"""Unit and concurrency tests for transport isolation, atomic storage, Studio safety, and runtime shutdown."""
from __future__ import annotations

import asyncio
import errno
import io
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi import HTTPException
from PIL import Image
from starlette.requests import ClientDisconnect, Request

from draw_studio.api import core as api_core, workflows as workflow_api
from draw_studio.errors import JobCanceled, StateConflict
from draw_studio.gallery import META_KEEP, Store, _parse_trash_days
from draw_studio.generation import queue_state, references
from draw_studio.generation.catalog import COMFY_BUILTIN_PRESETS
from draw_studio.generation.masked_edit import MaskedEdit
from draw_studio.generation.parameters import normalize_job
from draw_studio.generation.studio import Studio
from draw_studio.generation.video_reference import VIDEO_TASKS, reference_prompt
from draw_studio.generation.worker_bundle import build_runner_code, worker_rev
from draw_studio.llm import Provider, Providers, chat
from draw_studio.logs import LogBuffer
from draw_studio.network.routes import ProxyTransport, RouteSnapshot
from draw_studio.network.transport import (
    build_session,
    proxies_for_url,
    should_bypass_host,
    should_bypass_url,
)
from draw_studio.proxy import BYPASS_ENV, PROXY_ENV, ProxyProfiles
from draw_studio.runtime import (
    Runtime,
    ShutdownDrainError,
    _RETAINED_VOLUME_LOCKS,
    _RETAINED_VOLUME_LOCKS_GUARD,
    open_runtime,
)
from draw_studio.workflows.harness_errors import HarnessError


def _make_png(size=(96, 96), color=(20, 80, 180), mode="RGB") -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    if len(raw) < 1200:
        # Pad via PNG metadata chunk so studio's >1024B sanity check passes.
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("pad", "x" * 1200)
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=info)
        raw = buf.getvalue()
    return raw


class _StubColab:
    def __init__(self, *, release_gate: threading.Event | None = None, release_started: threading.Event | None = None):
        self.release_gate = release_gate
        self.release_started = release_started
        self.transport = None
        self.ensure_calls = 0
        self.uploaded: list[str] = []
        self.uploaded_jobs: list[dict] = []
        self.executed_code: list[str] = []
        self.interrupted = 0
        self.released_all = 0

    def set_transport(self, transport):
        self.transport = transport

    def has_credentials(self):
        return True

    def status_report(self, force=False, blocking=True):
        return {"authed": True, "ok": True, "sessions": [], "any_running": False}

    def ensure_session(self, **kw):
        self.ensure_calls += 1
        return SimpleNamespace(endpoint="ep-test", accelerator="A100", machine_shape="HIGH_RAM", url="https://ep.invalid")

    def upload_file(self, session, local: Path, remote: str):
        self.uploaded.append(remote)
        if remote == "content/job.json":
            self.uploaded_jobs.append(json.loads(local.read_text(encoding="utf-8")))

    def get_hf_token(self, fb=""):
        return fb

    def execute_code(self, session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        self.executed_code.append(code)
        if progress_cb:
            progress_cb({"label": "图像去噪", "pct": 50, "detail": "1/2", "rate": "1.0s/step"})

    def download_file(self, session, remote: str, local: Path):
        if remote.endswith("thumb.jpg"):
            raise RuntimeError("no thumb")
        local.write_bytes(_make_png((512, 512), (240, 20, 20)))

    def invalidate_status(self):
        pass

    def interrupt_active(self, endpoint=None):
        self.interrupted += 1

    def release_all(self):
        if self.release_started is not None:
            self.release_started.set()
        if self.release_gate is not None:
            assert self.release_gate.wait(5.0)
        self.released_all += 1
        return ["ep-test"]


# ── P1-01: Zero os.environ mutations, pure bypass matcher, lock-free callbacks, corrupt boot ──


def test_proxy_zero_environ_mutation_and_pure_bypass(tmp_path, monkeypatch):
    env_keys = (*PROXY_ENV, *BYPASS_ENV)
    before = {k: os.environ.get(k) for k in env_keys}
    log = LogBuffer()
    profiles = ProxyProfiles(
        tmp_path,
        {"proxy_url_a": "http://proxy-a.example:8080", "proxy_url_b": "socks5h://u:p@proxy-b.example:1080"},
        tmp_path / "queue.json",
        on_change=lambda: None,
        log=log,
    )
    assert isinstance(profiles, ProxyTransport)
    assert isinstance(profiles.transport, ProxyTransport)
    assert {k: os.environ.get(k) for k in env_keys} == before

    # Switching, saving, deleting, and polling routes must NEVER touch os.environ.
    profiles.configure("b")
    profiles.save("Extra", "https://proxy-c.example:8443")
    with profiles.allocation_routes(all_routes=True) as routes:
        assert len(routes) == 3
        assert all(isinstance(r, RouteSnapshot) for _, r in routes)
        assert routes[0][1].profile_id == "b"
    profiles.delete("a")
    profiles.configure("")
    profiles.close()
    assert {k: os.environ.get(k) for k in env_keys} == before

    # Pure bypass matcher never invokes requests.utils.should_bypass_proxies.
    def forbidden_bypass(*args, **kwargs):
        raise AssertionError("requests.utils.should_bypass_proxies mutates os.environ and must never be called")

    monkeypatch.setattr(requests.utils, "should_bypass_proxies", forbidden_bypass)
    snap = RouteSnapshot(
        profile_id="p1",
        revision=1,
        http="http://proxy.example:8080",
        https="http://proxy.example:8080",
        bypass=("localhost", ".internal.test", "10.0.0.0/8", "example.org:8443", "::1"),
    )
    assert should_bypass_host("localhost", snap.bypass)
    assert should_bypass_host("api.internal.test", snap.bypass)
    assert should_bypass_host("10.20.30.40", snap.bypass)
    assert should_bypass_host("::1", snap.bypass)
    assert should_bypass_url("https://example.org:8443/v1", snap)
    assert not should_bypass_url("https://example.org:443/v1", snap)
    assert proxies_for_url("https://huggingface.co/api", snap) == {
        "http": "http://proxy.example:8080",
        "https": "http://proxy.example:8080",
    }
    assert proxies_for_url("http://127.0.0.1:8000/v1", snap, bypass_private=True) == {}

    with build_session(snap) as s:
        assert s.trust_env is False
        settings_pub = s.merge_environment_settings("https://huggingface.co/api", {}, None, True, None)
        assert settings_pub["proxies"]["https"] == "http://proxy.example:8080"
        settings_local = s.merge_environment_settings("http://localhost:8000/api", {}, None, True, None)
        assert settings_local["proxies"] == {}


def test_proxy_on_change_runs_outside_lock(tmp_path):
    log = LogBuffer()
    callback_saw_unlocked = threading.Event()
    errors: list[BaseException] = []
    holder: dict[str, ProxyProfiles] = {}

    def on_change():
        # Attempt to acquire ProxyProfiles._lock from another thread while on_change runs.
        # If ProxyProfiles._lock were still held, this thread would deadlock.
        def reader():
            try:
                holder["p"].state()
                callback_saw_unlocked.set()
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=reader)
        t.start()
        t.join(timeout=2.0)
        assert not t.is_alive(), "Deadlock: _on_change() was invoked while holding ProxyProfiles._lock!"

    p = ProxyProfiles(
        tmp_path,
        {"proxy_url_a": "http://a.example:8080", "proxy_url_b": "http://b.example:8080"},
        tmp_path / "queue.json",
        on_change=on_change,
        log=log,
    )
    holder["p"] = p
    p.configure("b")
    assert callback_saw_unlocked.is_set() and not errors


def test_corrupt_proxies_json_backup_recovery_and_degraded_boot(tmp_path):
    log = LogBuffer()
    p = ProxyProfiles(
        tmp_path,
        {"proxy_url_main": "http://good.example:8080"},
        tmp_path / "queue.json",
        on_change=lambda: None,
        log=log,
    )
    assert p.path.is_file() and p.backup_path.is_file()

    # Case 1: Primary proxies.json corrupted while .proxies.json.bak is valid -> recovers from backup, does NOT wipe corrupt file.
    corrupt_bytes = "{broken json!!!"
    p.path.write_text(corrupt_bytes, encoding="utf-8")
    recovered = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=log)
    assert not recovered.degraded
    assert recovered.state()["active"] == "main"
    assert recovered.snapshot().https == "http://good.example:8080"
    assert p.path.read_text(encoding="utf-8") == corrupt_bytes

    # Case 2: Both primary and backup corrupted -> boots degraded (fail-closed, never wipes corrupt file, never falls back to direct!).
    p.backup_path.write_text("not-valid-backup", encoding="utf-8")
    degraded = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=log)
    assert degraded.degraded is True
    assert degraded.boot_error
    assert p.path.read_text(encoding="utf-8") == corrupt_bytes
    snap = degraded.snapshot()
    assert snap.profile_id == "__degraded__" and snap.configured is True
    if getattr(snap, "blocked", False):
        with pytest.raises(RuntimeError):
            degraded.proxies_for("https://huggingface.co/api")
    else:
        assert degraded.proxies_for("https://huggingface.co/api") != {}

    # Explicit user save recovers cleanly out of degraded mode and refreshes both primary and backup.
    degraded.save("Fresh", "http://fresh.example:8080")
    assert degraded.degraded is False
    assert degraded.snapshot().https == "http://fresh.example:8080"
    assert json.loads(p.path.read_text(encoding="utf-8"))["profiles"][0]["label"] == "Fresh"


def test_allocation_routes_cas_commit_vs_manual_override(tmp_path):
    log = LogBuffer()
    p = ProxyProfiles(
        tmp_path,
        {"proxy_url_a": "http://a.example:8080", "proxy_url_b": "http://b.example:8080"},
        tmp_path / "queue.json",
        on_change=lambda: None,
        log=log,
    )
    assert p.state()["active"] == "a"

    # Winning candidate commits via CAS when revision unchanged.
    routes = p.allocation_routes(all_routes=True)
    assert [r.profile_id for _, r in routes] == ["a", "b"]
    winner_b = routes[1][1]
    assert p.commit_allocation_route(winner_b) is True
    assert p.state()["active"] == "b"

    # Concurrent manual selection bumps selection_revision -> stale polling winner is rejected.
    routes2 = p.allocation_routes(all_routes=True)
    stale_a = next(r for _, r in routes2 if r.profile_id == "a")
    p.configure("")  # Manual user switch to system network.
    assert p.commit_allocation_route(stale_a) is False
    assert p.state()["active"] == ""


# ── P2-07 & Legacy llm.db discovery ────────────────────────────────────


def test_llm_temperature_forwarding_all_providers_and_legacy_db_discovery(tmp_path, monkeypatch):
    # Provider must not have dead fields.
    assert not hasattr(Provider, "context_window")
    assert not hasattr(Provider, "model_max_tokens")
    assert not hasattr(Provider, "max_tokens")

    sent: list[tuple[str, dict]] = []

    def fake_request(p, path, *, payload=None, params=None, timeout=30, route=None, transport=None):
        sent.append((p.kind, payload or {}))
        if p.kind == "openai":
            return {"choices": [{"message": {"content": "ok"}}]}
        if p.kind == "anthropic":
            return {"content": [{"type": "text", "text": "ok"}]}
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    monkeypatch.setattr("draw_studio.llm._request", fake_request)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    for kind in ("openai", "anthropic", "gemini"):
        prov = Provider("id1", kind, kind, "https://api.example.com", "sk-test", ["m1"], 1, legacy=False, enhanced_rewrite=False)
        assert chat(prov, "m1", msgs, max_tokens=64, timeout=10, temperature=0.35) == "ok"

    assert sent[0][1]["temperature"] == 0.35  # non-legacy OpenAI now forwards temperature!
    assert sent[1][1]["temperature"] == 0.35  # Anthropic forwards temperature!
    assert sent[2][1]["generationConfig"]["temperature"] == 0.35  # Gemini forwards temperature!

    # Legacy llm.db read-only discovery seeds canonical private/llm.sqlite3 when absent without modifying llm.db.
    legacy_root = tmp_path / "legacy_case"
    priv = legacy_root / "private"
    priv.mkdir(parents=True)
    legacy_db = priv / "llm.db"
    with sqlite3.connect(legacy_db) as db:
        db.execute("""CREATE TABLE providers (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, base_url TEXT NOT NULL,
            api_key TEXT NOT NULL, models TEXT NOT NULL, fetched INTEGER,
            revision INTEGER NOT NULL DEFAULT 0, legacy INTEGER NOT NULL DEFAULT 0
        )""")
        db.execute("CREATE TABLE settings (singleton INTEGER PRIMARY KEY CHECK(singleton=1), provider_id TEXT, model TEXT)")
        db.execute(
            "INSERT INTO providers(id,kind,name,base_url,api_key,models) VALUES(?,?,?,?,?,?)",
            ("llm_old", "openai", "Legacy", "https://legacy.example/v1", "sk-legacy", '["m-old"]'),
        )
        db.execute("INSERT INTO settings(singleton,provider_id,model) VALUES(1,'llm_old','m-old')")
    legacy_before = legacy_db.read_bytes()

    provs = Providers(legacy_root)
    assert provs.path == priv / "llm.sqlite3" and provs.path.is_file()
    assert provs.state()["active"] == {"provider_id": "llm_old", "model": "m-old"}
    assert legacy_db.read_bytes() == legacy_before  # legacy llm.db never mutated

    # When private/llm.sqlite3 already exists, legacy llm.db is NEVER merged.
    provs.save(kind="openai", name="Canonical", base_url_value="https://canon.example/v1", api_key="sk-new", models=["m-new"])
    with sqlite3.connect(legacy_db) as db:
        db.execute(
            "INSERT INTO providers(id,kind,name,base_url,api_key,models) VALUES(?,?,?,?,?,?)",
            ("llm_extra", "openai", "Extra", "https://extra.example/v1", "sk-extra", '["m-extra"]'),
        )
    reopened = Providers(legacy_root)
    ids = {p["id"] for p in reopened.state()["providers"]}
    assert "llm_extra" not in ids


# ── P1-01 & P3-01: Atomic gallery concurrent readers & TRASH_DAYS ──────


def test_atomic_latest_png_concurrent_readers_and_safe_trash_days(tmp_path):
    assert _parse_trash_days("14") == 14
    assert _parse_trash_days("invalid") == 7
    assert _parse_trash_days("") == 7
    assert _parse_trash_days("-5") == 1
    assert "custom_transformer_repo" in META_KEEP
    assert "custom_transformer_file" in META_KEEP

    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    png_a = _make_png((128, 128), (220, 40, 40))
    png_b = _make_png((128, 128), (40, 220, 40))
    src_a = tmp_path / "a.png"
    src_b = tmp_path / "b.png"
    src_a.write_bytes(png_a)
    src_b.write_bytes(png_b)
    valid_payloads = {png_a, png_b}

    store.save(src_a, "image", {"prompt": "seed", "custom_transformer_repo": "org/gguf", "custom_transformer_file": "a.gguf"})
    first_item = store.get("001")
    assert first_item is not None
    assert first_item["custom_transformer_repo"] == "org/gguf"
    assert first_item["custom_transformer_file"] == "a.gguf"

    latest = tmp_path / "out" / "latest.png"
    stop = threading.Event()
    read_errors: list[str] = []
    reads = {"count": 0}

    def reader():
        while not stop.is_set():
            try:
                raw = latest.read_bytes()
            except OSError as exc:
                read_errors.append(f"oserror:{exc}")
                return
            if raw not in valid_payloads:
                read_errors.append(f"torn_read:len={len(raw)}")
                return
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
            except Exception as exc:
                read_errors.append(f"corrupt_png:{exc}")
                return
            reads["count"] += 1

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for i in range(40):
            store.save(src_a if i % 2 == 0 else src_b, "image", {"prompt": f"round {i}"})
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5.0)
    assert not read_errors, read_errors
    assert reads["count"] > 0


# ── P1-08 & P3-01: Runtime missing secret.env & strict shutdown order ──


def test_runtime_missing_secret_error_and_shutdown_order(tmp_path, monkeypatch):
    monkeypatch.delenv("QP_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="secret.env"):
        Runtime.open(tmp_path)

    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)

    order: list[str] = []
    orig_hs = rt.harness_sessions.shutdown
    orig_dsh = rt.dsh.shutdown
    orig_studio = rt.studio.shutdown
    orig_detach = rt.workflows.detach_harness
    orig_close = rt.harness_store.close

    monkeypatch.setattr(rt.harness_sessions, "shutdown", lambda: (order.append("harness_sessions"), orig_hs()))
    monkeypatch.setattr(rt.dsh, "shutdown", lambda: (order.append("dsh"), orig_dsh()))
    monkeypatch.setattr(rt.studio, "shutdown", lambda: (order.append("studio"), orig_studio()))
    monkeypatch.setattr(rt.workflows, "detach_harness", lambda: (order.append("detach_harness"), orig_detach()))
    monkeypatch.setattr(rt.harness_store, "close", lambda: (order.append("harness_store_close"), orig_close()))

    rt.shutdown()
    assert order[:4] == ["harness_sessions", "dsh", "studio", "detach_harness"]
    assert rt.studio.on_job_finished is None


# ── P1-09, P2-05, P1-11, P2-03, P3-04: Studio fixes & invariants ───────


def test_studio_comfy_preset_last_frame_toctou_and_release_all_concurrency(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    gate = threading.Event()
    started = threading.Event()
    colab = _StubColab(release_gate=gate, release_started=started)
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    assert colab.transport is studio.proxies

    # 1. save_studio_preset must preserve ComfyUI config (both nested and top-level diffusion, or template defaults).
    top_preset, _ = studio.save_studio_preset({
        "name": "Comfy Top-Level",
        "mode": "image",
        "engine": "comfyui",
        "diffusion": COMFY_BUILTIN_PRESETS[0]["diffusion"],
    })
    assert top_preset["engine"] == "comfyui"
    assert top_preset["comfy"]["diffusion"] == COMFY_BUILTIN_PRESETS[0]["diffusion"]

    # Nested comfy config without explicit engine field also saves as comfyui (never silently downgraded).
    implicit_comfy, _ = studio.save_studio_preset({
        "name": "Comfy Implicit Engine",
        "mode": "image",
        "comfy": {
            "template": "qwen-image-2.1",
            "diffusion": COMFY_BUILTIN_PRESETS[0]["diffusion"],
        },
    })
    assert implicit_comfy["engine"] == "comfyui"
    assert implicit_comfy["comfy"]["template"] == "qwen-image-2.1"

    # Explicit engine="comfyui" without diffusion raises ValueError instead of silently falling back to diffusers.
    with pytest.raises(ValueError, match="扩散模型"):
        studio.save_studio_preset({
            "name": "Comfy Missing Diffusion",
            "mode": "image",
            "engine": "comfyui",
            "comfy": {"template": "qwen-image-2.1"},
        })

    # 2. last_frame.bin TOCTOU: deleting last_frame concurrently between ref_blobs() and read_last_ref_bytes()
    #    raises a clean ValueError instead of raw FileNotFoundError.
    studio.set_ref("first", _make_png(), "upload")
    studio.set_ref("last", _make_png(), "upload")
    orig_ref_blobs = studio.ref_blobs
    ref_blobs_entered = threading.Event()
    last_deleted = threading.Event()

    def interleaved_ref_blobs():
        blobs = orig_ref_blobs()
        ref_blobs_entered.set()
        assert last_deleted.wait(2.0)
        return blobs

    studio.ref_blobs = interleaved_ref_blobs  # type: ignore[method-assign]
    try:
        def deleter():
            assert ref_blobs_entered.wait(2.0)
            studio.clear_ref("last")
            last_deleted.set()

        t_del = threading.Thread(target=deleter, daemon=True)
        t_del.start()
        with pytest.raises(ValueError, match="尾帧"):
            studio.enqueue(normalize_job({"mode": "video", "workflow": "fl2va", "prompt": "go", "has_last_image": True}))
        t_del.join(timeout=2.0)
    finally:
        studio.ref_blobs = orig_ref_blobs  # type: ignore[method-assign]

    # 3. start_release_all sets _releasing_all synchronously, blocks concurrent enqueue, and shutdown joins release thread.
    assert studio.start_release_all() is True
    assert studio._releasing_all is True
    assert studio.start_release_all() is False  # Already releasing
    with pytest.raises(StateConflict):
        studio.enqueue(normalize_job({"prompt": "blocked during release"}))
    assert started.wait(2.0)

    shutdown_waiting = threading.Event()
    shutdown_done = threading.Event()
    orig_save = studio._save_state_locked

    def spy_save(*, strict: bool = False):
        orig_save(strict=strict)
        if studio._closing:
            shutdown_waiting.set()

    studio._save_state_locked = spy_save  # type: ignore[method-assign]

    def do_shutdown():
        studio.shutdown()
        shutdown_done.set()

    t_sd = threading.Thread(target=do_shutdown, daemon=True)
    t_sd.start()
    assert shutdown_waiting.wait(2.0), "shutdown() did not enter teardown phase"
    assert not shutdown_done.is_set(), "shutdown() must wait for active release thread to finish"
    gate.set()
    t_sd.join(timeout=5.0)
    assert shutdown_done.is_set()
    assert not studio._release_threads


def test_masked_edit_edge_crop_aspect_ratio_missing_blob_guard_and_sampling_meta(tmp_path):
    # 1. Edge stroke on 1000x1000 image shifts crop inside bounds preserving full padded dimensions!
    rgba_src = _make_png((1000, 1000), (10, 20, 30, 200), mode="RGBA")
    edge_mask = {
        "source_id": "001",
        "strokes": [{"size": 0.04, "points": [[0.02, 0.50]]}],
    }
    edit = MaskedEdit(rgba_src, edge_mask)
    cw, ch = edit.crop.size
    assert edit.box[0] == 0
    assert cw == ch, f"Edge crop distorted square stroke: {edit.box} ({cw}x{ch})"

    # Extreme thin edge strip: letterbox/unpad preserves aspect ratio & alpha/unmasked pixels.
    thin_src = _make_png((1000, 120), (15, 25, 35, 180), mode="RGBA")
    thin_mask = {
        "source_id": "001",
        "strokes": [{"size": 0.2, "points": [[0.05, 0.5], [0.95, 0.5]]}],
    }
    thin_edit = MaskedEdit(thin_src, thin_mask)
    sw, sh = thin_edit.prepare_sampling(1024, 1024)
    assert (sw, sh) == (1024, 512)
    ref_img = Image.open(io.BytesIO(thin_edit.reference()))
    # Reference canvas matches sampled aspect ratio (2:1) rather than stretching 8.3:1 -> 2:1.
    assert abs((ref_img.width / ref_img.height) - (sw / sh)) < 0.05
    # Generate a 2-color image where top half (active unpadded region) is bright green and bottom padding is blue.
    gen = Image.new("RGBA", (sw, sh), (0, 0, 255, 255))
    active_h = round(sh * thin_edit.crop.height / thin_edit.canvas_size[1])
    for y in range(active_h):
        for x in range(sw):
            gen.putpixel((x, y), (0, 255, 0, 255))
    comp = thin_edit.composite(gen)
    assert comp.mode == "RGBA" and comp.size == (1000, 120)
    # Unmasked corner preserves original RGBA pixel exactly.
    assert comp.getpixel((0, 0)) == (15, 25, 35, 180)
    # Painted center receives green from active region (not blue padding).
    assert comp.getpixel((500, 60))[:3] == (0, 255, 0)

    # 2. Missing mask source blob is rejected BEFORE GPU allocation!
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    with pytest.raises(ValueError, match="局部改图"):
        studio.enqueue_with_refs(
            normalize_job({"prompt": "fix", "edit_mask": edge_mask}),
            ref_blobs=[],
        )
    assert colab.ensure_calls == 0

    # 3. Masked edit execution records actual sampled dimensions (sampling_width/sampling_height) and omits chain_from when chain=False.
    src_path = tmp_path / "src.png"
    src_path.write_bytes(_make_png((400, 200), (10, 40, 90)))
    rid = store.save(src_path, "image", {"prompt": "orig"})
    mask = {"source_id": rid, "strokes": [{"size": 0.1, "points": [[0.02, 0.5]]}]}
    jobs = studio.enqueue(normalize_job({"prompt": "paint", "width": 768, "height": 1152, "edit_mask": mask, "chain": False}))
    done = studio.wait_for_job(jobs[0]["id"], timeout=5.0)
    assert done["status"] == "done", done
    saved = store.get(done["round_id"])
    assert saved is not None
    # Actual sampled size matches remote job.json (NOT original requested 768x1152).
    remote_job = colab.uploaded_jobs[-1]
    assert remote_job["width"] != 768
    assert saved["meta"]["sampling_width"] == remote_job["width"]
    assert saved["meta"]["sampling_height"] == remote_job["height"]
    assert "chain_from" not in saved["meta"]
    studio.shutdown()


def test_video_reference_prompt_idempotence_and_summary_pictures():
    plain_cases = [
        "make the street rainy at dusk",
        "character waves at the camera",
    ]
    summary_cases = [
        "summary: A traveler walks across the bridge.\nintegrated_multimodal_description: [Shot 1] Wide shot.",
        "summary: [video editing] Keep the lighting steady.\nintegrated_multimodal_description: [Shot 1] Mid shot.",
        "summary: [custom tag] Stylized anime scene.\nintegrated_multimodal_description: [Shot 1] Close up.",
    ]
    for task in VIDEO_TASKS:
        for img_count in (0, 1, 2, 3):
            for base in (*plain_cases, *summary_cases):
                once = reference_prompt(base, task, img_count)
                twice = reference_prompt(once, task, img_count)
                assert twice == once, f"Not idempotent for task={task} n={img_count}: {once!r} != {twice!r}"
                assert "<Video 1>" in once
                expected_pics = max(img_count, 1 if task == "motion" else 0)
                for idx in range(1, expected_pics + 1):
                    assert f"<Picture {idx}>" in once, f"Missing <Picture {idx}> for task={task} n={img_count}: {once!r}"


def test_comfy_uploads_worker_modules_worker_rev_hashing_and_job_canceled(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    # 1. ComfyUI job uploads worker_modules_for("image", "comfyui") (never skips helper modules).
    comfy_payload = normalize_job({
        "mode": "image",
        "engine": "comfyui",
        "comfy": {
            "template": COMFY_BUILTIN_PRESETS[0]["template"],
            "diffusion": COMFY_BUILTIN_PRESETS[0]["diffusion"],
            "text_encoder": COMFY_BUILTIN_PRESETS[0]["text_encoder"],
            "vae": COMFY_BUILTIN_PRESETS[0]["vae"],
        },
        "prompt": "comfy test",
    })
    jobs = studio.enqueue(comfy_payload)
    done = studio.wait_for_job(jobs[0]["id"], timeout=5.0)
    assert done["status"] == "done", done
    assert "content/colab_worker.py" in colab.uploaded
    assert "content/model_registry.py" in colab.uploaded
    assert "importlib.invalidate_caches()" in colab.executed_code[-1]
    assert "_LOADED_MODULES" in colab.executed_code[-1]
    assert colab.executed_code[-1].index("importlib.reload(colab_worker)") < colab.executed_code[-1].index("_LOADED_REV =")

    # 2. worker_rev changes when module name or boundary shifts (length-delimited hashing).
    w_dir = tmp_path / "bundle"
    w_dir.mkdir()
    w_main = w_dir / "worker.py"
    w_a = w_dir / "a.py"
    w_b = w_dir / "b.py"
    w_main.write_bytes(b"main")
    w_a.write_bytes(b"12")
    w_b.write_bytes(b"34")
    rev1 = worker_rev(w_main, [w_a, w_b])
    w_a.write_bytes(b"123")
    w_b.write_bytes(b"4")
    rev2 = worker_rev(w_main, [w_a, w_b])
    assert rev1 != rev2

    # 3. JobCanceled classifies as canceled without localized string matching.
    def raise_canceled(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        raise JobCanceled("custom non-localized cancel")

    colab.execute_code = raise_canceled  # type: ignore[method-assign]
    cjobs = studio.enqueue(normalize_job({"prompt": "cancel me"}))
    cdone = studio.wait_for_job(cjobs[0]["id"], timeout=5.0)
    assert cdone["status"] == "canceled"

    # 4. Restart recovery stamps structured interrupted_restart=True.
    queue_file = store.out / "queue.json"
    saved_q = json.loads(queue_file.read_text(encoding="utf-8"))
    saved_q["running"] = [{
        "id": "j0099deadbeef",
        "payload": normalize_job({"prompt": "in flight"}),
        "status": "running",
        "created_at": int(time.time()),
    }]
    queue_file.write_text(json.dumps(saved_q), encoding="utf-8")
    rec = studio.recover()
    assert rec["interrupted"] == "j0099deadbeef"
    rec_job = studio.find_job("j0099deadbeef")
    assert rec_job is not None and rec_job.get("interrupted_restart") is True

    # 5. build_runner_code includes eviction of old + new module names.
    code = build_runner_code("tok", "abc123", ("model_registry", "worker_comfy"))
    assert "importlib.invalidate_caches()" in code
    assert "_LOADED_MODULES" in code
    studio.shutdown()


# ── Wash-1 F2 Regressions (P0/P1/P2) ───────────────────────────────────


def test_enqueue_and_retry_strict_persistence_enospc_rollback(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    studio.set_ref("first", _make_png(), "upload")

    # 1. Ordinary enqueue enforces strict=True and rolls back queue + snapshots on ENOSPC.
    def fail_enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(queue_state, "atomic_write_json", fail_enospc)
    with pytest.raises(OSError) as exc_info:
        studio.enqueue(normalize_job({"prompt": "enospc enqueue", "has_image": True}))
    assert exc_info.value.errno == errno.ENOSPC
    assert len(studio._queue) == 0
    assert not list(studio.queue_refs_dir.glob("*.bin")) if studio.queue_refs_dir.exists() else True

    # 2. Seed a retryable failed job with intact snapshot, then inject ENOSPC on retry.
    monkeypatch.undo()
    colab.execute_code = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    created = studio.enqueue(normalize_job({"prompt": "retry enospc", "has_image": True}))
    failed = studio.wait_for_job(created[0]["id"], timeout=5.0)
    assert failed["status"] == "error" and failed["retryable"] is True
    orig_snap = studio._ref_snapshot_path(failed["id"], "first")
    assert orig_snap.is_file()
    orig_bytes = orig_snap.read_bytes()

    monkeypatch.setattr(queue_state, "atomic_write_json", fail_enospc)
    with pytest.raises(OSError):
        studio.retry_job(failed["id"])
    # Original retry snapshot MUST remain intact and retried_as must be rolled back!
    assert orig_snap.is_file() and orig_snap.read_bytes() == orig_bytes
    assert studio.find_job(failed["id"])["retried_as"] is None
    assert len(studio._queue) == 0

    # Once disk space returns, retry succeeds and retires the old snapshot after durable commit.
    monkeypatch.undo()
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    new_id = studio.retry_job(failed["id"])
    assert new_id and new_id != failed["id"]
    assert studio.find_job(failed["id"])["retried_as"] == new_id
    assert not orig_snap.exists()
    assert studio._ref_snapshot_path(new_id, "first").read_bytes() == orig_bytes
    studio.shutdown()


def test_store_save_outside_studio_lock(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    in_save = threading.Event()
    release_save = threading.Event()
    orig_save = store.save

    def gated_save(*args, **kwargs):
        in_save.set()
        assert release_save.wait(5.0)
        return orig_save(*args, **kwargs)

    store.save = gated_save  # type: ignore[method-assign]
    jobs = studio.enqueue(normalize_job({"prompt": "unlocked save"}))
    assert in_save.wait(5.0)
    try:
        # Must acquire studio._lock cleanly while store.save() is blocked in I/O.
        snap_done = threading.Event()

        def probe():
            studio.snapshot()
            snap_done.set()

        t = threading.Thread(target=probe, daemon=True)
        t.start()
        assert snap_done.wait(2.0), "Deadlock: Studio._lock held across Store.save()!"
        t.join(timeout=2.0)
    finally:
        release_save.set()
    done = studio.wait_for_job(jobs[0]["id"], timeout=5.0)
    assert done["status"] == "done" and done["round_id"] == "001"
    studio.shutdown()


def test_retry_job_three_phase_unlocked_and_concurrent_idempotence(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    studio.set_ref("first", _make_png(), "upload")

    colab.execute_code = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fail once"))  # type: ignore[method-assign]
    jobs = studio.enqueue(normalize_job({"prompt": "retry unlocked", "has_image": True}))
    failed = studio.wait_for_job(jobs[0]["id"], timeout=5.0)
    assert failed["retryable"] is True

    in_prefetch = threading.Event()
    release_prefetch = threading.Event()

    def gated_prefetch(payloads):
        in_prefetch.set()
        assert release_prefetch.wait(5.0)
        return {}

    monkeypatch.setattr(studio, "prefetch_lora_checks", gated_prefetch)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    with ThreadPoolExecutor(2) as pool:
        f1 = pool.submit(studio.retry_job, failed["id"])
        assert in_prefetch.wait(3.0)
        f2 = pool.submit(studio.retry_job, failed["id"])
        try:
            # studio._lock must NOT be held during retry_job() Phase 2 (prefetch / disk reads / enqueue Phase 1).
            snap_done = threading.Event()
            t = threading.Thread(target=lambda: (studio.snapshot(), snap_done.set()), daemon=True)
            t.start()
            assert snap_done.wait(2.0), "Deadlock: Studio._lock held across retry_job() I/O!"
            t.join(timeout=2.0)
        finally:
            release_prefetch.set()
        id1 = f1.result(timeout=5.0)
        id2 = f2.result(timeout=5.0)
    assert id1 == id2
    assert len(studio._queue) == 1
    studio.shutdown()


def test_on_job_finished_never_runs_under_studio_locks(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    callback_events: list[str] = []
    callback_errors: list[str] = []
    done_cb_seen = threading.Event()
    release_cb_done = threading.Event()

    def verify_unlocked_callback(job: dict):
        # Probe Studio._lock from a second thread; if caller holds studio._lock/_work, this deadlocks!
        ok = threading.Event()
        t = threading.Thread(target=lambda: (studio.snapshot(), ok.set()), daemon=True)
        t.start()
        if not ok.wait(2.0):
            callback_errors.append(f"lock_held_for_{job['id']}")
        t.join(timeout=2.0)
        callback_events.append(job["id"])
        if job.get("payload", {}).get("prompt") == "complete-cb":
            done_cb_seen.set()
        if job.get("payload", {}).get("prompt") == "release-clear":
            release_cb_done.set()

    studio.on_job_finished = verify_unlocked_callback

    # 1. job_worker completion path.
    j_done = studio.enqueue(normalize_job({"prompt": "complete-cb"}))[0]["id"]
    assert studio.wait_for_job(j_done, timeout=5.0)["status"] == "done"
    assert done_cb_seen.wait(3.0)
    assert j_done in callback_events

    # 2. remove_queued, cancel_job, clear_queue, cancel_current paths.
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    j_rm = studio.enqueue(normalize_job({"prompt": "remove-cb"}))[0]["id"]
    assert studio.remove_queued(j_rm) is True
    assert j_rm in callback_events

    j_cancel = studio.enqueue(normalize_job({"prompt": "cancel-cb"}))[0]["id"]
    assert studio.cancel_job(j_cancel) is True
    assert j_cancel in callback_events

    j_clear = studio.enqueue(normalize_job({"prompt": "clear-cb"}))[0]["id"]
    assert studio.clear_queue() == 1
    assert j_clear in callback_events

    j_cur = studio.enqueue(normalize_job({"prompt": "cancel-current-cb"}))[0]["id"]
    studio.cancel_current(clear_queue=True)
    assert j_cur in callback_events

    # 3. Reentrant allocation.begin_release_all_locked -> studio.clear_queue() path.
    j_rel = studio.enqueue(normalize_job({"prompt": "release-clear"}))[0]["id"]
    assert studio.start_release_all() is True
    assert release_cb_done.wait(3.0)
    assert j_rel in callback_events
    assert not callback_errors, callback_errors
    studio.shutdown()


def test_job_error_redacts_secrets_and_stage_based_progress_precedence(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    # 1. Stage-based image_denoise precedence works regardless of localized label text.
    observed_progress: list[dict | None] = []

    def staged_exec(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        assert progress_cb is not None
        progress_cb({"stage": "image_denoise", "label": "Renamed Denoise Label", "pct": 40, "detail": "2/5", "rate": ""})
        observed_progress.append(dict(studio.snapshot()["current"]["progress"]))
        # Unlabeled tqdm noise without stage must NOT clobber image_denoise progress.
        progress_cb({"label": "", "pct": 99, "detail": "99/100", "rate": ""})
        observed_progress.append(dict(studio.snapshot()["current"]["progress"]))

    colab.execute_code = staged_exec  # type: ignore[method-assign]
    j_ok = studio.enqueue(normalize_job({"prompt": "stage progress"}))[0]["id"]
    assert studio.wait_for_job(j_ok, timeout=5.0)["status"] == "done"
    assert observed_progress[0]["label"] == "Renamed Denoise Label"
    assert observed_progress[1]["pct"] == 40
    assert observed_progress[1]["stage"] == "image_denoise"

    # 2. Exception secrets are redacted before saving job["error"] into queue.json!
    secret_hf = "hf_" + "Z" * 28
    secret_url = "https://ep.invalid/api/contents?access_token=SUPERSECRETTOKEN123"

    def fail_with_secret(*args, **kwargs):
        raise RuntimeError(f"failed bearer {secret_hf} url={secret_url}")

    colab.execute_code = fail_with_secret  # type: ignore[method-assign]
    j_err = studio.enqueue(normalize_job({"prompt": "secret err"}))[0]["id"]
    err_job = studio.wait_for_job(j_err, timeout=5.0)
    assert err_job["status"] == "error"
    assert secret_hf not in err_job["error"]
    assert "SUPERSECRETTOKEN123" not in err_job["error"]
    raw_q = (store.out / "queue.json").read_text(encoding="utf-8")
    assert secret_hf not in raw_q
    assert "SUPERSECRETTOKEN123" not in raw_q
    studio.shutdown()


def test_start_job_thread_failure_rolls_back_running_state(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    created = studio.enqueue(normalize_job({"prompt": "thread start failure"}))
    job_obj = studio._queue[0]

    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("can't start thread")))
    with studio._work:
        with pytest.raises(RuntimeError, match="can't start thread"):
            studio._start_job_locked(job_obj)
    assert len(studio._running) == 0
    assert len(studio._job_threads) == 0
    assert len(studio._queue) == 1
    assert studio._queue[0]["id"] == created[0]["id"]
    assert studio._queue[0]["status"] == "queued"
    studio.shutdown()


def test_wait_for_job_deadline_cancels_gpu_job(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    started = threading.Event()
    interrupted = threading.Event()

    def slow_exec(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        started.set()
        assert interrupted.wait(5.0)
        raise JobCanceled("interrupted")

    def on_interrupt(endpoint=None):
        colab.interrupted += 1
        interrupted.set()

    colab.execute_code = slow_exec  # type: ignore[method-assign]
    colab.interrupt_active = on_interrupt  # type: ignore[method-assign]
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    jid = studio.enqueue(normalize_job({"prompt": "timeout cancel"}))[0]["id"]
    assert started.wait(3.0)
    res = studio.wait_for_job(jid, timeout=0.1)
    assert res["status"] == "error" and "超时" in res["error"]
    assert colab.interrupted >= 1
    assert jid not in studio._running
    studio.shutdown()


def test_reference_staging_and_video_probe_run_outside_studio_lock(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    def assert_unlocked_while(fn, target_mod, attr_name):
        entered = threading.Event()
        release = threading.Event()
        orig = getattr(target_mod, attr_name)

        def wrapped(*args, **kwargs):
            entered.set()
            assert release.wait(5.0)
            return orig(*args, **kwargs)

        monkeypatch.setattr(target_mod, attr_name, wrapped)
        err: list[BaseException] = []

        def worker():
            try:
                fn()
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        assert entered.wait(3.0)
        try:
            snap_ok = threading.Event()
            t_snap = threading.Thread(target=lambda: (studio.snapshot(), snap_ok.set()), daemon=True)
            t_snap.start()
            assert snap_ok.wait(2.0), f"Deadlock: studio._lock held during {attr_name}!"
            t_snap.join(timeout=2.0)
        finally:
            release.set()
        t.join(timeout=5.0)
        monkeypatch.setattr(target_mod, attr_name, orig)
        assert not err, err

    raw = _make_png()
    assert_unlocked_while(lambda: studio.set_ref("first", raw, "upload"), references, "stage_bytes")
    assert_unlocked_while(lambda: studio.add_ref(raw, "upload"), references, "stage_bytes")

    monkeypatch.setattr(references, "probe_reference_video", lambda path: 4.5)
    assert_unlocked_while(lambda: studio.set_video_ref(b"\x00" * 128, "upload"), references, "probe_reference_video")
    assert studio.refs_report()["video"]["duration_s"] == 4.5
    studio.shutdown()


def test_remote_ref_hash_mismatch_invalidates_cache_and_retries_bounded(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    ref_bytes = _make_png((64, 64), (10, 200, 30))
    last_bytes = _make_png((64, 64), (200, 10, 30))
    studio.set_ref("first", ref_bytes, "upload")
    studio.set_ref("last", last_bytes, "upload")

    import hashlib

    ref_h = hashlib.sha256(ref_bytes).hexdigest()
    last_h = hashlib.sha256(last_bytes).hexdigest()
    runtime_key = ("ep-test", "https://ep.invalid")
    studio._remote_ref_cache[runtime_key] = {ref_h, last_h}

    attempts = {"n": 0}

    def exec_once_mismatch(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("Colab 执行报错：RuntimeError: REF_HASH_MISMATCH: stale cache")

    colab.execute_code = exec_once_mismatch  # type: ignore[method-assign]
    jid = studio.enqueue(
        normalize_job({"mode": "video", "workflow": "fl2va", "prompt": "reupload test", "has_image": True, "has_last_image": True})
    )[0]["id"]
    # For video stub download, return valid bytes > 1024.
    colab.download_file = lambda s, r, local: local.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 2048) if not r.endswith("thumb.jpg") else (_ for _ in ()).throw(RuntimeError("no thumb"))  # type: ignore[method-assign]
    done = studio.wait_for_job(jid, timeout=5.0)
    assert done["status"] == "done", done
    assert attempts["n"] == 2
    assert "content/reference.bin" in colab.uploaded
    assert "content/last_frame.bin" in colab.uploaded
    assert ref_h in studio._remote_ref_cache[runtime_key]

    # Bounded retry: if mismatch persists on retry attempt, fails cleanly after 2 total executions.
    attempts["n"] = 0
    colab.execute_code = lambda *a, **k: (attempts.__setitem__("n", attempts["n"] + 1), (_ for _ in ()).throw(RuntimeError("REF_HASH_MISMATCH: persistent")))  # type: ignore[method-assign]
    jid2 = studio.enqueue(normalize_job({"prompt": "bounded mismatch", "has_image": True}))[0]["id"]
    failed = studio.wait_for_job(jid2, timeout=5.0)
    assert failed["status"] == "error"
    assert attempts["n"] == 2
    studio.shutdown()


def test_gallery_save_failure_cleans_provisional_files_without_metadata_less_round(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    src = tmp_path / "sample.png"
    src.write_bytes(_make_png((64, 64), (50, 120, 210)))
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"\xff\xd8" + b"0" * 128 + b"\xff\xd9")

    monkeypatch.setattr(store, "_write_meta", lambda path, data: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")))
    with pytest.raises(OSError):
        store.save(src, "image", {"prompt": "will fail meta", "job_id": "j0001"}, thumb)

    assert store.list()["rounds"] == []
    leftover = [p.name for p in store.rounds.iterdir() if p.name != ".seq"]
    assert leftover == [], f"Provisional or metadata-less round files leaked: {leftover}"
    assert not (store.out / "latest.png").exists()


def test_corrupt_queue_json_quarantined_and_preserved_across_shutdown(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    corrupt_text = "{corrupt queue json!!!"
    studio.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio.queue_state_path.write_text(corrupt_text, encoding="utf-8")

    rec = studio.recover()
    assert rec == {"queued": 0, "interrupted": None}
    assert studio._queue_state_corrupt is True
    quarantined = list(store.out.glob("queue.json.corrupt.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == corrupt_text

    # Automatic save during shutdown must NOT clobber the corrupt queue.json with an empty queue!
    studio.shutdown()
    assert studio.queue_state_path.read_text(encoding="utf-8") == corrupt_text


def test_runtime_housekeeping_safe_prune_contract_and_shutdown_drain(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    rt = Runtime.open(tmp_path)
    # Prepare one saved workflow run on disk.
    saved_run_id = "wr_saved1234"
    run_dir = rt.workflows.runs_dir / saved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")

    prune_called = threading.Event()
    prune_kwargs: dict[str, object] = {}

    def spy_prune_expired(*, active_keys=(), is_saved_run=None, prune_history=False):
        prune_kwargs["active_keys"] = set(active_keys)
        prune_kwargs["is_saved_run"] = is_saved_run
        prune_kwargs["prune_history"] = prune_history
        prune_called.set()
        return {}

    monkeypatch.setattr(rt.harness_store, "prune_expired", spy_prune_expired)
    monkeypatch.setattr("draw_studio.runtime.prune_profiles", lambda root: (_ for _ in ()).throw(OSError("perm")))

    # Attach an Event-gated workflow thread that exits once _cancel_event is set during shutdown().
    wf_exited = threading.Event()
    store_closed_after_wf = {"ok": False}

    def fake_wf_thread():
        assert rt.workflows._cancel_event.wait(5.0)
        wf_exited.set()

    t_wf = threading.Thread(target=fake_wf_thread, daemon=True)
    t_wf.start()
    rt.workflows._active_thread = t_wf

    orig_close = rt.harness_store.close

    def spy_close():
        store_closed_after_wf["ok"] = wf_exited.is_set() and not t_wf.is_alive()
        orig_close()

    monkeypatch.setattr(rt.harness_store, "close", spy_close)

    async def exercise():
        async with open_runtime(tmp_path, services=rt):
            assert prune_called.wait(3.0)

    asyncio.run(exercise())
    assert prune_kwargs["prune_history"] is False
    is_saved = prune_kwargs["is_saved_run"]
    assert callable(is_saved)
    assert is_saved(saved_run_id) is True
    assert is_saved("wr_nonexistent999") is False
    assert store_closed_after_wf["ok"] is True
    logs_text = "\n".join(rt.log.since(0)[0])
    assert "助手配置目录未能清理" in logs_text
    assert "助手插件目录" not in logs_text


def test_seed_scope_session_respects_deletion_guard_and_delete_run_unbounded_keys(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)
    try:
        # 1. W1-P1-02: _seed_scope_session_if_needed must not resurrect a scope being deleted.
        scope = "cr_" + "d" * 32
        exchanges = [{"id": "t1", "user": "hi", "answer": "hello", "state": "done", "tools": []}]
        in_delete = threading.Event()
        release_delete = threading.Event()
        monkeypatch.setattr(workflow_api, "recent_exchanges", lambda root, key: [] if release_delete.is_set() else exchanges)

        def deleter():
            with rt.harness_sessions.deletion_guard((scope,)):
                in_delete.set()
                assert release_delete.wait(3.0)
                rt.harness_store.delete_session(scope)

        t = threading.Thread(target=deleter, daemon=True)
        t.start()
        assert in_delete.wait(3.0)
        # Concurrent seeding sees _deleting[scope] > 0 and returns without inserting!
        workflow_api._seed_scope_session_if_needed(rt, scope)
        release_delete.set()
        t.join(timeout=3.0)
        assert rt.harness_store.get_session(scope) is None

        # 2. W1-P2-07: delete_run queries unbounded session_keys_for_run(run_id) and rejects 409 session_busy
        #    when any returned key (even >100th or run_id-only with different scope) has an active turn!
        run_id = "wr_unbounded1234"
        extra_keys = [f"as_{i:032x}" for i in range(120)]
        busy_key = extra_keys[-1]
        monkeypatch.setattr(rt.harness_store, "session_keys_for_run", lambda rid: extra_keys if rid == run_id else [], raising=False)
        lease = rt.harness_sessions.register_turn(busy_key, "t" * 32, threading.Event(), scope="other_scope")
        try:
            with pytest.raises(HarnessError) as exc_info:
                workflow_api.delete_run(run_id, rt)
            assert exc_info.value.code == "session_busy"
        finally:
            rt.harness_sessions.clear_turn(lease)
    finally:
        rt.shutdown()


def test_media_file_disconnect_closes_fd_and_unguarded_runtime_returns_503(tmp_path):
    # 1. Unguarded runtime(request) returns HTTP 503 service_unavailable instead of raw AttributeError.
    bare_app = SimpleNamespace(state=SimpleNamespace())
    bare_req = Request({"type": "http", "method": "GET", "path": "/api/status", "headers": [], "app": bare_app})
    with pytest.raises(HTTPException) as exc_info:
        api_core.runtime(bare_req)
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["code"] == "service_unavailable"

    # 2. HttpBoundary middleware returns 503 JSON ErrorEnvelope when app.state.runtime is absent.
    sent_messages: list[dict] = []

    async def dummy_app(scope, receive, send):
        raise AssertionError("inner app should not be called without runtime")

    async def fake_receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def fake_send(msg):
        sent_messages.append(msg)

    boundary = api_core.HttpBoundary(dummy_app)
    scope = {"type": "http", "method": "GET", "path": "/api/status", "headers": [], "query_string": b"", "app": bare_app}
    asyncio.run(boundary(scope, fake_receive, fake_send))
    assert sent_messages[0]["status"] == 503
    body = json.loads(sent_messages[1]["body"].decode("utf-8"))
    assert body["code"] == "service_unavailable"

    # 3. _ManagedFileResponse closes FD deterministically inside ASGI finally on ClientDisconnect
    #    even while a strong reference to the response is still held!
    sample = tmp_path / "big.bin"
    sample.write_bytes(b"A" * (256 * 1024))
    req = Request({"type": "http", "method": "GET", "path": "/file", "headers": []})
    resp = api_core.media_file(req, sample, "application/octet-stream")
    assert isinstance(resp, api_core._ManagedFileResponse)
    file_obj = resp._file_obj
    assert not file_obj.closed

    chunks_sent = {"n": 0}

    async def disconnect_send(msg):
        if msg["type"] == "http.response.body":
            chunks_sent["n"] += 1
            if chunks_sent["n"] == 1:
                raise ClientDisconnect()

    async def idle_receive():
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    with pytest.raises(ClientDisconnect):
        asyncio.run(resp({"type": "http"}, idle_receive, disconnect_send))
    # Response is STILL referenced here; FD MUST already be closed!
    assert file_obj.closed is True


# ── Wash-2 W2F-2 Regressions (P0/P1/P2) ────────────────────────────────


def test_w2a_p0_01_corrupt_queue_quarantine_structural_validation_and_ref_preservation(tmp_path, monkeypatch):
    # 1. Backup creation OSError -> _queue_state_corrupt stays True, strict save refuses overwrite.
    root1 = tmp_path / "case1"
    log = LogBuffer()
    store1 = Store(root1 / "out", log)
    studio1 = Studio(root1, {}, _StubColab(), store1, log, 600)
    corrupt_raw = "{broken json!!!"
    studio1.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio1.queue_state_path.write_text(corrupt_raw, encoding="utf-8")

    monkeypatch.setattr(queue_state.shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
    assert studio1.recover() == {"queued": 0, "interrupted": None}
    assert studio1._queue_state_corrupt is True
    assert studio1._queue_quarantine_path is None
    with studio1._lock:
        with pytest.raises(OSError):
            studio1._save_state_locked(strict=True)
    assert studio1._queue_state_corrupt is True
    assert studio1.queue_state_path.read_text(encoding="utf-8") == corrupt_raw
    studio1.shutdown()
    assert studio1.queue_state_path.read_text(encoding="utf-8") == corrupt_raw
    monkeypatch.undo()

    # 2. Structurally invalid JSON payloads are quarantined cleanly without crashing or mutating state.
    for idx, bad_payload in enumerate([
        {"history": 1},
        {"queue": "not-a-list"},
        {"running": 42},
        {"queue": [{"id": "j0001", "payload": {"prompt": "x"}, "ref_blob_count": "bad"}]},
        {"queue": [{"id": "j0002", "payload": {"prompt": "x"}, "ref_blob_count": -1}]},
    ]):
        croot = tmp_path / f"struct_{idx}"
        st_c = Studio(croot, {}, _StubColab(), Store(croot / "out", log), log, 600)
        st_c.idle_seconds = 900
        st_c.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
        st_c.queue_state_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert st_c.recover() == {"queued": 0, "interrupted": None}
        assert st_c._queue_state_corrupt is True
        assert st_c.idle_seconds == 900
        assert len(list((croot / "out").glob("queue.json.corrupt.*"))) == 1
        st_c.shutdown()

    # 3. After successful quarantine + replacement strict save + restart, old queue's ref binaries are NOT GC'd.
    root3 = tmp_path / "case3"
    store3 = Store(root3 / "out", log)
    studio3 = Studio(root3, {}, _StubColab(), store3, log, 600)
    studio3.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    old_ref = studio3.queue_refs_dir / "j0001old_first.bin"
    old_ref.write_bytes(b"precious-old-ref")
    studio3.queue_state_path.write_text("{corrupt-with-refs", encoding="utf-8")
    assert studio3.recover() == {"queued": 0, "interrupted": None}
    assert len(list(store3.out.glob("queue.json.corrupt.*"))) == 1

    # Strict replacement save (e.g. user submits a new job) succeeds after quarantine exists.
    monkeypatch.setattr(studio3, "_start_runner_locked", lambda: False)
    studio3.enqueue(normalize_job({"prompt": "replacement job"}))
    assert studio3._queue_state_corrupt is False
    studio3.shutdown()

    # Next restart MUST NOT prune old_ref while a quarantined corrupt queue file exists!
    studio3_restarted = Studio(root3, {}, _StubColab(), Store(root3 / "out", log), log, 600)
    monkeypatch.setattr(studio3_restarted, "_start_runner_locked", lambda: False)
    rec3 = studio3_restarted.recover()
    assert rec3["queued"] == 1
    assert old_ref.is_file() and old_ref.read_bytes() == b"precious-old-ref"
    studio3_restarted.shutdown()


def test_w2a_p0_02_housekeeping_passes_protected_session_keys_and_fails_closed(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    # 1. Contract #1: housekeeping passes s.harness_store.protected_session_keys() into prune_drafts(..., protected_keys=...).
    rt = Runtime.open(tmp_path)
    expected_protected = {"cr_" + "a" * 32, "wr_selected40d"}
    seen_protected: list[set[str]] = []
    pruned = threading.Event()

    monkeypatch.setattr(rt.harness_store, "protected_session_keys", lambda: set(expected_protected), raising=False)

    def spy_prune_drafts(root, saved, *, ttl=0, on_forget=None, protected_keys=()):
        seen_protected.append(set(protected_keys))
        pruned.set()

    monkeypatch.setattr(rt.harness_sessions, "prune_drafts", spy_prune_drafts)

    async def run_ok():
        async with open_runtime(tmp_path, services=rt):
            assert pruned.wait(3.0)

    asyncio.run(run_ok())
    assert seen_protected == [expected_protected]

    # 2. Fail-closed: sqlite3.Error from protected_session_keys skips prune_drafts instead of calling it unprotected.
    rt2 = Runtime.open(tmp_path)
    prune_called_on_err = threading.Event()
    expired_called = threading.Event()

    monkeypatch.setattr(
        rt2.harness_store,
        "protected_session_keys",
        lambda: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
        raising=False,
    )
    monkeypatch.setattr(
        rt2.harness_sessions,
        "prune_drafts",
        lambda *a, **k: prune_called_on_err.set(),
    )
    monkeypatch.setattr(
        rt2.harness_store,
        "prune_expired",
        lambda **k: (expired_called.set(), {})[1],
    )

    async def run_fail_closed():
        async with open_runtime(tmp_path, services=rt2):
            assert expired_called.wait(3.0)

    asyncio.run(run_fail_closed())
    assert not prune_called_on_err.is_set()


def test_w2a_p0_03_trash_delete_metadata_first_and_conservative_auto_purge(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    vid = tmp_path / "old.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 2048)
    rid = store.save(vid, "video", {"prompt": "old 9-day clip"})

    # Make the media file 9 days old (> 7 day TRASH_DAYS retention).
    nine_days_ago = time.time() - 9 * 86400
    media_file = store.rounds / f"{rid}.mp4"
    os.utime(media_file, (nine_days_ago, nine_days_ago))

    # 1. Inject failure moving media after trash/{rid}.json was written -> rolls back cleanly, round stays intact.
    orig_replace = os.replace

    def fail_media_move(src, dst):
        if Path(src).name == f"{rid}.mp4" and Path(dst).parent == store.trash:
            raise OSError(errno.EIO, "simulated rename failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_media_move)
    with pytest.raises(OSError):
        store.delete([rid])
    monkeypatch.undo()
    assert media_file.is_file()
    assert not (store.trash / f"{rid}.mp4").exists()
    assert not (store.trash / f"{rid}.json").exists()

    # 2. Normal soft delete writes trash/{rid}.json with deleted_at BEFORE moving media.
    replace_order: list[str] = []

    def track_replace(src, dst):
        if Path(dst).parent == store.trash:
            replace_order.append(Path(dst).name)
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", track_replace)
    res = store.delete([rid])
    monkeypatch.undo()
    assert res["deleted"] == [rid]
    assert replace_order[0] == f"{rid}.json"
    assert replace_order[-1] == f"{rid}.mp4"
    assert not (store.rounds / f"{rid}.json").exists()

    # 3. Simulate interrupted legacy trash move: 9-day-old media in trash/ with NO trash/{rid}.json!
    rid2 = store.save(vid, "video", {"prompt": "interrupted trash move"})
    m2 = store.rounds / f"{rid2}.mp4"
    os.utime(m2, (nine_days_ago, nine_days_ago))
    orig_replace(m2, store.trash / f"{rid2}.mp4")
    # rounds/{rid2}.json still exists (missing deleted_at), trash/{rid2}.json does NOT exist.
    assert not (store.trash / f"{rid2}.json").exists()
    store.auto_purge()
    assert (store.trash / f"{rid2}.mp4").is_file(), "auto_purge must NOT delete newly trashed older work!"
    assert (store.trash / f"{rid2}.json").is_file()
    assert not (store.rounds / f"{rid2}.json").exists()

    # 4. Even with ZERO metadata files anywhere, missing deleted_at falls back conservatively to now (never media mtime).
    bare_mp4 = store.trash / "099.mp4"
    bare_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 2048)
    os.utime(bare_mp4, (nine_days_ago, nine_days_ago))
    store.auto_purge()
    assert bare_mp4.is_file()
    items = {it["id"]: it for it in store.trash_list()["items"]}
    assert items["099"]["deleted_at"] > time.time() - 60


def test_w2a_p0_04_reference_enospc_preserves_committed_first_last_and_replace(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    img_a = _make_png((64, 64), (200, 20, 20))
    img_b = _make_png((64, 64), (20, 200, 20))
    img_last = _make_png((64, 64), (20, 20, 200))
    img_new = _make_png((64, 64), (240, 240, 10))

    studio.set_ref("first", img_a, "orig-a")
    item_b = studio.add_ref(img_b, "orig-b")
    studio.set_ref("last", img_last, "orig-last")

    def fail_enospc(st, meta):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(references, "save_refs_meta_locked", fail_enospc)

    # 1. set_ref("last") ENOSPC must preserve previously committed last_frame.bin & metadata!
    with pytest.raises(OSError):
        studio.set_ref("last", img_new, "failed-last")
    assert references.read_last_ref_bytes(studio) == img_last
    assert (tmp_path / "last_frame.bin").read_bytes() == img_last
    assert studio.refs_report()["last"]["source"] == "orig-last"

    # 2. set_ref("first") ENOSPC must preserve previously committed first ref & reference.bin!
    with pytest.raises(OSError):
        studio.set_ref("first", img_new, "failed-first")
    assert studio.ref_blobs() == [img_a, img_b]
    assert (tmp_path / "reference.bin").read_bytes() == img_a
    assert studio.refs_report()["first"]["source"] == "orig-a"

    # 3. replace_ref ENOSPC must preserve item_b bytes & metadata!
    with pytest.raises(OSError):
        studio.replace_ref(item_b["id"], img_new, "failed-replace")
    assert studio.ref_blobs() == [img_a, img_b]

    # 4. clear_ref ENOSPC must NOT delete committed files!
    with pytest.raises(OSError):
        studio.clear_ref("last")
    with pytest.raises(OSError):
        studio.clear_ref("first")
    assert references.read_last_ref_bytes(studio) == img_last
    assert studio.ref_blobs() == [img_a, img_b]

    # 5. Once space returns, replace_ref preserves logical id and updates bytes + legacy alias.
    monkeypatch.undo()
    replaced = studio.replace_ref(item_b["id"], img_new, "ok-replace")
    assert replaced["id"] == item_b["id"]
    assert studio.ref_blobs() == [img_a, img_new]
    studio.set_ref("last", img_new, "ok-last")
    assert references.read_last_ref_bytes(studio) == img_new
    assert (tmp_path / "last_frame.bin").read_bytes() == img_new
    studio.shutdown()


def test_w2a_p0_05_shutdown_calls_colab_close_and_retains_lock_on_hung_writer(tmp_path, monkeypatch):
    # 1. Studio.shutdown() calls self.colab.close() before self.proxies.close().
    log = LogBuffer()
    store = Store(tmp_path / "studio_only" / "out", log)
    close_order: list[str] = []

    class ClosingColab(_StubColab):
        def close(self, timeout: float = 5.0) -> None:
            close_order.append("colab.close")

    studio = Studio(tmp_path / "studio_only", {}, ClosingColab(), store, log, 600)
    orig_proxy_close = studio.proxies.close
    monkeypatch.setattr(studio.proxies, "close", lambda: (close_order.append("proxies.close"), orig_proxy_close()))
    studio.shutdown()
    assert close_order == ["colab.close", "proxies.close"]

    # 2. Hung live workflow writer prevents SQLite close and retains .studio.lock in open_runtime().
    vol = tmp_path / "hung_vol"
    vol.mkdir()
    secret = vol / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    rt = Runtime.open(vol)

    class HungThread:
        def __init__(self):
            self.join_timeouts: list[float] = []

        def is_alive(self) -> bool:
            return True

        def join(self, timeout=None) -> None:
            self.join_timeouts.append(timeout)

    hung = HungThread()
    rt.workflows._active_thread = hung  # type: ignore[assignment]
    store_closed = {"called": False}
    orig_store_close = rt.harness_store.close
    monkeypatch.setattr(rt.harness_store, "close", lambda: (store_closed.__setitem__("called", True), orig_store_close()))
    orig_shutdown = rt.shutdown
    monkeypatch.setattr(rt, "shutdown", lambda: orig_shutdown(drain_timeout=0.05))

    retained_before = len(_RETAINED_VOLUME_LOCKS)
    try:
        async def run_hung():
            async with open_runtime(vol, services=rt):
                pass

        with pytest.raises(ShutdownDrainError):
            asyncio.run(run_hung())

        assert rt.workflows._closing is True
        assert rt.workflows._cancel_event.is_set() is True
        assert len(hung.join_timeouts) == 1 and 0.0 < hung.join_timeouts[0] <= 0.05
        assert store_closed["called"] is False, "SQLite must NOT be closed while live workflow writer remains!"

        # Another worker MUST be blocked from acquiring .studio.lock on the same volume!
        async def open_contender():
            async with open_runtime(vol):
                pass

        with pytest.raises(RuntimeError, match="一个 worker"):
            asyncio.run(open_contender())
    finally:
        # Release test's retained lock & close SQLite cleanly so tmp_path teardown succeeds.
        with _RETAINED_VOLUME_LOCKS_GUARD:
            extra = _RETAINED_VOLUME_LOCKS[retained_before:]
            del _RETAINED_VOLUME_LOCKS[retained_before:]
        for conn in extra:
            conn.close()
        orig_store_close()


def test_w2a_p0_06_release_all_cleanup_permission_error_and_enospc_no_wedge(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    # 1. Queued job + PermissionError in cleanup_job_refs must NOT wedge _releasing_all or skip callbacks.
    finished_ids: list[str] = []
    studio.on_job_finished = lambda snap: finished_ids.append(snap["id"])
    studio.set_ref("first", _make_png(), "upload")
    jid = studio.enqueue(normalize_job({"prompt": "queued before release", "has_image": True}))[0]["id"]

    monkeypatch.setattr(
        queue_state,
        "cleanup_job_refs",
        lambda s, job_id: (_ for _ in ()).throw(PermissionError("denied")),
    )
    assert studio.start_release_all() is True
    assert jid in finished_ids
    # Release thread completes and clears _releasing_all cleanly; shutdown must not deadlock.
    deadline = time.time() + 3.0
    while studio._releasing_all and time.time() < deadline:
        time.sleep(0.02)
    assert studio._releasing_all is False
    assert colab.released_all == 1

    # 2. Persistence error during begin_release_all_locked rolls back _releasing_all = False cleanly.
    monkeypatch.undo()
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    studio.enqueue(normalize_job({"prompt": "queued before enospc release"}))
    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    with pytest.raises(OSError):
        studio.start_release_all()
    assert studio._releasing_all is False
    assert studio.phase != "stopping"
    assert not studio._release_threads
    monkeypatch.undo()
    studio.shutdown()


def test_w2a_p0_08_legacy_queue_error_redacted_on_recovery_public_and_reserialize(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    raw_err = (
        "HTTP 500 X-Colab-Runtime-Proxy-Token: LEGACY_HDR_SECRET "
        "url=https://ep.invalid/api?colab-runtime-proxy-token=LEGACY_URL_SECRET "
        "hf_" + "Q" * 24
    )
    legacy_q = {
        "version": 1,
        "history": [{
            "id": "j0001legacy",
            "payload": normalize_job({"prompt": "old err"}),
            "status": "error",
            "created_at": int(time.time()) - 100,
            "finished_at": int(time.time()) - 90,
            "error": raw_err,
        }],
        "queue": [],
    }
    studio.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio.queue_state_path.write_text(json.dumps(legacy_q), encoding="utf-8")

    studio.recover()
    pub = studio.find_job("j0001legacy")
    assert pub is not None
    for secret in ("LEGACY_HDR_SECRET", "LEGACY_URL_SECRET", "hf_" + "Q" * 24):
        assert secret not in pub["error"]
    persisted = studio.queue_state_path.read_text(encoding="utf-8")
    for secret in ("LEGACY_HDR_SECRET", "LEGACY_URL_SECRET", "hf_" + "Q" * 24):
        assert secret not in persisted
    # Direct job_public() also redacts any unredacted in-memory error.
    direct = queue_state.job_public({"id": "j2", "status": "error", "payload": normalize_job({"prompt": "p"}), "created_at": 1, "error": raw_err})
    assert direct is not None and "LEGACY_HDR_SECRET" not in direct["error"]
    studio.shutdown()


def test_w2a_p1_02_strict_enqueue_rollback_restores_all_memory_before_cleanup(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    studio.set_ref("first", _make_png(), "upload")

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    cleanup_attempts: list[str] = []

    def failing_cleanup(st, jid):
        cleanup_attempts.append(jid)
        raise PermissionError("unlink failed")

    monkeypatch.setattr(queue_state, "cleanup_job_refs", failing_cleanup)
    with pytest.raises(OSError) as exc_info:
        studio.enqueue(normalize_job({"prompt": "three jobs", "count": 3, "has_image": True}))
    assert exc_info.value.errno == errno.ENOSPC
    assert len(studio._queue) == 0, "All 3 rolled-back jobs must be removed from _queue!"
    assert studio._job_seq == 0
    assert len(cleanup_attempts) == 3
    studio.shutdown()


def test_w2a_p1_03_queue_remove_and_clear_use_strict_persistence_with_rollback(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    j1 = studio.enqueue(normalize_job({"prompt": "job one"}))[0]["id"]
    j2 = studio.enqueue(normalize_job({"prompt": "job two"}))[0]["id"]

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    with pytest.raises(OSError) as exc_rm:
        studio.remove_queued(j1)
    assert exc_rm.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]
    assert len(studio._history) == 0

    with pytest.raises(OSError) as exc_cancel:
        studio.cancel_job(j1)
    assert exc_cancel.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]

    with pytest.raises(OSError) as exc_clear:
        studio.clear_queue()
    assert exc_clear.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]
    assert len(studio._history) == 0

    # Once disk space returns, cancel commits strictly and restart does NOT resurrect canceled job.
    monkeypatch.undo()
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    assert studio.remove_queued(j1) is True
    assert studio.clear_queue() == 1
    studio.shutdown()

    restarted = Studio(tmp_path, {}, _StubColab(), Store(tmp_path / "out", log), log, 600)
    monkeypatch.setattr(restarted, "_start_runner_locked", lambda: False)
    rec = restarted.recover()
    assert rec["queued"] == 0
    assert restarted.find_job(j1)["status"] == "canceled"
    assert restarted.find_job(j2)["status"] == "canceled"
    restarted.shutdown()


def test_w2a_p1_06_recovery_preserves_done_running_entries_and_reconciles_gallery_job_id(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    png_src = tmp_path / "img.png"
    png_src.write_bytes(_make_png((64, 64), (10, 120, 220)))
    r1 = store.save(png_src, "image", {"prompt": "already done", "job_id": "j0001done"})
    r2 = store.save(png_src, "image", {"prompt": "saved before crash", "job_id": "j0002saved"})

    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    qdata = {
        "version": 2,
        "running": [
            {
                "id": "j0001done",
                "payload": normalize_job({"prompt": "already done"}),
                "status": "done",
                "round_id": r1,
                "created_at": int(time.time()) - 20,
            },
            {
                "id": "j0002saved",
                "payload": normalize_job({"prompt": "saved before crash"}),
                "status": "running",
                "round_id": None,
                "created_at": int(time.time()) - 10,
            },
        ],
        "queue": [],
        "history": [],
    }
    studio.queue_state_path.write_text(json.dumps(qdata), encoding="utf-8")

    rec = studio.recover()
    assert rec["interrupted"] is None
    j1 = studio.find_job("j0001done")
    j2 = studio.find_job("j0002saved")
    assert j1 is not None and j1["status"] == "done" and j1["round_id"] == r1 and j1["retryable"] is False
    assert j2 is not None and j2["status"] == "done" and j2["round_id"] == r2 and j2["retryable"] is False
    assert not j1.get("interrupted_restart")
    assert not j2.get("interrupted_restart")
    studio.shutdown()


def test_w2a_p1_07_cancel_during_store_save_returns_false_after_commit_point(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    cancel_results: list[bool] = []
    orig_save = store.save

    def cancel_inside_save(*args, **kwargs):
        jid = kwargs.get("meta", args[2])["job_id"]
        cancel_results.append(studio.cancel_job(jid))
        return orig_save(*args, **kwargs)

    store.save = cancel_inside_save  # type: ignore[method-assign]
    jid = studio.enqueue(normalize_job({"prompt": "commit point"}))[0]["id"]
    done = studio.wait_for_job(jid, timeout=5.0)
    assert cancel_results == [False], "cancel_job during Store.save() must return False once committing!"
    assert done["status"] == "done" and done["round_id"] == "001"
    raw_job = next(j for j in studio._history if j["id"] == jid)
    assert not raw_job.get("cancel_requested")
    assert colab.interrupted == 0
    studio.shutdown()


def test_w2a_p1_10_grab_thread_start_failure_restores_phase_plan_and_allows_retry(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    studio.active_gpu = "A100 (HIGH_RAM)"
    studio.set_phase("ready")
    studio.arm_idle()
    orig_plan = {"gpu_pool": ["H100"], "poll_rounds": 1, "poll_all_proxies": False}
    studio._grab_plan = dict(orig_plan)

    orig_start = threading.Thread.start
    fail_grab = {"once": True}

    def flaky_start(self):
        if self.name == "colab-grab" and fail_grab["once"]:
            fail_grab["once"] = False
            raise RuntimeError("can't start grab thread")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", flaky_start)
    with pytest.raises(RuntimeError, match="can't start grab thread"):
        studio.grab_card(["H100"], 1, False)

    assert studio._grabbing is False
    assert studio.phase == "ready"
    assert studio._grab_plan == orig_plan
    assert studio._idle_timer is not None
    assert not studio._grab_threads

    # Subsequent grab MUST succeed cleanly instead of raising StateConflict!
    studio.grab_card(["A100"], 1, False)
    deadline = time.time() + 3.0
    while studio._grabbing and time.time() < deadline:
        time.sleep(0.02)
    assert studio.phase == "ready"
    studio.shutdown()


# ── Wash-3 W3F-1 Regressions (3A-P0-01..02, 3A-P1-03..04, 3A-P1-06..08) ────


def test_3a_p0_01_invalid_utf8_gallery_meta_and_failed_recovery_preserve_queue_and_refs(tmp_path, monkeypatch):
    # 1. Invalid UTF-8 gallery JSON must NOT crash Store._read_meta() or open_runtime() recovery,
    #    and unreadable gallery metadata conservatively blocks orphan ref cleanup.
    vol = tmp_path / "utf8_vol"
    vol.mkdir()
    secret = vol / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    out = vol / "out"
    rounds = out / "rounds"
    qrefs = out / "queue_refs"
    rounds.mkdir(parents=True)
    qrefs.mkdir(parents=True)
    (rounds / "001.png").write_bytes(_make_png((32, 32), (10, 20, 30)))
    (rounds / "001.json").write_bytes(b"\xff\xfe\xfd invalid utf8")

    now = int(time.time())
    persisted_queue = {
        "version": 2,
        "idle_minutes": 10,
        "job_seq": 2,
        "running": [{
            "id": "j0001run",
            "payload": normalize_job({"prompt": "running job", "has_image": True}),
            "status": "running",
            "created_at": now - 30,
            "has_first_blob": True,
            "ref_blob_count": 1,
        }],
        "queue": [{
            "id": "j0002wait",
            "payload": normalize_job({"prompt": "queued job", "has_image": True}),
            "status": "queued",
            "created_at": now - 10,
            "has_first_blob": True,
            "ref_blob_count": 1,
        }],
        "history": [],
    }
    (out / "queue.json").write_text(json.dumps(persisted_queue), encoding="utf-8")
    ref1 = qrefs / "j0001run_first.bin"
    ref2 = qrefs / "j0002wait_first.bin"
    ref_orphan = qrefs / "j9999other_first.bin"
    ref1.write_bytes(_make_png((32, 32), (200, 10, 10)))
    ref2.write_bytes(_make_png((32, 32), (10, 200, 10)))
    ref_orphan.write_bytes(b"keep-while-gallery-incomplete")

    st = Store(out, LogBuffer())
    assert st._read_meta(rounds / "001.json") == {}
    mapping, incomplete = st.job_round_map_checked()
    assert mapping == {} and incomplete is True

    rt = Runtime.open(vol)
    monkeypatch.setattr(rt.colab, "has_credentials", lambda: False)

    async def boot_with_bad_utf8():
        async with open_runtime(vol, services=rt):
            assert rt.studio._recovered is True
            assert len(rt.studio._queue) == 1
            assert rt.studio._queue[0]["id"] == "j0002wait"
            assert rt.studio.find_job("j0001run")["interrupted_restart"] is True

    asyncio.run(boot_with_bad_utf8())
    assert ref1.is_file() and ref2.is_file()
    # Unreadable gallery sidecar conservatively suppresses orphan ref GC.
    assert ref_orphan.is_file()

    # 2. If recovery raises BEFORE completing, open_runtime() shutdown MUST NOT overwrite queue.json!
    vol2 = tmp_path / "failed_recover_vol"
    vol2.mkdir()
    secret2 = vol2 / "secret.env"
    secret2.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret2))
    out2 = vol2 / "out"
    qrefs2 = out2 / "queue_refs"
    qrefs2.mkdir(parents=True)
    raw_q_before = json.dumps(persisted_queue)
    (out2 / "queue.json").write_text(raw_q_before, encoding="utf-8")
    (qrefs2 / "j0001run_first.bin").write_bytes(_make_png((32, 32), (200, 10, 10)))
    (qrefs2 / "j0002wait_first.bin").write_bytes(_make_png((32, 32), (10, 200, 10)))

    rt_fail = Runtime.open(vol2)
    monkeypatch.setattr(
        rt_fail.store,
        "job_round_map_checked",
        lambda: (_ for _ in ()).throw(RuntimeError("injected recovery failure")),
    )

    async def boot_fail():
        async with open_runtime(vol2, services=rt_fail):
            pass

    with pytest.raises(RuntimeError, match="injected recovery failure"):
        asyncio.run(boot_fail())

    assert rt_fail.studio._recovered is False
    # Valid queue.json and both ref binaries MUST remain intact on disk!
    assert (out2 / "queue.json").read_text(encoding="utf-8") == raw_q_before
    assert (qrefs2 / "j0001run_first.bin").is_file()
    assert (qrefs2 / "j0002wait_first.bin").is_file()

    # Subsequent clean boot restores both jobs and both ref binaries intact!
    rt_ok = Runtime.open(vol2)
    monkeypatch.setattr(rt_ok.colab, "has_credentials", lambda: False)

    async def boot_ok():
        async with open_runtime(vol2, services=rt_ok):
            assert rt_ok.studio._recovered is True
            assert [j["id"] for j in rt_ok.studio._queue] == ["j0002wait"]
            assert rt_ok.studio.find_job("j0001run")["interrupted_restart"] is True

    asyncio.run(boot_ok())
    assert (qrefs2 / "j0001run_first.bin").is_file()
    assert (qrefs2 / "j0002wait_first.bin").is_file()


def test_3a_p0_02_queue_validation_quarantines_null_oversized_and_missing_history_fields(tmp_path, monkeypatch):
    log = LogBuffer()
    now = int(time.time())

    # 1. Explicit null for list sections (queue: null / history: null / running: null) quarantines cleanly
    #    and preserves existing reference snapshots without deleting them.
    for field_name in ("queue", "history", "running"):
        root = tmp_path / f"null_{field_name}"
        store = Store(root / "out", log)
        studio = Studio(root, {}, _StubColab(), store, log, 600)
        studio.queue_refs_dir.mkdir(parents=True, exist_ok=True)
        snap = studio.queue_refs_dir / "j0001keep_first.bin"
        snap.write_bytes(b"precious-ref")
        payload = {"version": 2, "queue": [], "history": [], "running": []}
        payload[field_name] = None
        studio.queue_state_path.write_text(json.dumps(payload), encoding="utf-8")

        assert studio.recover() == {"queued": 0, "interrupted": None}
        assert studio._queue_state_corrupt is True
        assert studio._recovered is False
        assert len(list(store.out.glob("queue.json.corrupt.*"))) == 1
        assert snap.is_file() and snap.read_bytes() == b"precious-ref"
        studio.shutdown()
        assert snap.is_file()

    # 2. Oversized queue (13 > QUEUE_MAX=12) quarantines without truncating or deleting job 13's ref across restarts.
    root_over = tmp_path / "oversized_queue"
    store_over = Store(root_over / "out", log)
    studio_over = Studio(root_over, {}, _StubColab(), store_over, log, 600)
    studio_over.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    thirteen = []
    for i in range(1, 14):
        jid = f"j{i:04d}oversized"
        thirteen.append({
            "id": jid,
            "payload": normalize_job({"prompt": f"job {i}", "has_image": True}),
            "status": "queued",
            "created_at": now - (20 - i),
            "has_first_blob": True,
            "ref_blob_count": 1,
        })
        (studio_over.queue_refs_dir / f"{jid}_first.bin").write_bytes(f"ref-{i}".encode())
    raw_over = json.dumps({"version": 2, "queue": thirteen, "history": [], "running": []})
    studio_over.queue_state_path.write_text(raw_over, encoding="utf-8")

    assert studio_over.recover() == {"queued": 0, "interrupted": None}
    assert studio_over._queue_state_corrupt is True
    assert studio_over.queue_state_path.read_text(encoding="utf-8") == raw_over
    assert (studio_over.queue_refs_dir / "j0013oversized_first.bin").is_file()
    studio_over.shutdown()
    assert studio_over.queue_state_path.read_text(encoding="utf-8") == raw_over

    # Second boot also refuses to truncate or delete job 13's ref!
    studio_over2 = Studio(root_over, {}, _StubColab(), Store(root_over / "out", log), log, 600)
    assert studio_over2.recover() == {"queued": 0, "interrupted": None}
    assert studio_over2._queue_state_corrupt is True
    assert (studio_over2.queue_refs_dir / "j0013oversized_first.bin").is_file()
    studio_over2.shutdown()

    # 3. History entries missing required status or created_at are quarantined cleanly
    #    so subsequent strict enqueue NEVER raises KeyError('status') or KeyError('created_at').
    for label, bad_row in (
        ("missing_status", {"id": "j0001hist", "payload": normalize_job({"prompt": "p"}), "created_at": now}),
        ("missing_created_at", {"id": "j0002hist", "payload": normalize_job({"prompt": "p"}), "status": "done"}),
    ):
        root_h = tmp_path / label
        store_h = Store(root_h / "out", log)
        studio_h = Studio(root_h, {}, _StubColab(), store_h, log, 600)
        studio_h.queue_state_path.write_text(
            json.dumps({"version": 2, "queue": [], "running": [], "history": [bad_row]}),
            encoding="utf-8",
        )
        assert studio_h.recover() == {"queued": 0, "interrupted": None}
        assert studio_h._queue_state_corrupt is True
        assert len(list(store_h.out.glob("queue.json.corrupt.*"))) == 1
        monkeypatch.setattr(studio_h, "_start_runner_locked", lambda: False)
        created = studio_h.enqueue(normalize_job({"prompt": "fresh strict enqueue"}))
        assert len(created) == 1
        studio_h.shutdown()


def test_3a_p1_03_strict_start_transition_and_queued_gallery_reconciliation(tmp_path, monkeypatch):
    log = LogBuffer()

    # 1. start_job_locked persists queued->running with strict=True BEFORE spawning worker thread;
    #    ENOSPC rolls back cleanly to _queue without executing on Colab!
    root1 = tmp_path / "strict_start"
    store1 = Store(root1 / "out", log)
    colab1 = _StubColab()
    studio1 = Studio(root1, {}, colab1, store1, log, 600)
    monkeypatch.setattr(studio1, "_start_runner_locked", lambda: False)
    jid = studio1.enqueue(normalize_job({"prompt": "strict start"}))[0]["id"]
    job_obj = studio1._queue[0]

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    with studio1._work:
        with pytest.raises(OSError) as exc_info:
            studio1._start_job_locked(job_obj)
    assert exc_info.value.errno == errno.ENOSPC
    assert len(studio1._running) == 0
    assert len(studio1._job_threads) == 0
    assert [j["id"] for j in studio1._queue] == [jid]
    assert studio1._queue[0]["status"] == "queued"
    assert colab1.ensure_calls == 0
    monkeypatch.undo()
    studio1.shutdown()

    # 2. If queue.json still has a stale queued entry whose gallery round already committed,
    #    recovery reconciles it into history as done and NEVER executes it a second time!
    root2 = tmp_path / "stale_queue_committed"
    store2 = Store(root2 / "out", log)
    png_src = tmp_path / "done.png"
    png_src.write_bytes(_make_png((64, 64), (20, 140, 220)))
    committed_rid = store2.save(png_src, "image", {"prompt": "already saved", "job_id": "j0001dup"})

    colab2 = _StubColab()
    studio2 = Studio(root2, {}, colab2, store2, log, 600)
    studio2.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    dup_ref = studio2.queue_refs_dir / "j0001dup_first.bin"
    dup_ref.write_bytes(_make_png((32, 32), (10, 10, 10)))
    studio2.queue_state_path.write_text(
        json.dumps({
            "version": 2,
            "running": [],
            "queue": [{
                "id": "j0001dup",
                "payload": normalize_job({"prompt": "already saved", "has_image": True}),
                "status": "queued",
                "created_at": int(time.time()) - 20,
                "has_first_blob": True,
                "ref_blob_count": 1,
            }],
            "history": [],
        }),
        encoding="utf-8",
    )

    rec = studio2.recover()
    assert rec == {"queued": 0, "interrupted": None}
    assert len(studio2._queue) == 0
    assert colab2.ensure_calls == 0
    found = studio2.find_job("j0001dup")
    assert found is not None and found["status"] == "done" and found["round_id"] == committed_rid
    assert store2.list()["total"] == 1
    assert not dup_ref.exists()
    studio2.shutdown()


def test_3a_p1_04_before_commit_hook_and_operation_queue_reconciliation(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    ref_img = _make_png((48, 48), (120, 40, 200))
    payload = normalize_job({"prompt": "op frozen job", "has_image": True})
    payload["operation_id"] = "op_test_1"

    # 1. before_commit runs STRICTLY OUTSIDE studio._lock (zero blocking callbacks under state locks)
    #    and returning False aborts cleanly without mutating _queue, writing queue.json, or leaving staged ref files behind!
    saw_lock_held = []

    def reject_commit() -> bool:
        # Verify studio._lock is NOT held (another thread can acquire non-blocking immediately).
        probed = threading.Event()

        def probe():
            got = studio._lock.acquire(blocking=False)
            if got:
                studio._lock.release()
            probed.set()
            saw_lock_held.append(not got)

        t = threading.Thread(target=probe, daemon=True)
        t.start()
        assert probed.wait(2.0)
        t.join(timeout=2.0)
        return False

    aborted = studio.enqueue_frozen([("j0001superseded", payload)], [ref_img], None, None, before_commit=reject_commit)
    assert aborted == []
    assert saw_lock_held == [False]
    assert len(studio._queue) == 0
    assert not studio.queue_state_path.exists()
    assert not list(studio.queue_refs_dir.glob("*")) if studio.queue_refs_dir.exists() else True

    # 1b. Nonblocking in-memory invalidation between unlocked before_commit() and studio._lock commit aborts cleanly!
    def invalidate_just_before_commit() -> bool:
        studio.invalidate_job_ids(["j0001raced"])
        return True

    aborted_raced = studio.enqueue_frozen(
        [("j0001raced", payload)], [ref_img], None, None, before_commit=invalidate_just_before_commit
    )
    assert aborted_raced == []
    assert len(studio._queue) == 0
    assert not studio.queue_state_path.exists()
    assert not list(studio.queue_refs_dir.glob("*")) if studio.queue_refs_dir.exists() else True

    # 2. before_commit returning True commits cleanly.
    committed = studio.enqueue_frozen([("j0002active", payload)], [ref_img], None, None, before_commit=lambda: True)
    assert [j["id"] for j in committed] == ["j0002active"]
    assert [j["id"] for j in studio._queue] == ["j0002active"]
    assert studio._ref_snapshot_path("j0002active", "first").is_file()

    # 3. Explicit reconcile_operation_queue() cancels superseded operation-owned queued jobs strictly.
    studio.enqueue_frozen([("j0003stale", payload)], [ref_img], None, None)
    canceled = studio.reconcile_operation_queue(lambda op_id, jid: jid == "j0002active")
    assert canceled == ["j0003stale"]
    assert [j["id"] for j in studio._queue] == ["j0002active"]
    assert studio.find_job("j0003stale")["status"] == "canceled"
    assert not studio._ref_snapshot_path("j0003stale", "first").exists()
    studio.shutdown()

    # 4. On recovery, is_operation_job_active filters out superseded operation-owned queued jobs!
    studio_rec = Studio(tmp_path, {}, _StubColab(), Store(tmp_path / "out", log), log, 600)
    studio_rec.is_operation_job_active = lambda op_id, jid: False
    rec = studio_rec.recover()
    assert rec["queued"] == 0
    assert studio_rec.find_job("j0002active")["status"] == "canceled"
    assert not studio_rec._ref_snapshot_path("j0002active", "first").exists()
    studio_rec.shutdown()

    # 5. Before dispatch in run_loop, is_operation_job_active returning False cancels job instead of running Colab!
    root_disp = tmp_path / "dispatch_reconcile"
    colab_disp = _StubColab()
    studio_disp = Studio(root_disp, {}, colab_disp, Store(root_disp / "out", log), log, 600)
    studio_disp.is_operation_job_active = lambda op_id, jid: False
    created_disp = studio_disp.enqueue_frozen([("j0004cancelbefore", payload)], [ref_img], None, None)
    res_disp = studio_disp.wait_for_job(created_disp[0]["id"], timeout=5.0)
    assert res_disp["status"] == "canceled"
    assert colab_disp.ensure_calls == 0
    studio_disp.shutdown()


def test_3a_p1_06_trash_reconciliation_and_mutations_refuse_unreadable_metadata(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    src = tmp_path / "img.png"
    src.write_bytes(_make_png((64, 64), (50, 90, 180)))
    rid1 = store.save(src, "image", {"prompt": "keep my metadata", "seed": 4242, "job_id": "j-keep-1", "starred": True})
    rid2 = store.save(src, "image", {"prompt": "live round meta", "seed": 7777, "job_id": "j-live-2"})

    store.delete([rid1])
    trash_meta = store.trash / f"{rid1}.json"
    orig_trash_text = trash_meta.read_text(encoding="utf-8")
    rounds_meta = store.rounds / f"{rid2}.json"
    orig_rounds_text = rounds_meta.read_text(encoding="utf-8")

    # Case 1: Make trash sidecar unreadable via chmod 0o000 (when non-root) AND via simulated PermissionError.
    if os.geteuid() != 0:
        os.chmod(trash_meta, 0o000)
        os.chmod(rounds_meta, 0o000)
        try:
            # Constructing Store runs _reconcile_trash_locked() — MUST NOT overwrite unreadable trash sidecar!
            reopened = Store(tmp_path / "out", log)
            # Refuses destructive restore / soft-delete / set_star on unreadable sidecars!
            with pytest.raises(PermissionError):
                reopened.restore([rid1])
            with pytest.raises(PermissionError):
                reopened.delete([rid2])
            with pytest.raises(PermissionError):
                reopened.set_star(rid2, True)
            assert (reopened.trash / f"{rid1}.png").is_file()
            assert (reopened.rounds / f"{rid2}.png").is_file()
        finally:
            os.chmod(trash_meta, 0o644)
            os.chmod(rounds_meta, 0o644)
        assert trash_meta.read_text(encoding="utf-8") == orig_trash_text
        assert rounds_meta.read_text(encoding="utf-8") == orig_rounds_text
        parsed = json.loads(trash_meta.read_text(encoding="utf-8"))
        assert parsed["prompt"] == "keep my metadata" and parsed["seed"] == 4242 and parsed["starred"] is True

    # Case 2: Invalid UTF-8 / corrupt JSON in trash sidecar is also preserved untouched by reconciliation & restore.
    bad_bytes = b"\xff\xfe{corrupt"
    trash_meta.write_bytes(bad_bytes)
    reopened2 = Store(tmp_path / "out", log)
    assert trash_meta.read_bytes() == bad_bytes
    with pytest.raises(ValueError):
        reopened2.restore([rid1])
    assert (reopened2.trash / f"{rid1}.png").is_file()
    assert trash_meta.read_bytes() == bad_bytes

    # Case 3: Genuinely missing trash sidecar (FileNotFoundError) is still stamped conservatively.
    trash_meta.unlink()
    reopened3 = Store(tmp_path / "out", log)
    stamped = json.loads(trash_meta.read_text(encoding="utf-8"))
    assert stamped["deleted_at"] > time.time() - 60


def test_3a_p1_07_references_strict_reader_preserves_other_slots_on_unreadable_refs_json(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    img1 = _make_png((64, 64), (200, 10, 10))
    img2 = _make_png((64, 64), (10, 200, 10))
    img_last = _make_png((64, 64), (10, 10, 200))

    studio.set_ref("first", img1, "img-1")
    item2 = studio.add_ref(img2, "img-2")
    orig_refs_text = studio.refs_path.read_text(encoding="utf-8")

    # 1. Unreadable refs.json (chmod 0o000 on non-root) blocks mutations and preserves all committed slots.
    if os.geteuid() != 0:
        os.chmod(studio.refs_path, 0o000)
        try:
            with pytest.raises(PermissionError):
                studio.set_ref("last", img_last, "should-fail-last")
            with pytest.raises(PermissionError):
                studio.add_ref(img_last, "should-fail-add")
            with pytest.raises(PermissionError):
                studio.replace_ref(item2["id"], img_last, "should-fail-replace")
            with pytest.raises(PermissionError):
                studio.remove_ref(item2["id"])
            with pytest.raises(PermissionError):
                studio.clear_ref("first")
            with pytest.raises(PermissionError):
                studio.prepend_ref(img_last, "should-fail-prepend")
        finally:
            os.chmod(studio.refs_path, 0o644)
        assert studio.refs_path.read_text(encoding="utf-8") == orig_refs_text
        assert studio.ref_blobs() == [img1, img2]
        assert not (tmp_path / "last_frame.bin").exists()

    # 2. Invalid UTF-8 / corrupt JSON in refs.json also refuses mutations while read-only refs_report() stays safe.
    corrupt_bytes = b"\xff\xfe{not-valid-json"
    studio.refs_path.write_bytes(corrupt_bytes)
    assert isinstance(studio.refs_report(), dict)
    with pytest.raises(ValueError):
        studio.set_ref("last", img_last, "corrupt-last")
    assert studio.refs_path.read_bytes() == corrupt_bytes
    assert not (tmp_path / "last_frame.bin").exists()
    studio.shutdown()


def test_3a_p1_08_references_clear_leaves_zero_lnk_hardlinks_or_private_image_bytes(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    imgs = [
        _make_png((64, 64), (30 * i + 10, 20 * i + 20, 250 - 30 * i))
        for i in range(6)
    ]
    for idx, raw in enumerate(imgs):
        studio.add_ref(raw, f"private-{idx}")

    # Zero hidden .lnk files leaked during 6 consecutive add_ref calls!
    assert list(studio.root.glob("*.lnk")) == []
    assert list(studio.refs_dir.glob("*.lnk")) == []

    # Plant pre-existing abandoned .lnk files (simulating volume upgraded from prior release).
    abandoned_root = studio.root / ".reference.bin.deadbeef1234.lnk"
    abandoned_ref = studio.refs_dir / ".r1234567890ab.bin.abcdef123456.lnk"
    abandoned_last = studio.root / ".last_frame.bin.1234567890ab.lnk"
    abandoned_root.write_bytes(imgs[0])
    abandoned_ref.write_bytes(imgs[1])
    abandoned_last.write_bytes(imgs[2])

    # Clear all first-frame references: API reports 0 refs and ZERO .lnk / image files remain!
    studio.clear_ref("first")
    rep = studio.refs_report()
    assert rep["items"] == [] and rep["first"]["set"] is False
    assert list(studio.root.glob(".reference.bin.*.lnk")) == []
    assert list(studio.refs_dir.glob("*.lnk")) == []
    assert list(studio.refs_dir.glob("*.bin")) == []
    assert not (studio.root / "reference.bin").exists()

    # Clear last slot cleans abandoned .last_frame.bin.*.lnk too.
    studio.clear_ref("last")
    assert list(studio.root.glob(".last_frame.bin.*.lnk")) == []

    # Direct _atomic_link_or_copy test: even if os.replace behaves like POSIX same-inode no-op
    # (succeeds without unlinking tmp_link), finally: MUST remove tmp_link!
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"secret-image-data")
    dst.write_bytes(b"different-inode")
    monkeypatch.setattr(references.os, "replace", lambda a, b: None)
    references._atomic_link_or_copy(src, dst)
    assert list(tmp_path.glob("*.lnk")) == []
    studio.shutdown()


def test_w4_p1_01_default_shutdown_budget_under_10s_and_shared_across_drains(tmp_path):
    """W4-P1-01: Default shutdown budget is 8.0s (<10s CPA Swarm grace) and shared across interrupt/studio/workflow/ops."""
    import inspect
    from draw_studio.runtime import Runtime, ShutdownDrainError

    assert inspect.signature(Runtime.shutdown).parameters["drain_timeout"].default == 8.0
    assert inspect.signature(Studio.shutdown).parameters["drain_timeout"].default == 8.0

    # Verify hanging interrupt_active + workflow thread are bounded by one shared deadline.
    release_blocker = threading.Event()
    secret = tmp_path / "secret.env"
    secret.write_text("password=pw\ntoken=tok\n", encoding="utf-8")
    rt = Runtime.open(tmp_path)
    try:
        rt.studio.colab.interrupt_active = lambda endpoint=None: release_blocker.wait(timeout=5.0)
        with rt.studio._work:
            rt.studio._running["j_hang"] = {"id": "j_hang", "status": "running", "payload": {"mode": "image"}}
        wf_thread = threading.Thread(target=lambda: release_blocker.wait(timeout=5.0), daemon=True)
        wf_thread.start()
        with rt.workflows._lock:
            rt.workflows._active_thread = wf_thread

        t0 = time.monotonic()
        with pytest.raises(ShutdownDrainError) as exc_info:
            rt.shutdown(drain_timeout=0.15)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8, f"shutdown exceeded shared deadline: {elapsed:.2f}s"
        assert "studio" in str(exc_info.value) and "workflow_engine" in str(exc_info.value)
    finally:
        release_blocker.set()
        with rt.studio._work:
            rt.studio._running.clear()
        with rt.workflows._lock:
            rt.workflows._active_thread = None
        rt.harness_store.close()
