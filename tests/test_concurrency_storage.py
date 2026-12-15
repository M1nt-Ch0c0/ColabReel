"""Unit and concurrency tests for transport isolation, atomic storage, Studio safety, and runtime shutdown."""
from __future__ import annotations

import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from PIL import Image

from draw_studio.errors import JobCanceled, StateConflict
from draw_studio.gallery import META_KEEP, Store, _parse_trash_days
from draw_studio.generation.catalog import COMFY_BUILTIN_PRESETS
from draw_studio.generation.masked_edit import MaskedEdit
from draw_studio.generation.parameters import normalize_job
from draw_studio.generation.studio import Studio
from draw_studio.generation.video_reference import VIDEO_TASKS, reference_prompt
from draw_studio.generation.worker_bundle import build_runner_code, worker_rev
from draw_studio.llm import Provider, Providers, chat
from draw_studio.logs import LogBuffer
from draw_studio.network.routes import DIRECT_ROUTE, ProxyTransport, RouteSnapshot
from draw_studio.network.transport import (
    RouteTransport,
    build_session,
    proxies_for_url,
    should_bypass_host,
    should_bypass_url,
)
from draw_studio.proxy import BYPASS_ENV, PROXY_ENV, ProxyProfiles
from draw_studio.runtime import Runtime
from tests.http_fixture import png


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

    # 2. last_frame.bin TOCTOU: deleting last_frame concurrently with enqueue never throws FileNotFoundError.
    studio.set_ref("first", _make_png(), "upload")
    studio.set_ref("last", _make_png(), "upload")
    studio.clear_ref("last")
    with pytest.raises(ValueError, match="尾帧"):
        studio.enqueue(normalize_job({"mode": "video", "workflow": "fl2va", "prompt": "go", "has_last_image": True}))

    # 3. start_release_all sets _releasing_all synchronously, blocks concurrent enqueue, and shutdown joins release thread.
    assert studio.start_release_all() is True
    assert studio._releasing_all is True
    assert studio.start_release_all() is False  # Already releasing
    with pytest.raises(StateConflict):
        studio.enqueue(normalize_job({"prompt": "blocked during release"}))
    assert started.wait(2.0)

    shutdown_done = threading.Event()

    def do_shutdown():
        studio.shutdown()
        shutdown_done.set()

    t_sd = threading.Thread(target=do_shutdown, daemon=True)
    t_sd.start()
    time.sleep(0.08)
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
