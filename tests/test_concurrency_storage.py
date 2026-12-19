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
from types import SimpleNamespace

import pytest
import requests
from fastapi import HTTPException
from PIL import Image
from starlette.requests import ClientDisconnect, Request

from draw_studio.generation.gpu_leases import Acquisition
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
from tests.storage_fixture import _StubColab, _make_png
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
    def record(name, action):
        def call(*args, **kwargs):
            order.append(name)
            return action(*args, **kwargs)
        return call

    for service, method, name in [
        (rt.harness_sessions, "begin_close", "stop_admission"),
        (rt.dsh, "shutdown", "dsh"),
        (rt.harness_sessions, "shutdown", "drain_sessions"),
        (rt.studio, "shutdown", "studio"),
        (rt.workflows, "detach_harness", "detach_harness"),
        (rt.harness_store, "close", "harness_store_close"),
    ]:
        monkeypatch.setattr(service, method, record(name, getattr(service, method)))

    rt.shutdown()
    assert order[0] == "stop_admission"
    assert [event for event in order if event != "stop_admission"] == [
        "dsh", "drain_sessions", "studio", "detach_harness", "harness_store_close",
    ]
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
    def raise_canceled(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None, job_id=None):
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
    retry = studio.find_job(id1)
    assert retry["id"] != failed["id"]
    assert retry["task_id"] == failed["task_id"] == failed["id"]
    assert retry["retry_of"] == failed["id"]
    assert (failed["attempt_number"], retry["attempt_number"]) == (1, 2)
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

    def staged_exec(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None, job_id=None):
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

    def slow_exec(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None, job_id=None):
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

    from draw_studio.colab.worker_events import ReferenceMismatch

    def exec_once_mismatch(session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None, job_id=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ReferenceMismatch("stale cache")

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
    colab.execute_code = lambda *a, **k: (attempts.__setitem__("n", attempts["n"] + 1), (_ for _ in ()).throw(ReferenceMismatch("persistent")))  # type: ignore[method-assign]
    jid2 = studio.enqueue(normalize_job({"prompt": "bounded mismatch", "has_image": True}))[0]["id"]
    failed = studio.wait_for_job(jid2, timeout=5.0)
    assert failed["status"] == "error"
    assert attempts["n"] == 2
    studio.shutdown()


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


def test_run_deletion_guard_blocks_active_target_run_and_detaches_interactive_sessions(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)
    try:
        # 1. Active turn targeting run_id blocks delete_run with 409 session_busy via run_deletion_guard.
        run = rt.workflows.create_run({"topic": "guarded", "workflow": {"name": "G", "steps": [{"id": "s1", "type": "llm_script"}]}})
        run_id = run["id"]
        interactive = rt.harness_store.create_session(target_kind="workflow_run", target_id=run_id, title="活跃会话")
        bg = rt.harness_store.create_session(scope=run_id, workspace="workflow", run_id=run_id, title="后台步骤", background=True)
        lease = rt.harness_sessions.register_turn(
            interactive["key"], "t" * 32, threading.Event(), target_run_id=run_id,
        )
        try:
            with pytest.raises(HarnessError) as exc_info:
                workflow_api.delete_run(run_id, rt)
            assert exc_info.value.code == "session_busy"
            assert rt.workflows.get_run(run_id) is not None
        finally:
            rt.harness_sessions.clear_turn(lease)

        # 2. Once idle, delete_run deletes ONLY background=1 sessions (enqueuing pending_dsh_forgets)
        #    and detaches interactive sessions to target_kind='none' preserving history.
        res = workflow_api.delete_run(run_id, rt)
        assert res == {"ok": True}
        assert rt.harness_store.get_session(bg["key"]) is None
        assert rt.harness_store.is_pending_dsh_forget(bg["key"]) is True
        detached = rt.harness_store.get_session(interactive["key"])
        assert detached is not None
        assert detached["target"] == {"kind": "none"}
        assert detached["run_id"] is None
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


def test_w2a_p1_10_grab_thread_start_failure_restores_phase_plan_and_allows_retry(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    studio.active_gpu = "A100 (HIGH_RAM)"
    studio.gpu_leases.record(Acquisition(SimpleNamespace(endpoint="ep-a", accelerator="A100"), True, 0))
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
