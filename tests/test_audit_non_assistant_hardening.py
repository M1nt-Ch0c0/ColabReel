"""Regression tests for non-assistant audit hardening fixes (Sections A, B, D)."""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import io
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel, ConfigDict

from draw_studio.api.error_models import ErrorDetails
from draw_studio.api.errors import _sanitize_details
from draw_studio.application import create_app
from draw_studio.colab import h3_telemetry, worker_comfy
from draw_studio.errors import StateConflict, StepCanceled
from draw_studio.gallery import Store
from draw_studio.generation.hf_links import detect_weight_format
from draw_studio.generation.prompt_service import (
    minor_sexual_request,
    vision_fallback_error,
)
from draw_studio.generation.queue_state import recover as recover_queue
from draw_studio.llm import _uses_max_completion_tokens
from draw_studio.logs import LogBuffer
from draw_studio.network.transport import is_socks_ruleset_error
from draw_studio.proxy import Route
from draw_studio.runtime import (
    _RETAINED_VOLUME_LOCKS,
    _RETAINED_VOLUME_LOCKS_GUARD,
    Runtime,
    ShutdownDrainError,
    open_runtime,
)
from draw_studio.workflows import shot_service
from draw_studio.workflows.steps.stitch import exec_video_stitch
from draw_studio.workflows.steps.web import exec_web_asset_fetch

ROOT = Path(__file__).resolve().parents[1]


def _make_img(fmt: str = "PNG", size: tuple[int, int] = (8, 8), color: str = "navy") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


def _save_bytes(store: Store, tmp_path: Path, raw: bytes, meta: dict, *, name: str = "src.png") -> str:
    src = tmp_path / name
    src.write_bytes(raw)
    return store.save(src, "image", meta)


@contextmanager
def _runtime_client(tmp_path: Path, monkeypatch):
    vol = tmp_path / "vol"
    vol.mkdir(exist_ok=True)
    secret = vol / "secret.env"
    secret.write_text("password=testpass\ntoken=testtoken\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(vol)
    app = create_app(services=rt)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["Authorization"] = "Bearer testtoken"
        yield rt, client


# ---------------------------------------------------------------------------
# Item 1: gallery.py — unlocked latest.* copy, Store.get locking, cleanup_plan
# ---------------------------------------------------------------------------
def test_store_delete_and_restore_sync_latest_outside_lock_and_skip_unchanged(tmp_path, monkeypatch):
    import draw_studio.gallery as gallery_mod

    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    raw = _make_img("PNG")

    r1 = _save_bytes(store, tmp_path, raw, {"prompt": "first"}, name="a.png")
    r2 = _save_bytes(store, tmp_path, raw, {"prompt": "second"}, name="b.png")
    assert store._latest_synced["image"] == r2

    lock_states: list[bool] = []
    orig_stage = gallery_mod._stage_copy

    def spy_stage(*args, **kwargs):
        # Probe whether Store._lock is held by the current thread when staging copies.
        # Lock is non-reentrant threading.Lock, so acquire(blocking=False) returns True iff unlocked!
        acquired = store._lock.acquire(blocking=False)
        if acquired:
            store._lock.release()
        lock_states.append(not acquired)
        return orig_stage(*args, **kwargs)

    monkeypatch.setattr(gallery_mod, "_stage_copy", spy_stage)

    # Deleting non-latest r1 must NOT copy latest.png at all (already synced to r2).
    assert store.delete([r1])["deleted"] == [r1]
    assert lock_states == [], "Deleting a non-latest round must skip redundant latest copy"

    # Deleting current latest r2 (now empty) removes latest without holding lock during stage copy.
    assert store.delete([r2])["deleted"] == [r2]
    assert lock_states == []

    # Restoring r2 must stage-copy latest.png OUTSIDE Store._lock.
    assert store.restore([r2])["restored"] == [r2]
    assert lock_states == [False], "latest.* stage copy must execute outside Store._lock"


def test_store_get_serializes_with_lock_and_handles_missing(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    rid = _save_bytes(store, tmp_path, _make_img("PNG"), {"prompt": "hello"})

    # Verify Store.get acquires Store._lock by holding it in another thread and checking blocking.
    entered = threading.Event()
    result_holder: list[object] = []

    def reader():
        entered.set()
        result_holder.append(store.get(rid))

    with store._lock:
        t = threading.Thread(target=reader)
        t.start()
        assert entered.wait(2.0)
        time.sleep(0.03)
        assert result_holder == [], "Store.get must wait for Store._lock"
    t.join(2.0)
    assert isinstance(result_holder[0], dict) and result_holder[0]["id"] == rid

    # Deleted item returns None cleanly (never 500 FileNotFoundError).
    assert store.delete([rid])["deleted"] == [rid]
    assert store.get(rid) is None


def test_store_cleanup_plan_max_mb_deletes_oldest_unstarred_first(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    # Create 3 rounds: #001 (~1.8 MiB, oldest), #002 (~5 MiB, middle), #003 (~8 MiB, newest). Total ~14.8 MiB.
    # With max_mb=10, deleting oldest unstarred first must delete #001 (left ~13) then #002 (left ~8 <= 10), keeping #003!
    base_png = _make_img("PNG")
    r1 = _save_bytes(store, tmp_path, base_png + b"\x00" * int(1.8 * 1024 * 1024), {"prompt": "oldest"}, name="r1.png")
    r2 = _save_bytes(store, tmp_path, base_png + b"\x00" * (5 * 1024 * 1024), {"prompt": "middle"}, name="r2.png")
    r3 = _save_bytes(store, tmp_path, base_png + b"\x00" * (8 * 1024 * 1024), {"prompt": "newest"}, name="r3.png")

    plan = store.cleanup_plan(None, None, max_mb=10, include_starred=False)
    assert {m["id"] for m in plan} == {r1, r2}
    assert r3 not in {m["id"] for m in plan}

    # If #001 is starred and include_starred=False, skip #001 and delete #002 (remaining ~9.8 MiB <= 10 MiB).
    store.set_star(r1, True)
    plan_starred = store.cleanup_plan(None, None, max_mb=10, include_starred=False)
    assert [m["id"] for m in plan_starred] == [r2]


# ---------------------------------------------------------------------------
# Item 2: references locking & atomic id, single-FD MIME sniffing, library API
# ---------------------------------------------------------------------------
def test_library_upload_dedupe_single_fd_mime_and_use_round_errors(tmp_path, monkeypatch):
    with _runtime_client(tmp_path, monkeypatch) as (rt, client):
        # 1. Empty body on /api/rounds/import -> 400 invalid_argument (NOT 413).
        empty_resp = client.post("/api/rounds/import", content=b"", headers={"Content-Type": "image/png"})
        assert empty_resp.status_code == 400
        assert empty_resp.json()["code"] == "invalid_argument"

        # 2. /api/reference returns atomic ref id and serves JPEG/PNG via single-FD MIME sniffing.
        jpeg_bytes = _make_img("JPEG")
        ref_resp = client.post("/api/reference?slot=first", content=jpeg_bytes, headers={"Content-Type": "image/jpeg"})
        assert ref_resp.status_code == 200
        ref_id = ref_resp.json()["id"]
        assert isinstance(ref_id, str) and ref_id

        got_ref = client.get(f"/api/reference?slot=first&id={ref_id}")
        assert got_ref.status_code == 200
        assert got_ref.headers["content-type"] == "image/jpeg"
        assert got_ref.content == jpeg_bytes

        # 3. Single-FD TOCTOU: path returned by ref_item_file vanishes before media_file opens it -> 404 (not 500).
        vanished = tmp_path / "vanished_ref.jpg"
        monkeypatch.setattr(rt.studio, "ref_item_file", lambda _rid: vanished)
        gone = client.get(f"/api/reference?slot=first&id={ref_id}")
        assert gone.status_code == 404

        # 4. /api/rounds/star deduplicates repeated ids.
        r1 = _save_bytes(rt.store, tmp_path, _make_img("PNG"), {"prompt": "one"}, name="star.png")
        seen_ids: list[str] = []
        orig_set_star = rt.store.set_star

        def spy_star(rid, starred):
            seen_ids.append(rid)
            return orig_set_star(rid, starred)

        monkeypatch.setattr(rt.store, "set_star", spy_star)
        star_resp = client.post("/api/rounds/star", json={"ids": [r1, r1, r1], "starred": True})
        assert star_resp.status_code == 200
        assert seen_ids == [r1]

        # 5. /api/rounds/{rid}/use preserves StateConflict as HTTP 409 instead of swallowing as 400.
        monkeypatch.setattr(rt.studio, "use_round", lambda *a, **k: (_ for _ in ()).throw(StateConflict("busy")))
        conflict_resp = client.post(f"/api/rounds/{r1}/use", json={"slot": "first"})
        assert conflict_resp.status_code == 409
        assert conflict_resp.json()["code"] == "state_conflict"


# ---------------------------------------------------------------------------
# Item 3: open_runtime housekeeping timeout does NOT close SQLite; no duplicate prune_telemetry
# ---------------------------------------------------------------------------
def test_open_runtime_cleaner_timeout_preserves_sqlite_and_skips_duplicate_prune(tmp_path, monkeypatch):
    vol = tmp_path / "vol"
    vol.mkdir()
    secret = vol / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    # Part A: Normal startup runs prune_expired(prune_history=False) and does NOT call prune_telemetry().
    rt_ok = Runtime.open(vol)
    prune_expired_calls: list[dict] = []
    prune_telemetry_calls: list[int] = []
    done_event = threading.Event()
    orig_prune_expired = rt_ok.harness_store.prune_expired

    def spy_prune_expired(*args, **kwargs):
        prune_expired_calls.append(dict(kwargs))
        res = orig_prune_expired(*args, **kwargs)
        done_event.set()
        return res

    monkeypatch.setattr(rt_ok.harness_store, "prune_expired", spy_prune_expired)
    monkeypatch.setattr(rt_ok.harness_store, "prune_telemetry", lambda *a, **k: prune_telemetry_calls.append(1))

    async def run_normal():
        async with open_runtime(vol, services=rt_ok):
            assert done_event.wait(3.0)

    asyncio.run(run_normal())
    assert prune_expired_calls and prune_expired_calls[0].get("prune_history") is False
    assert prune_telemetry_calls == [], "prune_telemetry() must not be called redundantly alongside prune_expired"

    # Part B: Hung cleaner thread must NOT close SQLite before raising ShutdownDrainError.
    rt_hung = Runtime.open(vol)
    store_closed = {"called": False}
    orig_close = rt_hung.harness_store.close
    monkeypatch.setattr(rt_hung.harness_store, "close", lambda: (store_closed.__setitem__("called", True), orig_close()))

    real_thread = threading.Thread

    class HungCleanerThread:
        def __init__(self, target=None, name=None, daemon=None):
            self._target = target
            self._name = name

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return True

    def fake_thread(*args, **kwargs):
        if kwargs.get("name") == "runtime-housekeeping":
            return HungCleanerThread(*args, **kwargs)
        return real_thread(*args, **kwargs)

    monkeypatch.setattr("draw_studio.runtime.threading.Thread", fake_thread)
    retained_before = len(_RETAINED_VOLUME_LOCKS)
    try:
        async def run_hung():
            async with open_runtime(vol, services=rt_hung):
                pass

        with pytest.raises(ShutdownDrainError):
            asyncio.run(run_hung())
        assert store_closed["called"] is False, "SQLite must remain open while housekeeping thread is still alive"
    finally:
        with _RETAINED_VOLUME_LOCKS_GUARD:
            extra = _RETAINED_VOLUME_LOCKS[retained_before:]
            del _RETAINED_VOLUME_LOCKS[retained_before:]
        for conn in extra:
            conn.close()
        orig_close()


# ---------------------------------------------------------------------------
# Item 4: rewrite_shots deletion_guard/scope, 404 on missing runs, strict AnswerAgentQuestion
# ---------------------------------------------------------------------------
def test_workflows_api_rewrite_guard_404_and_strict_question_answers(tmp_path, monkeypatch):
    with _runtime_client(tmp_path, monkeypatch) as (rt, client):
        # 1. Missing run returns 404 for start / retry / save-output.
        for ep, payload in (
            ("/api/workflows/runs/missing_run_id/start", {}),
            ("/api/workflows/runs/missing_run_id/retry", {"step_id": "s1"}),
            ("/api/workflows/runs/missing_run_id/save-output", {"step_id": "s1"}),
        ):
            r = client.post(ep, json=payload)
            assert r.status_code == 404, (ep, r.status_code, r.text)
            assert r.json()["code"] == "not_found"

        # 2. AnswerAgentQuestion rejects extra keys inside nested answers[] items.
        bad_q = client.post(
            "/api/workflows/agent/conversations/cr_test123/answer",
            json={"request_id": "req_123", "answers": [{"id": "q1", "selected": ["A"], "unexpected_key": True}]},
        )
        assert bad_q.status_code == 400
        assert bad_q.json()["code"] == "invalid_argument"

        # 3. rewrite-shots respects deletion_guard -> 409 session_busy when run is being deleted.
        wf = rt.workflows.list_workflows()["builtin"][0]
        created = client.post("/api/workflows/runs", json={"workflow_id": wf["id"], "topic": "test"})
        assert created.status_code == 201, created.text
        run_id = created.json()["run"]["id"]
        step_id = wf["steps"][0]["id"]
        with rt.harness_sessions.deletion_guard([run_id]):
            blocked = client.post(
                f"/api/workflows/runs/{run_id}/steps/{step_id}/shots/rewrite",
                json={"instruction": "润色画面描述"},
            )
        assert blocked.status_code == 409
        assert blocked.json()["code"] == "session_busy"


# ---------------------------------------------------------------------------
# Item 5: recursive _sanitize_details, ErrorDetails.vision_fallback, prompt safety & llm StateConflict
# ---------------------------------------------------------------------------
def test_error_sanitization_safety_word_boundaries_and_llm_rewrite_errors(tmp_path, monkeypatch):
    # 1. _sanitize_details recursively redacts secrets inside nested dicts and lists.
    nested = {
        "outer": {
            "hf": "token hf_abcdefghijklmno failed",
            "nested_list": [
                {"proxy": "http://alice:supersecret@proxy.example:8080"},
                "https://api.example/x?api_key=topsecret123",
            ],
        },
        "items": ["safe", {"header": "X-Colab-Runtime-Proxy-Token: secret-colab-tok"}],
    }
    sanitized = _sanitize_details(nested)
    assert "hf_abcdefghijklmno" not in sanitized["outer"]["hf"]
    assert "supersecret" not in sanitized["outer"]["nested_list"][0]["proxy"]
    assert "topsecret123" not in sanitized["outer"]["nested_list"][1]
    assert "secret-colab-tok" not in sanitized["items"][1]["header"]

    # 2. ErrorDetails accepts string vision_fallback="unconfigured" and copy omits "DSH".
    ed = ErrorDetails(vision_fallback="unconfigured")
    assert ed.vision_fallback == "unconfigured"
    assert "DSH" not in str(vision_fallback_error(RuntimeError("image unsupported")))
    assert "DSH" not in str(
        vision_fallback_error(
            RuntimeError("image unsupported"),
            fallback_model="m1",
            fallback_exc=RuntimeError("fallback failed"),
        )
    )

    # 3. Word-boundary minor_sexual_request allows benign phrases and blocks actual violations.
    assert minor_sexual_request("一位女孩身穿裸色lolita裙在花园散步") is False
    assert minor_sexual_request("unisex lolita fashion editorial photoshoot") is False
    assert minor_sexual_request("小学生在科技馆看裸眼3D电影") is False
    assert minor_sexual_request("nude underage portrait") is True
    assert minor_sexual_request("未成年人色情写真") is True

    # 4. /api/prompt returns HTTP 400 (not 502) on safety refusal, and 409 on StateConflict.
    with _runtime_client(tmp_path, monkeypatch) as (rt, client):
        refused = client.post("/api/prompt", json={"text": "nude underage portrait", "mode": "image"})
        assert refused.status_code == 400
        assert refused.json()["code"] == "invalid_argument"
        assert "未成年人" in refused.json()["error"]

        monkeypatch.setattr(rt.studio, "write_prompt_rich", lambda *a, **k: (_ for _ in ()).throw(StateConflict("locked")))
        conflict = client.post("/api/prompt", json={"text": "sunset landscape", "mode": "image"})
        assert conflict.status_code == 409
        assert conflict.json()["code"] == "state_conflict"


# ---------------------------------------------------------------------------
# Item 6: Route empty port, SOCKS ruleset matching, llm max_completion_tokens
# ---------------------------------------------------------------------------
def test_proxy_route_socks_matching_and_llm_max_completion_tokens():
    # Empty port rejected consistently at Route construction time.
    with pytest.raises(ValueError):
        Route("p1", "test", "http://example.com:")

    # Targeted SOCKS5 0x02 ruleset matcher rejects unrelated hex / TLS strings.
    assert is_socks_ruleset_error(RuntimeError("SOCKS5 connection not allowed by ruleset (0x02)")) is True
    assert is_socks_ruleset_error(RuntimeError("0x02: Connection not allowed by ruleset")) is True
    assert is_socks_ruleset_error(RuntimeError("TLS alert 0x02 unexpected_message")) is False
    assert is_socks_ruleset_error(RuntimeError("error code 0x02ab while reading")) is False

    # OpenAI reasoning / GPT-5 models behind custom proxy gateways use max_completion_tokens.
    assert _uses_max_completion_tokens("https://api.openai.com/v1", "gpt-4o") is True
    assert _uses_max_completion_tokens("https://proxy.example.com/v1", "o3-mini") is True
    assert _uses_max_completion_tokens("https://proxy.example.com/v1", "openai/o4-mini") is True
    assert _uses_max_completion_tokens("https://proxy.example.com/v1", "gpt-5") is True
    assert _uses_max_completion_tokens("https://proxy.example.com/v1", "gpt-4o") is False


# ---------------------------------------------------------------------------
# Item 9: h3_telemetry host_terminal / host_pressure / external_used + queue_state recovery
# ---------------------------------------------------------------------------
def test_h3_telemetry_consumes_host_terminal_pressure_and_external_contention(tmp_path):
    sig_clean = "bf16/cpu/full/50/0"
    sig_restart = "bf16/gpu/full/50/0"
    sig_contended = "bf16/cpu/full/25/0"
    events = [
        # Attempt 1: clean success
        {"v": 2, "attempt": "a1", "seq": 1, "event": "device", "checkpoint": "ready", "external_used": 0.1},
        {"v": 2, "attempt": "a1", "seq": 2, "event": "plan", "bucket": "b1", "step_bucket": "sb1", "signature": sig_clean, "cache": "checkpoint", "stage_gib": {"denoise": 14.0}},
        {"v": 2, "attempt": "a1", "seq": 3, "event": "stage_end", "stage": "denoise", "ok": True, "seconds": 12.0, "allocated": 14.5},
        {"v": 2, "attempt": "a1", "seq": 4, "event": "finish", "status": "ok"},
        # Attempt 2: kernel restart with no finish -> host_terminal(kernel_restart=True)
        {"v": 2, "attempt": "a2", "seq": 1, "event": "device", "checkpoint": "ready", "external_used": 0.2},
        {"v": 2, "attempt": "a2", "seq": 2, "event": "plan", "bucket": "b1", "step_bucket": "sb1", "signature": sig_restart, "cache": "checkpoint", "stage_gib": {"denoise": 19.0}},
        {"v": 2, "attempt": "a2", "seq": 3, "event": "host_terminal", "status": "kernel_restart", "kernel_restart": True},
        # Attempt 3: external VRAM contention (>= 1.0 GiB) + failure -> must NOT poison clean failed set or stats
        {"v": 2, "attempt": "a3", "seq": 1, "event": "device", "checkpoint": "ready", "external_used": 2.5},
        {"v": 2, "attempt": "a3", "seq": 2, "event": "plan", "bucket": "b1", "step_bucket": "sb1", "signature": sig_contended, "cache": "checkpoint", "stage_gib": {"denoise": 15.0}},
        {"v": 2, "attempt": "a3", "seq": 3, "event": "host_pressure", "host_free": 0.4},
        {"v": 2, "attempt": "a3", "seq": 4, "event": "oom"},
    ]
    (tmp_path / "run1.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    rows = h3_telemetry.calibration(tmp_path)
    by_att = {r["attempt"]: r for r in rows}
    assert by_att["a2"]["kernel_restart"] is True
    assert by_att["a2"]["censored"] is True
    assert by_att["a3"]["external_contention"] is True
    assert by_att["a3"]["oom"] is True

    stats, failed = h3_telemetry.calibration_for(rows, "b1", {}, None)
    assert sig_clean in stats and stats[sig_clean]["count"] == 1
    assert sig_restart in failed
    # Contended failure is tracked separately under external_contention and does not poison clean failed.
    assert sig_contended not in failed
    assert stats[sig_contended]["external_contention"]["count"] == 1
    assert stats[sig_contended]["external_contention"]["failures"] == 1
    assert stats[sig_contended]["external_contention"]["max_external_used"] == pytest.approx(2.5)


def test_queue_state_interrupted_recovery_emits_host_terminal_contract(tmp_path, monkeypatch):
    with _runtime_client(tmp_path, monkeypatch) as (rt, _):
        studio = rt.studio
        studio.queue_state_path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "running": [
                        {
                            "id": "job_interrupted",
                            "status": "running",
                            "created_at": 1000,
                            "payload": {"mode": "video", "prompt": "test"},
                        }
                    ],
                    "queue": [],
                    "history": [],
                }
            ),
            encoding="utf-8",
        )
        recorded: list[tuple[dict, dict]] = []
        monkeypatch.setattr(studio, "memory_attempts", lambda jid: [{"attempt": "att_99", "status": "running"}])
        monkeypatch.setattr(studio, "_record_memory", lambda entry, ev: recorded.append((entry, ev)))
        recover_queue(studio)
        assert len(recorded) == 1
        _, ev = recorded[0]
        assert ev["event"] == "host_terminal"
        assert ev["attempt"] == "att_99"
        assert ev["status"] == "error"
        assert ev["kernel_restart"] is False


# ---------------------------------------------------------------------------
# Item 10: worker_comfy temp ref cleanup & /system_stats VRAM reporting
# ---------------------------------------------------------------------------
def test_worker_comfy_cleans_temp_refs_on_error_and_reads_system_stats_vram(tmp_path, monkeypatch):
    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "input").mkdir(parents=True)
    ref_src = tmp_path / "src_ref.png"
    ref_src.write_bytes(_make_img("PNG"))

    # 1. _comfy_vram_used_gb reads ComfyUI /system_stats instead of main-process CUDA stats.
    fake_stats_worker = SimpleNamespace(
        _comfy_http=lambda path, timeout=3.0: {
            "devices": [{"type": "cuda", "vram_total": 24 * 1024**3, "vram_free": 10 * 1024**3}]
        }
    )
    assert worker_comfy._comfy_vram_used_gb(fake_stats_worker) == pytest.approx(14.0)

    # 2. run_comfy_image_job unlinks colab_ref_*.png even when workflow submission raises.
    monkeypatch.setitem(sys.modules, "websocket", SimpleNamespace())

    def fail_build(*args, **kwargs):
        # Verify the temp file was created before raising.
        assert list((comfy_dir / "input").glob("colab_ref_*.png"))
        raise RuntimeError("boom during workflow build")

    worker = SimpleNamespace(
        COMFY_DIR=comfy_dir,
        _CACHE={},
        _clear_cache=lambda: None,
        ensure_comfy_env=lambda require_gguf=False: None,
        _ensure_comfy_server=lambda vram_gb: None,
        _download_comfy_asset=lambda spec, folder, label, token: "model.safetensors",
        _worker_module=lambda name: SimpleNamespace(),
        _normalize_loras=lambda raw: [],
        _load_ref_paths=lambda job: [ref_src],
        _build_comfy_prompt=fail_build,
    )
    job = {
        "comfy": {
            "template": "qwen-image-2.1",
            "diffusion": {"filename": "d.safetensors"},
            "text_encoder": {"filename": "te.safetensors"},
            "vae": {"filename": "vae.safetensors"},
        },
        "width": 512,
        "height": 512,
        "steps": 4,
        "cfg": 1.0,
        "seed": 1,
        "prompt": "p",
    }
    with pytest.raises(RuntimeError, match="boom during workflow build"):
        worker_comfy.run_comfy_image_job(worker, job, None, 24.0)
    assert list((comfy_dir / "input").glob("colab_ref_*.png")) == []


# ---------------------------------------------------------------------------
# Item 11: hf_links.detect_weight_format GGUF quant tags & basename precedence
# ---------------------------------------------------------------------------
def test_hf_links_detect_weight_format_gguf_quants_and_basename_precedence():
    assert detect_weight_format("unsloth/Qwen-Image-2.1-GGUF/qwen-image-2.1-Q5_K_M.gguf") == "Q5_K_M"
    assert detect_weight_format("dir/model-q8_0.gguf") == "Q8_0"
    assert detect_weight_format("dir/model-q6_k.gguf") == "Q6_K"
    assert detect_weight_format("dir/model-q4_k_m.gguf") == "Q4_K_M"
    assert detect_weight_format("dir/model-q4_0.gguf") == "Q4_0"
    # Preserves .gguf precedence over bf16 when no GGUF quant tag is present.
    assert detect_weight_format("qwen-image21-bf16.gguf") == "GGUF"
    # Filename takes precedence over folder name prefix.
    assert detect_weight_format("fp8-and-bf16/model_bf16.safetensors") == "BF16"
    assert detect_weight_format("bf16-pack/weights_fp8_e4m3fn.safetensors") == "FP8"


# ---------------------------------------------------------------------------
# Item 12: workflows/steps/web.py download cap & cancelable LLM conversation
# ---------------------------------------------------------------------------
def test_web_step_caps_downloads_and_propagates_llm_cancellation(tmp_path):
    candidates = [{"url": f"https://img.example/{i}.jpg", "alt": f"img {i}", "source": "web"} for i in range(10)]
    downloaded: list[str] = []
    seen_conversations: list[object] = []

    class FakeWebAssets:
        MAX_WEB_IMAGE_BYTES = 10 * 1024 * 1024

        def search_wikimedia_images(self, *a, **k):
            return list(candidates)

        def sanitize_url(self, u, include_scheme=False):
            return u

        def sanitize_text_urls(self, t):
            return t

        def fetch_public_bytes(self, url, **k):
            downloaded.append(url)
            raise RuntimeError("download failed")

    engine_mod = SimpleNamespace(web_assets=FakeWebAssets())
    cancel_ev = threading.Event()
    run = {"id": "run_web", "topic": "cats", "step_states": {}, "logs": [], "assets": []}
    step = {
        "id": "s_web",
        "name": "找参考图",
        "type": "web_asset_fetch",
        "config": {"search_query": "cats", "max_images": 2},
    }

    # 1. Verify cap = min(len(chosen), max_images * 2) == 4 (not 10!) and conversation is passed.
    def ok_llm(msgs, **kw):
        seen_conversations.append(kw.get("conversation"))
        return '{"selected":[0,1]}', {}

    engine = SimpleNamespace(
        _cancel_event=cancel_ev,
        _set_step_progress=lambda *a, **k: None,
        _append_run_log=lambda *a, **k: None,
        _assets_dir=lambda rid: tmp_path,
        _step_scenes=lambda *a, **k: [],
        _save_run=lambda *a, **k: None,
        studio=SimpleNamespace(call_llm=ok_llm),
    )
    with pytest.raises(RuntimeError):
        exec_web_asset_fetch(engine, engine_mod, run, step)
    assert len(downloaded) == 4, f"Expected cap max_images*2=4 downloads, got {len(downloaded)}"
    assert len(seen_conversations) == 1 and getattr(seen_conversations[0], "cancel", None) is cancel_ev

    # 2. Verify cancellation during call_llm raises StepCanceled instead of degrading.
    def cancel_llm(msgs, **kw):
        cancel_ev.set()
        raise RuntimeError("canceled")

    engine.studio.call_llm = cancel_llm
    with pytest.raises(StepCanceled):
        exec_web_asset_fetch(engine, engine_mod, run, step)


# ---------------------------------------------------------------------------
# Item 13: shot_service.py — L2VA header preservation, keyframe_from="", unlocked _composer_images
# ---------------------------------------------------------------------------
def test_shot_service_l2va_keyframe_disconnect_and_unlocked_composer_images(tmp_path, monkeypatch):
    # 1. _matching_round respects explicit keyframe_from="" on h3_prompt (does NOT fall back to image_gen).
    run = {
        "id": "r1",
        "workflow": {
            "steps": [
                {"id": "img", "type": "image_gen", "config": {"scenes_from": "sc"}},
                {"id": "vid", "type": "h3_prompt", "config": {"scenes_from": "sc", "keyframe_from": ""}},
            ]
        },
        "step_states": {"img": {"status": "done", "output": {"round_ids": ["001"]}}},
    }
    assert shot_service._matching_round(run, run["workflow"]["steps"][1], "image", 0) is None

    # 2. _composer_images reads bytes and Store.get OUTSIDE studio._lock (depth == 0),
    # and last-frame-only L2VA rewrite preserves single-frame L2VA header through finish_rewrite.
    with _runtime_client(tmp_path, monkeypatch) as (rt, _):
        png_raw = _make_img("PNG")
        r_last = _save_bytes(rt.store, tmp_path, png_raw, {"prompt": "tail frame"}, name="tail.png")
        rt.studio.set_ref("last", png_raw, f"round:{r_last}")

        class TrackingRLock:
            def __init__(self, inner):
                self._inner = inner
                self.depth = 0

            def __enter__(self):
                self._inner.acquire()
                self.depth += 1
                return self

            def __exit__(self, exc_type, exc, tb):
                self.depth -= 1
                self._inner.release()

        tracker = TrackingRLock(rt.studio._lock)
        rt.studio._lock = tracker
        store_lock_depths: list[int] = []
        orig_get = rt.store.get

        def spy_get(rid):
            store_lock_depths.append(tracker.depth)
            return orig_get(rid)

        monkeypatch.setattr(rt.store, "get", spy_get)

        attached, _used, flags = shot_service._composer_images(
            rt, {"workflow": "fl2va", "has_image": False, "has_last_image": True}, "video", {}
        )
        assert len(attached) == 1
        assert flags["has_image"] is False and flags["has_last_image"] is True
        assert store_lock_depths and all(d == 0 for d in store_lock_depths), (
            f"Store.get must run outside studio._lock, saw depths={store_lock_depths}"
        )

        # Prepare + finish last-frame-only L2VA rewrite -> must NOT overwrite with <Picture 2> FL2VA header.
        composer = {
            "mode": "video",
            "workflow": "fl2va",
            "num_frames": 124,
            "has_image": False,
            "has_last_image": True,
            "prompt": "镜头缓缓推近金色夕阳海面",
        }
        req = shot_service.RewriteInput(instruction="把运镜改得更柔和")
        proposal, jobs = shot_service.prepare_rewrite(rt, req, scope="cr_test", composer=composer)
        assert len(jobs) == 1
        _, job_opts = jobs[0]
        assert job_opts["has_image"] is False
        assert job_opts["has_last_image"] is True
        res = shot_service.finish_rewrite(
            rt,
            proposal,
            ["The final frame matches <Picture 1>. Slow dolly-in toward the golden sunset sea."],
            "test-model",
        )
        rewritten = res["after"][0]["text"]
        assert "<Picture 2>" not in rewritten
        assert "<Picture 1>" in rewritten


# ---------------------------------------------------------------------------
# Item 16: stitch.py preserves fade_s=0 as cut and clamps width/height to 4096
# ---------------------------------------------------------------------------
def test_stitch_preserves_zero_fade_as_cut_and_clamps_dimensions(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    captured: dict = {}

    def fake_stitch(clips, out_mp4, out_thumb, **kwargs):
        captured.update(kwargs)
        out_mp4.write_bytes(b"out")
        return {"width": kwargs["target_width"], "height": kwargs["target_height"], "duration_s": 2.0, "transition": kwargs["transition"]}

    engine_mod = SimpleNamespace(video=SimpleNamespace(stitch_videos=fake_stitch))
    engine = SimpleNamespace(
        _cancel_event=threading.Event(),
        _set_step_progress=lambda *a, **k: None,
        _run_dir=lambda rid: tmp_path,
        store=SimpleNamespace(
            media_path=lambda rid: ("video", clip),
            save=lambda *a, **k: "009",
        ),
    )
    run = {"id": "run_stitch", "topic": "t", "workflow": {"name": "w"}, "step_states": {}}
    step = {
        "id": "st1",
        "type": "video_stitch",
        "config": {
            "clips_from": [],
            "clip_round_ids": ["001"],
            "transition": "fade",
            "fade_s": 0,
            "target_width": 9999,
            "target_height": 100,
            "fps": 24,
        },
    }
    exec_video_stitch(engine, engine_mod, run, step)
    assert captured["fade_s"] == 0.0
    assert captured["transition"] == "cut"
    assert captured["target_width"] == 4096
    assert captured["target_height"] == 256


# ---------------------------------------------------------------------------
# Items 18, 20, 21: Architecture guard self-checks, Dockerfile HEALTHCHECK, check_hub_models SSOT
# ---------------------------------------------------------------------------
def test_section_d_guards_dockerfile_and_hub_model_ssot():
    import tests.test_architecture_guards as guards

    # 1. A13 _iter_module_imports resolves `from draw_studio import runtime` -> `draw_studio.runtime`.
    sample_tree = ast.parse("from draw_studio import runtime, api\n")
    imports = guards._iter_module_imports(ROOT / "draw_studio" / "network" / "routes.py", sample_tree)
    mods = [mod for _, mod, _ in imports]
    assert "draw_studio.runtime" in mods
    assert "draw_studio.api" in mods

    # 2. A01 _iter_pydantic_models recurses into nested BaseModel fields.
    class Inner(BaseModel):
        x: int

    class Outer(BaseModel):
        model_config = ConfigDict(extra="forbid")
        items: list[Inner]
        mapping: dict[str, Inner]

    discovered = set(guards._iter_pydantic_models(Outer))
    assert Outer in discovered and Inner in discovered

    # 3. check_hub_models derives all BUILTIN_MODEL_SPECS (including MiniMax-H3) from model_registry.
    spec = importlib.util.spec_from_file_location("check_hub_models", ROOT / ".github" / "scripts" / "check_hub_models.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.catalog_files()
    assert "modular_model_index.json" in files[("MiniMaxAI/MiniMax-H3", "main")]
    assert "model_index.json" in files[("Qwen/Qwen-Image-2.1", "main")]
    assert "qwen-image-2.1-Q5_K_M.gguf" in files[("unsloth/Qwen-Image-2.1-GGUF", "main")]
    assert "model_index.json" in files[("black-forest-labs/FLUX.2-dev", "main")]

    # 4. Dockerfile HEALTHCHECK dynamically reads QP_PORT and bypasses HTTP_PROXY.
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "QP_PORT" in dockerfile
    assert "ProxyHandler({})" in dockerfile
