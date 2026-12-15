"""Concurrency, lock-ordering, async-boundary, SSRF DNS-pinning, GC, and tool correctness tests."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import http.server
import json
import os
import select
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from draw_studio.errors import JobCanceled, LlmError, StateConflict, StepCanceled
from draw_studio.generation.parameters import normalize_job
from draw_studio.network import public_fetch
from draw_studio.workflows import (
    agent_bridge,
    chat_images,
    composer_sessions,
    copilot,
    dsh_daemon,
    shot_service,
    video,
    web_assets,
)
from draw_studio.workflows.agent_tools import EditorTools, editor_revision
from draw_studio.workflows.definitions import normalize_workflow_def
from draw_studio.workflows.engine import WorkflowEngine, _extract_json_object
from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.harness_paths import profile_home
from draw_studio.workflows.harness_store import HarnessStore
from draw_studio.workflows.harness_telemetry import TurnTelemetry
from draw_studio.workflows.steps import safe_int
from tests.harness_fixture import local_runtime, stateful_model
from tests.operation_fixture import instrumented_operation_env, make_png_bytes, seed_image_round


# ── P0-02: Async event-loop isolation & DshBridge guard ───────────────


def test_dsh_bridge_guards_running_event_loop(tmp_path):
    with local_runtime(tmp_path) as rt:
        editor = EditorTools(rt, {"workflow": {"name": "W", "steps": []}, "topic": ""}, scope="cr_" + "a" * 32)

        async def call_ws_in_loop():
            rt.dsh._call_ws("probe", {})

        async def run_turn_in_loop():
            rt.dsh.run_turn(editor, "cr_" + "a" * 32, "1" * 32, "hi", [], lambda _: None, threading.Event())

        with pytest.raises(RuntimeError, match="event loop"):
            asyncio.run(call_ws_in_loop())
        with pytest.raises(RuntimeError, match="event loop"):
            asyncio.run(run_turn_in_loop())


def test_copilot_turn_events_offloads_stage_composer_to_worker_thread(tmp_path):
    key = "cr_" + "1" * 32
    seen_threads: list[int] = []
    orig_stage = composer_sessions.stage_composer

    def spy_stage(*args, **kwargs):
        seen_threads.append(threading.get_ident())
        return orig_stage(*args, **kwargs)

    async def reply(payload, _emit):
        await asyncio.to_thread(
            host.tool,
            payload["session_id"],
            "studio_generation",
            {"op": "edit_composer", "spec": {"prompt": "Offloaded prompt", "width": 768}},
        )
        return "Updated composer."

    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt, turn_reply=reply) as (_, host):
        composer_sessions.sync_composer(
            rt.harness_store, key, "tab-1", "a" * 32, "image", {"mode": "image", "prompt": "Base", "revision": "a" * 32}, claim=True,
        )
        ed = EditorTools(
            rt, {"workflow": {"name": "", "steps": []}, "topic": ""},
            scope=key, workspace="image", composer={"mode": "image", "prompt": "Base", "revision": "a" * 32},
        )
        ed.composer_client = "tab-1"

        async def run_and_check():
            loop_tid = threading.get_ident()
            with patch.object(copilot, "stage_composer", side_effect=spy_stage):
                events = [ev async for ev in copilot.turn_events(ed, "edit", None, key, "2" * 32, session_scope=key)]
            return loop_tid, events

        loop_tid, events = asyncio.run(run_and_check())
        assert events[-1]["type"] == "done"
        # Called exactly once by the atomic staging state machine, and never on the event-loop thread.
        assert len(seen_threads) == 1
        assert seen_threads[0] != loop_tid


# ── P0-03: TurnLease, deletion_guard, forced forget & non-resurrection ─


def test_turn_lease_deletion_guard_blocks_active_turn_scope_and_rewrites(tmp_path):
    sessions = copilot.HarnessSessions()
    run_id = "wr_" + "a" * 32
    sub_key = "as_" + "b" * 24

    lease = sessions.register_turn(sub_key, "t1", threading.Event(), scope=run_id)
    assert sessions.is_turn_active(sub_key)
    assert sessions.is_turn_active(run_id)

    with pytest.raises(HarnessError) as busy_sub:
        with sessions.deletion_guard([sub_key]):
            pass
    assert busy_sub.value.code == "session_busy"

    with pytest.raises(HarnessError) as busy_scope:
        with sessions.deletion_guard([run_id]):
            pass
    assert busy_scope.value.code == "session_busy"

    # Active shot rewrite blocks deletion_guard too.
    sessions.clear_turn(lease)
    with sessions.track_shot_rewrite(run_id):
        with pytest.raises(HarnessError) as busy_rw:
            with sessions.deletion_guard([run_id]):
                pass
        assert busy_rw.value.code == "session_busy"

    # Holding deletion_guard blocks new turns on that key/scope.
    with sessions.deletion_guard([run_id]):
        with pytest.raises(HarnessError) as blocked_reg:
            sessions.register_turn(sub_key, "t2", threading.Event(), scope=run_id)
        assert blocked_reg.value.code == "session_busy"


def test_forced_forget_waits_for_worker_and_prevents_resurrection(tmp_path):
    store = HarnessStore(tmp_path)
    try:
        sessions = copilot.HarnessSessions()
        key = "wr_" + "c" * 32
        store.touch_session(key, scope=key, workspace="workflow", title="init")
        copilot._remember(tmp_path, key, {"id": "0", "user": "old", "answer": "old", "state": "done", "tools": []})

        cancel = threading.Event()
        lease = sessions.register_turn(key, "t-race", cancel, scope=key, has_worker=True)
        started = threading.Event()
        worker_done_trying = threading.Event()
        observed_lock_free = threading.Event()

        def worker():
            started.set()
            cancel.wait(5.0)
            time.sleep(0.08)
            try:
                with sessions.finalization_gate(key):
                    if sessions.can_persist(lease):
                        copilot._remember(tmp_path, key, {"id": "1", "user": "late", "answer": "zombie", "state": "done", "tools": []})
                        store.touch_session(key, scope=key, workspace="workflow", title="zombie")
            finally:
                sessions.clear_turn(lease)
                worker_done_trying.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        assert started.wait(2.0)

        def probe_lock_not_held():
            time.sleep(0.02)
            # If forget() held sessions.lock while joining done_event, this would stall.
            _ = sessions.active_keys()
            observed_lock_free.set()

        p = threading.Thread(target=probe_lock_not_held, daemon=True)
        p.start()

        sessions.forget(tmp_path, key, wait_timeout=3.0)
        store.delete_session(key)
        assert worker_done_trying.wait(2.0)
        p.join(timeout=2.0)
        assert observed_lock_free.is_set()
        # Neither recent.json nor agent_sessions may be resurrected by the late worker.
        assert not (profile_home(tmp_path) / "conversations" / key).exists()
        assert store.get_session(key) is None
    finally:
        store.close()


def test_workflow_engine_no_resurrect_deleted_run_and_detach_joins_worker(tmp_path):
    with local_runtime(tmp_path) as rt:
        engine = rt.workflows
        run = engine.create_run({"topic": "T", "workflow": {"name": "W", "steps": [{"id": "s1", "type": "asset_input"}]}})
        rid = run["id"]
        assert engine.delete_run(rid)
        assert not engine._run_dir(rid).exists()

        with engine._lock:
            with pytest.raises(FileNotFoundError):
                engine._write_run_locked(run)
        assert not engine._run_dir(rid).exists()

        # Progress & log writes on a deleted run swallow FileNotFoundError without recreating run_dir.
        engine._append_run_log(run, "late log")
        engine._set_step_progress(rid, "s1", "late progress")
        assert not engine._run_dir(rid).exists()

        # detach_harness joins an active workflow worker before closing SQLite.
        run2 = engine.create_run({"topic": "Block", "workflow": {"name": "W2", "steps": [{"id": "s1", "type": "asset_input"}]}})
        entered = threading.Event()
        exited = threading.Event()

        def blocking_step(_r, _s):
            entered.set()
            engine._cancel_event.wait(5.0)
            time.sleep(0.05)
            exited.set()
            raise StepCanceled()

        with patch.object(engine, "_run_step", side_effect=blocking_step):
            engine.start_run(run2["id"])
            assert entered.wait(2.0)
            engine.detach_harness(timeout=5.0)
            assert exited.is_set()
            assert engine.harness_store is None


# ── P1-12 & P3-05: Explicit save outcomes & secret redaction ──────────


def test_copilot_explicit_save_outcomes_and_prompt_error_redaction(tmp_path):
    async def reply(payload, _emit):
        await asyncio.to_thread(
            host.tool,
            payload["session_id"],
            "studio_edit_workflow",
            {"operations": [{"op": "set_topic", "text": "Agent topic"}]},
        )
        return "Updated."

    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt, turn_reply=reply) as (_, host):
        # 1. Successful saved-run edit emits editor_saved=True, editor_conflict=False.
        run = rt.workflows.create_run({"topic": "Orig", "workflow": {"name": "Save", "steps": [{"id": "a", "type": "asset_input"}]}})
        rev = editor_revision(run)
        ed = EditorTools(rt, {"topic": run["topic"], "workflow": copy.deepcopy(run["workflow"])},
                         run_id=run["id"], scope=run["id"], revision=rev, workspace="workflow")

        async def collect(editor_obj, key, tid, revision_val):
            return [e async for e in copilot.turn_events(editor_obj, "go", revision_val, key, tid, session_scope=key)]

        ev_ok = asyncio.run(collect(ed, run["id"], "a" * 32, rev))
        done_ok = ev_ok[-1]
        assert done_ok["type"] == "done"
        assert done_ok["editor_saved"] is True
        assert done_ok["editor_conflict"] is False
        assert done_ok["editor_error_code"] is None
        saved_ex = copilot.recent_exchanges(tmp_path, run["id"])[-1]
        assert saved_ex["editor_saved"] is True
        assert saved_ex["editor_conflict"] is False

        # 2. Concurrent edit triggers revision_conflict -> editor_saved=False, editor_conflict=True, candidate editor preserved.
        run2 = rt.workflows.create_run({"topic": "Orig2", "workflow": {"name": "Conflict", "steps": [{"id": "a", "type": "asset_input"}]}})
        stale_rev = editor_revision(run2)
        rt.workflows.update_run_config(run2["id"], {"topic": "Human concurrent edit"})
        ed2 = EditorTools(rt, {"topic": run2["topic"], "workflow": copy.deepcopy(run2["workflow"])},
                          run_id=run2["id"], scope=run2["id"], revision=stale_rev, workspace="workflow")
        ev_conflict = asyncio.run(collect(ed2, run2["id"], "b" * 32, stale_rev))
        done_conflict = ev_conflict[-1]
        assert done_conflict["type"] == "done"
        assert done_conflict["editor_saved"] is False
        assert done_conflict["editor_conflict"] is True
        assert done_conflict["editor_error_code"] == "revision_conflict"
        assert done_conflict["editor"]["topic"] == "Agent topic"
        conflict_ex = copilot.recent_exchanges(tmp_path, run2["id"])[-1]
        assert conflict_ex["editor_saved"] is False
        assert conflict_ex["editor_conflict"] is True
        assert conflict_ex["editor_error_code"] == "revision_conflict"
        assert conflict_ex["editor"]["topic"] == "Agent topic"

        # 3. run_prompt_turn redacts secrets in persisted error text (P3-05).
        from draw_studio.workflows.prompt_rules import PromptConversation
        conv = PromptConversation.composer("image")
        secret_msg = "upstream failed via http://u:pass_secret@proxy.test:8080 with ?token=leak_xyz&api_key=ak_secret999 and hf_secret1234567890"
        with patch.object(rt.dsh, "run_turn", side_effect=HarnessError("model_error", message=secret_msg)):
            with pytest.raises(HarnessError):
                copilot.run_prompt_turn(rt, conv, "sys", "usr", [], "test", timeout=10)
        exchanges = copilot.recent_exchanges(tmp_path, conv.key)
        assert exchanges and exchanges[-1]["state"] == "error"
        err_text = exchanges[-1]["answer"]
        assert "pass_secret" not in err_text
        assert "ak_secret999" not in err_text
        assert "leak_xyz" not in err_text
        assert "hf_secret1234567890" not in err_text
        assert "***" in err_text


# ── P0-01: Operations 3-phase lock-free execution & rollback ──────────


def test_operations_cancel_and_3phase_probes_hold_zero_locks_and_preserve_cancel_reason(tmp_path):
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        rid = seed_image_round(rt)
        scope = "cr_" + "9" * 32
        orig_thumb = __import__("draw_studio.workflows.operation_service", fromlist=["image_thumbnail"]).image_thumbnail
        orig_prefetch = rt.studio.prefetch_lora_checks
        orig_cancel_job = rt.studio.cancel_job
        probe_calls: list[str] = []

        def checked_thumb(*args, **kwargs):
            checker.assert_unlocked("image_thumbnail")
            probe_calls.append("thumb")
            return orig_thumb(*args, **kwargs)

        def checked_prefetch(*args, **kwargs):
            checker.assert_unlocked("prefetch_lora_checks")
            probe_calls.append("prefetch")
            return orig_prefetch(*args, **kwargs)

        def checked_cancel_job(jid):
            checker.assert_unlocked("studio.cancel_job")
            probe_calls.append("cancel_job")
            # Simulate a job that is still running while cancel HTTP is in flight.
            with rt.studio._lock:
                for qj in rt.studio._queue:
                    if qj["id"] == jid:
                        qj["status"] = "running"
                        return dict(qj)
            return orig_cancel_job(jid)

        with patch("draw_studio.workflows.operation_service.image_thumbnail", side_effect=checked_thumb), \
             patch.object(rt.studio, "prefetch_lora_checks", side_effect=checked_prefetch), \
             patch.object(rt.studio, "cancel_job", side_effect=checked_cancel_job), \
             patch.object(rt.studio, "_start_runner_locked", return_value=None):
            spec = normalize_job({
                "mode": "image",
                "prompt": "Moonlit harbor",
                "has_image": True,
                "reference_round_ids": [rid],
                "loras": [{"repo_id": "alice/style", "weight_name": "a.safetensors", "scale": 1.0}],
            })
            ops.prepare(spec)
            created = ops.create(scope, "k-lock-free", spec)
            approved = ops.approve(created["operation_id"])
            assert approved["state"] == "queued"

            # Cancel while job remains running: cancel_job runs UNLOCKED and cancel_reason is preserved!
            canceled = ops.cancel(created["operation_id"], reason="user_canceled")
            assert canceled["state"] == "running"
            assert canceled["cancel_reason"] == "user_canceled"

            # Now transition job to canceled and reopen unlocked.
            with rt.studio._lock:
                for qj in rt.studio._queue:
                    qj["status"] = "canceled"
            after = ops.get(created["operation_id"])
            assert after["state"] == "canceled"
            assert after["cancel_reason"] == "user_canceled"

            reopened = ops.reopen(created["operation_id"])
            assert reopened["state"] == "awaiting_approval"

        assert "thumb" in probe_calls
        assert "prefetch" in probe_calls
        assert "cancel_job" in probe_calls
        assert checker.violations == []


def test_operations_immutable_frozen_digest_and_submit_rollback_semantics(tmp_path):
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        rid = seed_image_round(rt, color=(10, 20, 30))
        scope = "cr_" + "8" * 32

        # 1. Immutable frozen SHA-256 digest rejects tampered source image when frozen file is missing.
        op1 = ops.create(scope, "k-digest", normalize_job({
            "mode": "image", "prompt": "Check digest", "has_image": True, "reference_round_ids": [rid],
        }))
        in_dir = ops.inputs / op1["operation_id"]
        for bin_file in in_dir.glob("*.bin"):
            bin_file.unlink()
        media_kind, media_path = rt.store.media_path(rid)
        assert media_kind == "image"
        media_path.write_bytes(make_png_bytes(color=(250, 240, 230)))
        with pytest.raises(HarnessError) as tampered:
            ops.approve(op1["operation_id"])
        assert tampered.value.code == "media_invalid"

        # 2. Unexpected RuntimeError BEFORE durable enqueue rolls back ALL item fields + cancel_reason.
        op2 = ops.create(scope, "k-rollback", normalize_job({"mode": "image", "prompt": "Rollback me"}))
        with patch.object(rt.studio, "enqueue_frozen", side_effect=RuntimeError("boom before queue commit")):
            with pytest.raises(HarnessError) as boom:
                ops.approve(op2["operation_id"])
            assert boom.value.code == "internal_error"
        restored = ops.get(op2["operation_id"])
        assert restored["state"] == "awaiting_approval"
        assert restored["items"][0]["state"] == "awaiting_approval"
        assert restored["items"][0]["job_id"] is None

        # 3. Error AFTER durable enqueue (job exists in studio queue) reconciles instead of rolling back.
        op3 = ops.create(scope, "k-post-commit", normalize_job({"mode": "image", "prompt": "Durable commit"}))
        real_enqueue_frozen = rt.studio.enqueue_frozen

        def commit_then_fail(*args, **kwargs):
            with patch.object(rt.studio, "_start_runner_locked", return_value=None):
                real_enqueue_frozen(*args, **kwargs)
            raise RuntimeError("post-commit notification boom")

        with patch.object(rt.studio, "enqueue_frozen", side_effect=commit_then_fail):
            reconciled = ops.approve(op3["operation_id"])
        assert reconciled["state"] == "queued"
        assert reconciled["items"][0]["job_id"] is not None
        assert checker.violations == []


def test_operations_bounded_auto_retry_and_structured_restart_recovery(tmp_path):
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "7" * 32
        op = ops.create(scope, "k-restart", normalize_job({"mode": "image", "prompt": "Restart test"}), retry_once=True)
        with patch.object(rt.studio, "_start_runner_locked", return_value=None):
            approved = ops.approve(op["operation_id"])
        jid = approved["items"][0]["job_id"]

        # Seed a gallery round linked to this job_id (simulating completion before server restart).
        img_file = tmp_path / "done_restart.png"
        img_file.write_bytes(make_png_bytes())
        saved_rid = rt.store.save(img_file, "image", {"prompt": "Restart test", "job_id": jid})

        # Structured `interrupted_restart: True` (no Chinese substring needed!) reconciles to done.
        ops.record_terminal({"id": jid, "status": "error", "error": "server_restarted", "interrupted_restart": True})
        after = ops.get(op["operation_id"])
        assert after["state"] == "done"
        assert after["items"][0]["round_id"] == saved_rid

        # Bounded auto-retry in-flight set stays empty after retry completes.
        op2 = ops.create(scope, "k-retry-once", normalize_job({"mode": "image", "prompt": "Retry once"}), retry_once=True)
        with patch.object(rt.studio, "_start_runner_locked", return_value=None):
            approved2 = ops.approve(op2["operation_id"])
        jid2 = approved2["items"][0]["job_id"]
        with rt.studio._lock:
            rt.studio._queue = [j for j in rt.studio._queue if j["id"] != jid2]
        retry_done = threading.Event()
        orig_retry = ops.retry

        def tracked_retry(op_id, item_keys=None, **kw):
            try:
                with patch.object(rt.studio, "_start_runner_locked", return_value=None):
                    return orig_retry(op_id, item_keys=item_keys, **kw)
            finally:
                retry_done.set()

        with patch.object(ops, "retry", side_effect=tracked_retry):
            ops.record_terminal({"id": jid2, "status": "error", "error": "transient gpu oom"})
            assert retry_done.wait(3.0)
        # Wait briefly for finally block to discard from _auto_retry_inflight.
        deadline = time.monotonic() + 2.0
        while ops._auto_retry_inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(ops._auto_retry_inflight) == 0
        assert checker.violations == []


# ── P0-04: DNS-pinned SSRF protection ─────────────────────────────────


def test_public_fetch_pins_dns_against_rebinding_and_mixed_answers():
    # 1. Mixed public + private DNS answer is rejected fail-closed.
    mixed = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443)),
    ]
    with patch("socket.getaddrinfo", return_value=mixed):
        with pytest.raises(ValueError, match="安全拦截"):
            public_fetch.resolve_public_target("https://mixed.example.test/a.png")

    # 2. DNS rebinding: getaddrinfo is called ONCE; adapter pins verified IP and HTTPS preserves SNI/assert_hostname.
    calls = {"n": 0}

    def rebinding_dns(host, port, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(port or 443)))]

    with patch("socket.getaddrinfo", side_effect=rebinding_dns):
        target = public_fetch.resolve_public_target("https://rebind.example.test/pic.png")
    assert calls["n"] == 1
    assert target.ip == "93.184.216.34"
    adapter = public_fetch.PinnedAdapter(target)
    host_params, pool_kwargs = adapter.build_connection_pool_key_attributes(
        requests.Request("GET", target.url).prepare(), verify=True,
    )
    assert host_params["host"] == "93.184.216.34"
    assert host_params["port"] == 443
    assert pool_kwargs["server_hostname"] == "rebind.example.test"
    assert pool_kwargs["assert_hostname"] == "rebind.example.test"


def test_public_fetch_http_proxy_uses_numeric_connect_and_fails_closed():
    png_bytes = make_png_bytes(64, 64)

    class _OriginHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png_bytes)))
            self.end_headers()
            self.wfile.write(png_bytes)

        def log_message(self, *args):
            pass

    origin = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
    origin_port = origin.server_address[1]
    threading.Thread(target=origin.serve_forever, daemon=True).start()

    seen_lines: list[str] = []
    allow_connect = [False]
    stop = threading.Event()
    proxy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    proxy_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    proxy_sock.bind(("127.0.0.1", 0))
    proxy_sock.listen(8)
    proxy_sock.settimeout(0.2)
    proxy_port = proxy_sock.getsockname()[1]

    def handle_proxy(conn: socket.socket):
        upstream = None
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            head, rest = buf.split(b"\r\n\r\n", 1)
            req_line = head.split(b"\r\n", 1)[0].decode("latin-1")
            seen_lines.append(req_line)
            if not allow_connect[0]:
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                return
            upstream = socket.create_connection(("127.0.0.1", origin_port), timeout=5)
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            socks = [conn, upstream]
            while not stop.is_set():
                r, _, _ = select.select(socks, [], [], 0.2)
                for s in r:
                    data = s.recv(65536)
                    if not data:
                        return
                    (upstream if s is conn else conn).sendall(data)
        except OSError:
            pass
        finally:
            if upstream:
                upstream.close()
            conn.close()

    def serve_proxy():
        while not stop.is_set():
            try:
                c, _ = proxy_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=handle_proxy, args=(c,), daemon=True).start()

    threading.Thread(target=serve_proxy, daemon=True).start()
    real_getaddrinfo = socket.getaddrinfo

    def fake_dns(host, port, *args, **kwargs):
        if host == "pinned.example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 80)))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    try:
        env = {"HTTP_PROXY": f"http://127.0.0.1:{proxy_port}", "NO_PROXY": "", "no_proxy": ""}
        with patch.dict(os.environ, env, clear=False), patch("socket.getaddrinfo", side_effect=fake_dns):
            # Case 1: Proxy rejects CONNECT -> fails closed (never falls back to forward GET with hostname).
            with pytest.raises(RuntimeError):
                web_assets.fetch_public_bytes(f"http://pinned.example.test:{origin_port}/img.png", max_bytes=1024 * 1024, timeout=5)
            assert seen_lines == [f"CONNECT 93.184.216.34:{origin_port} HTTP/1.1"]

            # Case 2: Proxy allows CONNECT -> tunnels numeric IP and fetches image with Host header.
            seen_lines.clear()
            allow_connect[0] = True
            data, ctype, _ = web_assets.fetch_public_bytes(
                f"http://pinned.example.test:{origin_port}/img.png", max_bytes=1024 * 1024, timeout=5,
            )
            assert data == png_bytes
            assert ctype == "image/png"
            assert seen_lines == [f"CONNECT 93.184.216.34:{origin_port} HTTP/1.1"]
    finally:
        stop.set()
        proxy_sock.close()
        origin.shutdown()
        origin.server_close()


# ── P1-05: ToolBridge & composer_sessions lease/isolation/ephemeral ───


def test_composer_lease_protection_and_tool_bridge_isolation(tmp_path):
    with local_runtime(tmp_path) as rt:
        key = "cr_" + "6" * 32
        store = rt.harness_store
        # Claim tab-A lease.
        composer_sessions.sync_composer(
            store, key, "tab-A", "1" * 32, "image", {"mode": "image", "prompt": "v1", "revision": "1" * 32}, claim=True,
        )
        # Empty client MUST NOT steal tab-A's lease.
        composer_sessions.sync_composer(
            store, key, "", "1" * 32, "image", {"mode": "image", "prompt": "v1", "revision": "1" * 32}, bind=True,
        )
        with store.lock:
            row = store.db.execute("SELECT client, pending FROM agent_composers WHERE key=?", (key,)).fetchone()
        assert row["client"] == "tab-A"

        # Stage a patch; a bind=True sync MUST NOT mark it delivered=True before browser delivers it.
        composer_sessions.stage_composer(
            store, key, {"workspace": "image", "base_revision": "1" * 32, "changes": {"prompt": "agent-v2"}},
        )
        composer_sessions.sync_composer(
            store, key, "tab-A", "1" * 32, "image", {"mode": "image", "prompt": "v1", "revision": "1" * 32}, bind=True,
        )
        with store.lock:
            pending = json.loads(store.db.execute("SELECT pending FROM agent_composers WHERE key=?", (key,)).fetchone()["pending"])
        assert pending and not pending[0].get("delivered")

        # Browser sync with conflicting revision returns conflict=True without delivering the stale patch.
        res_conflict = composer_sessions.sync_composer(
            store, key, "tab-A", "2" * 32, "image", {"mode": "image", "prompt": "user-v3", "revision": "2" * 32}, bind=False,
        )
        assert res_conflict == {"conflict": True}
        with store.lock:
            pending_after = json.loads(store.db.execute("SELECT pending FROM agent_composers WHERE key=?", (key,)).fetchone()["pending"])
        assert pending_after == []

        # ToolBridge: unknown non-empty session_id does NOT fall back to self.active!
        bridge = agent_bridge.ToolBridge(runtime=rt)
        ed = EditorTools(rt, {"workflow": {"name": "Bound", "steps": []}, "topic": "bound-topic"}, scope=key)
        with bridge.bind(ed, lambda _: None, threading.Event(), session_id="known-sid"):
            assert bridge.handle("/context", {"session_id": "known-sid"})["topic"] == "bound-topic"
            ctx_other = bridge.handle("/context", {"session_id": "unknown-other-sid"})
            assert ctx_other["topic"] != "bound-topic"

        # Ephemeral RPC returns run_request & refresh flags in result.
        sid = "ephemeral-sid-1"
        bridge.handle("/tool", {
            "session_id": sid,
            "name": "studio_edit_workflow",
            "args": {"operations": [{"op": "add_step", "step_id": "s1", "step_type": "asset_input"}]},
        })
        req_res = bridge.handle("/tool", {"session_id": sid, "name": "studio_request_run", "args": {}})
        assert req_res["run_request"] == {"step_id": "", "single_step": False}


# ── P1-08: HarnessStore retention GC & cascade deletion ───────────────


def test_harness_store_prune_expired_and_delete_scope_cascade(tmp_path):
    with local_runtime(tmp_path) as rt:
        store = rt.harness_store
        now = 1_700_000_000
        old_31d = now - 31 * 86400
        old_8d = now - 8 * 86400
        old_2d = now - 2 * 86400

        def seed_op(oid: str, scope_k: str, state: str, ts: int) -> None:
            with store.transaction() as db:
                db.execute(
                    """INSERT INTO operations (operation_id, scope_key, tool, idempotency_key, spec_hash, state,
                       spec_json, frozen_refs_json, executor_ids_json, result_json, created_at, updated_at)
                       VALUES (?, ?, 'studio_generation', ?, 'h', ?, '{}', '{}', '[]', '{}', ?, ?)""",
                    (oid, scope_k, oid, state, ts, ts),
                )
                db.execute(
                    """INSERT INTO operation_items (operation_id, item_key, seq, frozen_input_json, state, updated_at)
                       VALUES (?, ?, 1, '{}', ?, ?)""",
                    (oid, f"{oid}:0", state, ts),
                )

        # Seed: old done op (31d -> purge), failed op (8d -> prune bins), awaiting op (8d -> expire), active running op (keep).
        op_purge = "op_" + "1" * 24
        op_failed = "op_" + "2" * 24
        op_await = "op_" + "3" * 24
        op_active = "op_" + "4" * 24
        for oid, state, ts in (
            (op_purge, "done", old_31d),
            (op_failed, "failed", old_8d),
            (op_await, "awaiting_approval", old_8d),
            (op_active, "running", old_31d),
        ):
            seed_op(oid, "cr_" + "a" * 32, state, ts)
            d = store.inputs_dir / oid
            d.mkdir(parents=True, exist_ok=True)
            (d / "image0.bin").write_bytes(b"heavy-binary")
            (d / "image0.jpg").write_bytes(b"thumb")

        # Orphan input dir older than 60s -> removed.
        orphan_dir = store.inputs_dir / ("op_" + "9" * 24)
        orphan_dir.mkdir(parents=True, exist_ok=True)
        os.utime(orphan_dir, (old_2d, old_2d))

        # Seed applied proposal whose undo record expired (>7d past expiry).
        store.save_proposal({
            "proposal_id": "pr_" + "a" * 24,
            "scope_key": "cr_" + "a" * 32,
            "kind": "composer",
            "run_id": None,
            "step_id": None,
            "status": "applied",
            "target": {},
            "readset": [],
            "references_used": [],
            "model": "m",
            "before": [],
            "after": [],
            "writeset": [],
            "undo_id": None,
            "created_at": old_8d,
            "expires_at": old_8d,
        })

        # Seed orphan draft session (>7d) vs protected saved run session vs active session.
        orphan_draft = "wr_" + "d" * 32
        saved_run = "wr_" + "e" * 32
        active_sess = "wr_" + "f" * 32
        old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old_8d))
        for k in (orphan_draft, saved_run, active_sess):
            store.touch_session(k, scope=k, workspace="workflow", title="t")
            with store.transaction() as db:
                db.execute("UPDATE agent_sessions SET updated_at=? WHERE key=?", (old_iso, k))

        stats = store.prune_expired(
            active_keys={active_sess},
            saved_run_check=lambda k: k == saved_run,
            now=now,
        )
        assert stats["purged_operations"] >= 1
        assert stats["expired_awaiting_ops"] >= 1
        with store.lock:
            def op_state(oid):
                r = store.db.execute("SELECT state FROM operations WHERE operation_id=?", (oid,)).fetchone()
                return r["state"] if r else None

            assert op_state(op_purge) is None
            assert op_state(op_failed) == "failed"
            assert op_state(op_await) == "canceled"
            assert op_state(op_active) == "running"
        assert not (store.inputs_dir / op_purge).exists()
        assert not (store.inputs_dir / op_failed / "image0.bin").exists()
        assert (store.inputs_dir / op_failed / "image0.jpg").exists()
        assert not orphan_dir.exists()
        assert store.get_proposal("pr_" + "a" * 24) is None
        assert store.get_session(orphan_draft) is None
        assert store.get_session(saved_run) is not None
        assert store.get_session(active_sess) is not None

        # Transactional delete_scope_sessions cascades ops/proposals/composers + disk input dir.
        scope_del = "wr_" + "5" * 32
        op_del = "op_" + "5" * 24
        store.touch_session(scope_del, scope=scope_del, workspace="workflow", title="del")
        seed_op(op_del, scope_del, "done", now)
        del_dir = store.inputs_dir / op_del
        del_dir.mkdir(parents=True, exist_ok=True)
        (del_dir / "image0.bin").write_bytes(b"x")

        store.delete_scope_sessions(scope_del)
        assert store.get_session(scope_del) is None
        with store.lock:
            assert store.db.execute("SELECT 1 FROM operations WHERE operation_id=?", (op_del,)).fetchone() is None
        assert not del_dir.exists()


# ── P1-07, P1-13, P1-14, P2-09, P2-10, P3-05: Focused domain fixes ───


def test_telemetry_zero_tool_cache_hits_and_chat_image_sha256_verify(tmp_path):
    store = HarnessStore(tmp_path)
    try:
        t = TurnTelemetry(SimpleNamespace(harness_store=store), "1" * 32, "wr_" + "a" * 32, "test-model")
        t.observe({"type": "_usage", "hit": 120, "miss": 30})
        t.finish()
        summary = store.telemetry()
        assert summary["cache_hit_tokens"] == 120
        assert summary["cache_miss_tokens"] == 30
        assert summary["by_tool"] == {}
    finally:
        store.close()

    # chat_images verifies sha256 on replay.
    key = "cr_" + "a" * 32
    raw = make_png_bytes(32, 32)
    ref = chat_images.ChatImageRef(id=hashlib.sha256(raw).hexdigest(), name="pic.png", size=len(raw))
    chat_images.save_images(tmp_path, key, [(ref, raw)])
    assert len(chat_images.resolve_images(tmp_path, key, [ref])) == 1
    # Tamper disk bytes -> rejected on replay!
    (chat_images.image_folder(tmp_path, key) / ref.id).write_bytes(b"corrupted-bytes")
    with pytest.raises(HarnessError) as bad_sha:
        chat_images.resolve_images(tmp_path, key, [ref])
    assert bad_sha.value.code == "media_invalid"


def test_video_probe_no_fabricated_fallback(tmp_path):
    bogus = tmp_path / "corrupt.mp4"
    bogus.write_bytes(b"not a real video")
    with pytest.raises(ValueError):
        video._probe_video_info(bogus)


def test_creative_mask_clears_refs_and_shot_service_fixes(tmp_path):
    with local_runtime(tmp_path) as rt:
        rid1 = seed_image_round(rt, color=(10, 10, 10))
        rid2 = seed_image_round(rt, color=(200, 200, 200))
        scope = "cr_" + "b" * 32

        # 1. mask_id clears inherited reference_round_ids cleanly in studio_generation.
        ed = EditorTools(
            rt, {"workflow": {"name": "", "steps": []}, "topic": ""},
            scope=scope, workspace="image",
            composer={"mode": "image", "prompt": "Base", "reference_round_ids": [rid2], "revision": "a" * 32},
        )
        mask_res = ed.call("studio_prepare_mask", {
            "source_id": rid1,
            "strokes": [{"size": 0.1, "points": [[0.2, 0.2], [0.8, 0.8]]}],
        })
        prep = ed.call("studio_generation", {
            "op": "prepare",
            "spec": {"prompt": "Inpaint sky", "mask_id": mask_res["mask_id"]},
        })
        assert prep["references"]["mask"] is True
        assert prep["references"]["images"] == 1

        # 2. Proposal model accepts "writing" status.
        p = shot_service.Proposal(
            proposal_id="pr_" + "1" * 24, scope_key=scope, kind="composer", status="writing",
            run_id=None, step_id=None,
            target={"shot_ids": [], "field": "prompt", "instruction": "rewrite", "reference_round_ids": []},
            readset=[], before=[], after=[], writeset=[],
            references_used=[], model="m", undo_id=None, created_at=1, expires_at=2,
        )
        assert p.status == "writing"

        # 3. _composer_images honors options["reference_round_ids"] & finish_rewrite calls normalize_h3_prompt.
        plan, jobs = shot_service.prepare_rewrite(
            rt,
            shot_service.RewriteInput(instruction="Enhance motion", reference_round_ids=[rid2]),
            scope=scope,
            composer={"mode": "video", "workflow": "fl2va", "num_frames": 124, "prompt": "Walk"},
        )
        assert len(jobs) == 1
        assert len(plan["references_used"]) == 1
        assert plan["references_used"][0]["id"] == rid2
        plan.update(status="writing", after=[], writeset=[], model="test")
        rt.harness_store.save_proposal(plan)
        bad_h3 = (
            "<Picture 1> 是视频在 0.00 秒处的首帧。\n\n"
            "integrated_multimodal_description: [Shot 1] Wide shot.\n"
            "overall_soundscape: Wind.\nnon_diegetic_music: Piano."
        )
        done = shot_service.finish_rewrite(rt, plan, [bad_h3], "test")
        assert done["after"][0]["text"].startswith(
            "For the target video, at 0.00 seconds into the target video, <Picture 1>"
        )

        # 4. per_shot conflict keys by (shot_id, field) so same shot's non-conflicting field still applies!
        run = rt.workflows.create_run({"topic": "S", "workflow": {"name": "Shots", "steps": [{"id": "script", "type": "llm_script"}]}})
        rt.workflows.update_step_output(run["id"], "script", {
            "scenes": [{"index": 1, "title": "S1", "keyframe_prompt": "kf1", "video_prompt": "vp1"}],
        })
        shot = shot_service.read_shots(rt, run["id"], "script")[0]
        res = shot_service.apply_shot_edits(
            rt,
            run_id=run["id"],
            step_id="script",
            scope=run["id"],
            atomicity="per_shot",
            patches=[
                {
                    "shot_id": shot["shot_id"], "field": "keyframe_prompt",
                    "generation": shot["generation"], "expected_version": shot["field_versions"]["keyframe_prompt"] + 99,
                    "value": "stale-kf",
                },
                {
                    "shot_id": shot["shot_id"], "field": "video_prompt",
                    "generation": shot["generation"], "expected_version": shot["field_versions"]["video_prompt"],
                    "value": "fresh-vp",
                },
            ],
        )
        assert len(res["conflicts"]) == 1
        assert res["conflicts"][0]["field"] == "keyframe_prompt"
        assert len(res["applied"]) == 1
        assert res["applied"][0]["field"] == "video_prompt"


def test_engine_typed_cancel_disabled_upstream_single_step_and_parsers(tmp_path):
    # 1. safe_int & balanced/fenced _extract_json_object.
    assert safe_int("5s", 3, low=1, high=10) == 5
    assert safe_int(True, 3) == 3
    assert safe_int("nan", 4) == 4
    fenced_with_backticks = 'Intro\n```json\n{"title": "Use `code` here", "scenes": [{"index": 1}]}\n```\nOutro'
    parsed = _extract_json_object(fenced_with_backticks)
    assert parsed == {"title": "Use `code` here", "scenes": [{"index": 1}]}

    with local_runtime(tmp_path) as rt:
        engine = rt.workflows

        # 2. Chinese text in RuntimeError does NOT trigger cancel; typed StepCanceled/JobCanceled DOES.
        run1 = engine.create_run({"topic": "T", "workflow": {"name": "NoCN", "steps": [{"id": "s1", "type": "asset_input"}]}})
        with patch.object(engine, "_run_step", side_effect=RuntimeError("模型提示词包含取消与终止二字")):
            engine.start_run(run1["id"])
            deadline = time.monotonic() + 5
            while (r := engine.get_run(run1["id"]))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert r["status"] == "error"

        run2 = engine.create_run({"topic": "T", "workflow": {"name": "Typed", "steps": [{"id": "s1", "type": "asset_input"}]}})
        with patch.object(engine, "_run_step", side_effect=JobCanceled()):
            engine.start_run(run2["id"])
            deadline = time.monotonic() + 5
            while (r2 := engine.get_run(run2["id"]))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert r2["status"] == "canceled"

        # 3. _finish_execution reports disabled-upstream error even when another branch set pause_after.
        run3 = engine.create_run({"topic": "T", "workflow": {
            "name": "PauseMask",
            "steps": [
                {"id": "branch_a", "type": "asset_input", "pause_after": True},
                {"id": "disabled_up", "type": "llm_script", "enabled": False},
                {"id": "blocked_down", "type": "image_gen", "config": {"scenes_from": "disabled_up"}},
            ],
        }})
        with patch.object(engine, "_run_step", return_value={"count": 0}):
            engine.start_run(run3["id"])
            deadline = time.monotonic() + 5
            while (r3 := engine.get_run(run3["id"]))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert r3["status"] == "error"
            assert "blocked_down" in r3["error"]

        # 4. single_step=True without from_step_id excludes disabled steps.
        run4 = engine.create_run({"topic": "T", "workflow": {
            "name": "SingleSkip",
            "steps": [
                {"id": "off_step", "type": "asset_input", "enabled": False},
                {"id": "on_step", "type": "asset_input", "enabled": True},
            ],
        }})
        executed: list[str] = []
        with patch.object(engine, "_run_step", side_effect=lambda _r, st: (executed.append(st["id"]), {"count": 0})[1]):
            engine.start_run(run4["id"], single_step=True)
            deadline = time.monotonic() + 5
            while (r4 := engine.get_run(run4["id"]))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
        assert executed == ["on_step"]


def test_agent_tools_fixes_conflicts_auto_confirm_draft_id_gpu_scope_and_watch_cancel(tmp_path):
    with local_runtime(tmp_path) as rt:
        # 1. as_* draft_id resolves through harness_store session scope.
        draft_scope = "wr_" + "d" * 32
        sub_key = "as_" + "e" * 24
        rt.harness_store.touch_session(sub_key, scope=draft_scope, workspace="workflow", title="sub")
        ed_sub = EditorTools(rt, {"workflow": {"name": "Sub", "steps": []}, "topic": ""}, scope=sub_key, workspace="workflow")
        ctx = ed_sub.call("studio_read_context", {})
        assert ctx["draft_id"] == "d" * 32

        # 2. _align_held_gpus does NOT rewrite gpu/gpu_pool on unrelated update_step edits (e.g. rename).
        wf = normalize_workflow_def({
            "name": "GpuScope",
            "steps": [{"id": "ig", "type": "image_gen", "config": {"gpu": "L4", "gpu_pool": ["L4"]}}],
        })
        ed_gpu = EditorTools(rt, {"workflow": wf, "topic": "t"}, workspace="workflow")
        with patch.object(rt.colab, "status_report", return_value={"authed": True, "sessions": [{"endpoint": "ep-a100", "gpu": "A100"}]}):
            ed_gpu.call("studio_edit_workflow", {"operations": [{"op": "update_step", "step_id": "ig", "name": "Renamed"}]})
            assert ed_gpu.editor["workflow"]["steps"][0]["config"]["gpu"] == "L4"
            # Explicit runtime_endpoint update DOES align held GPU.
            ed_gpu.call("studio_edit_workflow", {
                "operations": [{"op": "update_step", "step_id": "ig", "config": {"runtime_endpoint": "ep-a100"}}],
            })
            assert ed_gpu.editor["workflow"]["steps"][0]["config"]["gpu"] == "A100"

        # 3. auto_confirm_held_only enforced on studio_request_run for GPU steps, and refresh_run set before start_run StateConflict.
        rt.update_agent_settings({"auto_confirm": True, "auto_confirm_held_only": True})
        run = rt.workflows.create_run({"topic": "T", "workflow": wf})
        ed_run = EditorTools(rt, {"workflow": copy.deepcopy(run["workflow"]), "topic": run["topic"]},
                             run_id=run["id"], revision=editor_revision(run), workspace="workflow")
        with patch.object(rt.colab, "status_report", return_value={"authed": True, "sessions": []}):
            denied = ed_run.call("studio_request_run", {"auto_confirm": True})
            assert denied["auto_confirmed"] is False
            assert denied["auto_confirm_reason"] == "held_gpu_required"

        # With held GPU present, edit + auto_confirm sets refresh_run=True BEFORE start_run raises StateConflict -> busy!
        ed_run.call("studio_edit_workflow", {"operations": [{"op": "set_topic", "text": "Persisted before conflict"}]})
        with patch.object(rt.colab, "status_report", return_value={"authed": True, "sessions": [{"endpoint": "ep-a100", "gpu": "A100"}]}), \
             patch.object(rt.workflows, "start_run", side_effect=StateConflict("another run active")):
            with pytest.raises(HarnessError) as busy_err:
                ed_run.call("studio_request_run", {"auto_confirm": True})
        assert busy_err.value.code == "busy"
        assert ed_run.refresh_run is True
        assert rt.workflows.get_run(run["id"])["topic"] == "Persisted before conflict"

        # 4. LlmError in EditorTools.call() maps to HarnessError("model_error").
        with patch.object(ed_run, "_creative", side_effect=LlmError(502, "upstream llm down")):
            with pytest.raises(HarnessError) as llm_err:
                ed_run.call("studio_read_context", {})
        assert llm_err.value.code == "model_error"

        # 5. watch loop raises turn_stopped immediately on cancel (both cancel and self.cancel).
        with rt.workflows.shot_run(run["id"], write=True) as rec:
            rec["status"] = "running"
            rt.workflows._write_run_locked(rec)
        ev_cancel = threading.Event()
        threading.Timer(0.05, ev_cancel.set).start()
        with pytest.raises(HarnessError) as stopped_err:
            ed_run.call("studio_run_status", {
                "op": "watch", "run_id": run["id"], "wait_until": "terminal", "timeout_ms": 5000,
            }, cancel=ev_cancel)
        assert stopped_err.value.code == "turn_stopped"
