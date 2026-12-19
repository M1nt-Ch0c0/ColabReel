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
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from pydantic import ValidationError

from draw_studio.errors import JobCanceled, LlmError, StateConflict, StepCanceled
from draw_studio.generation.parameters import normalize_job
from draw_studio.network import public_fetch
from draw_studio.workflows import (
    agent_bridge,
    chat_images,
    composer_sessions,
    copilot,
    creative_service,
    dsh_daemon,
    operation_service,
    shot_service,
    video,
    web_assets,
)
from draw_studio.workflows.agent_tools import EditorTools, editor_revision
from draw_studio.workflows.definitions import normalize_workflow_def
from draw_studio.workflows.engine import _extract_json_object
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
            rt.harness_store, composer_sessions.composer_stage_key("image"), "tab-1", "a" * 32, "image",
            {"mode": "image", "prompt": "Base", "revision": "a" * 32}, claim=True,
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


def test_turn_lease_deletion_guard_blocks_active_turn_scope_and_rewrites():
    sessions = copilot.HarnessSessions()
    run_id = "wr_" + "a" * 32
    sub_key = "as_" + "b" * 32

    lease = sessions.register_turn(sub_key, "t1", threading.Event(), target_run_id=run_id)
    assert sessions.is_turn_active(sub_key)
    assert sessions.is_run_busy(run_id)

    with pytest.raises(HarnessError) as busy_sub:
        with sessions.deletion_guard([sub_key]):
            pass
    assert busy_sub.value.code == "session_busy"

    with pytest.raises(HarnessError) as busy_run:
        with sessions.run_deletion_guard(run_id):
            pass
    assert busy_run.value.code == "session_busy"

    # Active shot rewrite blocks both session deletion_guard and run_deletion_guard.
    sessions.clear_turn(lease)
    with sessions.track_shot_rewrite(sub_key, target_run_id=run_id):
        with pytest.raises(HarnessError) as busy_rw:
            with sessions.deletion_guard([sub_key]):
                pass
        assert busy_rw.value.code == "session_busy"
        with pytest.raises(HarnessError) as busy_rw_run:
            with sessions.run_deletion_guard(run_id):
                pass
        assert busy_rw_run.value.code == "session_busy"

    # Holding run_deletion_guard blocks new turns targeting run_id (404 not_found).
    with sessions.run_deletion_guard(run_id):
        with pytest.raises(HarnessError) as blocked_reg:
            sessions.register_turn(sub_key, "t2", threading.Event(), target_run_id=run_id)
        assert blocked_reg.value.code == "not_found"

    # Holding deletion_guard(sub_key) blocks new turns on sub_key (409 session_busy).
    with sessions.deletion_guard([sub_key]):
        with pytest.raises(HarnessError) as blocked_sess:
            sessions.register_turn(sub_key, "t3", threading.Event())
        assert blocked_sess.value.code == "session_busy"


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
        cancel_seen = threading.Event()
        release_worker = threading.Event()
        worker_done_trying = threading.Event()
        observed_lock_free = threading.Event()

        def worker():
            started.set()
            assert cancel.wait(5.0)
            cancel_seen.set()
            assert release_worker.wait(5.0)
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
            # Wait deterministically until forget() has signaled cancel and entered its unlocked wait.
            assert cancel_seen.wait(2.0)
            # If forget() held sessions.lock while joining done_event, this would deadlock.
            _ = sessions.active_keys()
            observed_lock_free.set()
            release_worker.set()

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

        def blocking_step(execution):
            entered.set()
            assert engine._cancel_event.wait(5.0)
            exited.set()
            raise StepCanceled()

        with patch.object(engine, "_run_step", side_effect=blocking_step):
            engine.start_run(run2["id"])
            assert entered.wait(2.0)
            drained = engine.detach_harness(timeout=5.0)
            assert drained is True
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

        def seed_op(oid: str, scope_k: str, state: str, ts: int, *, with_digest: bool = True) -> None:
            frozen = (
                {"count": 1, "last": False, "video": False, "references": [], "digests": {"images": [{"id": "001", "sha256": "abc"}], "last": None, "video": None}}
                if with_digest
                else {"count": 1, "last": False, "video": False, "references": []}
            )
            with store.transaction() as db:
                db.execute(
                    """INSERT INTO operations (operation_id, scope_key, tool, idempotency_key, spec_hash, state,
                       spec_json, frozen_refs_json, executor_ids_json, result_json, created_at, updated_at)
                       VALUES (?, ?, 'studio_generation', ?, 'h', ?, '{}', ?, '[]', '{}', ?, ?)""",
                    (oid, scope_k, oid, state, json.dumps(frozen), ts, ts),
                )
                db.execute(
                    """INSERT INTO operation_items (operation_id, item_key, seq, frozen_input_json, state, updated_at)
                       VALUES (?, ?, 1, '{}', ?, ?)""",
                    (oid, f"{oid}:0", state, ts),
                )

        # Seed: old done op (31d -> purge on prune_history=True), failed op w/ digest (8d -> prune bins),
        # legacy failed op without digest (8d -> KEEP bins!), awaiting op (8d -> expire), active running op (keep).
        op_purge = "op_" + "1" * 24
        op_failed = "op_" + "2" * 24
        op_legacy_failed = "op_" + "6" * 24
        op_await = "op_" + "3" * 24
        op_active = "op_" + "4" * 24
        for oid, state, ts, with_digest in (
            (op_purge, "done", old_31d, True),
            (op_failed, "failed", old_8d, True),
            (op_legacy_failed, "failed", old_8d, False),
            (op_await, "awaiting_approval", old_8d, True),
            (op_active, "running", old_31d, True),
        ):
            seed_op(oid, "cr_" + "a" * 32, state, ts, with_digest=with_digest)
            d = store.inputs_dir / oid
            d.mkdir(parents=True, exist_ok=True)
            (d / "image0.bin").write_bytes(b"heavy-binary")
            (d / "image0.jpg").write_bytes(b"thumb")

        # Orphan input dir older than 60s -> removed even when prune_history=False.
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

        # Seed inactive orphan draft (>7d), selected/active draft (>31d -> MUST survive!), saved run, active_keys, pending composer.
        orphan_draft = "wr_" + "d" * 32
        selected_active = "cr_" + "b" * 32
        saved_run = "wr_" + "e" * 32
        active_sess = "wr_" + "f" * 32
        old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old_8d))
        very_old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old_31d))
        for k, is_active, ts_iso in (
            (orphan_draft, 0, old_iso),
            (selected_active, 1, very_old_iso),
            (saved_run, 0, very_old_iso),
            (active_sess, 0, very_old_iso),
        ):
            store.touch_session(k, scope=k, workspace="workflow", title="t")
            with store.transaction() as db:
                db.execute("UPDATE agent_sessions SET active=?, updated_at=? WHERE key=?", (is_active, ts_iso, k))

        # 1. Default prune_history=False (boot safety): preserves SQLite history rows & legacy digestless binaries,
        # while always reclaiming expired transient records, stale >7d awaiting_approval states, heavy binaries, and orphan dirs.
        boot_stats = store.prune_expired(
            active_keys={active_sess},
            is_saved_run=lambda k: k == saved_run,
            now=now,
        )
        assert boot_stats["purged_operations"] == 0
        assert boot_stats["expired_awaiting_ops"] == 1
        assert boot_stats["cleaned_binary_ops"] == 3
        assert boot_stats["pruned_sessions"] == 0
        assert boot_stats["removed_orphan_dirs"] == 1
        assert store.get_proposal("pr_" + "a" * 24) is None
        assert not orphan_dir.exists()
        assert not (store.inputs_dir / op_purge / "image0.bin").exists()
        assert (store.inputs_dir / op_purge / "image0.jpg").exists()
        assert not (store.inputs_dir / op_failed / "image0.bin").exists()
        assert (store.inputs_dir / op_failed / "image0.jpg").exists()
        assert not (store.inputs_dir / op_await / "image0.bin").exists()
        # Legacy record lacking SHA-256 digests and active running ops keep their frozen binaries intact!
        assert (store.inputs_dir / op_legacy_failed / "image0.bin").exists()
        assert (store.inputs_dir / op_active / "image0.bin").exists()
        assert store.get_session(orphan_draft) is not None
        assert store.get_session(selected_active) is not None

        # 2. Opt-in prune_history=True cleans expired history rows while protecting active/selected/saved/legacy-digestless!
        stats = store.prune_expired(
            active_keys={active_sess},
            is_saved_run=lambda k: k == saved_run,
            prune_history=True,
            now=now,
        )
        assert stats["purged_operations"] >= 1
        assert stats["expired_awaiting_ops"] == 0
        with store.lock:
            def op_state(oid):
                r = store.db.execute("SELECT state FROM operations WHERE operation_id=?", (oid,)).fetchone()
                return r["state"] if r else None

            assert op_state(op_purge) is None
            assert op_state(op_failed) == "failed"
            assert op_state(op_legacy_failed) == "failed"
            assert op_state(op_await) == "canceled"
            assert op_state(op_active) == "running"
        assert not (store.inputs_dir / op_purge).exists()
        assert not (store.inputs_dir / op_failed / "image0.bin").exists()
        assert (store.inputs_dir / op_failed / "image0.jpg").exists()
        # Legacy v0.10.0 record lacking SHA-256 digests keeps its frozen binary intact!
        assert (store.inputs_dir / op_legacy_failed / "image0.bin").exists()
        assert store.get_session(orphan_draft) is None
        assert store.get_session(selected_active) is not None
        assert store.get_session(saved_run) is not None
        assert store.get_session(active_sess) is not None

        # Transactional cleanup_deleted_run deletes background=1 sessions + ops + disk input dirs and detaches interactive sessions.
        run_del = "wr_" + "5" * 32
        bg_sess = store.create_session(scope=run_del, workspace="workflow", run_id=run_del, title="bg", background=True)
        inter_sess = store.create_session(target_kind="workflow_run", target_id=run_del, title="interactive")
        op_del = "op_" + "5" * 24
        seed_op(op_del, bg_sess["key"], "done", now)
        del_dir = store.inputs_dir / op_del
        del_dir.mkdir(parents=True, exist_ok=True)
        (del_dir / "image0.bin").write_bytes(b"x")

        cleaned = store.cleanup_deleted_run(run_del)
        assert cleaned["deleted_bg_keys"] == [bg_sess["key"]]
        assert store.get_session(bg_sess["key"]) is None
        assert store.is_pending_dsh_forget(bg_sess["key"]) is True
        detached = store.get_session(inter_sess["key"])
        assert detached is not None and detached["target"] == {"kind": "none"} and detached["run_id"] is None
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
        with patch.object(engine, "_run_step", side_effect=lambda task: (executed.append(task.step["id"]), {"count": 0})[1]):
            engine.start_run(run4["id"], single_step=True)
            deadline = time.monotonic() + 5
            while engine.get_run(run4["id"])["status"] == "running" and time.monotonic() < deadline:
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


# ── Wash-1 Regression Coverage (W1-P0-02, W1-P0-08, W1-P0-10, W1-P1-01..09, W1-P1-36/37, W1-P2-07/08/13) ──


def test_legacy_digestless_operation_missing_binary_fails_closed(tmp_path):
    """W1-P0-02: Legacy v0.10.0 ops lacking digests MUST fail closed when frozen bytes are missing."""
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "7" * 32
        img_a = make_png_bytes(color=(10, 20, 30))
        img_b = make_png_bytes(color=(240, 230, 220))
        rt.studio.set_ref("first", img_a, "upload")
        spec = normalize_job({"mode": "image", "prompt": "Legacy retry", "has_image": True})
        op = ops.create(scope, "k-legacy-no-digest", spec)
        oid = op["operation_id"]

        # Strip digests to emulate a v0.10.0 record and remove frozen binary.
        with rt.harness_store.transaction() as db:
            row = db.execute("SELECT frozen_refs_json FROM operations WHERE operation_id=?", (oid,)).fetchone()
            legacy_frozen = json.loads(row["frozen_refs_json"])
            legacy_frozen.pop("digests", None)
            db.execute("UPDATE operations SET frozen_refs_json=? WHERE operation_id=?", (json.dumps(legacy_frozen), oid))
        for bin_file in (ops.inputs / oid).glob("*.bin"):
            bin_file.unlink()

        # User replaces the active reference slot with image B; approval/retry MUST fail closed!
        rt.studio.set_ref("first", img_b, "upload")
        with pytest.raises(HarnessError) as err:
            ops.approve(oid)
        assert err.value.code == "media_invalid"
        assert err.value.details.get("reason") == "frozen_input_unverifiable"
        assert checker.violations == []


def test_dsh_bridge_token_rotation_rejects_inflight_handshake(tmp_path):
    """W1-P0-08: Rotating pairing token mid-handshake rejects stale generation with 4401."""
    with local_runtime(tmp_path) as rt:
        bridge = rt.dsh
        bridge.enabled = True
        old_token = bridge.bridge_token

        class FakeWebSocket:
            def __init__(self, hello_payload: dict):
                self.hello_payload = hello_payload
                self.sent: list[dict] = []
                self.closed: list[tuple[int, str]] = []
                self._received = False

            async def accept(self):
                return None

            async def receive_text(self):
                if not self._received:
                    self._received = True
                    return json.dumps(self.hello_payload)
                raise RuntimeError("should not reach message loop")

            async def send_text(self, text: str):
                self.sent.append(json.loads(text))

            async def close(self, code: int = 1000, reason: str = ""):
                self.closed.append((code, reason))

        fake_ws = FakeWebSocket({"type": "hello", "token": old_token, "status": {"ready": True}})
        rotated = False
        orig_now_iso = dsh_daemon._now_iso

        def rotate_during_handshake():
            nonlocal rotated
            if not rotated:
                rotated = True
                bridge.rotate_token()
            return orig_now_iso()

        with patch.object(dsh_daemon, "_now_iso", side_effect=rotate_during_handshake):
            asyncio.run(bridge.handle_websocket(fake_ws))

        assert rotated is True
        assert bridge.connected is False
        assert fake_ws.closed and fake_ws.closed[-1][0] == 4401
        assert fake_ws.sent and fake_ws.sent[-1].get("ok") is False


def test_video_ffmpeg_popen_interruptible_and_unique_run_tempfiles(tmp_path):
    """W1-P0-10: _run_ffmpeg terminates child immediately on cancel; run.json uses unique tempfiles."""
    cancel = threading.Event()
    started_at = time.monotonic()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(StepCanceled):
        video._run_ffmpeg(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=30.0,
            cancel=cancel,
            poll_interval=0.02,
        )
    assert time.monotonic() - started_at < 3.0

    with local_runtime(tmp_path) as rt:
        run = rt.workflows.create_run({"topic": "tmp", "workflow": {"name": "Tmp", "steps": [{"id": "s1", "type": "asset_input"}]}})
        seen_names: list[str] = []
        orig_replace = os.replace

        def spy_replace(src, dst):
            seen_names.append(os.path.basename(str(src)))
            return orig_replace(src, dst)

        with patch("draw_studio.workflows.run_repository.os.replace", side_effect=spy_replace):
            rt.workflows.update_run_config(run["id"], {"topic": "tmp-1"})
            rt.workflows.update_run_config(run["id"], {"topic": "tmp-2"})
        assert len(seen_names) == 2
        assert seen_names[0] != seen_names[1]
        assert all(name != "run.json.tmp" for name in seen_names)


def test_turn_events_registers_lease_before_run_read_and_offloads_off_event_loop(tmp_path):
    """W1-P1-01 & W1-P1-03: Lease registered first, validation offloaded via to_thread, released on error."""
    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt) as (_, _host):
        run = rt.workflows.create_run({"topic": "LeaseFirst", "workflow": {"name": "W", "steps": [{"id": "s1", "type": "asset_input"}]}})
        rid = run["id"]
        observed: dict[str, object] = {}
        orig_get_run = rt.workflows.get_run
        orig_resolve = copilot._resolve_model_for_turn

        def spy_resolve(runtime):
            observed["resolve_tid"] = threading.get_ident()
            observed["active_during_resolve"] = runtime.harness_sessions.is_turn_active(rid)
            return orig_resolve(runtime)

        def spy_get_run(run_id):
            observed["get_run_tid"] = threading.get_ident()
            observed["active_during_get_run"] = rt.harness_sessions.is_turn_active(run_id)
            # Concurrent deletion_guard MUST see session_busy while get_run is validating!
            with pytest.raises(HarnessError) as busy:
                with rt.harness_sessions.deletion_guard([run_id]):
                    pass
            observed["deletion_blocked_code"] = busy.value.code
            return orig_get_run(run_id)

        ed = EditorTools(rt, {"topic": run["topic"], "workflow": copy.deepcopy(run["workflow"])}, run_id=rid, scope=rid)

        async def run_ok():
            loop_tid = threading.get_ident()
            with patch.object(copilot, "_resolve_model_for_turn", side_effect=spy_resolve), \
                 patch.object(rt.workflows, "get_run", side_effect=spy_get_run):
                events = [ev async for ev in copilot.turn_events(ed, "hi", None, rid, "1" * 32, session_scope=rid)]
            return loop_tid, events

        loop_tid, events = asyncio.run(run_ok())
        assert events[-1]["type"] == "done"
        assert observed["resolve_tid"] != loop_tid
        assert observed["get_run_tid"] != loop_tid
        assert observed["active_during_resolve"] is True
        assert observed["active_during_get_run"] is True
        assert observed["deletion_blocked_code"] == "session_busy"
        assert not rt.harness_sessions.is_turn_active(rid)

        # Validation error (missing run) releases the TurnLease cleanly.
        ed_missing = EditorTools(rt, {"topic": "", "workflow": {"name": "W", "steps": []}}, run_id="wr_" + "0" * 32, scope="wr_" + "0" * 32)

        async def run_missing():
            return [ev async for ev in copilot.turn_events(ed_missing, "hi", None, "wr_" + "0" * 32, "2" * 32)]

        err_events = asyncio.run(run_missing())
        assert err_events[-1]["type"] == "error"
        assert err_events[-1]["code"] == "not_found"
        assert not rt.harness_sessions.is_turn_active("wr_" + "0" * 32)


def test_telemetry_clamps_int64_preserves_agent_codes_and_never_leaks_turn_lease(tmp_path):
    """W1-P1-04 & W1-P2-08: Clamp overflow counters, preserve host_disconnected/session_busy, always release lease."""
    store = HarnessStore(tmp_path)
    try:
        t1 = TurnTelemetry(SimpleNamespace(harness_store=store), "1" * 32, "wr_" + "a" * 32, "m")
        t1.observe({"type": "_usage", "hit": 10**30, "miss": 10**30})
        t1.finish("host_disconnected")

        t2 = TurnTelemetry(SimpleNamespace(harness_store=store), "2" * 32, "wr_" + "a" * 32, "m")
        t2.observe({"type": "_usage", "hit": 5, "miss": 7})
        t2.finish("session_busy")

        with store.transaction() as db:
            rows = db.execute("SELECT error_code, cache_hit_tokens, cache_miss_tokens FROM tool_telemetry ORDER BY id").fetchall()
        assert len(rows) == 2
        assert rows[0]["error_code"] == "host_disconnected"
        assert rows[0]["cache_hit_tokens"] == (1 << 63) - 1
        assert rows[0]["cache_miss_tokens"] == (1 << 63) - 1
        assert rows[1]["error_code"] == "session_busy"
    finally:
        store.close()

    # Even if metrics.finish raises unexpectedly, turn_events emits terminal event and clears TurnLease!
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    with local_runtime(rt_dir) as rt, stateful_model(rt_dir, runtime=rt):
        key = "cr_" + "f" * 32
        ed = EditorTools(rt, {"topic": "", "workflow": {"name": "", "steps": []}}, scope=key, workspace="image")

        async def collect():
            with patch.object(TurnTelemetry, "finish", side_effect=RuntimeError("telemetry boom")):
                return [ev async for ev in copilot.turn_events(ed, "hello", None, key, "3" * 32, session_scope=key)]

        events = asyncio.run(collect())
        assert events[-1]["type"] == "done"
        assert not rt.harness_sessions.is_turn_active(key)


def test_forget_wait_timeout_does_not_wedge_session_busy_and_shutdown_drains(tmp_path):
    """W1-P1-05 & W1-P0-10: Timed-out forget() releases _deleting[key]; shutdown() stops admission and drains."""
    sessions = copilot.HarnessSessions()
    key = "wr_" + "e" * 32
    cancel = threading.Event()
    lease = sessions.register_turn(key, "t-slow", cancel, scope=key, has_worker=True)

    # Forced forget times out while slow worker is still running.
    sessions.forget(tmp_path, key, wait_timeout=0.01)
    assert cancel.is_set()
    assert not sessions.can_persist(lease)

    # Once the slow worker exits, the key MUST NOT stay permanently wedged in 409 session_busy!
    sessions.clear_turn(lease)
    next_lease = sessions.register_turn(key, "t-next", threading.Event(), scope=key, has_worker=True)
    assert sessions.is_turn_active(key)

    worker_released = threading.Event()

    def slow_worker():
        assert next_lease.cancel.wait(2.0)
        sessions.clear_turn(next_lease)
        worker_released.set()

    t = threading.Thread(target=slow_worker, daemon=True)
    next_lease.thread = t
    t.start()
    assert sessions.shutdown(wait_timeout=3.0) is True
    assert worker_released.is_set()
    with pytest.raises(HarnessError) as closed_err:
        sessions.register_turn(key, "t-after-shutdown", threading.Event(), scope=key)
    assert closed_err.value.code == "busy"


def test_engine_start_run_rollback_on_thread_start_failure_and_paused_step_id(tmp_path):
    """W1-P1-07 & W1-P2-13: Thread.start failure rolls back run state; paused_step_id persisted and cleared."""
    with local_runtime(tmp_path) as rt:
        engine = rt.workflows
        run = engine.create_run({
            "topic": "Rollback",
            "workflow": {
                "name": "PauseAndRollback",
                "steps": [
                    {"id": "s1", "type": "llm_script", "pause_after": True},
                    {"id": "s2", "type": "image_gen", "config": {"scenes_from": "s1"}},
                ],
            },
        })
        rid = run["id"]

        # 1. Thread.start raising rolls back active pointers and restores on-disk draft state.
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("thread limit")):
            with pytest.raises(RuntimeError, match="thread limit"):
                engine.start_run(rid)
        assert engine._active_run_id is None
        assert engine._active_thread is None
        restored = engine.get_run(rid)
        assert restored["status"] == "draft"
        assert restored["paused_step_id"] == ""

        # 2. Normal execution pauses after s1 and persists paused_step_id="s1", then clears on completion.
        with patch.object(engine, "_run_step", return_value={"scenes": [{"index": 1, "keyframe_prompt": "k"}], "count": 1}):
            engine.start_run(rid)
            deadline = time.monotonic() + 5.0
            while (paused := engine.get_run(rid))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert paused["status"] == "paused"
            assert paused["paused_step_id"] == "s1"

            engine.start_run(rid)
            deadline = time.monotonic() + 5.0
            while (done := engine.get_run(rid))["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert done["status"] == "done"
            assert done["paused_step_id"] == ""


def test_operations_submit_and_creative_references_run_unlocked(tmp_path):
    """W1-P1-09 & W1-P1-36: enqueue_frozen and creative use_round run outside ranked locks; OperationApproval forbids extras."""
    with pytest.raises(ValidationError):
        operation_service.OperationApproval.model_validate({"held_onyl": True})

    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        rid = seed_image_round(rt)
        scope = "cr_" + "6" * 32
        spec = normalize_job({"mode": "image", "prompt": "Unlocked submit", "has_image": True, "reference_round_ids": [rid]})
        created = ops.create(scope, "k-unlocked-enqueue", spec)

        orig_enqueue = rt.studio.enqueue_frozen
        orig_use_round = rt.studio.use_round
        seen: list[str] = []

        def checked_enqueue(*args, **kwargs):
            checker.assert_unlocked("studio.enqueue_frozen")
            seen.append("enqueue_frozen")
            with patch.object(rt.studio, "_start_runner_locked", return_value=None):
                return orig_enqueue(*args, **kwargs)

        def checked_use_round(*args, **kwargs):
            checker.assert_unlocked("studio.use_round")
            seen.append("use_round")
            return orig_use_round(*args, **kwargs)

        with patch.object(rt.studio, "enqueue_frozen", side_effect=checked_enqueue), \
             patch.object(rt.studio, "use_round", side_effect=checked_use_round):
            approved = ops.approve(created["operation_id"])
            assert approved["state"] == "queued"
            creative_service.references(rt, creative_service.ReferencesAction(op="use_round", slot="first", round_id=rid))

        assert seen == ["enqueue_frozen", "use_round"]
        assert checker.violations == []


def test_cleanup_deleted_run_unbounded_and_fixture_records_real_hello_ack_tools(tmp_path):
    """cleanup_deleted_run detaches >100 interactive sessions and deletes background sessions; fixture records real hello_ack.tools."""
    store = HarnessStore(tmp_path / "store")
    try:
        run_id = "wr_" + "1" * 32
        for i in range(110):
            store.create_session(target_kind="workflow_run", target_id=run_id, title=f"s{i}")
        bg = store.create_session(scope=run_id, workspace="workflow", run_id=run_id, title="bg", background=True)
        cleaned = store.cleanup_deleted_run(run_id)
        assert len(cleaned["detached_sessions"]) == 110
        assert all(item["target"] == {"kind": "none"} and item["run_id"] is None for item in cleaned["detached_sessions"])
        assert cleaned["deleted_bg_keys"] == [bg["key"]]
        assert store.get_session(bg["key"]) is None
    finally:
        store.close()

    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    with local_runtime(rt_dir) as rt:
        sentinel_tools = [{"name": "wire_probe_tool", "description": "probe", "parameters": {"type": "object"}}]
        with patch.object(dsh_daemon, "tools_payload", return_value=sentinel_tools):
            with stateful_model(rt_dir, runtime=rt) as (_, host):
                assert host.hello_ack is not None
                assert host.hello_ack["tools"] == sentinel_tools
                assert host.registered_tools == sentinel_tools


# ── Wash-2 Regression Coverage (W2A-P0-02, P0-05, P1-01, P1-04, P1-08, P1-16, P2-01) ──


def test_w2a_p0_02_prune_drafts_protects_persisted_session_and_composer_keys(tmp_path):
    """W2A-P0-02: 40-day-old persisted cr_*/wr_* session & composer folders survive prune_drafts()."""
    import sqlite3

    store = HarnessStore(tmp_path)
    try:
        sessions = copilot.HarnessSessions()
        cr_selected = "cr_" + "1" * 32
        wr_persisted = "wr_" + "2" * 32
        wr_bound_run = "wr_" + "3" * 32
        as_sub = "as_" + "4" * 32
        cr_composer_only = "cr_" + "5" * 32
        cr_unreferenced = "cr_" + "6" * 32

        store.touch_session(cr_selected, scope=cr_selected, workspace="image", title="old-selected")
        store.touch_session(as_sub, scope=wr_persisted, run_id=wr_bound_run, workspace="workflow", title="sub")
        composer_sessions.sync_composer(
            store, cr_composer_only, "tab-1", "a" * 32, "image", {"mode": "image", "prompt": "kept", "revision": "a" * 32}, claim=True,
        )

        protected = store.protected_session_keys()
        assert {cr_selected, wr_persisted, wr_bound_run, as_sub, cr_composer_only}.issubset(protected)
        assert cr_unreferenced not in protected

        old_ts = time.time() - 40 * 86400
        conv_root = profile_home(tmp_path) / "conversations"
        for key in (cr_selected, wr_persisted, wr_bound_run, cr_composer_only, cr_unreferenced):
            copilot._remember(tmp_path, key, {"id": "ex1", "user": "hi", "answer": "ok", "state": "done", "tools": []})
            d = conv_root / key
            for item in d.iterdir():
                os.utime(item, (old_ts, old_ts))
            os.utime(d, (old_ts, old_ts))

        forgotten: list[str] = []
        sessions.prune_drafts(
            tmp_path,
            saved=lambda _: False,
            ttl=7 * 86400,
            on_forget=forgotten.append,
            protected_keys=protected,
        )
        assert forgotten == [cr_unreferenced]
        assert not (conv_root / cr_unreferenced).exists()
        for kept in (cr_selected, wr_persisted, wr_bound_run, cr_composer_only):
            assert (conv_root / kept / "recent.json").is_file()
    finally:
        store.close()
        with pytest.raises(sqlite3.ProgrammingError):
            store.db.execute("SELECT 1")


def test_w2a_p2_01_sqlite_outer_read_rollback_undoes_nested_savepoint_writes(tmp_path):
    """W2A-P2-01: Outer txn starting with a read explicitly begins so rollback never leaks nested writes."""
    store = HarnessStore(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="abort outer"):
            with store.transaction() as db:
                db.execute("SELECT 1").fetchone()
                store.set_setting("leaked_key", {"enabled": True})
                assert store.get_setting("leaked_key") == {"enabled": True}
                raise RuntimeError("abort outer")

        assert store.get_setting("leaked_key") is None

        # Inner savepoint rollback still preserves outer writes cleanly.
        with store.transaction() as db:
            db.execute(
                "INSERT INTO agent_settings(key, value_json, updated_at) VALUES (?, ?, ?)",
                ("outer_ok", json.dumps({"ok": True}), int(time.time())),
            )
            with pytest.raises(ValueError, match="abort inner"):
                with store.transaction():
                    store.set_setting("inner_bad", {"bad": True})
                    raise ValueError("abort inner")
        assert store.get_setting("outer_ok") == {"ok": True}
        assert store.get_setting("inner_bad") is None
    finally:
        store.close()


def test_w2a_p0_05_detach_harness_does_not_close_sqlite_while_worker_alive(tmp_path):
    """W2A-P0-05: detach_harness() refuses to close SQLite on timeout while workflow worker is still running."""
    import sqlite3

    with local_runtime(tmp_path) as rt:
        engine = rt.workflows
        run = engine.create_run({"topic": "Slow", "workflow": {"name": "Slow", "steps": [{"id": "s1", "type": "asset_input"}]}})
        entered = threading.Event()
        release = threading.Event()

        def slow_step(execution):
            entered.set()
            assert release.wait(5.0)
            raise StepCanceled()

        with patch.object(engine, "_run_step", side_effect=slow_step):
            engine.start_run(run["id"])
            assert entered.wait(2.0)

            # Short timeout while worker is still alive -> returns False, SQLite remains open & attached!
            assert engine.detach_harness(timeout=0.05) is False
            assert engine._cancel_event.is_set()
            assert engine.harness_store is not None
            assert engine.harness_store.get_setting("probe_still_open", "ok") == "ok"

            # New run admission is rejected while closing.
            run2 = engine.create_run({"topic": "Blocked", "workflow": {"name": "Blocked", "steps": [{"id": "s1", "type": "asset_input"}]}})
            with pytest.raises(StateConflict):
                engine.start_run(run2["id"])

            # Once worker exits, a subsequent detach_harness() drains and closes SQLite cleanly.
            release.set()
            store_ref = engine.harness_store
            assert engine.detach_harness(timeout=5.0) is True
            assert engine.harness_store is None
            with pytest.raises(sqlite3.ProgrammingError):
                store_ref.db.execute("SELECT 1")


def test_w2a_p1_01_orphan_gc_revalidates_under_publication_boundary(tmp_path):
    """W2A-P1-01: Operation committed after initial GC snapshot with >60s mtime is NOT deleted by orphan GC."""
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        store = rt.harness_store
        rid = seed_image_round(rt)
        scope = "cr_" + "a" * 32
        now = int(time.time())
        stale_ts = now - 120

        # Seed one genuine orphan dir older than 60s.
        true_orphan = store.inputs_dir / ("op_" + "f" * 24)
        true_orphan.mkdir(parents=True, exist_ok=True)
        (true_orphan / "image0.bin").write_bytes(b"orphan")
        os.utime(true_orphan, (stale_ts, stale_ts))

        # Inject a brand-new committed operation (with an aged dir mtime!) right between
        # prune_expired's initial existing_op_ids SQLite snapshot and the directory scan.
        injected_oid: list[str] = []
        orig_iterdir = type(store.inputs_dir).iterdir

        def racing_iterdir(path_self):
            if path_self == store.inputs_dir and not injected_oid:
                created = ops.create(
                    scope,
                    "k-race-gc",
                    normalize_job({"mode": "image", "prompt": "Live op", "has_image": True, "reference_round_ids": [rid]}),
                )
                oid = created["operation_id"]
                injected_oid.append(oid)
                # Simulate staging dir mtime > 60s old preserved across rename.
                os.utime(store.inputs_dir / oid, (stale_ts, stale_ts))
            return orig_iterdir(path_self)

        with patch.object(type(store.inputs_dir), "iterdir", racing_iterdir):
            stats = store.prune_expired(prune_history=False, now=now)

        assert len(injected_oid) == 1
        live_dir = store.inputs_dir / injected_oid[0]
        assert live_dir.is_dir()
        assert (live_dir / "image0.bin").is_file()
        assert not true_orphan.exists()
        assert stats["removed_orphan_dirs"] == 1
        assert checker.violations == []


def test_w2a_p1_04_concurrent_cancel_and_retry_cancels_superseded_reservation(tmp_path):
    """W2A-P1-04: Cancel + retry on an unknown reservation cancels the original superseded job after enqueue."""
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "b" * 32
        op = ops.create(scope, "k-cancel-retry-race", normalize_job({"mode": "image", "prompt": "Race"}))
        oid = op["operation_id"]

        entered_first_enqueue = threading.Event()
        release_first_enqueue = threading.Event()
        orig_enqueue = rt.studio.enqueue_frozen
        orig_cancel_job = rt.studio.cancel_job
        enqueued_jids: list[str] = []
        canceled_jids: list[str] = []

        def intercepted_enqueue(jobs, refs, last, video, **kwargs):
            jid = jobs[0][0]
            enqueued_jids.append(jid)
            if len(enqueued_jids) == 1:
                entered_first_enqueue.set()
                assert release_first_enqueue.wait(5.0)
            with patch.object(rt.studio, "_start_runner_locked", return_value=None):
                return orig_enqueue(jobs, refs, last, video, **kwargs)

        def spy_cancel(jid):
            canceled_jids.append(jid)
            return orig_cancel_job(jid)

        with patch.object(rt.studio, "enqueue_frozen", side_effect=intercepted_enqueue), \
             patch.object(rt.studio, "cancel_job", side_effect=spy_cancel):
            t1 = threading.Thread(target=ops.approve, args=(oid,), daemon=True)
            t1.start()
            assert entered_first_enqueue.wait(3.0)

            # While T1 is blocked in unlocked enqueue_frozen (item state='unknown', job_id=J1):
            # 1. Cancel marks the unknown reservation canceled.
            ops.cancel(oid, reason="user_canceled")
            # 2. Retry replaces item.job_id with J2 and enqueues J2.
            retried = ops.retry(oid)
            j2 = retried["items"][0]["job_id"]
            assert j2 is not None and j2 != enqueued_jids[0]

            # 3. Release T1 so J1 finishes enqueueing and runs Phase 3c ownership check.
            release_first_enqueue.set()
            t1.join(timeout=5.0)
            assert not t1.is_alive()

        j1 = enqueued_jids[0]
        assert j1 in canceled_jids
        assert j2 not in canceled_jids
        with rt.studio._lock:
            queued_ids = [j["id"] for j in rt.studio._queue]
        assert queued_ids == [j2]
        final_op = ops.get(oid)
        assert final_op["items"][0]["job_id"] == j2
        assert final_op["items"][0]["state"] == "queued"
        assert checker.violations == []


def test_w2a_p1_08_prompt_turn_reserves_scope_and_revalidates_against_concurrent_delete(tmp_path):
    """W2A-P1-08: Prompt turns block concurrent DELETE and never resurrect a session deleted before lease."""
    from draw_studio.workflows.prompt_rules import PromptConversation

    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt):
        store = rt.harness_store
        store.create_session(target_kind="image", title="default")
        sub = store.create_session(target_kind="image", title="sub")
        sub_key = sub["key"]
        assert sub_key.startswith("as_")

        # Case 1: If the selected as_* session is deleted right before register_turn(), revalidation aborts cleanly.
        orig_prompt_session = store.prompt_session

        def race_delete_after_select(*args, **kwargs):
            selected = orig_prompt_session(*args, **kwargs)
            assert selected == sub_key
            # Simulate concurrent DELETE /agent/conversations/{sub_key} completing before register_turn(sub_key).
            with rt.harness_sessions.deletion_guard((sub_key,)):
                rt.harness_sessions.forget(tmp_path, sub_key)
                store.delete_session(sub_key)
            return selected

        conv = PromptConversation("", "image", "改写图片提示词")
        with patch.object(store, "prompt_session", side_effect=race_delete_after_select), \
             patch.object(rt.dsh, "run_turn", side_effect=AssertionError("must not execute turn on deleted session")):
            with pytest.raises(HarnessError) as err:
                copilot.run_prompt_turn(rt, conv, "guide", "user", [], "test", timeout=10)

        assert err.value.code == "session_busy"
        assert store.get_session(sub_key) is None
        assert not (profile_home(tmp_path) / "conversations" / sub_key).exists()
        assert not rt.harness_sessions.is_turn_active(sub_key)


def test_w2a_p1_16_existing_frozen_binaries_verify_persisted_sha256_digests(tmp_path):
    """W2A-P1-16: Tampered existing image0.bin and video.mp4 fail closed on SHA-256 verification."""
    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "d" * 32

        # 1. Image operation: overwrite present image0.bin while gallery source remains intact -> MUST reject!
        rid = seed_image_round(rt, color=(15, 35, 55))
        op_img = ops.create(scope, "k-tamper-img", normalize_job({
            "mode": "image", "prompt": "Check existing bin", "has_image": True, "reference_round_ids": [rid],
        }))
        img_oid = op_img["operation_id"]
        (ops.inputs / img_oid / "image0.bin").write_bytes(make_png_bytes(color=(250, 200, 150)))

        with pytest.raises(HarnessError) as img_err:
            ops.approve(img_oid)
        assert img_err.value.code == "media_invalid"
        assert img_err.value.details.get("reason") == "frozen_input_digest_mismatch"

        # 2. Video operation: overwrite present video.mp4 -> MUST reject!
        vid_file = tmp_path / "src_ref.mp4"
        vid_file.write_bytes(b"\x00\x00\x00\x20ftypisom" + (b"\x11" * 2048))
        vrid = rt.store.save(vid_file, "video", {"prompt": "ref clip"})
        with patch("draw_studio.workflows.operation_service.probe_reference_video", return_value=None):
            op_vid = ops.create(scope, "k-tamper-vid", normalize_job({
                "mode": "video",
                "workflow": "ref2va",
                "prompt": "Edit clip",
                "video_task": "edit",
                "video_round_id": vrid,
            }))
        vid_oid = op_vid["operation_id"]
        (ops.inputs / vid_oid / "video.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + (b"\x99" * 2048))

        with pytest.raises(HarnessError) as vid_err:
            ops.approve(vid_oid)
        assert vid_err.value.code == "media_invalid"
        assert vid_err.value.details.get("reason") == "frozen_input_digest_mismatch"
        assert checker.violations == []


# ── Wash-3 Regression Coverage (3A-P1-04, 3A-P1-05) ───────────────────────


def test_3a_p1_04_before_commit_prevents_superseded_publish_and_reconciles_stale_op_jobs(tmp_path):
    """3A-P1-04: before_commit aborts superseded enqueue inside studio._lock even under ENOSPC on cancel_job,
    and is_job_active/reconcile_studio_queue remove stale operation-owned queued jobs."""
    import errno

    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "e" * 32
        op = ops.create(scope, "k-3a-p1-04", normalize_job({"mode": "image", "prompt": "Wash3 race"}))
        oid = op["operation_id"]

        assert rt.studio.is_operation_job_active == ops.is_job_active

        entered_first = threading.Event()
        release_first = threading.Event()
        orig_enqueue = rt.studio.enqueue_frozen
        seen_before_commits: list[bool] = []
        seen_jids: list[str] = []

        # Exercise real enqueue_frozen(..., before_commit=...) verifying before_commit runs strictly UNLOCKED
        # and nonblocking in-memory invalidation aborts J1 cleanly at commit without ever running SQLite under studio._lock!
        def contract_enqueue(jobs, refs, last, video, *, lora_checks=None, grab=None, wait_for_gpu=False, before_commit=None):
            seen_before_commits.append(callable(before_commit))
            jid = jobs[0][0]
            seen_jids.append(jid)
            if len(seen_jids) == 1:
                entered_first.set()
                assert release_first.wait(5.0)

            def checked_before_commit() -> bool:
                checker.assert_unlocked("enqueue_frozen.before_commit")
                return bool(before_commit()) if before_commit is not None else True

            with patch.object(rt.studio, "_start_runner_locked", return_value=None):
                return orig_enqueue(
                    jobs,
                    refs,
                    last,
                    video,
                    lora_checks=lora_checks,
                    grab=grab,
                    wait_for_gpu=wait_for_gpu,
                    before_commit=checked_before_commit,
                )

        with patch.object(rt.studio, "enqueue_frozen", side_effect=contract_enqueue):
            t1 = threading.Thread(target=ops.approve, args=(oid,), daemon=True)
            t1.start()
            assert entered_first.wait(3.0)

            # Cancel J1 while unknown, then retry as J2.
            ops.cancel(oid, reason="user_canceled")
            retried = ops.retry(oid)
            j2 = retried["items"][0]["job_id"]
            assert j2 is not None and j2 != seen_jids[0]

            # Even if compensating cancel_job raises ENOSPC, before_commit aborts J1 cleanly before mutating _queue!
            with patch.object(rt.studio, "cancel_job", side_effect=OSError(errno.ENOSPC, "No space left")):
                release_first.set()
                t1.join(timeout=5.0)
                assert not t1.is_alive()

        j1 = seen_jids[0]
        assert seen_before_commits == [True, True]
        assert ops.is_job_active(oid, j1) is False
        assert ops.is_job_active(oid, j2) is True
        assert ops.is_job_active("op_" + "9" * 24, j2) is False
        with rt.studio._lock:
            assert [j["id"] for j in rt.studio._queue] == [j2]
        saved_queue = json.loads(rt.studio.queue_state_path.read_text(encoding="utf-8"))
        assert [j["id"] for j in saved_queue["queue"]] == [j2]

        # Even if a stale/superseded operation job somehow exists in Studio's queue (e.g. post-commit ENOSPC),
        # reconcile_studio_queue removes stale jobs while keeping active J2 intact.
        j_stale = "j" + "1" * 24
        j_deleted_op = "j" + "2" * 24
        with patch.object(rt.studio, "_start_runner_locked", return_value=None):
            orig_enqueue(
                [
                    (j_stale, {**normalize_job({"mode": "image", "prompt": "stale"}), "operation_id": oid}),
                    (j_deleted_op, {**normalize_job({"mode": "image", "prompt": "gone"}), "operation_id": "op_" + "9" * 24}),
                ],
                [],
                None,
                None,
            )
        removed = ops.reconcile_studio_queue()
        assert set(removed) == {j_stale, j_deleted_op}
        with rt.studio._lock:
            assert [j["id"] for j in rt.studio._queue] == [j2]
        assert checker.violations == []


def test_3a_p1_05_run_prompt_turn_revalidates_preselected_scope_equal_key_without_resurrection(tmp_path):
    """3A-P1-05: Preselected keys are revalidated under TurnLease and touch_session(create_if_missing=False) never resurrects."""
    from draw_studio.workflows.prompt_rules import PromptConversation

    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt):
        store = rt.harness_store
        key = store.prompt_session("image", None)
        assert key.startswith("as_")

        # Delete the session before run_prompt_turn runs (e.g. stale preselected key).
        with rt.harness_sessions.deletion_guard((key,)):
            rt.harness_sessions.forget(tmp_path, key)
            store.delete_session(key)
        assert store.get_session(key) is None

        # Preselected deleted key MUST fail closed with session_busy without running turn or resurrecting disk/SQLite.
        conv = PromptConversation.composer("image", key)
        with patch.object(rt.dsh, "run_turn", side_effect=AssertionError("must not execute on deleted session")):
            with pytest.raises(HarnessError) as err:
                copilot.run_prompt_turn(rt, conv, "guide", "user", [], "test", timeout=10)

        assert err.value.code == "session_busy"
        assert store.get_session(key) is None
        assert not (profile_home(tmp_path) / "conversations" / key).exists()
        assert not rt.harness_sessions.is_turn_active(key)

        # HarnessStore.touch_session(..., create_if_missing=False) refuses to resurrect missing rows.
        assert store.touch_session(
            key, workspace="image", title="zombie", preview="zombie",
            increment_count=True, create_if_missing=False,
        ) is None
        assert store.get_session(key) is None

        # Defense-in-depth: even if SQLite row vanishes during turn execution, finalization does not resurrect disk or SQLite.
        key2 = store.prompt_session("image", None)
        conv2 = PromptConversation.composer("image", key2)

        def delete_during_turn(*_args, **_kwargs):
            store.delete_session(key2)
            return "rewritten prompt"

        with patch.object(rt.dsh, "run_turn", side_effect=delete_during_turn):
            answer, _ = copilot.run_prompt_turn(rt, conv2, "guide", "user", [], "test", timeout=10)
        assert answer == "rewritten prompt"
        assert store.get_session(key2) is None
        assert not (profile_home(tmp_path) / "conversations" / key2 / "recent.json").exists()


def test_w4_p1_02_cancel_during_gpu_lookup_with_enospc_blocks_dispatch_and_retry(tmp_path):
    """W4-P1-02: Cancel during held-GPU lookup + ENOSPC invalidates J1 unlocked before dispatch/upload and blocks retry."""
    import errno
    from draw_studio.generation import job_execution, queue_state as qs

    with instrumented_operation_env(tmp_path) as (rt, ops, checker):
        scope = "cr_" + "e" * 32
        spec = normalize_job({"mode": "image", "prompt": "w4 race", "held_only": True})
        created = ops.create(scope, "k-w4-enospc-race", spec)
        op_id = created["operation_id"]

        with patch.object(rt.studio, "_start_runner_locked", return_value=False):
            approved = ops.approve(op_id, held_only=True)
        j1 = approved["items"][0]["job_id"]
        assert j1

        orig_is_active = rt.studio.is_operation_job_active
        assert callable(orig_is_active)

        def checked_is_active(oid: str, jid: str) -> bool:
            checker.assert_unlocked("studio.is_operation_job_active")
            return orig_is_active(oid, jid)

        rt.studio.is_operation_job_active = checked_is_active

        enospc = {"active": True}
        orig_atomic = qs.atomic_write_json

        def maybe_enospc(*args, **kwargs):
            if enospc["active"]:
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_atomic(*args, **kwargs)

        # Case A: Cancel queued J1 while queue.json write fails with ENOSPC -> J1 is invalidated in memory and cannot dispatch.
        with patch.object(qs, "atomic_write_json", side_effect=maybe_enospc):
            ops.cancel(op_id, reason="user_canceled")
            with rt.studio._work:
                j1_obj = next(j for j in rt.studio._queue if j["id"] == j1)
                assert j1_obj.get("cancel_pending") is True
                with pytest.raises(RuntimeError):
                    rt.studio._start_job_locked(j1_obj)

            # Case B: Item is already marked 'canceled' in SQLite (e.g. concurrent cancel during held-GPU lookup + ENOSPC):
            # 1) Post-GPU-lookup unlocked revalidation checks ownership outside locks and marks cancel_pending on ENOSPC.
            with rt.harness_store.transaction() as db:
                db.execute("UPDATE operation_items SET state='canceled' WHERE operation_id=? AND job_id=?", (op_id, j1))
                db.execute("UPDATE operations SET state='canceled', cancel_reason='user_canceled' WHERE operation_id=?", (op_id,))
            with rt.studio._work:
                j1_obj.pop("cancel_pending", None)
            changed, had_err = job_execution._check_operation_jobs_unlocked(rt.studio, [(op_id, j1)])
            assert changed is True and had_err is True
            with rt.studio._work:
                assert j1_obj.get("cancel_pending") is True
                with pytest.raises(RuntimeError):
                    rt.studio._start_job_locked(j1_obj)

            # 2) Defense-in-depth: run_job() checks ownership unlocked before touching Colab / uploading anything.
            j1_probe = dict(j1_obj)
            j1_probe.pop("cancel_pending", None)
            with patch.object(rt.studio, "_acquire_session", side_effect=AssertionError("must not acquire/upload stale job")):
                job_execution.run_job(rt.studio, j1_probe)
            assert j1_probe["status"] == "canceled"

            # 3) Retry while J1 is still uncleaned in Studio MUST fail closed with 409 busy (stale_job_cleanup_pending).
            with pytest.raises(HarnessError) as retry_err:
                ops.retry(op_id, held_only=True)
            assert retry_err.value.code == "busy"
            assert retry_err.value.details.get("reason") == "stale_job_cleanup_pending"
            with rt.studio._lock:
                assert [j["id"] for j in rt.studio._queue] == [j1]

        # Once disk space recovers, retry reconciles J1 out of Studio queue and submits only J2.
        enospc["active"] = False
        with patch.object(rt.studio, "_start_runner_locked", return_value=False):
            retried = ops.retry(op_id, held_only=True)
        j2 = retried["items"][0]["job_id"]
        assert j2 and j2 != j1
        with rt.studio._lock:
            assert [j["id"] for j in rt.studio._queue] == [j2]
        assert checker.violations == []
