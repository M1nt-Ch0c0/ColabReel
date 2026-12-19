"""Regression tests for Backend Redesign v4.x (pure DSH, v1.4.0 bridge, 3-tier prompt, blocks, SQLite/lock hardening)."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from unittest.mock import patch

import requests
import websockets
from fastapi import FastAPI, WebSocket

from draw_studio.application import create_app
from draw_studio.generation.catalog import (
    IMAGE_SIZES,
    VIDEO_ALIGNED_FRAMES,
    VIDEO_FPS,
    VIDEO_FRAME_PRESETS,
    VIDEO_H3_PRECISIONS,
)
from draw_studio.generation.parameters import normalize_job
from draw_studio.workflows import copilot, dsh_daemon
from draw_studio.workflows.agent_tools import EditorTools
from draw_studio.workflows.harness_store import HarnessStore
from draw_studio.workflows.workbench_prompt import (
    build_context_note,
    workbench_skills_payload,
    workbench_system_prompt,
)
from tests.harness_fixture import local_runtime, stateful_model
from tests.http_fixture import serving


def _ws_url(http_url: str) -> str:
    return "ws://" + http_url.removeprefix("http://").rstrip("/") + "/api/workflows/agent/dsh/bridge"


def _ws_app(bridge: dsh_daemon.DshBridge) -> FastAPI:
    app = FastAPI()

    @app.websocket("/api/workflows/agent/dsh/bridge")
    async def _bridge(ws: WebSocket):
        await bridge.handle_websocket(ws)

    return app


def test_pure_dsh_retirement_and_extended_config_ssot(tmp_path: Path):
    secret = tmp_path / "secret.env"
    secret.write_text("password=pw\ntoken=tok\n", encoding="utf-8")
    app = create_app(root=tmp_path)
    headers = {"Authorization": "Bearer tok"}

    with patch.dict("os.environ", {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as base:
        # Legacy /api/llm* routes are completely absent.
        for path in ("/api/llm", "/api/llm/providers", "/api/llm/active"):
            res = requests.get(base + path, headers=headers, timeout=5)
            assert res.status_code == 404

        # /api/prompt rejects legacy provider_id/model and returns 409 host_disconnected when host disconnected.
        bad = requests.post(base + "/api/prompt", headers=headers, json={"text": "雨夜", "provider_id": "p1"}, timeout=5)
        assert bad.status_code == 400 and bad.json()["code"] == "invalid_argument"
        disc = requests.post(base + "/api/prompt", headers=headers, json={"text": "雨夜"}, timeout=5)
        assert disc.status_code == 409 and disc.json()["code"] == "host_disconnected"

        # /api/config exposes SSOT presets & frame alignment matching Python catalog.
        cfg = requests.get(base + "/api/config", headers=headers, timeout=5).json()
        assert cfg["image_sizes"] == IMAGE_SIZES
        assert cfg["video_h3_precisions"] == VIDEO_H3_PRECISIONS
        assert cfg["video_frame_presets"] == VIDEO_FRAME_PRESETS
        assert cfg["video_fps"] == VIDEO_FPS
        assert cfg["video_frame_alignment"]["valid_values"] == list(VIDEO_ALIGNED_FRAMES)
        assert set(cfg["video_tasks"]) == {"edit", "continue", "motion"}


def test_hello_ack_system_prompt_skills_capabilities_and_3tier_context_note(tmp_path: Path):
    prompt_text = workbench_system_prompt()
    assert "ColabReel" in prompt_text
    assert "studio_read_workflow" in prompt_text
    assert "与当区护栏" not in prompt_text
    skills = workbench_skills_payload()
    skill_names = {s["name"] for s in skills}
    assert skill_names == {"image-prompt-writing", "h3-prompt-writing"}
    assert "colabreel-workbench" not in skill_names
    assert all(isinstance(s["content"], str) and len(s["content"]) > 40 for s in skills)

    with local_runtime(tmp_path) as rt:
        # Modern v1.7.0 plugin with native_context=True receives system_prompt + on-demand skills in hello_ack.
        with stateful_model(tmp_path, runtime=rt) as (_, backend):
            ack = backend.hello_ack
            assert ack["ok"] is True
            assert ack["min_plugin_version"] == "1.7.0"
            assert ack["system_prompt"] == prompt_text
            assert {s["name"] for s in ack["skills"]} == skill_names
            st = rt.dsh.status(wait=False)
            assert st["plugin_outdated"] is False
            assert st["capabilities"].get("dynamic_system_prompt") is True
            assert st["capabilities"].get("native_context") is True
            assert rt.dsh.has_capability("native_context") is True

        # Advisory v1.6.0 plugin without native_context STILL connects cleanly.
        with stateful_model(
            tmp_path,
            runtime=rt,
            plugin_version="1.6.0",
            capabilities={"dynamic_system_prompt": True, "host_turn_stream": True, "session_sync": True},
        ) as (_, legacy_backend):
            assert legacy_backend.hello_ack["ok"] is True
            assert legacy_backend.hello_ack["min_plugin_version"] == "1.7.0"
            st16 = rt.dsh.status(wait=False)
            assert st16["connected"] is True and st16["ready"] is True
            assert st16["plugin_outdated"] is True
            assert rt.dsh.has_capability("native_context") is False

        # Compact stage snapshot (no guardrails, merges composer_patch, uses public held_gpu_sessions()).
        ed_wf = EditorTools(rt, {"topic": "港湾", "workflow": {"name": "港湾", "steps": []}}, scope="wr_" + "1" * 32, workspace="workflow")
        ed_img = EditorTools(
            rt,
            {"topic": "", "workflow": {"name": "", "steps": []}},
            scope="cr_" + "1" * 32,
            workspace="image",
            composer={"prompt": "", "width": 768, "height": 1152},
        )
        assert callable(ed_wf.held_gpu_sessions)

        note_wf = build_context_note(ed_wf, prior_workspace="workflow")
        assert len(note_wf) < 200
        assert "\n" not in note_wf
        assert "护栏1" not in note_wf and "护栏2" not in note_wf
        assert "工作区切换" not in note_wf

        note_switched = build_context_note(ed_img, prior_workspace="workflow")
        assert "提示词=空" in note_switched and "画幅=768x1152" in note_switched
        assert "工作区切换：已切至创作台" in note_switched
        assert "护栏1" not in note_switched and "护栏2" not in note_switched

        # Staged composer_patch overrides prompt/width/height in snapshot.
        ed_img.composer_patch = {"workspace": "image", "changes": {"prompt": "雨夜灯塔", "width": 1280, "height": 768}}
        note_patched = build_context_note(ed_img, prior_workspace="image")
        assert "提示词=有" in note_patched and "画幅=1280x768" in note_patched
        assert "\n" not in note_patched


def test_rich_v140_turn_stream_host_approval_pause_blocks_command_and_unlimited_proposals(tmp_path: Path):
    """Verify thinking_delta, assistant_segment, plan, host_approval (pausing TurnDeadline),
    tool summary/error, session_updated, ordered blocks, command persistence, and >2 proposals."""
    with local_runtime(tmp_path) as rt:
        rt.dsh = dsh_daemon.DshBridge(rt)
        rt.dsh.enabled = True
        token = rt.dsh.bridge_token
        run = rt.workflows.create_run({
            "topic": "雨夜",
            "workflow": {"name": "丰富事件", "steps": [{"id": "s1", "type": "llm_script"}]},
        })
        key = run["id"]
        # Seed 3 proposals for this turn to verify removal of the old [-2:] cap.
        now = int(time.time())
        prop_ids = []
        for idx in range(3):
            pid = f"pr_{idx:024x}"
            prop_ids.append(pid)
            rt.harness_store.save_proposal({
                "proposal_id": pid,
                "scope_key": key,
                "kind": "shots",
                "run_id": key,
                "step_id": "s1",
                "status": "pending",
                "model": "test",
                "target": {"field": "keyframe_prompt"},
                "before": [{"shot_id": f"sh_{idx:012x}", "n": idx + 1, "field": "keyframe_prompt", "text": "old"}],
                "after": [{"shot_id": f"sh_{idx:012x}", "n": idx + 1, "field": "keyframe_prompt", "text": f"new-{idx}"}],
                "references_used": [],
                "readset": [],
                "writeset": [],
                "created_at": now,
                "expires_at": now + 3600,
                "undo_id": None,
            })

        editor = EditorTools(
            rt,
            {"topic": run["topic"], "workflow": run["workflow"]},
            run_id=key,
            scope=key,
            workspace="workflow",
        )
        with editor.lock:
            editor.proposal_ids.extend(prop_ids)

        approval_observed: list[dict | None] = []
        approval_gate = threading.Event()
        release_approval = threading.Event()

        with serving(_ws_app(rt.dsh)) as base:
            ws_uri = _ws_url(base)

            async def fake_host():
                async with websockets.connect(ws_uri) as ws:
                    await ws.send(json.dumps({
                        "type": "hello",
                        "token": token,
                        "pid": 7777,
                        "host_profile": "web",
                        "plugin_version": "1.5.0",
                        "capabilities": {"dynamic_system_prompt": True, "thinking_stream": True, "host_approval": True},
                        "status": {
                            "ready": True,
                            "routable": True,
                            "default_model": {"provider": "openai", "model": "test"},
                            "routable_providers": ["openai"],
                        },
                    }))
                    ack = json.loads(await ws.recv())
                    assert ack["ok"] is True
                    req = json.loads(await ws.recv())
                    assert req["op"] == "turn"
                    rid = req["req_id"]

                    async def emit(ev: dict):
                        await ws.send(json.dumps({"type": "stream", "req_id": rid, "event": ev}))

                    await emit({"type": "session", "state": "new", "process_id": 7777, "model": "test"})
                    await emit({"type": "thinking_delta", "block_id": "th-1", "text": "先分析"})
                    await emit({"type": "thinking_delta", "block_id": "th-1", "text": "需求"})
                    await emit({"type": "plan", "items": [{"id": "p1", "content": "读取工作流", "status": "in_progress"}]})
                    await emit({"type": "assistant_segment", "block_id": "seg-1", "text": "我先检查一下外部工具。"})
                    await emit({"type": "tool_call", "name": "host_shell", "call_id": "c1", "args": {"cmd": "ls"}})
                    await emit({"type": "host_approval", "state": "waiting", "kind": "command", "summary": "允许执行 ls"})
                    approval_gate.set()
                    # Hold longer than idle timeout (0.3s) to prove host_approval pauses TurnDeadline!
                    await asyncio.to_thread(release_approval.wait, 5.0)
                    await emit({"type": "host_approval", "state": "resolved", "kind": "command", "summary": "已批准"})
                    await emit({"type": "tool_result", "name": "host_shell", "call_id": "c1", "ok": True, "summary": "找到 3 个文件"})
                    await emit({"type": "plan", "items": [{"id": "p1", "content": "读取工作流", "status": "completed"}]})
                    await emit({"type": "text_delta", "block_id": "final-1", "text": "全部处理完成。"})
                    await emit({"type": "done", "message": "全部处理完成。"})
                    await ws.send(json.dumps({"type": "response", "req_id": rid, "ok": True}))
                    await asyncio.sleep(0.05)

            async def run_all():
                host_task = asyncio.create_task(fake_host())
                for _ in range(200):
                    if rt.dsh.connected:
                        break
                    await asyncio.sleep(0.01)
                assert rt.dsh.connected

                # Patch TURN_IDLE_SECONDS short (0.3s) so any unpaused wait would time out.
                events = []
                cmd = {"name": "h3-prompt-writing", "args": "雨夜", "source": "skill:colabreel"}

                async def watch_approval():
                    await asyncio.to_thread(approval_gate.wait, 5.0)
                    await asyncio.sleep(0.45)  # exceeds 0.3s idle limit!
                    approval_observed.append(rt.dsh.status(wait=False).get("host_approval"))
                    release_approval.set()

                watcher = asyncio.create_task(watch_approval())
                with patch.object(dsh_daemon, "TURN_IDLE_SECONDS", 0.3):
                    async for ev in copilot.turn_events(
                        editor, "帮我整理", None, conversation_key=key, turn_id="a" * 32, command=cmd,
                    ):
                        events.append(ev)
                await watcher
                await host_task
                return events

            events = asyncio.run(run_all())

        # Host approval was exposed in dsh.status() while waiting and cleared afterwards.
        assert approval_observed and approval_observed[0] is not None
        assert approval_observed[0]["state"] == "waiting"
        assert approval_observed[0]["kind"] == "command"
        assert rt.dsh.status(wait=False).get("host_approval") is None

        # Wire events: session_updated separated from session, done carries all 3 proposals and ordered blocks.
        assert any(e["type"] == "session_updated" and e["key"] == key for e in events)
        assert not any(e["type"] == "session" and "key" in e for e in events)
        done = events[-1]
        assert done["type"] == "done" and done["message"] == "全部处理完成。"
        assert [p["proposal_id"] for p in done["proposals"]] == prop_ids  # all 3 preserved, no [-2:] cap!
        block_types = [b["type"] for b in done["blocks"]]
        assert block_types == ["thinking", "plan", "text", "tool", "host_approval", "plan", "text"]
        assert done["blocks"][0]["text"] == "先分析需求"
        assert done["blocks"][3]["summary"] == "找到 3 个文件"
        assert done["blocks"][4]["state"] == "resolved"

        # Persisted exchange in recent.json preserves command, workspace, blocks, and all 3 proposal_ids.
        saved = copilot.recent_exchanges(tmp_path, key)
        assert len(saved) == 1
        assert saved[0]["command"] == {"name": "h3-prompt-writing", "args": "雨夜", "source": "skill:colabreel"}
        assert saved[0]["workspace"] == "workflow"
        assert saved[0]["proposal_ids"] == prop_ids
        assert [b["type"] for b in saved[0]["blocks"]] == block_types


def test_pending_question_recovery_and_error_path_composer_patch_preservation(tmp_path: Path):
    from draw_studio.workflows.composer_sessions import sync_composer

    secret = tmp_path / "secret.env"
    secret.write_text("password=pw\ntoken=tok\n", encoding="utf-8")
    app = create_app(root=tmp_path)
    headers = {"Authorization": "Bearer tok"}

    with patch.dict("os.environ", {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as base:
        rt = app.state.runtime
        from draw_studio.workflows.composer_sessions import composer_stage_key
        scope = "cr_" + "b" * 32
        client_id = "c" * 32
        rev = "1" * 32
        sync_composer(rt.harness_store, composer_stage_key("image"), client_id, rev, "image", {"mode": "image", "revision": rev, "prompt": "old"}, claim=True)

        # 1. Error-path composer_patch preservation: tool commits composer_patch, then turn fails with TimeoutError.
        ed = EditorTools(
            rt,
            {"topic": "", "workflow": {"name": "", "steps": []}},
            scope=scope,
            workspace="image",
            composer={"mode": "image", "revision": rev, "prompt": "old"},
        )
        ed.composer_client = client_id

        def fail_after_composer_edit(editor, *_args, **_kwargs):
            with editor.lock:
                editor.composer_patch = {
                    "workspace": "image",
                    "base_revision": rev,
                    "changes": {"prompt": "preserved after timeout"},
                }
            raise TimeoutError("simulated timeout")

        with patch.object(type(rt.dsh), "connected", new=property(lambda self: True)), \
             patch.object(rt.dsh, "status", return_value={"routable": True, "default_model": {"provider": "openai", "model": "test"}}), \
             patch.object(rt.dsh, "run_turn", side_effect=fail_after_composer_edit):
            async def collect():
                out = []
                async for ev in copilot.turn_events(ed, "改一下创作台", None, conversation_key=scope, turn_id="d" * 32):
                    out.append(ev)
                return out

            events = asyncio.run(collect())
        err = events[-1]
        assert err["type"] == "error" and err["code"] == "turn_timeout"
        assert err["composer_patch"]["changes"]["prompt"] == "preserved after timeout"
        assert err.get("composer_patch_revision")

        # 2. Pending question recovery on GET /timeline during active question wait.
        with stateful_model(tmp_path, runtime=rt, url=base) as (_, backend):
            run = rt.workflows.create_run({
                "topic": "提问测试",
                "workflow": {"name": "Q", "steps": [{"id": "s1", "type": "llm_script"}]},
            })
            key = run["id"]
            resp = requests.post(
                f"{base}/api/workflows/agent/turn",
                headers=headers,
                json={
                    "message": "ASK_QUESTION",
                    "workflow": run["workflow"],
                    "run_id": key,
                    "topic": run["topic"],
                    "turn_id": "e" * 32,
                },
                timeout=5,
            )
            assert resp.status_code == 202
            assert resp.json()["turn_id"] == "e" * 32
            try:
                # Poll timeline until pending_question appears (simulating page reload / second tab).
                pq = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    tl = requests.get(f"{base}/api/workflows/agent/conversations/{key}/timeline", headers=headers, timeout=5).json()
                    if tl.get("pending_question"):
                        pq = tl["pending_question"]
                        break
                    time.sleep(0.02)
                assert pq is not None
                assert pq["turn_id"] == "e" * 32
                assert pq["request_id"]
                assert len(pq["questions"]) >= 1

                # Answer via API and verify pending_question clears.
                ans = requests.post(
                    f"{base}/api/workflows/agent/conversations/{key}/answer",
                    headers=headers,
                    json={
                        "turn_id": pq["turn_id"],
                        "request_id": pq["request_id"],
                        "answers": [{"id": "style", "selected": ["写实"]}],
                    },
                    timeout=5,
                )
                assert ans.status_code == 200
                deadline = time.monotonic() + 5.0
                while rt.harness_sessions.is_turn_active(key) and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not rt.harness_sessions.is_turn_active(key)
                tl_after = requests.get(f"{base}/api/workflows/agent/conversations/{key}/timeline", headers=headers, timeout=5).json()
                assert tl_after.get("pending_question") is None
                assert tl_after["exchanges"][-1]["state"] == "done"
            finally:
                backend.release.set()


def test_copilot_blocks_cancelled_question_and_terminal_sse_after_clear_turn(tmp_path: Path):
    """Unanswered question blocks carry outcome='cancelled' on NDJSON/SSE result['blocks'],
    and terminal SSE 'exchange' is published strictly AFTER clear_turn(lease)."""
    with local_runtime(tmp_path) as rt:
        run = rt.workflows.create_run({
            "topic": "收尾时序",
            "workflow": {"name": "收尾时序", "steps": [{"id": "s1", "type": "llm_script"}]},
        })
        key = run["id"]
        ed = EditorTools(rt, {"topic": run["topic"], "workflow": run["workflow"]}, run_id=key, scope=key, workspace="workflow")

        def emit_question_then_fail(editor, session_id, turn_id, prompt, prior, emit, cancel, **kwargs):
            emit({
                "type": "question",
                "request_id": "req-q-1",
                "questions": [{"id": "q1", "question": "选哪种光线？", "options": [{"label": "黄昏"}]}],
            })
            raise RuntimeError("boom after question")

        observed_active_on_terminal_sse: list[bool] = []
        terminal_sse_result: list[dict] = []

        async def scenario():
            stream = rt.events.stream(since=rt.events.seq, topics=frozenset({"exchange"}))
            # Consume initial ready frame so subscriber is registered before the turn starts.
            await asyncio.wait_for(stream.__anext__(), timeout=2.0)

            async def watch_sse():
                async for frame in stream:
                    data_line = next((ln[5:].strip() for ln in frame.splitlines() if ln.startswith("data:")), "")
                    if not data_line:
                        continue
                    payload = json.loads(data_line)
                    body = payload.get("data") or {}
                    if body.get("phase") in ("done", "error", "stopped"):
                        observed_active_on_terminal_sse.append(rt.harness_sessions.is_turn_active(key))
                        terminal_sse_result.append(body.get("result") or {})
                        break

            watcher = asyncio.create_task(watch_sse())
            events: list[dict] = []
            with patch.object(type(rt.dsh), "connected", new=property(lambda self: True)), \
                 patch.object(rt.dsh, "status", return_value={"routable": True, "default_model": {"provider": "openai", "model": "test"}}), \
                 patch.object(rt.dsh, "run_turn", side_effect=emit_question_then_fail):
                async for ev in copilot.turn_events(ed, "测试提问中断", None, conversation_key=key, turn_id="f" * 32):
                    events.append(ev)
            await asyncio.wait_for(watcher, timeout=3.0)
            await stream.aclose()
            return events

        events = asyncio.run(scenario())
        err = events[-1]
        assert err["type"] == "error"
        q_blocks_ndjson = [b for b in (err.get("blocks") or []) if b.get("type") == "question"]
        assert len(q_blocks_ndjson) == 1 and q_blocks_ndjson[0]["outcome"] == "cancelled"

        # Terminal SSE was published ONLY after clear_turn(lease), and carries the same cancelled outcome.
        assert observed_active_on_terminal_sse == [False]
        q_blocks_sse = [b for b in (terminal_sse_result[0].get("blocks") or []) if b.get("type") == "question"]
        assert len(q_blocks_sse) == 1 and q_blocks_sse[0]["outcome"] == "cancelled"
        assert rt.harness_sessions.pending_question(key) is None


def test_harness_store_inputs_pruned_migration_and_batch_list_operations(tmp_path: Path):
    # 1. Genuine legacy DB migration: create pre-upgrade operations table WITHOUT inputs_pruned column.
    legacy_root = tmp_path / "legacy"
    priv = legacy_root / "private" / "workflow-harness"
    priv.mkdir(parents=True, exist_ok=True)
    legacy_db = priv / "state.sqlite3"
    with sqlite3.connect(legacy_db) as raw:
        raw.execute(
            """CREATE TABLE operations (
                operation_id TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                tool TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                spec_hash TEXT NOT NULL,
                state TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                frozen_refs_json TEXT NOT NULL,
                executor_ids_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )"""
        )
        raw.execute(
            """INSERT INTO operations VALUES (
                'op_000000000000000000000001', 'cr_11111111111111111111111111111111',
                'studio_generation', 'k0', 'h0', 'done', '{}', '{}', '[]', '{}', 100, 100
            )"""
        )
    migrated = HarnessStore(legacy_root)
    try:
        with migrated.transaction() as db:
            cols = {r[1] for r in db.execute("PRAGMA table_info(operations)")}
            assert {"cancel_reason", "retry_once", "inputs_pruned"}.issubset(cols)
            idxs = {r[1] for r in db.execute("PRAGMA index_list(operations)")}
            assert "operations_inputs_pruned" in idxs
            plan_rows = db.execute(
                """EXPLAIN QUERY PLAN
                   SELECT o.operation_id, o.frozen_refs_json FROM operations o
                   WHERE o.inputs_pruned = 0
                     AND (o.state = 'done' OR (o.state IN ('failed', 'canceled', 'partial') AND o.updated_at < 500))
                   ORDER BY o.updated_at ASC LIMIT 500"""
            ).fetchall()
            plan_text = " ".join(str(r[-1]) for r in plan_rows)
            assert "operations_inputs_pruned" in plan_text, plan_text

        # 2. >500 already-pruned done operations MUST NOT starve cleaning an older (>7d) failed op's binary.
        now = 1_800_000_000
        old_8d = now - 8 * 86400
        digest_frozen = json.dumps({
            "count": 1, "last": False, "video": False, "references": [],
            "digests": {"images": [{"id": "001", "sha256": "abc"}], "last": None, "video": None},
        })
        with migrated.transaction() as db:
            for i in range(505):
                oid = f"op_done_{i:018d}"
                db.execute(
                    """INSERT INTO operations (operation_id, scope_key, tool, idempotency_key, spec_hash, state,
                       spec_json, frozen_refs_json, executor_ids_json, result_json, created_at, updated_at, inputs_pruned)
                       VALUES (?, 'cr_1', 'studio_generation', ?, 'h', 'done', '{}', ?, '[]', '{}', ?, ?, 1)""",
                    (oid, oid, digest_frozen, old_8d - i, old_8d - i),
                )
            failed_oid = "op_" + "e" * 24
            db.execute(
                """INSERT INTO operations (operation_id, scope_key, tool, idempotency_key, spec_hash, state,
                   spec_json, frozen_refs_json, executor_ids_json, result_json, created_at, updated_at, inputs_pruned)
                   VALUES (?, 'cr_1', 'studio_generation', ?, 'h', 'failed', '{}', ?, '[]', '{}', ?, ?, 0)""",
                (failed_oid, failed_oid, digest_frozen, old_8d, old_8d),
            )
            db.execute(
                """INSERT INTO operation_items (operation_id, item_key, seq, frozen_input_json, state, updated_at)
                   VALUES (?, ?, 1, '{}', 'failed', ?)""",
                (failed_oid, f"{failed_oid}:0", old_8d),
            )
        fdir = migrated.inputs_dir / failed_oid
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "image0.bin").write_bytes(b"heavy")
        stats = migrated.prune_expired(prune_history=False, now=now)
        assert stats["cleaned_binary_ops"] == 1
        assert not (fdir / "image0.bin").exists()
    finally:
        migrated.close()

    # 3. Batch Operations.list avoids N+1 on terminal ops AND reconciles mixed awaiting_approval + running ops.
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir(parents=True, exist_ok=True)
    with local_runtime(rt_dir) as rt:
        scope = "cr_" + "f" * 32
        op1 = rt.operations.create(scope, "k1", normalize_job({"mode": "image", "prompt": "a", "count": 1, "seed": 1}))
        op2 = rt.operations.create(scope, "k2", normalize_job({"mode": "image", "prompt": "b", "count": 2, "seed": 2}))

        with patch.object(rt.operations, "_reconcile_operation", side_effect=AssertionError("should not reconcile terminal ops")):
            listed = rt.operations.list(scope)
        assert len(listed) == 2
        by_id = {r["operation_id"]: r for r in listed}
        assert len(by_id[op1["operation_id"]]["items"]) == 1
        assert len(by_id[op2["operation_id"]]["items"]) == 2

        # Mixed operation: op2 aggregate state is 'awaiting_approval', but item 2 is 'running' -> MUST reconcile!
        with rt.harness_store.transaction() as db:
            db.execute(
                "UPDATE operation_items SET state='running', job_id='job_ghost' WHERE operation_id=? AND seq=2",
                (op2["operation_id"],),
            )
        reconciled_ids: list[str] = []
        orig_reconcile = rt.operations._reconcile_operation

        def spy_reconcile(oid, **kwargs):
            reconciled_ids.append(oid)
            return orig_reconcile(oid, **kwargs)

        with patch.object(rt.operations, "_reconcile_operation", side_effect=spy_reconcile):
            rt.operations.list(scope)
        assert op2["operation_id"] in reconciled_ids
        assert op1["operation_id"] not in reconciled_ids

        # Also verify filtered list(status='awaiting_approval') pre-reconciles mixed op.
        with rt.harness_store.transaction() as db:
            db.execute("UPDATE operations SET state='awaiting_approval' WHERE operation_id=?", (op2["operation_id"],))
            db.execute(
                "UPDATE operation_items SET state='running', job_id='job_ghost2' WHERE operation_id=? AND seq=2",
                (op2["operation_id"],),
            )
        reconciled_ids.clear()
        with patch.object(rt.operations, "_reconcile_operation", side_effect=spy_reconcile):
            rt.operations.list(scope, status="awaiting_approval")
        assert op2["operation_id"] in reconciled_ids

        # Mark done + cleanup binaries flips inputs_pruned from 0 -> 1.
        with rt.harness_store.transaction() as db:
            db.execute("UPDATE operations SET state='done' WHERE operation_id=?", (op1["operation_id"],))
            before = db.execute("SELECT inputs_pruned FROM operations WHERE operation_id=?", (op1["operation_id"],)).fetchone()[0]
        assert before == 0
        rt.operations._cleanup_frozen_binaries(op1["operation_id"])
        with rt.harness_store.transaction() as db:
            after = db.execute("SELECT inputs_pruned FROM operations WHERE operation_id=?", (op1["operation_id"],)).fetchone()[0]
        assert after == 1

