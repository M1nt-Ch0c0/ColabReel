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
    legacy_workbench_skill,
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
    skills = workbench_skills_payload()
    skill_names = {s["name"] for s in skills}
    assert {"image-prompt-writing", "h3-prompt-writing"}.issubset(skill_names)
    assert all(isinstance(s["content"], str) and len(s["content"]) > 40 for s in skills)

    with local_runtime(tmp_path) as rt:
        # Modern v1.4.0 plugin with dynamic_system_prompt=True receives system_prompt + skills in hello_ack.
        with stateful_model(tmp_path, runtime=rt) as (_, backend):
            ack = backend.hello_ack
            assert ack["ok"] is True
            assert ack["min_plugin_version"] == "1.4.0"
            assert ack["system_prompt"] == prompt_text
            assert {s["name"] for s in ack["skills"]} == skill_names
            st = rt.dsh.status(wait=False)
            assert st["plugin_outdated"] is False
            assert st["capabilities"].get("dynamic_system_prompt") is True
            assert rt.dsh.has_capability("dynamic_system_prompt") is True

        # Compact dynamic context_note vs legacy fallback context_note.
        ed_wf = EditorTools(rt, {"topic": "港湾", "workflow": {"name": "港湾", "steps": []}}, scope="wr_" + "1" * 32, workspace="workflow")
        ed_img = EditorTools(rt, {"topic": "", "workflow": {"name": "", "steps": []}}, scope="cr_" + "1" * 32, workspace="image")

        note_dyn = build_context_note(ed_wf, prior_workspace="workflow", dynamic_system_prompt=True)
        assert len(note_dyn) < 400
        assert legacy_workbench_skill(True) not in note_dyn
        assert "工作区已从" not in note_dyn

        note_switched = build_context_note(ed_img, prior_workspace="workflow", dynamic_system_prompt=True)
        assert "工作区切换：已切至创作台" in note_switched
        assert legacy_workbench_skill(False) not in note_switched

        note_legacy = build_context_note(ed_wf, prior_workspace="workflow", dynamic_system_prompt=False)
        assert legacy_workbench_skill(True) in note_legacy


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
                        "plugin_version": "1.4.0",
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
        scope = "cr_" + "b" * 32
        client_id = "c" * 32
        rev = "1" * 32
        sync_composer(rt.harness_store, scope, client_id, rev, "image", {"mode": "image", "revision": rev, "prompt": "old"}, claim=True)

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
            turn_done = threading.Event()

            def run_question_turn():
                try:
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
                        stream=True,
                        timeout=(5, 10),
                    )
                    for _ in resp.iter_lines():
                        pass
                finally:
                    turn_done.set()

            t = threading.Thread(target=run_question_turn, daemon=True)
            t.start()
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
                assert turn_done.wait(5.0)
                tl_after = requests.get(f"{base}/api/workflows/agent/conversations/{key}/timeline", headers=headers, timeout=5).json()
                assert tl_after.get("pending_question") is None
            finally:
                backend.release.set()
                t.join(timeout=5.0)


def test_harness_store_inputs_pruned_migration_and_batch_list_operations(tmp_path: Path):
    # Verify inputs_pruned column exists on operations table.
    store = HarnessStore(tmp_path)
    db_path = store.path
    store.close()
    with sqlite3.connect(db_path) as raw:
        cols = [r[1] for r in raw.execute("PRAGMA table_info(operations)")]
        assert "inputs_pruned" in cols

    with local_runtime(tmp_path) as rt:
        scope = "cr_" + "f" * 32
        op1 = rt.operations.create(scope, "k1", normalize_job({"mode": "image", "prompt": "a", "count": 1, "seed": 1}))
        op2 = rt.operations.create(scope, "k2", normalize_job({"mode": "image", "prompt": "b", "count": 2, "seed": 2}))

        # Batch Operations.list fetches terminal/awaiting ops cleanly without N+1 reconcile calls.
        with patch.object(rt.operations, "_reconcile_operation", side_effect=AssertionError("should not reconcile terminal ops")):
            listed = rt.operations.list(scope)
        assert len(listed) == 2
        by_id = {r["operation_id"]: r for r in listed}
        assert len(by_id[op1["operation_id"]]["items"]) == 1
        assert len(by_id[op2["operation_id"]]["items"]) == 2

        # Mark done + cleanup binaries flips inputs_pruned from 0 -> 1.
        with rt.harness_store.transaction() as db:
            db.execute("UPDATE operations SET state='done' WHERE operation_id=?", (op1["operation_id"],))
            before = db.execute("SELECT inputs_pruned FROM operations WHERE operation_id=?", (op1["operation_id"],)).fetchone()[0]
        assert before == 0
        rt.operations._cleanup_frozen_binaries(op1["operation_id"])
        with rt.harness_store.transaction() as db:
            after = db.execute("SELECT inputs_pruned FROM operations WHERE operation_id=?", (op1["operation_id"],)).fetchone()[0]
        assert after == 1
