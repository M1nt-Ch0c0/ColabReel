"""Tests for native DSH session fork, dsh_session_id mapping, and post-turn workflow handoff."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from draw_studio.application import create_app
from draw_studio.workflows import copilot, dsh_daemon
from draw_studio.workflows.agent_tools import EditorTools
from draw_studio.workflows.chat_images import ChatImageRef, image_folder
from draw_studio.workflows.harness_store import HarnessStore
from tests.harness_fixture import local_runtime, stateful_model
from tests.test_harness_tools import step


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (32, 128, 224)).save(buf, format="PNG")
    return buf.getvalue()


class SessionForkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_existing_run_create_draft_forks_dsh_session_and_routes_lifecycle(self):
        with local_runtime(self.root) as runtime, stateful_model(self.root, runtime=runtime):
            old_run = runtime.workflows.create_run({
                "workflow": {"name": "午后海边灯塔", "steps": [step("s1", "llm_script")]},
                "topic": "海边灯塔与纸飞机",
            })
            old_rid = old_run["id"]
            new_req_id = "f" * 32
            new_rid = "wr_" + new_req_id

            events_order: list[tuple[str, str]] = []
            orig_run_turn = runtime.dsh.run_turn
            orig_stop_turn = runtime.dsh.stop_turn
            orig_forget = runtime.dsh.forget
            answered_calls: list[tuple[str, str, str]] = []
            stopped_sessions: list[str] = []
            forgotten_sessions: list[str] = []

            def spy_run_turn(ed, session_id, *args, **kwargs):
                events_order.append(("run_turn_start", session_id))
                out = orig_run_turn(ed, session_id, *args, **kwargs)
                events_order.append(("run_turn_end", session_id))
                return out

            def spy_fork(session_id, *, at_seq=None):
                events_order.append(("fork", session_id))
                return "session-fork-space-001"

            def spy_stop(session_id):
                stopped_sessions.append(session_id)
                return orig_stop_turn(session_id)

            def spy_answer(session_id, turn_id, request_id, answers):
                answered_calls.append((session_id, turn_id, request_id))
                return {"accepted": True}

            def spy_forget(session_id):
                forgotten_sessions.append(session_id)
                return orig_forget(session_id)

            png = _tiny_png()
            img_ref = ChatImageRef(name="ref.png", id=hashlib.sha256(png).hexdigest(), size=len(png))

            with (
                patch.object(runtime.dsh, "run_turn", side_effect=spy_run_turn),
                patch.object(runtime.dsh, "fork_session", side_effect=spy_fork),
                patch.object(runtime.dsh, "stop_turn", side_effect=spy_stop),
                patch.object(runtime.dsh, "answer_question", side_effect=spy_answer),
                patch.object(runtime.dsh, "forget", side_effect=spy_forget),
            ):
                ed = EditorTools(
                    runtime,
                    {"topic": old_run["topic"], "workflow": old_run["workflow"]},
                    run_id=old_rid,
                    scope=old_rid,
                    workspace="workflow",
                )
                msg = "USE_CREATIVE_TOOL " + json.dumps(["studio_create_draft", {
                    "request_id": new_req_id,
                    "topic": "太空大战：跃迁突袭",
                }])

                async def run_first():
                    return [ev async for ev in copilot.turn_events(
                        ed, msg, None, old_rid, images=[(img_ref, png)],
                    )]

                first_events = asyncio.run(run_first())
                done = first_events[-1]
                self.assertEqual(done["type"], "done", done)
                self.assertEqual(done["created_run_id"], new_rid)
                self.assertEqual(done["open_run_id"], new_rid)

                # Native fork ran strictly AFTER run_turn finished (turn-closed).
                self.assertEqual(
                    events_order,
                    [("run_turn_start", old_rid), ("run_turn_end", old_rid), ("fork", old_rid)],
                )

                # Source run keeps its own session and history untouched.
                old_sessions = runtime.harness_store.list_sessions(scope=old_rid)
                self.assertEqual(len(old_sessions), 1)
                self.assertEqual(old_sessions[0]["key"], old_rid)
                self.assertEqual(runtime.harness_store.resolve_dsh_session_id(old_rid), old_rid)

                # Newly created run immediately has an active forked session with persisted history & copied image.
                new_sessions = runtime.harness_store.list_sessions(scope=new_rid)
                self.assertEqual(len(new_sessions), 1)
                forked_sess = new_sessions[0]
                self.assertEqual(forked_sess["scope"], new_rid)
                self.assertEqual(forked_sess["run_id"], new_rid)
                self.assertTrue(forked_sess["active"])
                self.assertEqual(forked_sess["message_count"], 1)
                self.assertEqual(
                    runtime.harness_store.resolve_dsh_session_id(forked_sess["key"]),
                    "session-fork-space-001",
                )
                copied_rows = copilot.recent_exchanges(self.root, forked_sess["key"])
                self.assertEqual(len(copied_rows), 1)
                self.assertEqual(copied_rows[0]["created_run_id"], new_rid)
                self.assertNotIn("editor", copied_rows[0])
                self.assertNotIn("run_request", copied_rows[0])
                self.assertTrue((image_folder(self.root, forked_sess["key"]) / img_ref.id).is_file())

                # Follow-up turn on the new run uses the forked DSH session ID.
                new_run = runtime.workflows.get_run(new_rid)
                ed2 = EditorTools(
                    runtime,
                    {"topic": new_run["topic"], "workflow": new_run["workflow"]},
                    run_id=new_rid,
                    scope=forked_sess["key"],
                    workspace="workflow",
                )

                async def run_followup():
                    return [ev async for ev in copilot.turn_events(
                        ed2, "把第 5 镜改成慢动作", None, forked_sess["key"], session_scope=new_rid,
                    )]

                followup_events = asyncio.run(run_followup())
                self.assertEqual(followup_events[-1]["type"], "done", followup_events[-1])
                self.assertEqual(events_order[-2], ("run_turn_start", "session-fork-space-001"))
                self.assertEqual(events_order[-1], ("run_turn_end", "session-fork-space-001"))

                # HTTP endpoints route timeline, image, stop, answer, and delete_run to the forked DSH session ID.
                app = create_app(services=runtime)
                auth = {"Authorization": "Bearer fixture-token"}
                with TestClient(app, headers=auth) as client:
                    tl = client.get(f"/api/workflows/agent/conversations/{forked_sess['key']}/timeline")
                    self.assertEqual(tl.status_code, 200)
                    self.assertEqual(len(tl.json()["exchanges"]), 2)

                    img_resp = client.get(f"/api/workflows/agent/conversations/{forked_sess['key']}/images/{img_ref.id}")
                    self.assertEqual(img_resp.status_code, 200)
                    self.assertEqual(img_resp.content, png)

                    turn_ans_id = "a" * 32
                    ans = client.post(
                        f"/api/workflows/agent/conversations/{forked_sess['key']}/answer",
                        json={"turn_id": turn_ans_id, "request_id": "q1", "answers": [{"id": "a", "selected": ["ok"]}]},
                    )
                    self.assertEqual(ans.status_code, 200, ans.text)
                    self.assertEqual(answered_calls, [("session-fork-space-001", turn_ans_id, "q1")])

                    # Register a fake active turn so /stop forwards to dsh.stop_turn with the mapped DSH ID.
                    turn_stop_id = "b" * 32
                    lease = runtime.harness_sessions.register_turn(
                        forked_sess["key"], turn_stop_id, threading.Event(), scope=new_rid,
                    )
                    try:
                        stp = client.post(
                            f"/api/workflows/agent/conversations/{forked_sess['key']}/stop",
                            json={"turn_id": turn_stop_id},
                        )
                        self.assertEqual(stp.status_code, 200, stp.text)
                        self.assertTrue(stp.json()["stopped"])
                        self.assertEqual(stopped_sessions, ["session-fork-space-001"])
                    finally:
                        runtime.harness_sessions.clear_turn(lease)

                    # Deleting the new run forgets the forked DSH session ID without touching the old run.
                    deleted = client.delete(f"/api/workflows/runs/{new_rid}")
                    self.assertEqual(deleted.status_code, 200)
                    self.assertIn("session-fork-space-001", forgotten_sessions)
                    self.assertNotIn(old_rid, forgotten_sessions)
                    self.assertEqual(len(copilot.recent_exchanges(self.root, old_rid)), 1)

                    # Deleting a single forked conversation forgets its mapped DSH session ID.
                    extra = runtime.harness_store.create_session(
                        scope=old_rid, workspace="workflow", run_id=old_rid,
                        title="extra forked", dsh_session_id="session-fork-extra-002",
                    )
                    del_conv = client.delete(f"/api/workflows/agent/conversations/{extra['key']}")
                    self.assertEqual(del_conv.status_code, 200)
                    self.assertIn("session-fork-extra-002", forgotten_sessions)

    def test_existing_run_create_draft_falls_back_gracefully_when_host_fork_unsupported(self):
        with local_runtime(self.root) as runtime, stateful_model(self.root, runtime=runtime):
            old_run = runtime.workflows.create_run({
                "workflow": {"name": "旧工作流", "steps": [step("s1", "llm_script")]},
                "topic": "旧主题",
            })
            old_rid = old_run["id"]
            new_req_id = "e" * 32
            new_rid = "wr_" + new_req_id

            with patch.object(runtime.dsh, "fork_session", return_value=None):
                ed = EditorTools(
                    runtime,
                    {"topic": old_run["topic"], "workflow": old_run["workflow"]},
                    run_id=old_rid,
                    scope=old_rid,
                    workspace="workflow",
                )
                msg = "USE_CREATIVE_TOOL " + json.dumps(["studio_create_draft", {
                    "request_id": new_req_id,
                    "topic": "降级复制主题",
                }])

                async def run_turn():
                    return [ev async for ev in copilot.turn_events(ed, msg, None, old_rid)]

                events = asyncio.run(run_turn())
                self.assertEqual(events[-1]["type"], "done")

            new_sessions = runtime.harness_store.list_sessions(scope=new_rid)
            self.assertEqual(len(new_sessions), 1)
            key = new_sessions[0]["key"]
            self.assertEqual(runtime.harness_store.resolve_dsh_session_id(key), key)
            copied = copilot.recent_exchanges(self.root, key)
            self.assertEqual(len(copied), 1)
            self.assertEqual(copied[0]["created_run_id"], new_rid)

    def test_unsaved_draft_promotion_does_not_fork_duplicate_session(self):
        with local_runtime(self.root) as runtime, stateful_model(self.root, runtime=runtime):
            draft_key = "wr_" + "1" * 32
            new_req_id = "2" * 32
            new_rid = "wr_" + new_req_id
            fork_calls: list[str] = []

            with patch.object(runtime.dsh, "fork_session", side_effect=lambda sid, **kw: fork_calls.append(sid) or "unused"):
                ed = EditorTools(
                    runtime,
                    {"topic": "", "workflow": {"name": "未命名工作流", "steps": [step("s1", "llm_script")]}},
                    run_id=None,
                    scope=draft_key,
                    workspace="workflow",
                )
                msg = "USE_CREATIVE_TOOL " + json.dumps(["studio_create_draft", {
                    "request_id": new_req_id,
                    "topic": "太空大战草稿",
                }])

                async def run_turn():
                    return [ev async for ev in copilot.turn_events(ed, msg, None, draft_key)]

                events = asyncio.run(run_turn())
                self.assertEqual(events[-1]["type"], "done", events[-1])

            # Draft promotion already migrated scope to new_rid -> zero duplicate sessions and zero fork RPC.
            self.assertEqual(fork_calls, [])
            self.assertEqual(runtime.harness_store.list_sessions(scope=draft_key), [])
            bound_sessions = runtime.harness_store.list_sessions(scope=new_rid)
            self.assertEqual(len(bound_sessions), 1)
            self.assertEqual(bound_sessions[0]["key"], draft_key)
            self.assertEqual(bound_sessions[0]["run_id"], new_rid)
            self.assertTrue(bound_sessions[0]["active"])
            self.assertEqual(len(copilot.recent_exchanges(self.root, draft_key)), 1)

    def test_uncommitted_fork_is_forgotten_when_target_run_vanishes(self):
        with local_runtime(self.root) as runtime:
            old_run = runtime.workflows.create_run({
                "workflow": {"name": "旧工作流", "steps": [step("s1", "llm_script")]},
                "topic": "旧主题",
            })
            old_rid = old_run["id"]
            new_run = runtime.workflows.create_run({
                "workflow": {"name": "待删工作流", "steps": [step("s1", "llm_script")]},
                "topic": "待删",
            })
            new_rid = new_run["id"]
            copilot._remember(self.root, old_rid, {
                "id": "ex1", "user": "hi", "answer": "done", "tools": [], "state": "done",
            })
            forgotten: list[str] = []

            def fork_and_delete(session_id, *, at_seq=None):
                runtime.workflows.delete_run(new_rid)
                return "session-orphan-fork-999"

            with (
                patch.object(runtime.dsh, "fork_session", side_effect=fork_and_delete),
                patch.object(runtime.dsh, "forget", side_effect=lambda sid: forgotten.append(sid)),
            ):
                res = copilot._fork_session_to_created_run(
                    runtime,
                    source_key=old_rid,
                    source_dsh_session_id=old_rid,
                    created_run_id=new_rid,
                    prompt_title="test",
                    preview_text="done",
                )

            self.assertIsNone(res)
            self.assertEqual(forgotten, ["session-orphan-fork-999"])
            self.assertEqual(runtime.harness_store.list_sessions(scope=new_rid), [])

    def test_dsh_bridge_fork_session_handles_success_rejection_and_event_loop_guard(self):
        with local_runtime(self.root) as runtime:
            bridge = dsh_daemon.DshBridge(runtime)
            self.addCleanup(bridge.shutdown)

            self.assertIsNone(bridge.fork_session("wr_disconnected"))

            with patch.object(type(bridge), "connected", new=property(lambda self: True)):
                with patch.object(
                    bridge, "_call_ws",
                    return_value={"ok": True, "status": 200, "data": {"session_id": "session-abc-123"}},
                ) as mock_ws:
                    self.assertEqual(bridge.fork_session("wr_src"), "session-abc-123")
                    mock_ws.assert_called_once_with("fork", {"session_id": "wr_src"}, timeout=15.0)

                with patch.object(
                    bridge, "_call_ws",
                    return_value={"ok": False, "status": 501, "code": "unsupported", "error": "no fork"},
                ):
                    self.assertIsNone(bridge.fork_session("wr_src"))

            async def call_on_loop():
                with self.assertRaises(RuntimeError):
                    bridge.fork_session("wr_src")

            asyncio.run(call_on_loop())

    def test_existing_sqlite_migrates_dsh_session_id_column_compatibly(self):
        store = HarnessStore(self.root)
        with store.transaction() as db:
            db.execute("DROP TABLE agent_sessions")
            db.execute("""CREATE TABLE agent_sessions (
                key TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                workspace TEXT NOT NULL DEFAULT 'workflow',
                run_id TEXT,
                message_count INTEGER NOT NULL DEFAULT 0,
                preview TEXT NOT NULL DEFAULT '',
                active INTEGER NOT NULL DEFAULT 0,
                background INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")
            db.execute(
                """INSERT INTO agent_sessions
                   (key, scope, title, workspace, run_id, message_count, preview, active, background, updated_at, created_at)
                   VALUES ('wr_legacy01', 'wr_legacy01', 'old', 'workflow', 'wr_legacy01', 1, 'hi', 1, 0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"""
            )
        store.db.close()

        migrated = HarnessStore(self.root)
        self.addCleanup(migrated.db.close)
        cols = {row["name"] for row in migrated.db.execute("PRAGMA table_info(agent_sessions)").fetchall()}
        self.assertIn("dsh_session_id", cols)
        self.assertEqual(migrated.resolve_dsh_session_id("wr_legacy01"), "wr_legacy01")


if __name__ == "__main__":
    unittest.main()
