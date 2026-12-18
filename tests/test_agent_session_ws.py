"""Tests for agent session previews, draft promotion, WS reconnect grace, disconnect reasons, and compat (#99, #103, #107-#113)."""
from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from unittest.mock import patch

import pytest
import requests
import websockets
from fastapi import FastAPI, WebSocket

from draw_studio.api import responses
from draw_studio.application import create_app
from draw_studio.workflows import copilot, dsh_daemon
from draw_studio.workflows.agent_tools import EditorTools, editor_revision
from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.harness_store import plain_preview
from tests.harness_fixture import local_runtime, stateful_model
from tests.http_fixture import serving


def _wf(name: str = "多镜故事短片") -> dict:
    return {"name": name, "steps": [{"id": "s1", "type": "llm_script"}]}


# #99-be — O(1) idempotent plain_preview & HarnessStore sanitization


def test_plain_preview_strips_markdown_idempotent_and_bounded():
    samples = [
        ("结果预览\n第二行", "结果预览 第二行"),
        ("### 方案概览\n- **场景一**：使用 `image_gen` 生成 [首帧](https://example.com/a)\n> 引用说明",
         "方案概览 场景一：使用 image_gen 生成 首帧 引用说明"),
        ("已设置 `h3_precision` 为 **auto_int8**，3 * 4 * 5", "已设置 h3_precision 为 auto_int8，3 * 4 * 5"),
        ("```json\n{\"scene_count\": 6}\n```", '{"scene_count": 6}'),
        ("![猫](https://x/cat.png) ~~旧稿~~ ***新稿***", "猫 旧稿 新稿"),
        ("| 镜头 | 时长 |\n| --- | :---: |\n| 第1镜 | 5s |", "镜头 时长 第1镜 5s"),
        ("已经创建 **《深夜拉面馆》含 `llm_script", "已经创建 《深夜拉面馆》含 llm_script"),
        ("查看 [分镜详情](https://example.com/trunc", "查看 分镜详情"),
        ("**# 嵌套标题**", "嵌套标题"),
        ("1. **2. 双层列表**", "双层列表"),
    ]
    for raw, expected in samples:
        out = plain_preview(raw)
        assert out == expected
        assert plain_preview(out) == out

    # Truncation edge cases & O(1) prefix slicing on oversized inputs remain idempotent.
    edge_inputs = ["A" * 78 + " # B", "**" + "甲" * 40 + "** `" + "乙" * 40 + "`", ("**x** " * 20000)]
    for raw in edge_inputs:
        t0 = time.monotonic()
        once = plain_preview(raw)
        assert time.monotonic() - t0 < 0.2
        assert len(once) <= 80
        assert plain_preview(once) == once


def test_harness_store_sanitizes_preview_on_write_and_legacy_read(tmp_path):
    with local_runtime(tmp_path) as rt:
        store = rt.harness_store
        k1, k2, k3 = "wr_" + "1" * 32, "wr_" + "2" * 32, "wr_" + "3" * 32
        assert store.touch_session(k1, scope=k1, preview="### **标题**\n- `video_gen`", increment_count=True)["preview"] == "标题 video_gen"
        assert store.ensure_session(key=k2, scope=k2, preview="> [链接](https://a.test)\n二")["preview"] == "链接 二"
        with store.transaction() as db:
            db.execute(
                """INSERT INTO agent_sessions (key, scope, title, workspace, run_id, message_count, preview, active, updated_at, created_at)
                   VALUES (?, ?, '旧会话', 'workflow', NULL, 1, '### 旧 **未闭合 `代码', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')""",
                (k3, k3),
            )
        assert store.get_session(k3)["preview"] == "旧 未闭合 代码"


# #107-be & #108-be — Draft promotion, single-active invariant, R1-02/R1-03, >40 runs title


def test_migrate_scope_single_active_and_key_isolation(tmp_path):
    with local_runtime(tmp_path) as rt:
        store = rt.harness_store
        draft, run_id, other_run = "wr_" + "a" * 32, "wr_" + "b" * 32, "wr_" + "c" * 32
        s_draft = store.touch_session(draft, scope=draft, workspace="workflow", title="草稿", preview="首轮", increment_count=True)
        store.touch_session(run_id, scope=run_id, workspace="workflow", run_id=run_id, title="旧会话", preview="旧")
        other = store.create_session(scope=other_run, workspace="workflow", run_id=other_run, title="别处")

        migrated = store.migrate_scope_run_id(draft, run_id, active_key=s_draft["key"], title="草稿")
        assert migrated["key"] == draft and migrated["scope"] == run_id and migrated["run_id"] == run_id and migrated["active"] is True

        # Exactly one active session in run_id scope.
        run_sessions = store.list_sessions(limit=20, scope=run_id)
        assert sum(1 for item in run_sessions if item["active"]) == 1

        # Creating/prompting under the vacated draft scope never hijacks the migrated key in run_id.
        new_draft_sess = store.create_session(scope=draft, workspace="workflow", title="新草稿")
        assert new_draft_sess["key"] != draft and new_draft_sess["scope"] == draft
        assert store.get_session(draft)["scope"] == run_id
        assert store.prompt_session(draft, "workflow", None) == new_draft_sess["key"]

        # Unrelated scope cannot be hijacked by preferred_key or migrate_scope_run_id.
        with pytest.raises(HarnessError) as bad_pref:
            store.create_session(scope=draft, preferred_key=other["key"])
        assert bad_pref.value.code == "invalid_argument"
        store.migrate_scope_run_id(draft, run_id, active_key=other["key"])
        assert store.get_session(other["key"])["scope"] == other_run

        # R1-03: Direct-host arbitrary key is never inserted as a Studio session or allowed to deactivate active Studio rows.
        assert store.migrate_scope_run_id("dsh-web-draft-1", run_id, active_key="dsh-web-draft-1") is None
        assert store.get_session("dsh-web-draft-1") is None
        assert sum(1 for item in store.list_sessions(limit=20, scope=run_id) if item["active"]) == 1


def test_delete_run_preserves_migrated_conversation_owned_by_other_run(tmp_path):
    with local_runtime(tmp_path) as rt:
        run_a = rt.workflows.create_run({"topic": "A", "workflow": _wf("工作流A"), "request_id": "a" * 32})
        run_b = rt.workflows.create_run({"topic": "B", "workflow": _wf("工作流B"), "request_id": "b" * 32})
        rid_a, rid_b = run_a["id"], run_b["id"]
        rt.harness_store.touch_session(rid_a, scope=rid_a, workspace="workflow", title="草稿A", preview="首轮")
        copilot._remember(tmp_path, rid_a, {"id": "e1", "user": "hi", "answer": "ok", "state": "done", "tools": []})
        rt.harness_store.migrate_scope_run_id(rid_a, rid_b, active_key=rid_a, title="草稿A")
        own_a = rt.harness_store.create_session(scope=rid_a, workspace="workflow", run_id=rid_a, title="A专属")["key"]
        copilot._remember(tmp_path, own_a, {"id": "e2", "user": "a", "answer": "a", "state": "done", "tools": []})
        forgotten: list[str] = []
        with patch.object(rt.dsh, "forget", side_effect=forgotten.append), serving(create_app(services=rt)) as base:
            hdr = {"Authorization": "Bearer fixture-token"}
            assert requests.delete(f"{base}/api/workflows/runs/{rid_a}", headers=hdr, timeout=10).status_code == 200
            assert rid_a not in forgotten and own_a in forgotten
            assert rt.harness_store.get_session(own_a) is None and copilot.recent_exchanges(tmp_path, own_a) == []
            assert rt.harness_store.get_session(rid_a)["scope"] == rid_b
            assert len(copilot.recent_exchanges(tmp_path, rid_a)) == 1
            # Deleting run_b later cleans up the migrated rid_a conversation cleanly.
            assert requests.delete(f"{base}/api/workflows/runs/{rid_b}", headers=hdr, timeout=10).status_code == 200
            assert rid_a in forgotten and rt.harness_store.get_session(rid_a) is None
            assert copilot.recent_exchanges(tmp_path, rid_a) == []


def test_rebind_lease_scope_protects_both_scopes_and_draft_turn_promotion(tmp_path):
    sessions = copilot.HarnessSessions()
    draft, run_id = "wr_" + "d" * 32, "wr_" + "e" * 32
    lease = sessions.register_turn(draft, "1" * 32, threading.Event(), scope=draft, has_worker=True)
    assert sessions.rebind_lease_scope(lease, run_id) is True
    assert sessions.is_turn_active(draft) and sessions.is_turn_active(run_id)
    for target in (draft, run_id):
        with pytest.raises(HarnessError) as busy:
            with sessions.deletion_guard([target]):
                pass
        assert busy.value.code == "session_busy"
    # Rejects rebind into a scope currently under deletion_guard.
    other = "wr_" + "f" * 32
    with sessions.deletion_guard([other]):
        assert sessions.rebind_lease_scope(lease, other) is False
    sessions.clear_turn(lease)

    # End-to-end draft turn promotes scope, emits open_run_id, and blocks subsequent draft_already_saved on as_* key.
    with local_runtime(tmp_path) as rt:
        created_holder: list[str] = []

        async def reply(payload, _emit):
            res = await asyncio.to_thread(
                host.tool,
                payload["session_id"],
                "studio_create_draft",
                {"topic": "雨夜拉面", "definition": _wf("深夜拉面馆")},
            )
            created_holder.append(res["created_run_id"])
            return "已创建并保存草稿。"

        with stateful_model(tmp_path, runtime=rt, turn_reply=reply) as (_, host):
            draft_scope = "wr_" + "4" * 32
            sub_key = "as_" + "5" * 32
            rt.harness_store.create_session(scope=draft_scope, workspace="workflow", preferred_key=sub_key, title="初始")
            ed = EditorTools(rt, {"topic": "", "workflow": _wf("草稿")}, scope=sub_key, workspace="workflow")
            events = asyncio.run(_collect_turn(ed, "创建工作流", None, sub_key, "a" * 32, session_scope=draft_scope))
            done = events[-1]
            assert done["type"] == "done", done
            assert created_holder
            rid = created_holder[0]
            assert done["created_run_id"] == rid and done["open_run_id"] == rid
            row = rt.harness_store.get_session(sub_key)
            assert row["scope"] == rid and row["run_id"] == rid and row["active"] is True

            # Draft already saved check resolves scope_key (wr_*) even when conversation_key is as_*.
            saved_draft = rt.workflows.create_run({"topic": "T", "workflow": _wf("已存"), "draft_id": "6" * 32})
            ed_dup = EditorTools(rt, {"topic": "T", "workflow": _wf("已存")}, scope="as_" + "7" * 32, workspace="workflow")
            dup_events = asyncio.run(_collect_turn(ed_dup, "继续", None, "as_" + "7" * 32, "b" * 32, session_scope=saved_draft["id"]))
            assert dup_events[-1]["type"] == "error" and dup_events[-1]["code"] == "draft_already_saved"


def test_sessions_api_resolves_workflow_name_beyond_newest_40_runs(tmp_path):
    with local_runtime(tmp_path) as rt:
        oldest = rt.workflows.create_run({"topic": "old", "workflow": _wf("第1号远古工作流")})
        oldest_file = rt.workflows._run_dir(oldest["id"]) / "run.json"
        data = json.loads(oldest_file.read_text(encoding="utf-8"))
        data["updated_at"] = 1.0
        oldest_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        rt.harness_store.touch_session(oldest["id"], scope=oldest["id"], workspace="workflow", run_id=oldest["id"], title="旧", preview="ok")
        for idx in range(42):
            rt.workflows.create_run({"topic": f"t{idx}", "workflow": _wf(f"新工作流-{idx}")})
        assert all(item["id"] != oldest["id"] for item in rt.workflows.list_runs())

        with serving(create_app(services=rt)) as base:
            res = requests.get(f"{base}/api/workflows/agent/sessions", params={"limit": 50}, headers={"Authorization": "Bearer fixture-token"}, timeout=10)
            assert res.status_code == 200
            by_key = {item["key"]: item for item in res.json()["sessions"]}
            assert by_key[oldest["id"]]["workflow_name"] == "第1号远古工作流"


# #109, #110-be, #113-compat — WS reconnect grace, questions, rotate_token, socket replacement, semver, reasons


def _ws_url(base: str) -> str:
    return "ws://" + base[len("http://"):] + "/api/workflows/agent/dsh/bridge"


def _ws_app_for(bridge: dsh_daemon.DshBridge) -> FastAPI:
    app = FastAPI()

    @app.websocket("/api/workflows/agent/dsh/bridge")
    async def _endpoint(ws: WebSocket):
        await bridge.handle_websocket(ws)

    return app


async def _wait_connected(bridge: dsh_daemon.DshBridge) -> None:
    for _ in range(100):
        if bridge.connected:
            return
        await asyncio.sleep(0.01)


def test_ws_reconnect_grace_reattaches_and_legacy_timeout_queues_stop(tmp_path):
    with local_runtime(tmp_path) as rt:
        rt.dsh = dsh_daemon.DshBridge(rt, reconnect_grace_seconds=2.0, reattach_confirm_seconds=0.35)
        rt.dsh.enabled = True
        token = rt.dsh.bridge_token
        editor = EditorTools(rt, {"topic": "", "workflow": _wf()}, scope="wr_" + "8" * 32)
        emitted: list[dict] = []
        stop_received: list[str] = []

        with serving(_ws_app_for(rt.dsh)) as base:
            ws_uri = _ws_url(base)

            async def host_blip_and_resume():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({"type": "hello", "token": token, "pid": 4242, "host_profile": "web", "plugin_version": "1.4.0"}))
                    ack1 = json.loads(await ws1.recv())
                    assert ack1["ok"] is True and ack1["min_plugin_version"] == "1.4.0"
                    req = json.loads(await ws1.recv())
                    req_id = req["req_id"]
                    await ws1.send(json.dumps({"type": "stream", "req_id": req_id, "event": {"type": "text_delta", "text": "前半段"}}))
                await asyncio.sleep(0.05)
                async with websockets.connect(ws_uri) as ws2:
                    await ws2.send(json.dumps({"type": "hello", "token": token, "pid": 4242, "host_profile": "web", "plugin_version": "1.4.0", "active_req_ids": [req_id]}))
                    ack2 = json.loads(await ws2.recv())
                    assert ack2["ok"] is True and ack2["active_turns"][0]["req_id"] == req_id
                    await ws2.send(json.dumps({"type": "stream", "req_id": req_id, "event": {"type": "text_delta", "text": "后半段"}}))
                    await ws2.send(json.dumps({"type": "stream", "req_id": req_id, "event": {"type": "done", "message": "前半段后半段"}}))
                    await ws2.send(json.dumps({"type": "response", "req_id": req_id, "ok": True}))
                    await asyncio.sleep(0.05)

            async def run_scenario_1():
                host_task = asyncio.create_task(host_blip_and_resume())
                await _wait_connected(rt.dsh)
                ans = await asyncio.to_thread(rt.dsh.run_turn, editor, "wr_" + "8" * 32, "1" * 32, "hi", [], emitted.append, threading.Event())
                await host_task
                return ans

            assert asyncio.run(run_scenario_1()) == "前半段后半段"

            # Cancel while disconnected queues best-effort remote stop delivered on reconnect.
            rt.dsh._reconnect_grace_seconds = 1.5
            cancelled_done = threading.Event()

            async def host_drop_then_reconnect():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({"type": "hello", "token": token, "pid": 4242, "host_profile": "web", "plugin_version": "1.4.0"}))
                    await ws1.recv()
                    await ws1.recv()
                await asyncio.to_thread(cancelled_done.wait, 2.0)
                async with websockets.connect(ws_uri) as ws2:
                    await ws2.send(json.dumps({"type": "hello", "token": token, "pid": 4242, "host_profile": "web", "plugin_version": "1.4.0", "active_req_ids": []}))
                    await ws2.recv()
                    msg = json.loads(await asyncio.wait_for(ws2.recv(), timeout=2.0))
                    if msg.get("op") == "stop":
                        stop_received.append(msg["payload"]["session_id"])

            async def run_scenario_2():
                cancel = threading.Event()
                host_task = asyncio.create_task(host_drop_then_reconnect())
                await _wait_connected(rt.dsh)

                def _cancel_after_drop():
                    for _ in range(100):
                        if not rt.dsh.connected:
                            cancel.set()
                            return
                        time.sleep(0.005)

                threading.Thread(target=_cancel_after_drop, daemon=True).start()
                with pytest.raises(HarnessError) as exc:
                    await asyncio.to_thread(rt.dsh.run_turn, editor, "sess-cancel-1", "2" * 32, "hi", [], lambda _: None, cancel)
                assert exc.value.code == "turn_stopped"
                cancelled_done.set()
                await host_task

            asyncio.run(run_scenario_2())
            assert stop_received == ["sess-cancel-1"]


def test_ws_pending_question_fails_cleanly_and_rotate_blocks_reattach(tmp_path):
    with local_runtime(tmp_path) as rt:
        rt.dsh = dsh_daemon.DshBridge(rt, reconnect_grace_seconds=5.0)
        rt.dsh.enabled = True
        token = rt.dsh.bridge_token
        editor = EditorTools(rt, {"topic": "", "workflow": _wf()}, scope="wr_" + "9" * 32)
        q_seen = threading.Event()

        with serving(_ws_app_for(rt.dsh)) as base:
            ws_uri = _ws_url(base)

            async def host_question_then_drop():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({"type": "hello", "token": token, "pid": 5151, "plugin_version": "1.4.0"}))
                    await ws1.recv()
                    req = json.loads(await ws1.recv())
                    await ws1.send(json.dumps({
                        "type": "stream", "req_id": req["req_id"],
                        "event": {"type": "question", "request_id": "q1", "questions": [{"id": "a", "question": "选哪个？", "options": [{"label": "A"}]}]},
                    }))
                    await asyncio.to_thread(q_seen.wait, 2.0)

            async def run_q():
                t = asyncio.create_task(host_question_then_drop())
                await _wait_connected(rt.dsh)
                with pytest.raises(HarnessError) as exc:
                    await asyncio.to_thread(
                        rt.dsh.run_turn, editor, "sess-q", "3" * 32, "ask", [],
                        lambda ev: q_seen.set() if ev.get("type") == "question" else None,
                        threading.Event(), interactive_questions=True,
                    )
                assert exc.value.code == "host_disconnected" and exc.value.details.get("reason") == "mid_turn_disconnect"
                await t

            asyncio.run(run_q())
            with pytest.raises(HarnessError) as expired:
                rt.dsh.answer_question("sess-q", "3" * 32, "q1", [{"id": "a", "selected": ["A"]}])
            assert expired.value.code == "revision_conflict" and expired.value.details.get("reason") == "question_expired"

            turn_seen, old_req = threading.Event(), []

            async def host_rotate():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({"type": "hello", "token": token, "pid": 5151, "plugin_version": "1.4.0"}))
                    await ws1.recv()
                    old_req.append(json.loads(await ws1.recv())["req_id"])
                    turn_seen.set()
                    await asyncio.sleep(0.3)

            async def run_rotate():
                t = asyncio.create_task(host_rotate())
                await _wait_connected(rt.dsh)
                threading.Thread(target=lambda: (turn_seen.wait(2.0), rt.dsh.rotate_token()), daemon=True).start()
                with pytest.raises(HarnessError) as exc:
                    await asyncio.to_thread(rt.dsh.run_turn, editor, "sess-rot", "4" * 32, "hi", [], lambda _: None, threading.Event())
                assert exc.value.code == "host_disconnected" and exc.value.details.get("reason") == "mid_turn_disconnect"
                await t
                async with websockets.connect(ws_uri) as ws2:
                    await ws2.send(json.dumps({"type": "hello", "token": rt.dsh.bridge_token, "pid": 5151, "plugin_version": "1.4.0", "active_req_ids": old_req}))
                    ack = json.loads(await ws2.recv())
                    assert ack["ok"] is True and "active_turns" not in ack

            asyncio.run(run_rotate())


def test_ws_already_succeeded_turn_survives_socket_replacement(tmp_path):
    with local_runtime(tmp_path) as rt:
        rt.dsh = dsh_daemon.DshBridge(rt, reconnect_grace_seconds=2.0)
        rt.dsh.enabled = True
        token = rt.dsh.bridge_token
        editor = EditorTools(rt, {"topic": "", "workflow": _wf()}, scope="wr_" + "7" * 32)

        with serving(_ws_app_for(rt.dsh)) as base:
            ws_uri = _ws_url(base)

            async def host_finish_then_supersede():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({"type": "hello", "token": token, "pid": 6161, "plugin_version": "1.4.0"}))
                    await ws1.recv()
                    rid = json.loads(await ws1.recv())["req_id"]
                    await ws1.send(json.dumps({"type": "stream", "req_id": rid, "event": {"type": "done", "message": "完整结果"}}))
                    await ws1.send(json.dumps({"type": "response", "req_id": rid, "ok": True}))
                    async with websockets.connect(ws_uri) as ws2:
                        await ws2.send(json.dumps({"type": "hello", "token": token, "pid": 9999, "plugin_version": "1.4.0"}))
                        await ws2.recv()
                        await asyncio.sleep(0.05)

            async def run_sup():
                t = asyncio.create_task(host_finish_then_supersede())
                await _wait_connected(rt.dsh)
                ans = await asyncio.to_thread(rt.dsh.run_turn, editor, "sess-ok", "5" * 32, "hi", [], lambda _: None, threading.Event())
                await t
                return ans

            assert asyncio.run(run_sup()) == "完整结果"


def test_semver_compat_warning_error_reasons_and_editor_recovery(tmp_path, caplog):
    assert dsh_daemon.is_plugin_outdated("") and dsh_daemon.is_plugin_outdated("1.3.1") and dsh_daemon.is_plugin_outdated("1.4.0-rc.1")
    assert not dsh_daemon.is_plugin_outdated("1.4.0") and not dsh_daemon.is_plugin_outdated("2.0.0")
    assert not dsh_daemon.is_plugin_outdated("9" * 10000 + ".0.0")
    err_conn = dsh_daemon._turn_error("host_disconnected")
    assert err_conn.details["reason"] == "mid_turn_disconnect" and "没连上" not in err_conn.message
    with local_runtime(tmp_path) as rt:
        ed_off = EditorTools(rt, {"topic": "", "workflow": _wf()}, scope="wr_" + "1" * 32)
        ev_off = asyncio.run(_collect_turn(ed_off, "hi", None, None, "6" * 32))
        assert ev_off[-1]["code"] == "host_disconnected" and ev_off[-1]["reason"] == "host_disconnected"
        with caplog.at_level("WARNING"), stateful_model(tmp_path, runtime=rt, plugin_version="1.3.0") as _:
            st = rt.dsh.status(wait=False)
            assert st["plugin_outdated"] is True and st["min_plugin_version"] == "1.4.0"
            assert any("1.4.0" in rec.message for rec in caplog.records)
        # #111-be: Aborted turn preserves recoverable staged workflow edits + base_revision on AgentEventError & timeline.
        run = rt.workflows.create_run({"topic": "原题", "workflow": _wf("原名")})
        stale_rev = editor_revision(run)
        rt.workflows.update_run_config(run["id"], {"topic": "人工修改"})
        ed_rec = EditorTools(rt, {"topic": run["topic"], "workflow": copy.deepcopy(run["workflow"])}, run_id=run["id"], scope=run["id"], revision=stale_rev, workspace="workflow")

        def fail_after_edit(editor, *_args, **_kwargs):
            editor.editor["topic"] = "助手草稿修改"
            raise dsh_daemon._disconnect_error(True)

        with patch.object(rt.dsh, "run_turn", side_effect=fail_after_edit), stateful_model(tmp_path, runtime=rt) as _:
            events = asyncio.run(_collect_turn(ed_rec, "改一下", stale_rev, run["id"], "7" * 32, session_scope=run["id"]))
        err_ev = events[-1]
        assert err_ev["type"] == "error" and err_ev["reason"] == "mid_turn_disconnect"
        assert err_ev["editor_saved"] is False and err_ev["editor_conflict"] is True and err_ev["editor_error_code"] == "revision_conflict"
        assert err_ev["editor"]["topic"] == "助手草稿修改" and err_ev["base_revision"] == stale_rev
        parsed_err = responses.AgentEventError.model_validate(err_ev)
        assert parsed_err.editor_conflict is True and parsed_err.base_revision == stale_rev
        assert responses.AgentEventTool.model_validate({"type": "tool", "name": "studio_create_draft", "promoted_run_id": run["id"]}).promoted_run_id == run["id"]
        assert "h3_precision" in responses.VideoDefaults.__annotations__ and rt.store.list()["rev"] == rt.store.rev
        ex = copilot.recent_exchanges(tmp_path, run["id"])[-1]
        assert ex["error_reason"] == "mid_turn_disconnect" and ex["base_revision"] == stale_rev


async def _collect_turn(editor, prompt, base_rev, conv_key, turn_id, *, session_scope=None):
    return [ev async for ev in copilot.turn_events(editor, prompt, base_rev, conv_key, turn_id, session_scope=session_scope)]
