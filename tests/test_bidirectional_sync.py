"""End-to-end tests for unified CQRS 202 /agent/turn, /goal multi-round projection, and bidirectional DSH Desktop sync."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

import requests
import websockets
from fastapi import FastAPI, WebSocket

from draw_studio.application import create_app
from draw_studio.workflows import copilot, dsh_daemon
from draw_studio.workflows.harness_store import HarnessStore
from tests.harness_fixture import local_runtime, patch_env, stateful_model
from tests.http_fixture import serving


def _collect_sse_frames(
    base_url: str,
    headers: dict[str, str],
    *,
    since: int,
    topics: str = "exchange,question,composer,host",
    stop_when,
    timeout: float = 10.0,
) -> list[dict]:
    frames: list[dict] = []
    deadline = time.monotonic() + timeout
    with requests.get(
        f"{base_url}/api/events?topics={topics}&since={since}",
        headers=headers,
        stream=True,
        timeout=(5, timeout),
    ) as resp:
        assert resp.status_code == 200
        data_lines: list[str] = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if time.monotonic() > deadline:
                break
            if raw_line is None:
                continue
            if raw_line == "":
                if data_lines:
                    frame = json.loads("\n".join(data_lines))
                    data_lines = []
                    frames.append(frame)
                    if stop_when(frames):
                        break
                continue
            if raw_line.startswith("data:"):
                data_lines.append(raw_line[len("data:"):].strip())
    return frames


def _wait_idle(rt, key: str, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while rt.harness_sessions.is_turn_active(key) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not rt.harness_sessions.is_turn_active(key)


def test_cqrs_turn_and_multi_round_goal_projection_keep_causal_sse_order(tmp_path: Path):
    """Studio `/goal` 202 turn + immediate Round 1 & Round 2 `host_turn`s project in strict causal order."""
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base:
            rt = app.state.runtime
            run = rt.workflows.create_run({
                "topic": "深海列车",
                "workflow": {"name": "列车短片", "steps": [{"id": "s1", "type": "llm_script"}]},
            })
            rid = run["id"]
            t0_id = "0" * 32
            r1_id = "1" * 32
            r2_id = "2" * 32

            async def goal_command_reply(_payload, _emit):
                return "已创建目标：深海列车分镜制作（最多 5 轮）。"

            with stateful_model(tmp_path, runtime=rt, url=base, turn_reply=goal_command_reply) as (_, host):
                start_seq = rt.events.seq
                resp = requests.post(
                    f"{base}/api/workflows/agent/turn",
                    headers=headers,
                    json={
                        "message": "/goal 完成深海列车分镜与生图节点配置",
                        "workflow": run["workflow"],
                        "run_id": rid,
                        "topic": run["topic"],
                        "conversation_key": rid,
                        "turn_id": t0_id,
                        "command": {"name": "goal", "args": "完成深海列车分镜与生图节点配置", "source": "command"},
                    },
                    timeout=5,
                )
                assert resp.status_code == 202
                accepted = resp.json()
                assert accepted == {
                    "ok": True,
                    "turn_id": t0_id,
                    "session_key": rid,
                    "scope": rid,
                    "model": "test",
                }

                # Immediately fire Goal Round 1 on the heels of Turn 0 to exercise wait_for_turn_slot + settled_event!
                host.emit_host_turn(rid, r1_id, 0, {
                    "type": "started",
                    "user": "继续执行目标（第 1 轮）",
                    "origin": "goal",
                    "model": "test",
                })
                host.emit_host_turn(rid, r1_id, 1, {
                    "type": "thinking_delta",
                    "text": "先添加关键帧生图步骤并更新主题。",
                    "block_id": "think_r1",
                })
                host.emit_host_turn(rid, r1_id, 2, {
                    "type": "plan",
                    "items": [
                        {"id": "p1", "content": "配置生图步骤", "status": "in_progress"},
                        {"id": "p2", "content": "汇报最终结构", "status": "pending"},
                    ],
                })
                # Call a real Studio mutation tool DURING the projected host turn (verifying wait_host_turn_ready binding!).
                edit_res = host.tool(rid, "studio_edit_workflow", {
                    "operations": [
                        {"op": "set_topic", "text": "深海列车：荧光珊瑚隧道"},
                        {"op": "add_step", "step_id": "s2", "step_type": "image_gen", "config": {"scenes_from": "s1"}},
                    ],
                })
                assert edit_res["step_ids"] == ["s1", "s2"] and edit_res["state"] == "saved"
                # Also emit a host-only tool (`update_goal`) and finish Round 1 with empty prose to verify synthesis.
                host.emit_host_turn(rid, r1_id, 3, {
                    "type": "tool_call",
                    "name": "update_goal",
                    "call_id": "goal_upd_1",
                    "args": {"action": "checkpoint"},
                })
                host.emit_host_turn(rid, r1_id, 4, {
                    "type": "tool_result",
                    "name": "update_goal",
                    "call_id": "goal_upd_1",
                    "args": {"action": "checkpoint"},
                    "ok": True,
                    "summary": "已完成第 1 阶段",
                })
                host.emit_host_turn(rid, r1_id, 5, {"type": "done", "message": ""})

                # Wait for Round 1 to settle, then run Goal Round 2 to completion.
                frames_r1 = _collect_sse_frames(
                    base,
                    headers,
                    since=start_seq,
                    topics="exchange",
                    stop_when=lambda fs: any(
                        (f.get("data") or {}).get("turn_id") == r1_id
                        and (f.get("data") or {}).get("phase") == "done"
                        for f in fs
                    ),
                )
                assert frames_r1

                host.emit_host_turn(rid, r2_id, 0, {
                    "type": "started",
                    "user": "继续执行目标（第 2 轮）",
                    "origin": "goal",
                    "model": "openai/test",
                })
                host.emit_host_turn(rid, r2_id, 1, {
                    "type": "text_delta",
                    "text": "两步工作流已配置完毕，可以开始生成分镜。",
                    "block_id": "txt_r2",
                })
                host.emit_host_turn(rid, r2_id, 2, {
                    "type": "done",
                    "message": "两步工作流已配置完毕，可以开始生成分镜。",
                })

                all_frames = _collect_sse_frames(
                    base,
                    headers,
                    since=start_seq,
                    topics="exchange",
                    stop_when=lambda fs: any(
                        (f.get("data") or {}).get("turn_id") == r2_id
                        and (f.get("data") or {}).get("phase") == "done"
                        for f in fs
                    ),
                )
                _wait_idle(rt, rid)

                # Verify strict causal lifecycle ordering across Turn 0 -> Round 1 -> Round 2.
                lifecycle = [
                    ((f["data"].get("turn_id")), f["data"].get("phase"))
                    for f in all_frames
                    if f["data"].get("phase") in ("started", "done")
                ]
                assert lifecycle == [
                    (t0_id, "started"),
                    (t0_id, "done"),
                    (r1_id, "started"),
                    (r1_id, "done"),
                    (r2_id, "started"),
                    (r2_id, "done"),
                ]

                # Verify session_updated SSE reflected running=True during turns and running=False on completion.
                sess_updates = [
                    f["data"]["session"]
                    for f in all_frames
                    if f["data"].get("phase") == "session_updated" and isinstance(f["data"].get("session"), dict)
                ]
                assert any(s["running"] is True for s in sess_updates)

                # Verify persisted timeline, origins, blocks, and saved workflow mutations.
                tl = requests.get(f"{base}/api/workflows/agent/conversations/{rid}/timeline", headers=headers, timeout=5).json()
                assert tl["writing"] is False
                exchanges = tl["exchanges"]
                assert len(exchanges) == 3
                assert [ex["id"] for ex in exchanges] == [t0_id, r1_id, r2_id]
                assert [ex["origin"] for ex in exchanges] == ["studio", "goal", "goal"]
                assert exchanges[0]["command"]["name"] == "goal"
                assert exchanges[1]["state"] == "done" and exchanges[1]["answer"]
                assert [t["name"] for t in exchanges[1]["tools"]] == ["studio_edit_workflow", "update_goal"]
                block_types_r1 = [b["type"] for b in exchanges[1]["blocks"]]
                assert "thinking" in block_types_r1 and "plan" in block_types_r1 and "tool" in block_types_r1
                assert exchanges[2]["answer"] == "两步工作流已配置完毕，可以开始生成分镜。"

                updated_run = rt.workflows.get_run(rid)
                assert updated_run["topic"] == "深海列车：荧光珊瑚隧道"
                assert [s["id"] for s in updated_run["workflow"]["steps"]] == ["s1", "s2"]

                sessions = requests.get(f"{base}/api/workflows/agent/sessions?scope={rid}", headers=headers, timeout=5).json()["sessions"]
                assert len(sessions) == 1
                assert sessions[0]["message_count"] == 3
                assert sessions[0]["running"] is False


def test_unsaved_draft_continuity_composer_sync_forked_desktop_turns_and_foreign_isolation(tmp_path: Path):
    """Unsaved draft edits persist across host rounds until promoted; forked & composer sessions sync bidirectionally; foreign sessions stay isolated."""
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base, stateful_model(tmp_path, runtime=app.state.runtime, url=base) as (_, host):
            rt = app.state.runtime
            # 1. Unsaved workflow draft: Studio turn -> Host Round 1 edits draft -> Host Round 2 promotes via studio_create_draft.
            draft_hex = "a" * 32
            draft_key = f"wr_{draft_hex}"
            since_draft = rt.events.seq
            r_init = requests.post(
                f"{base}/api/workflows/agent/turn",
                headers=headers,
                json={
                    "message": "/goal 完善当前未保存草稿并落盘",
                    "draft_id": draft_hex,
                    "topic": "雨夜车站",
                    "workflow": {"name": "未保存草稿", "steps": [{"id": "script", "type": "llm_script"}]},
                    "turn_id": "3" * 32,
                },
                timeout=5,
            )
            assert r_init.status_code == 202
            _collect_sse_frames(
                base,
                headers,
                since=since_draft,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == "3" * 32
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )

            # Host Round 1 modifies unsaved draft (adds image_gen step) without saving yet.
            since_hr1 = rt.events.seq
            hr1 = "4" * 32
            host.emit_host_turn(draft_key, hr1, 0, {
                "type": "started", "user": "继续执行目标", "origin": "goal", "model": "openai/test",
            })
            res_ed = host.tool(draft_key, "studio_edit_workflow", {
                "operations": [{"op": "add_step", "step_id": "img", "step_type": "image_gen", "config": {"scenes_from": "script"}}],
            })
            assert res_ed["step_ids"] == ["script", "img"] and res_ed["state"] == "awaiting_editor"
            host.emit_host_turn(draft_key, hr1, 1, {"type": "done", "message": "已为未保存草稿补齐生图节点。"})
            hr1_frames = _collect_sse_frames(
                base,
                headers,
                since=since_hr1,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == hr1
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            hr1_done = next(f["data"]["result"] for f in hr1_frames if f["data"].get("turn_id") == hr1 and f["data"].get("phase") == "done")
            assert [s["id"] for s in hr1_done["editor"]["workflow"]["steps"]] == ["script", "img"]

            # Host Round 2 promotes the 2-step unsaved draft into a saved run.
            since_hr2 = rt.events.seq
            hr2 = "5" * 32
            host.emit_host_turn(draft_key, hr2, 0, {
                "type": "started", "user": "继续执行目标", "origin": "goal", "model": "openai/test",
            })
            promoted = host.tool(draft_key, "studio_create_draft", {})
            assert promoted["created_run_id"] == draft_key
            host.emit_host_turn(draft_key, hr2, 1, {"type": "done", "message": "草稿已保存为正式运行记录。"})
            hr2_frames = _collect_sse_frames(
                base,
                headers,
                since=since_hr2,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == hr2
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, draft_key)
            hr2_done = next(f["data"]["result"] for f in hr2_frames if f["data"].get("turn_id") == hr2 and f["data"].get("phase") == "done")
            assert hr2_done["created_run_id"] == draft_key
            saved_promoted = rt.workflows.get_run(draft_key)
            assert saved_promoted is not None
            assert [s["id"] for s in saved_promoted["workflow"]["steps"]] == ["script", "img"]

            # 2. Creating a second run from a saved run NEVER forks a DSH session; legacy forked rows still route cleanly!
            fork_req = "b" * 32
            fork_rid = f"wr_{fork_req}"
            since_fork = rt.events.seq
            fk_turn = "6" * 32
            host.emit_host_turn(draft_key, fk_turn, 0, {
                "type": "started", "user": "基于当前工作流另存新版本", "origin": "host", "model": "openai/test",
            })
            host.tool(draft_key, "studio_create_draft", {"request_id": fork_req, "topic": "车站续集"})
            host.emit_host_turn(draft_key, fk_turn, 1, {"type": "done", "message": "已创建续集工作流。"})
            _collect_sse_frames(
                base,
                headers,
                since=since_fork,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == fk_turn
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, draft_key)
            assert rt.workflows.get_run(fork_rid) is not None
            # No automatic fork created for fork_rid; source session stays pinned to its original promoted run.
            assert rt.harness_store.list_sessions(target_kind="workflow_run", target_id=fork_rid) == []

            # Pre-existing legacy forked session row (dsh_session_id != key) still routes DSH Desktop turns & commands!
            legacy_fork = rt.harness_store.create_session(
                target_kind="workflow_run",
                target_id=fork_rid,
                title="续集对话",
                dsh_session_id="dsh-fork-001",
            )
            forked_key = legacy_fork["key"]
            forked_dsh_id = rt.harness_store.resolve_dsh_session_id(forked_key)
            assert forked_dsh_id == "dsh-fork-001"
            assert rt.harness_store.resolve_session_by_dsh_id(forked_dsh_id)["key"] == forked_key

            # Now send a DSH Desktop turn AND a standalone 2-frame command (`/goal pause`) using `forked_dsh_id`!
            since_desk = rt.events.seq
            desk_turn = "7" * 32
            host.emit_host_turn(forked_dsh_id, desk_turn, 0, {
                "type": "started", "user": "在桌面端修改续集主题", "origin": "host", "model": "openai/test",
            })
            host.tool(forked_dsh_id, "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "车站续集：黎明发车"}],
            })
            host.emit_host_turn(forked_dsh_id, desk_turn, 1, {"type": "done", "message": "已在桌面端更新续集主题。"})
            _collect_sse_frames(
                base,
                headers,
                since=since_desk,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == desk_turn
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, forked_key)
            assert rt.workflows.get_run(fork_rid)["topic"] == "车站续集：黎明发车"

            since_cmd = rt.events.seq
            cmd_turn = "8" * 32
            host.emit_host_turn(forked_dsh_id, cmd_turn, 0, {
                "type": "started",
                "user": "/goal pause",
                "origin": "host",
                "model": "openai/test",
                "command": {"name": "goal", "args": "pause", "source": "command"},
            })
            host.emit_host_turn(forked_dsh_id, cmd_turn, 1, {"type": "done", "message": "目标已暂停。"})
            _collect_sse_frames(
                base,
                headers,
                since=since_cmd,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == cmd_turn
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, forked_key)
            forked_tl = requests.get(f"{base}/api/workflows/agent/conversations/{forked_key}/timeline", headers=headers, timeout=5).json()
            assert [ex["origin"] for ex in forked_tl["exchanges"][-2:]] == ["host", "host"]
            assert forked_tl["exchanges"][-1]["command"] == {"name": "goal", "args": "pause", "source": "command"}
            assert forked_tl["exchanges"][-1]["answer"] == "目标已暂停。"

            # 3. Image Composer session edited from DSH Desktop `host_turn` stages patch + emits SSE `composer`.
            comp_key = "cr_" + "c" * 32
            comp_client = "d" * 32
            comp_rev = "e" * 32
            rt.harness_store.ensure_session(key=comp_key, scope=comp_key, workspace="image", title="灯塔生图")
            sync_res = requests.post(
                f"{base}/api/workflows/agent/composer",
                headers=headers,
                json={
                    "claim": True,
                    "client": comp_client,
                    "workspace": "image",
                    "revision": comp_rev,
                    "composer": {"mode": "image", "revision": comp_rev, "prompt": "初始灯塔"},
                },
                timeout=5,
            )
            assert sync_res.status_code == 200
            since_comp = rt.events.seq
            comp_turn = "9" * 32
            host.emit_host_turn(comp_key, comp_turn, 0, {
                "type": "started", "user": "把提示词改成暴风雪灯塔", "origin": "host", "model": "openai/test",
            })
            host.tool(comp_key, "studio_generation", {
                "op": "edit_composer", "spec": {"prompt": "暴风雪中的孤岛灯塔", "width": 768},
            })
            host.emit_host_turn(comp_key, comp_turn, 1, {"type": "done", "message": "已更新生图提示词与宽度。"})
            comp_frames = _collect_sse_frames(
                base,
                headers,
                since=since_comp,
                topics="exchange,composer",
                stop_when=lambda fs: any(
                    f.get("topic") == "exchange"
                    and (f.get("data") or {}).get("turn_id") == comp_turn
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, comp_key)
            assert any(f.get("topic") == "composer" and f["data"]["patch"]["changes"]["prompt"] == "暴风雪中的孤岛灯塔" for f in comp_frames)
            pulled = requests.post(
                f"{base}/api/workflows/agent/composer",
                headers=headers,
                json={"client": comp_client, "workspace": "image", "revision": comp_rev},
                timeout=5,
            ).json()
            assert pulled["patch"]["changes"] == {"prompt": "暴风雪中的孤岛灯塔", "width": 768}

            # 4. Foreign non-Studio DSH session is completely ignored (zero SQLite rows, zero disk folders).
            foreign_sid = "dsh-desktop-foreign-session-999"
            host.emit_host_turn(foreign_sid, "f" * 32, 0, {
                "type": "started", "user": "外部普通聊天", "origin": "host", "model": "openai/test",
            })
            host.emit_host_turn(foreign_sid, "f" * 32, 1, {"type": "done", "message": "不影响 Studio"})
            deadline = time.monotonic() + 2.0
            while rt.dsh._host_turns and time.monotonic() < deadline:
                time.sleep(0.01)
            assert rt.harness_store.get_session(foreign_sid) is None
            assert rt.harness_store.resolve_session_by_dsh_id(foreign_sid) is None
            assert copilot.recent_exchanges(tmp_path, foreign_sid) == []


def test_host_turn_question_approval_and_mid_or_inter_round_stop(tmp_path: Path):
    """Host-initiated turns support interactive questions, host_approval status, mid-round /stop, and inter-round armed /goal /stop."""
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base, stateful_model(tmp_path, runtime=app.state.runtime, url=base) as (_, host):
            rt = app.state.runtime
            run = rt.workflows.create_run({
                "topic": "交互测试",
                "workflow": {"name": "交互工作流", "steps": [{"id": "s1", "type": "llm_script"}]},
            })
            rid = run["id"]

            # 1. Host approval + interactive question answered from Studio HTTP API during a projected host turn.
            q_turn = "a" * 32
            q_req = "q_host_1"
            answered_ev, answer_box = host.register_host_question(rid, q_turn, q_req)
            since_q = rt.events.seq
            host.emit_host_turn(rid, q_turn, 0, {
                "type": "started", "user": "继续执行目标", "origin": "goal", "model": "openai/test",
            })
            host.emit_host_turn(rid, q_turn, 1, {
                "type": "host_approval", "state": "waiting", "kind": "command", "summary": "等待宿主授权",
            })
            _collect_sse_frames(
                base,
                headers,
                since=since_q,
                topics="host",
                stop_when=lambda fs: any(((f.get("data") or {}).get("host_approval") or {}).get("state") == "waiting" for f in fs),
            )
            dsh_st = requests.get(f"{base}/api/workflows/agent/dsh", headers=headers, timeout=5).json()
            assert dsh_st["host_approval"]["state"] == "waiting"

            host.emit_host_turn(rid, q_turn, 2, {"type": "host_approval", "state": "resolved"})
            host.emit_host_turn(rid, q_turn, 3, {
                "type": "question",
                "request_id": q_req,
                "questions": [{"id": "tone", "question": "选择色调？", "options": [{"label": "冷色"}, {"label": "暖色"}]}],
            })
            _collect_sse_frames(
                base,
                headers,
                since=since_q,
                topics="question",
                stop_when=lambda fs: any((f.get("data") or {}).get("request_id") == q_req for f in fs),
            )
            tl_mid = requests.get(f"{base}/api/workflows/agent/conversations/{rid}/timeline", headers=headers, timeout=5).json()
            assert tl_mid["pending_question"]["request_id"] == q_req

            ans_resp = requests.post(
                f"{base}/api/workflows/agent/conversations/{rid}/answer",
                headers=headers,
                json={"turn_id": q_turn, "request_id": q_req, "answers": [{"id": "tone", "selected": ["冷色"]}]},
                timeout=5,
            )
            assert ans_resp.status_code == 200 and ans_resp.json() == {"accepted": True}
            assert answered_ev.wait(5.0)
            assert answer_box[0] == [{"id": "tone", "selected": ["冷色"]}]

            host.emit_host_turn(rid, q_turn, 4, {
                "type": "question_resolved",
                "request_id": q_req,
                "outcome": "answered",
                "answers": answer_box[0],
            })
            host.emit_host_turn(rid, q_turn, 5, {"type": "done", "message": "已按冷色调完成设定。"})
            _collect_sse_frames(
                base,
                headers,
                since=since_q,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == q_turn
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, rid)

            # 2. Mid-round /stop on an active projected host_turn (wrong turn_id rejected, right turn_id stops).
            stop_turn_id = "b" * 32
            since_stop = rt.events.seq
            with host.cancel_lock:
                host.armed_goals.add(rid)
            host.emit_host_turn(rid, stop_turn_id, 0, {
                "type": "started", "user": "继续执行目标（耗时轮次）", "origin": "goal", "model": "openai/test",
            })
            _collect_sse_frames(
                base,
                headers,
                since=since_stop,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == stop_turn_id
                    and (f.get("data") or {}).get("phase") == "started"
                    for f in fs
                ),
            )
            wrong_stop = requests.post(
                f"{base}/api/workflows/agent/conversations/{rid}/stop",
                headers=headers,
                json={"turn_id": "c" * 32},
                timeout=5,
            ).json()
            assert wrong_stop == {"stopped": False}

            right_stop = requests.post(
                f"{base}/api/workflows/agent/conversations/{rid}/stop",
                headers=headers,
                json={"turn_id": stop_turn_id},
                timeout=5,
            ).json()
            assert right_stop == {"stopped": True}
            _collect_sse_frames(
                base,
                headers,
                since=since_stop,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == stop_turn_id
                    and (f.get("data") or {}).get("phase") == "stopped"
                    for f in fs
                ),
            )
            _wait_idle(rt, rid)
            assert rid in host.paused_goals

            # 3. Inter-round armed /goal gap: no local TurnLease is active, /stop pauses armed goal and returns True;
            # subsequent /stop when genuinely idle returns False.
            with host.cancel_lock:
                host.armed_goals.add(rid)
            gap_stop = requests.post(
                f"{base}/api/workflows/agent/conversations/{rid}/stop",
                headers=headers,
                json={"turn_id": stop_turn_id},
                timeout=5,
            ).json()
            assert gap_stop == {"stopped": True}

            idle_stop = requests.post(
                f"{base}/api/workflows/agent/conversations/{rid}/stop",
                headers=headers,
                json={"turn_id": stop_turn_id},
                timeout=5,
            ).json()
            assert idle_stop == {"stopped": False}


def test_ws_reconnect_rebinds_active_host_turns_deduplicates_replayed_seq_and_drops_unconfirmed(tmp_path: Path):
    """Reconnect within grace reattaches `active_host_turns` and deduplicates replayed `seq` frames; unconfirmed host turns fail cleanly."""
    with local_runtime(tmp_path) as rt:
        rt.dsh = dsh_daemon.DshBridge(rt, reconnect_grace_seconds=2.5, reattach_confirm_seconds=0.4)
        rt.dsh.enabled = True
        token = rt.dsh.bridge_token
        run = rt.workflows.create_run({
            "topic": "断线重连",
            "workflow": {"name": "重连测试", "steps": [{"id": "s1", "type": "llm_script"}]},
        })
        rid = run["id"]

        ws_app = FastAPI()

        @ws_app.websocket("/api/workflows/agent/dsh/bridge")
        async def _ep(ws: WebSocket):
            await rt.dsh.handle_websocket(ws)

        with serving(ws_app) as base:
            ws_uri = "ws://" + base[len("http://"):] + "/api/workflows/agent/dsh/bridge"

            # Scenario 1: WS drops mid-host_turn, reconnects with active_host_turns, replays seq 0..1, and finishes seq 2..3.
            tid_ok = "1" * 32

            async def host_blip_and_replay():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({
                        "type": "hello", "token": token, "pid": 8181, "host_profile": "desktop", "plugin_version": "1.5.0",
                    }))
                    ack1 = json.loads(await ws1.recv())
                    assert ack1["ok"] is True
                    await ws1.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 0,
                        "event": {"type": "started", "user": "桌面端长任务", "origin": "host", "model": "deepseek-chat"},
                    }))
                    await ws1.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 1,
                        "event": {"type": "text_delta", "text": "第一段，"},
                    }))
                    for _ in range(100):
                        if rt.harness_sessions.is_turn_active(rid):
                            break
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                async with websockets.connect(ws_uri) as ws2:
                    await ws2.send(json.dumps({
                        "type": "hello",
                        "token": token,
                        "pid": 8181,
                        "host_profile": "desktop",
                        "plugin_version": "1.5.0",
                        "active_host_turns": [{"session_id": rid, "turn_id": tid_ok}],
                    }))
                    ack2 = json.loads(await ws2.recv())
                    assert ack2["ok"] is True
                    assert ack2["active_host_turns"] == [{"session_id": rid, "turn_id": tid_ok}]
                    # Replay already-delivered seq 0 and seq 1 (must be deduplicated!), then send seq 2 and seq 3.
                    await ws2.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 0,
                        "event": {"type": "started", "user": "桌面端长任务", "origin": "host", "model": "deepseek-chat"},
                    }))
                    await ws2.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 1,
                        "event": {"type": "text_delta", "text": "第一段，"},
                    }))
                    await ws2.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 2,
                        "event": {"type": "text_delta", "text": "第二段完成。"},
                    }))
                    await ws2.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_ok, "seq": 3,
                        "event": {"type": "done", "message": "第一段，第二段完成。"},
                    }))
                    for _ in range(100):
                        if not rt.harness_sessions.is_turn_active(rid):
                            break
                        await asyncio.sleep(0.02)

            asyncio.run(host_blip_and_replay())
            _wait_idle(rt, rid)
            rows = copilot.recent_exchanges(tmp_path, rid)
            assert len(rows) == 1
            assert rows[0]["state"] == "done"
            assert rows[0]["answer"] == "第一段，第二段完成。"
            text_blocks = [b["text"] for b in rows[0]["blocks"] if b.get("type") == "text"]
            assert text_blocks == ["第一段，第二段完成。"]

            # Scenario 2: WS drops mid-host_turn and reconnects with active_host_turns=[] -> drops immediately with mid_turn_disconnect.
            tid_drop = "2" * 32

            async def host_blip_unconfirmed():
                async with websockets.connect(ws_uri) as ws1:
                    await ws1.send(json.dumps({
                        "type": "hello", "token": token, "pid": 8181, "host_profile": "desktop", "plugin_version": "1.5.0",
                    }))
                    await ws1.recv()
                    await ws1.send(json.dumps({
                        "type": "host_turn", "session_id": rid, "turn_id": tid_drop, "seq": 0,
                        "event": {"type": "started", "user": "中断任务", "origin": "goal", "model": "deepseek-chat"},
                    }))
                    for _ in range(100):
                        if rt.harness_sessions.is_turn_active(rid):
                            break
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                async with websockets.connect(ws_uri) as ws2:
                    await ws2.send(json.dumps({
                        "type": "hello",
                        "token": token,
                        "pid": 8181,
                        "host_profile": "desktop",
                        "plugin_version": "1.5.0",
                        "active_host_turns": [],
                    }))
                    ack2 = json.loads(await ws2.recv())
                    assert ack2["ok"] is True and "active_host_turns" not in ack2
                    for _ in range(100):
                        if not rt.harness_sessions.is_turn_active(rid):
                            break
                        await asyncio.sleep(0.02)

            asyncio.run(host_blip_unconfirmed())
            _wait_idle(rt, rid)
            rows_after = copilot.recent_exchanges(tmp_path, rid)
            assert len(rows_after) == 2
            assert rows_after[-1]["state"] == "error"
            assert rows_after[-1]["error_code"] == "host_disconnected"
            assert rows_after[-1]["error_reason"] == "mid_turn_disconnect"


def test_legacy_sqlite_migrates_agent_sessions_dsh_id_index_and_resolves_bijectively(tmp_path: Path):
    """Pre-upgrade SQLite DB without `dsh_session_id` column migrates cleanly with `agent_sessions_dsh_id` index."""
    priv = tmp_path / "private" / "workflow-harness"
    priv.mkdir(parents=True, exist_ok=True)
    db_path = priv / "state.sqlite3"
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            """CREATE TABLE agent_sessions (
                key TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                workspace TEXT NOT NULL DEFAULT 'workflow',
                run_id TEXT,
                message_count INTEGER NOT NULL DEFAULT 0,
                preview TEXT NOT NULL DEFAULT '',
                active INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        raw.execute(
            """INSERT INTO agent_sessions
               (key, scope, title, workspace, run_id, message_count, preview, active, updated_at, created_at)
               VALUES ('wr_legacy_bijective', 'wr_legacy_bijective', '旧会话', 'workflow', 'wr_legacy_bijective', 2, 'ok', 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"""
        )

    store = HarnessStore(tmp_path)
    try:
        indexes = {row["name"] for row in store.db.execute("PRAGMA index_list(agent_sessions)").fetchall()}
        assert "agent_sessions_dsh_id" in indexes
        assert store.resolve_session_by_dsh_id("wr_legacy_bijective")["key"] == "wr_legacy_bijective"
        forked = store.create_session(
            scope="wr_legacy_bijective",
            workspace="workflow",
            run_id="wr_legacy_bijective",
            title="分叉",
            dsh_session_id="dsh-native-uuid-42",
        )
        assert store.resolve_session_by_dsh_id("dsh-native-uuid-42")["key"] == forked["key"]
        # Once bound to `dsh-native-uuid-42`, passing raw Studio key `forked["key"]` as a DSH ID does not false-match.
        assert store.resolve_session_by_dsh_id(forked["key"]) is None
        assert store.resolve_session_by_dsh_id("unknown-foreign-dsh") is None
    finally:
        store.close()


def test_deleted_draft_or_composer_never_resurrects_and_deleting_session_blocks_ephemeral_tools(tmp_path: Path):
    """#17.1 & #17.2: Deleted/ghost wr_* & cr_* sessions never resurrect from late host_turns, and active deletion_guard blocks ephemeral ToolBridge fallback."""
    import pytest
    from draw_studio.workflows.composer_sessions import read_composer

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base, stateful_model(tmp_path, runtime=app.state.runtime, url=base) as (_, host):
            rt = app.state.runtime

            # 1. Unsaved draft conversation created via Studio turn, then deleted via HTTP API -> late in-flight host_turn MUST NOT resurrect it.
            draft_hex = "d" * 32
            draft_key = f"wr_{draft_hex}"
            since_d = rt.events.seq
            r_draft = requests.post(
                f"{base}/api/workflows/agent/turn",
                headers=headers,
                json={
                    "message": "先记录一轮草稿对话",
                    "draft_id": draft_hex,
                    "topic": "待删草稿",
                    "workflow": {"name": "待删", "steps": [{"id": "s1", "type": "llm_script"}]},
                    "turn_id": "1" * 32,
                },
                timeout=5,
            )
            assert r_draft.status_code == 202
            _collect_sse_frames(
                base,
                headers,
                since=since_d,
                topics="exchange",
                stop_when=lambda fs: any(
                    (f.get("data") or {}).get("turn_id") == "1" * 32
                    and (f.get("data") or {}).get("phase") == "done"
                    for f in fs
                ),
            )
            _wait_idle(rt, draft_key)
            assert rt.harness_store.get_session(draft_key) is not None

            del_draft = requests.delete(
                f"{base}/api/workflows/agent/conversations/{draft_key}",
                headers=headers,
                timeout=5,
            )
            assert del_draft.status_code == 200 and del_draft.json()["deleted"] is True

            # Late in-flight host_turn arriving right after DELETE completes must drop without recreating recent.json or agent_sessions.
            host.emit_host_turn(draft_key, "2" * 32, 0, {
                "type": "started", "user": "迟到的自动续跑", "origin": "goal", "model": "test",
            })
            host.emit_host_turn(draft_key, "2" * 32, 1, {
                "type": "text_delta", "text": "不应复活",
            })
            host.emit_host_turn(draft_key, "2" * 32, 2, {
                "type": "done", "message": "不应复活",
            })

            # 2. Synced composer session deleted via HTTP API -> late in-flight host_turn MUST NOT resurrect it.
            from draw_studio.workflows.composer_sessions import composer_stage_key
            comp_key = "cr_" + "e" * 32
            comp_rev = "f" * 32
            rt.harness_store.ensure_session(key=comp_key, scope=comp_key, workspace="image", title="待删创作台")
            sync_r = requests.post(
                f"{base}/api/workflows/agent/composer",
                headers=headers,
                json={
                    "claim": True,
                    "client": "a" * 32,
                    "workspace": "image",
                    "revision": comp_rev,
                    "composer": {"mode": "image", "revision": comp_rev, "prompt": "待删创作台"},
                },
                timeout=5,
            )
            assert sync_r.status_code == 200
            del_comp = requests.delete(
                f"{base}/api/workflows/agent/conversations/{comp_key}",
                headers=headers,
                timeout=5,
            )
            assert del_comp.status_code == 200 and del_comp.json()["deleted"] is True

            host.emit_host_turn(comp_key, "3" * 32, 0, {
                "type": "started", "user": "迟到的桌面端消息", "origin": "host", "model": "test",
            })
            host.emit_host_turn(comp_key, "3" * 32, 1, {
                "type": "done", "message": "不应复活创作台",
            })

            # Also verify brand-new ghost wr_<32hex> and cr_<32hex> that never existed in Studio are ignored.
            ghost_wr = "wr_" + "9" * 32
            ghost_cr = "cr_" + "8" * 32
            for gk, tid in ((ghost_wr, "4" * 32), (ghost_cr, "5" * 32)):
                host.emit_host_turn(gk, tid, 0, {"type": "started", "user": "幽灵会话", "origin": "host", "model": "test"})
                host.emit_host_turn(gk, tid, 1, {"type": "done", "message": "忽略"})

            deadline = time.monotonic() + 2.0
            while rt.dsh._host_turns and time.monotonic() < deadline:
                time.sleep(0.01)

            for dead_key in (draft_key, comp_key, ghost_wr, ghost_cr):
                assert not rt.harness_sessions.is_turn_active(dead_key)
                assert rt.harness_store.get_session(dead_key) is None
                assert read_composer(rt.harness_store, dead_key) is None
                assert copilot.recent_exchanges(tmp_path, dead_key) == []

            # 3. #17.2: While deletion_guard holds _deleting[active_comp] > 0, both an arriving host_turn + tool call
            # AND direct ephemeral tool calls fail closed with 409 session_busy instead of writing orphaned state.
            active_comp = "cr_" + "7" * 32
            rev_active = "6" * 32
            rt.harness_store.ensure_session(key=active_comp, scope=active_comp, workspace="image", title="删除保护中")
            requests.post(
                f"{base}/api/workflows/agent/composer",
                headers=headers,
                json={
                    "claim": True,
                    "client": "a" * 32,
                    "workspace": "image",
                    "revision": rev_active,
                    "composer": {"mode": "image", "revision": rev_active, "prompt": "删除保护中"},
                },
                timeout=5,
            ).raise_for_status()

            with rt.harness_sessions.deletion_guard([active_comp]):
                host.emit_host_turn(active_comp, "6" * 32, 0, {
                    "type": "started", "user": "删除中抢写", "origin": "host", "model": "test",
                })
                with pytest.raises(RuntimeError) as tool_exc:
                    host.tool(active_comp, "studio_generation", {
                        "op": "edit_composer", "spec": {"prompt": "越权写入"},
                    })
                assert '"code": "session_busy"' in str(tool_exc.value)

                with pytest.raises(RuntimeError) as op_exc:
                    host.tool(active_comp, "studio_generation", {
                        "op": "submit_image", "idempotency_key": "during-delete", "spec": {"prompt": "孤儿操作"},
                    })
                assert '"code": "session_busy"' in str(op_exc.value)

            assert read_composer(rt.harness_store, composer_stage_key("image"))["prompt"] == "删除保护中"
            assert rt.operations.list(active_comp, 20) == []

