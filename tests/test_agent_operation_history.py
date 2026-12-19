"""Operation links through the HTTP timeline and streaming assistant turns."""
import asyncio
import json
import threading
import time

import pytest
import requests

from draw_studio.application import create_app
from draw_studio.workflows.copilot import _remember
from tests.harness_fixture import patch_env, stateful_model
from tests.http_fixture import serving


def _iter_sse_turn_events(sse_resp, turn_id: str):
    data_lines: list[str] = []
    for raw_line in sse_resp.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        if raw_line == "":
            if data_lines:
                frame = json.loads("\n".join(data_lines))
                data_lines = []
                body = frame.get("data") or {}
                if frame.get("topic") != "exchange" or body.get("turn_id") != turn_id:
                    continue
                phase = body.get("phase")
                if phase == "started":
                    yield {"type": "started"}
                elif phase == "delta" and isinstance(body.get("event"), dict):
                    yield body["event"]
                elif phase in ("done", "error", "stopped") and isinstance(body.get("result"), dict):
                    yield body["result"]
                    return
            continue
        if raw_line.startswith("data:"):
            data_lines.append(raw_line[len("data:"):].strip())


@pytest.mark.parametrize("outcome", ["done", "error", "stopped"])
def test_operations_stay_linked_to_the_turn(tmp_path, outcome):
    key, turn_id = "cr_" + "a" * 32, "b" * 32
    old_operation = "op_" + "f" * 24
    _remember(tmp_path, key, {"id": "legacy-turn", "user": "Old request", "answer": "Old reply",
                              "state": "done", "tools": [], "operation_id": old_operation})
    release = threading.Event()

    async def reply(payload, _emit):
        for variant in ("first", "second", "first"):
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_generation", {
                "op": "submit_image", "idempotency_key": variant, "spec": {"prompt": variant},
            })
        await asyncio.to_thread(release.wait, 10)
        if outcome == "error":
            raise RuntimeError("Model failed after submitting operations")
        return "Two variants are ready."

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-only\n")
    app = create_app(root=tmp_path)
    with (patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as url,
          stateful_model(tmp_path, runtime=app.state.runtime, url=url, turn_reply=reply) as (_, host),
          requests.Session() as http):
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture-only"
        base = url + "/api/workflows/agent/"
        conversation = base + "conversations/" + key

        def read(target):
            response = http.get(target, timeout=8)
            response.raise_for_status()
            return response.json()

        since = app.state.runtime.events.seq
        accepted = http.post(base + "turn", json={"workspace": "image", "conversation_key": key, "turn_id": turn_id,
                                                  "message": "Prepare two variants"}, timeout=8)
        assert accepted.status_code == 202
        with http.get(f"{url}/api/events?topics=exchange&since={since}", stream=True, timeout=8) as stream:
            stream.raise_for_status()
            events = _iter_sse_turn_events(stream, turn_id)
            touched = []
            try:
                for event in events:
                    if event["type"] == "tool" and event.get("operations"):
                        touched.extend(op["operation_id"] for op in event["operations"])
                        if len(touched) == 3:
                            break
                first, second, repeated = touched
                assert first == repeated != second
                timeline = read(conversation + "/timeline")
                pending = timeline["exchanges"][-1]
                assert timeline["writing"] and pending["state"] == "working"
                assert (pending["id"], pending["operation_ids"], pending["operation_id"]) == (turn_id, [first, second], first)
                if outcome == "stopped":
                    stopped = http.post(conversation + "/stop", json={"turn_id": turn_id}, timeout=8)
                    stopped.raise_for_status()
                    assert stopped.json()["stopped"]
            finally:
                release.set()
            final = list(events)[-1]

        if outcome == "done":
            assert [op["operation_id"] for op in final["operations"]] == [first, second]
        else:
            assert final["code"] == ("turn_stopped" if outcome == "stopped" else "model_error")
        timeline = read(conversation + "/timeline")
        legacy, saved = timeline["exchanges"]
        assert not timeline["writing"] and saved["state"] == outcome
        assert (legacy["operation_ids"], legacy["operation_id"]) == ([old_operation], old_operation)
        assert (saved["id"], saved["operation_ids"], saved["operation_id"]) == (turn_id, [first, second], first)
        rows = read(conversation)["exchanges"]
        assert [row["operation_ids"] for row in rows] == ([[old_operation], [first, second]] if outcome == "done" else [[old_operation]])
        ledger = read(base + "operations?scope_key=" + key)["operations"]
        assert {op["operation_id"]: op["state"] for op in ledger} == {first: "awaiting_approval", second: "awaiting_approval"}


def test_persisted_turn_completes_in_background_after_client_disconnect(tmp_path):
    release = threading.Event()
    turn_id = "c" * 32

    async def reply(payload, emit):
        await asyncio.to_thread(host.tool, payload["session_id"], "studio_edit_workflow", {
            "operations": [{"op": "set_topic", "text": "后台已更新主题"}],
        })
        await asyncio.to_thread(host.tool, payload["session_id"], "studio_generation", {
            "op": "submit_image", "idempotency_key": "bg-card", "spec": {"prompt": "bg shot", "width": 512, "height": 512},
        })
        await emit({"type": "text_delta", "text": "正在后台继续"})
        await asyncio.to_thread(release.wait, 10)
        return "正在后台继续——已完成。"

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-only\n")
    app = create_app(root=tmp_path)

    with (patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as url,
          stateful_model(tmp_path, runtime=app.state.runtime, url=url, turn_reply=reply) as (_, host),
          requests.Session() as http):
        run = app.state.runtime.workflows.create_run({
            "topic": "原始主题",
            "workflow": {"name": "后台续跑", "steps": [{"id": "refs", "type": "asset_input"}]},
        })
        key = run["id"]
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture-only"
        base = url + "/api/workflows/agent/"
        timeline_url = f"{base}conversations/{key}/timeline"

        def read(target):
            response = http.get(target, timeout=8)
            response.raise_for_status()
            return response.json()

        # Submit 202 turn, then drop the SSE stream mid-turn right after receiving text_delta.
        since = app.state.runtime.events.seq
        accepted = http.post(base + "turn", json={
            "workspace": "workflow", "run_id": key, "conversation_key": key, "turn_id": turn_id,
            "topic": run["topic"], "workflow": run["workflow"], "message": "切后台也要跑完",
        }, timeout=8)
        assert accepted.status_code == 202
        with http.get(f"{url}/api/events?topics=exchange&since={since}", stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for event in _iter_sse_turn_events(stream, turn_id):
                if event["type"] == "text_delta":
                    break
            stream.raw.close()

        # Give a moment after SSE client disconnect, then verify the turn is still running.
        time.sleep(0.1)
        live = read(timeline_url)
        assert live["writing"]
        pending = live["exchanges"][-1]
        assert pending["id"] == turn_id and pending["state"] == "working"
        assert pending["answer"] == "正在后台继续"
        assert len(pending["operation_ids"]) == 1
        assert [t["name"] for t in pending["tools"]] == ["studio_edit_workflow", "studio_generation"]

        release.set()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            done_timeline = read(timeline_url)
            if not done_timeline["writing"]:
                break
            time.sleep(0.1)
        assert not done_timeline["writing"]
        finished = done_timeline["exchanges"][-1]
        assert (finished["id"], finished["state"], finished["answer"]) == (turn_id, "done", "正在后台继续——已完成。")
        assert finished["operation_ids"] == pending["operation_ids"]
        updated_run = read(f"{url}/api/workflows/runs/{key}")["run"]
        assert updated_run["topic"] == "后台已更新主题"


def test_unsaved_workflow_edits_and_resolved_questions_persist_on_timeline(tmp_path):
    release = threading.Event()
    draft_id = "d" * 32
    key = f"wr_{draft_id}"
    edit_turn_id = "e" * 32
    question_turn_id = "f" * 32

    async def reply(payload, emit):
        await asyncio.to_thread(host.tool, payload["session_id"], "studio_edit_workflow", {
            "operations": [
                {"op": "set_topic", "text": "未保存草稿后台主题"},
                {"op": "add_step", "step_id": "script", "step_type": "llm_script", "name": "分镜脚本", "config": {"scene_count": 3}},
            ],
        })
        await asyncio.to_thread(host.tool, payload["session_id"], "studio_request_run", {})
        await emit({"type": "text_delta", "text": "正在后台编辑草稿"})
        await asyncio.to_thread(release.wait, 10)
        return "草稿已更新。"

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-only\n")
    app = create_app(root=tmp_path)

    with (patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as url,
          stateful_model(tmp_path, runtime=app.state.runtime, url=url, turn_reply=reply) as (_, host),
          requests.Session() as http):
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture-only"
        base = url + "/api/workflows/agent/"
        timeline_url = f"{base}conversations/{key}/timeline"

        def read(target):
            response = http.get(target, timeout=8)
            response.raise_for_status()
            return response.json()

        draft_workflow = {"id": "", "builtin": False, "name": "未命名工作流", "description": "", "steps": []}

        # 1. Unsaved workflow edit turn disconnects SSE mid-stream; final editor snapshot and run_request persist on /timeline.
        since1 = app.state.runtime.events.seq
        acc1 = http.post(base + "turn", json={
            "workspace": "workflow", "draft_id": draft_id, "conversation_key": key, "turn_id": edit_turn_id,
            "topic": "原始草稿", "workflow": draft_workflow, "message": "帮我搭一个三镜工作流",
        }, timeout=8)
        assert acc1.status_code == 202
        with http.get(f"{url}/api/events?topics=exchange&since={since1}", stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for event in _iter_sse_turn_events(stream, edit_turn_id):
                if event["type"] == "text_delta":
                    break
            stream.raw.close()

        time.sleep(0.1)
        assert read(timeline_url)["writing"]
        release.set()

        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            timeline = read(timeline_url)
            if not timeline["writing"]:
                break
            time.sleep(0.1)
        assert not timeline["writing"]
        edit_row = timeline["exchanges"][-1]
        assert (edit_row["id"], edit_row["state"]) == (edit_turn_id, "done")
        assert edit_row["editor"]["topic"] == "未保存草稿后台主题"
        assert [s["id"] for s in edit_row["editor"]["workflow"]["steps"]] == ["script"]
        assert edit_row["run_request"] == {"step_id": "", "single_step": False}

        # 2. Interactive question answered after SSE disconnect persists resolved outcome + answers on the completed exchange.
        since2 = app.state.runtime.events.seq
        acc2 = http.post(base + "turn", json={
            "workspace": "workflow", "draft_id": draft_id, "conversation_key": key, "turn_id": question_turn_id,
            "topic": "未保存草稿后台主题", "workflow": edit_row["editor"]["workflow"], "message": "ASK_QUESTION",
        }, timeout=8)
        assert acc2.status_code == 202
        with http.get(f"{url}/api/events?topics=exchange&since={since2}", stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for event in _iter_sse_turn_events(stream, question_turn_id):
                if event["type"] == "question":
                    break
            stream.raw.close()

        live = read(timeline_url)
        assert live["writing"]
        pending_q = live["exchanges"][-1]["questions"][0]
        assert pending_q["outcome"] is None

        submitted = [
            {"id": "style", "selected": ["写实"]},
            {"id": "elements", "selected": ["雨"]},
            {"id": "note", "selected": [], "custom": "电影质感"},
        ]
        ans = http.post(f"{base}conversations/{key}/answer", json={
            "turn_id": question_turn_id,
            "request_id": pending_q["request_id"],
            "answers": submitted,
        }, timeout=8)
        ans.raise_for_status()
        assert ans.json()["accepted"] is True

        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            done_timeline = read(timeline_url)
            if not done_timeline["writing"]:
                break
            time.sleep(0.1)
        assert not done_timeline["writing"]
        q_row = done_timeline["exchanges"][-1]
        assert (q_row["id"], q_row["state"]) == (question_turn_id, "done")
        assert len(q_row["questions"]) == 1
        persisted_q = q_row["questions"][0]
        assert persisted_q["request_id"] == pending_q["request_id"]
        assert persisted_q["outcome"] == "answered"
        assert persisted_q["answers"] == [
            {"id": "style", "selected": ["写实"], "custom": None},
            {"id": "elements", "selected": ["雨"], "custom": None},
            {"id": "note", "selected": [], "custom": "电影质感"},
        ]


def test_edits_and_composer_patches_survive_disconnect_after_worker_finishes(tmp_path):
    from draw_studio.workflows.agent_tools import EditorTools, editor_revision
    from draw_studio.workflows.composer_sessions import sync_composer
    from draw_studio.workflows.copilot import turn_events

    async def reply(payload, _emit):
        if payload["message"] == "EDIT_SAVED_RUN":
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "断流竞态不丢失主题"}],
            })
            return "已修改保存的工作流。"
        await asyncio.to_thread(host.tool, payload["session_id"], "studio_generation", {
            "op": "edit_composer", "spec": {"prompt": "雨夜霓虹", "width": 768},
        })
        return "已修改创作台。"

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-only\n")
    app = create_app(root=tmp_path)

    with (patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as url,
          stateful_model(tmp_path, runtime=app.state.runtime, url=url, turn_reply=reply) as (_, host)):
        rt = app.state.runtime
        # 1. Existing run: worker completes while stream is still open, then generator closes before consuming `done`.
        run = rt.workflows.create_run({
            "topic": "原始保存主题",
            "workflow": {"name": "竞态测试", "steps": [{"id": "refs", "type": "asset_input"}]},
        })
        run_rev = editor_revision(run)
        run_editor = EditorTools(
            rt, {"workflow": run["workflow"], "topic": run["topic"]},
            run_id=run["id"], scope=run["id"], revision=run_rev, workspace="workflow",
        )

        async def drop_after_worker_done(ed, prompt, rev, key, tid):
            gen = turn_events(ed, prompt, rev, key, tid, session_scope=key)
            first = await gen.__anext__()
            assert first["type"] == "started"
            deadline = time.monotonic() + 8
            while rt.harness_sessions.is_turn_active(key) and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert not rt.harness_sessions.is_turn_active(key)
            await gen.aclose()

        asyncio.run(drop_after_worker_done(run_editor, "EDIT_SAVED_RUN", run_rev, run["id"], "1" * 32))
        assert rt.workflows.get_run(run["id"])["topic"] == "断流竞态不丢失主题"

        # 2. Composer patch (both with and without composer_client): closing before `done` preserves patch in sync_composer.
        from draw_studio.workflows.composer_sessions import composer_stage_key
        img_stage = composer_stage_key("image")
        for idx, client_id in enumerate(("a" * 32, "")):
            with rt.harness_store.transaction() as db:
                db.execute("DELETE FROM agent_composers WHERE key = ?", (img_stage,))
            scope = f"cr_{str(idx + 2) * 32}"
            rev0 = f"{idx + 4}" * 32
            composer_ctx = {"mode": "image", "revision": rev0, "prompt": "旧提示词"}
            comp_editor = EditorTools(
                rt, {"workflow": {"name": "工作流", "description": "", "default_topic": "", "steps": []}, "topic": ""},
                scope=scope, workspace="image", composer=composer_ctx,
            )
            comp_editor.composer_client = client_id
            asyncio.run(drop_after_worker_done(comp_editor, "EDIT_COMPOSER", None, scope, f"{idx + 6}" * 32))
            sync_client = client_id or ("9" * 32)
            synced = sync_composer(rt.harness_store, img_stage, sync_client, rev0, "image", composer_ctx, claim=True)
            assert "patch" in synced, synced
            assert synced["patch"]["changes"]["prompt"] == "雨夜霓虹"
            assert synced["patch"]["changes"]["width"] == 768
            assert sync_composer(rt.harness_store, img_stage, sync_client, synced["patch"]["revision"], "image") == {}

        # 3. Connected browser client receives composer_patch_revision and acknowledges it cleanly with zero duplicate delivery.
        with rt.harness_store.transaction() as db:
            db.execute("DELETE FROM agent_composers WHERE key = ?", (img_stage,))
        scope_ok = "cr_" + "8" * 32
        client_ok = "b" * 32
        rev_ok = "c" * 32
        ctx_ok = {"mode": "image", "revision": rev_ok, "prompt": "旧提示词"}
        ed_ok = EditorTools(
            rt, {"workflow": {"name": "工作流", "description": "", "default_topic": "", "steps": []}, "topic": ""},
            scope=scope_ok, workspace="image", composer=ctx_ok,
        )
        ed_ok.composer_client = client_ok

        async def collect_done():
            events = [ev async for ev in turn_events(ed_ok, "EDIT_COMPOSER", None, scope_ok, "7" * 32, session_scope=scope_ok)]
            return events[-1]

        done_ev = asyncio.run(collect_done())
        assert done_ev["type"] == "done"
        assert done_ev["composer_patch"]["changes"]["prompt"] == "雨夜霓虹"
        staged_rev = done_ev.get("composer_patch_revision")
        assert isinstance(staged_rev, str) and len(staged_rev) == 32
        assert sync_composer(rt.harness_store, img_stage, client_ok, staged_rev, "image") == {}


