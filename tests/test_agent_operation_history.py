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

        def read(url):
            response = http.get(url, timeout=8)
            response.raise_for_status()
            return response.json()

        with http.post(base + "turn", json={"workspace": "image", "composer_scope": key, "turn_id": turn_id,
                                            "message": "Prepare two variants"}, stream=True, timeout=8) as stream:
            stream.raise_for_status()
            events = (json.loads(line) for line in stream.iter_lines())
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

        # Simulate mobile Safari dropping the HTTP stream right after receiving the first tool operation.
        with http.post(base + "turn", json={
            "workspace": "workflow", "run_id": key, "conversation_key": key, "turn_id": turn_id,
            "topic": run["topic"], "workflow": run["workflow"], "message": "切后台也要跑完",
        }, stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                event = json.loads(line)
                if event["type"] == "text_delta":
                    break
            stream.raw.close()

        # Give the ASGI generator a moment to observe the disconnect, then verify the turn is still running.
        time.sleep(0.3)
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

        # 1. Unsaved workflow edit turn disconnects mid-stream; final editor snapshot and run_request persist on /timeline.
        with http.post(base + "turn", json={
            "workspace": "workflow", "draft_id": draft_id, "conversation_key": key, "turn_id": edit_turn_id,
            "topic": "原始草稿", "workflow": draft_workflow, "message": "帮我搭一个三镜工作流",
        }, stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                if json.loads(line)["type"] == "text_delta":
                    break
            stream.raw.close()

        time.sleep(0.2)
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

        # 2. Interactive question answered after disconnect persists resolved outcome + answers on the completed exchange.
        with http.post(base + "turn", json={
            "workspace": "workflow", "draft_id": draft_id, "conversation_key": key, "turn_id": question_turn_id,
            "topic": "未保存草稿后台主题", "workflow": edit_row["editor"]["workflow"], "message": "ASK_QUESTION",
        }, stream=True, timeout=8) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                if json.loads(line)["type"] == "question":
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

