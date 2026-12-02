"""Operation links through the HTTP timeline and streaming assistant turns."""
import asyncio
import json
import threading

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
