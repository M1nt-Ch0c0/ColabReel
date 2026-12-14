"""Question answers and archived sessions across HTTP, NDJSON and the reverse bridge."""
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import requests

from draw_studio.application import create_app
from draw_studio.workflows.agent_tools import EditorTools
from draw_studio.workflows.harness_errors import HarnessError
from tests.harness_fixture import stateful_model
from tests.http_fixture import serving


class DshQuestionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        secret = root / "secret.env"
        secret.write_text("password=fixture\ntoken=fixture-only\n")
        self.stack.enter_context(patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}))
        app = create_app(root=root)
        self.url = self.stack.enter_context(serving(app))
        self.rt = app.state.runtime
        _, self.host = self.stack.enter_context(stateful_model(root, runtime=self.rt, url=self.url))
        self.key = "cr_" + "a" * 32
        self.turn_id = "b" * 32
        self.headers = {"Authorization": "Bearer fixture-only"}

    def request(self, path, body, auth=True):
        return requests.post(self.url + "/api/workflows/agent/" + path, json=body,
                             headers=self.headers if auth else {}, timeout=8)

    def test_http_answer_round_trip_rejects_wrong_turn_and_late_answers(self):
        with requests.post(self.url + "/api/workflows/agent/turn", headers=self.headers, stream=True,
                           json={"message": "ASK_QUESTION", "workspace": "image", "composer_scope": self.key,
                                 "turn_id": self.turn_id}, timeout=8) as stream:
            events = (json.loads(line) for line in stream.iter_lines())
            question = next(event for event in events if event["type"] == "question")
            body = {"turn_id": self.turn_id, "request_id": question["request_id"], "answers": [
                {"id": "style", "selected": ["写实"]},
                {"id": "elements", "selected": ["雨", "夜景"]},
                {"id": "note", "selected": [], "custom": "保持暖色光线"},
            ]}
            path = "conversations/" + self.key + "/answer"
            self.assertEqual(self.request(path, body, auth=False).status_code, 401)
            self.assertEqual(self.request(path, {**body, "turn_id": "c" * 32}).json()["details"]["reason"], "question_expired")
            self.assertEqual(self.request("conversations/cr_" + "d" * 32 + "/answer", body).json()["details"]["reason"], "question_expired")
            self.assertEqual(self.request(path, {**body, "answers": []}).status_code, 400)
            self.host.fail_answer_once = True
            self.assertEqual(self.request(path, body).json()["code"], "internal_error")
            self.assertEqual(self.request(path, body).json(), {"accepted": True})
            rest = list(events)
            self.assertEqual(next(e for e in rest if e["type"] == "question_resolved")["answers"], body["answers"])
            self.assertEqual(rest[-1]["type"], "done")
            self.assertEqual(self.host.answers[0]["answers"], body["answers"])
            self.assertEqual(self.request(path, body).json()["details"]["reason"], "question_expired")
            self.assertFalse(self.rt.dsh._questions)

    def test_stop_while_waiting_clears_pending_question(self):
        with requests.post(self.url + "/api/workflows/agent/turn", headers=self.headers, stream=True,
                           json={"message": "ASK_QUESTION", "workspace": "image", "composer_scope": self.key,
                                 "turn_id": self.turn_id}, timeout=8) as stream:
            events = (json.loads(line) for line in stream.iter_lines())
            next(event for event in events if event["type"] == "question")
            self.assertTrue(self.request("conversations/" + self.key + "/stop", {"turn_id": self.turn_id}).json()["stopped"])
            self.assertEqual(list(events)[-1]["code"], "turn_stopped")
            self.assertFalse(self.rt.dsh._questions)

    def test_archived_session_preserves_reason_in_stream(self):
        response = self.request("turn", {"message": "SESSION_ARCHIVED", "workspace": "image", "composer_scope": self.key})
        final = [json.loads(line) for line in response.iter_lines()][-1]
        self.assertEqual(final["code"], "model_error")
        self.assertEqual(final["reason"], "session_archived")
        self.assertIn("归档", final["message"])
        self.assertFalse(self.rt.harness_sessions.is_turn_active(self.key))

    def test_bridge_timeout_pauses_while_waiting_and_disconnect_cleans_up(self):
        editor = EditorTools(self.rt, {"workflow": {"name": "test", "steps": []}, "topic": ""}, scope=self.key, workspace="image")
        events = []
        with ThreadPoolExecutor() as pool:
            future = pool.submit(self.rt.dsh.run_turn, editor, self.key, self.turn_id, "ASK_QUESTION", [],
                                 events.append, threading.Event(), timeout_seconds=0.1, interactive_questions=True)
            deadline = time.monotonic() + 5
            while not any(e["type"] == "question" for e in events) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(any(e["type"] == "question" for e in events))
            # Exceed the bridge deadline including its transport allowance.
            time.sleep(2.3)
            self.assertFalse(future.done())
            self.rt.dsh.shutdown()
            with self.assertRaises(HarnessError) as raised:
                future.result(timeout=5)
            self.assertIn(raised.exception.code, ("host_disconnected", "plugin_unavailable"))
            self.assertFalse(self.rt.dsh._questions)

    def test_error_messages_propagate_from_stream_and_rpc_and_image_rejections(self):
        from draw_studio.workflows.dsh_daemon import _turn_error

        # 1. Stream error event propagates actionable message (instead of generic "模型这次没有回应")
        response = self.request("turn", {"message": "MODEL_FAIL", "workspace": "image", "composer_scope": self.key})
        final = [json.loads(line) for line in response.iter_lines()][-1]
        self.assertEqual(final["code"], "model_error")
        self.assertEqual(final["message"], "Model request failed")

        # 2. _turn_error preserves explicit message, redacts secrets, and explains attachment rejection when empty
        secret_err = _turn_error("model_error", "vision unsupported sk-secret123?token=abc")
        self.assertEqual(secret_err.code, "model_error")
        self.assertIn("vision unsupported", secret_err.message)
        self.assertNotIn("abc", secret_err.message)

        attach_err = _turn_error("model_error", None, has_images=True)
        self.assertEqual(attach_err.code, "model_error")
        self.assertIn("图片附件", attach_err.message)

        coded_err = _turn_error("attachment_unsupported", None, has_images=True)
        self.assertEqual(coded_err.code, "model_error")
        self.assertIn("attachment_unsupported", coded_err.message)
        self.assertEqual(coded_err.details.get("reason"), "attachment_unsupported")
