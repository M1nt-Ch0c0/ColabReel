"""HTTP contract tests for the React client. All media, credentials and upstreams are local fixtures."""
import asyncio
import base64
import io
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import requests
from PIL import Image

ROOT = Path(sys.argv[1]).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import create_app
from draw_studio.api import workflows as workflow_api
from draw_studio.colab.client import ColabBackend
from draw_studio.llm import Providers
from draw_studio.proxy import ProxyProfiles
from draw_studio.workflows.engine import WorkflowEngine
from draw_studio.workflows.agent_bridge import ToolBridge
from draw_studio.workflows.agent_tools import TOOLS, editor_revision
from tests.harness_fixture import stateful_model
from tests.http_fixture import gateway, mp4, png, serving


def fixture_dist(root: Path) -> Path:
    dist = root / "fixture-dist"
    assets = dist / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "index-12345678.js").write_text("export {}\n", encoding="utf-8")
    (assets / "index-12345678.css").write_text("body {}\n", encoding="utf-8")
    (dist / "index.html").write_text(
        '<!doctype html><div id="root"></div>'
        '<script type="module" src="./assets/index-12345678.js"></script>'
        '<link rel="stylesheet" href="./assets/index-12345678.css">',
        encoding="utf-8",
    )
    return dist


def test_health_starts_without_contacting_colab():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret.env"
        secret.write_text("password=fixture-password\ntoken=fixture-token\n")
        with patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), \
             patch.object(ColabBackend, "status_report", side_effect=TimeoutError) as status_report, \
             serving(create_app(root=root)) as url, requests.Session() as session:
            session.trust_env = False
            response = session.get(url + "/healthz", timeout=5)
            assert response.status_code == 200
            assert response.json()["ok"] is True
            status_report.assert_not_called()


def test_favicon_returns_204_without_auth():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret.env"
        secret.write_text("password=fixture-password\ntoken=fixture-token\n")
        with patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), \
             serving(create_app(root=root)) as url, requests.Session() as session:
            session.trust_env = False
            for method in ("GET", "HEAD"):
                response = session.request(method, url + "/favicon.ico", timeout=5)
                assert response.status_code == 204
                assert response.content == b""


def test_missing_dist_returns_503():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        secret = root / "secret.env"
        secret.write_text("password=fixture-password\ntoken=fixture-token\n")
        with patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), \
             serving(create_app(root=root, dist=root / "missing-dist")) as url, requests.Session() as session:
            session.trust_env = False
            response = session.get(url + "/", timeout=5)
            assert response.status_code == 503
            body = response.json()
            assert set(body) == {"error", "code", "details"}
            assert body["code"] == "service_unavailable"


class WebTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        secret = self.root / "secret.env"
        secret.write_text("password=fixture-password\ntoken=fixture-token\n")
        self.stack.enter_context(patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}))
        self.app = create_app(root=self.root, dist=fixture_dist(self.root))
        self.url = self.stack.enter_context(serving(self.app))
        self.s = self.app.state.runtime
        self.http = self.stack.enter_context(requests.Session())
        self.http.trust_env = False

    def assert_error_envelope(self, response, expected_code=None):
        body = response.json()
        self.assertEqual(set(body), {"error", "code", "details"}, body)
        self.assertIsInstance(body["error"], str)
        self.assertTrue(body["error"])
        self.assertIsInstance(body["code"], str)
        self.assertIsInstance(body["details"], dict)
        if expected_code is not None:
            self.assertEqual(body["code"], expected_code, body)
        return body

    def req(self, method, path, *, expected=200, auth=True, **kw):
        headers = kw.pop("headers", {})
        if auth:
            headers = {"Authorization": "Bearer fixture-token", **headers}
        # Starting the companion dsh-web daemon or running a streamed turn can take several seconds on a cold runner.
        slow = method == "POST" and (path == "/api/workflows/agent/turn" or path.startswith("/api/workflows/agent/dsh"))
        response = self.http.request(method, self.url + path, headers=headers, timeout=(5, 45 if slow else 5),
                                     allow_redirects=False, **kw)
        self.assertEqual(response.status_code, expected, (method, path, response.status_code, response.text[:160]))
        return response

    def test_release_invalidates_an_inflight_held_assignment_list(self):
        lookup, resume = threading.Event(), threading.Event()
        releasing, unassign = threading.Event(), threading.Event()
        assignments = {ep: SimpleNamespace(endpoint=ep, accelerator="A100", machine_shape="HIGH_RAM")
                       for ep in ("first", "second")}
        used = []

        def sessions():
            snapshot = dict(assignments)
            lookup.set()
            assert resume.wait(5)
            return snapshot

        def release(ep):
            releasing.set()
            assert unassign.wait(5)
            del assignments[ep]
            return True, ["A100"]

        with patch.object(self.s.colab, "has_credentials", return_value=True), \
             patch.object(self.s.colab, "held_gpu_sessions", side_effect=sessions), \
             patch.object(self.s.colab, "release_endpoint", side_effect=release), \
             patch.object(self.s.colab, "upload_file"), \
             patch.object(self.s.colab, "execute_code", side_effect=lambda session, *a, **k: used.append(session.endpoint)), \
             patch.object(self.s.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(png())):
            payload = {"prompt": "held", "held_only": True}
            job = self.req("POST", "/api/generate", json=payload, expected=202).json()["jobs"][0]
            try:
                self.assertTrue(lookup.wait(3))
                pinned = self.req("POST", "/api/generate", json=dict(payload, runtime_endpoint="second"),
                                  expected=202).json()["jobs"][0]
                conflict = self.req("POST", "/api/release", json={"endpoint": "second"}, expected=409)
                self.assertIn(pinned["id"], conflict.json()["error"])
                self.req("DELETE", "/api/queue/" + pinned["id"])
                with ThreadPoolExecutor(1) as pool:
                    future = pool.submit(self.req, "POST", "/api/release", json={"endpoint": "first"})
                    try:
                        self.assertTrue(releasing.wait(3))
                        self.assertEqual(self.s.studio.snapshot()["releasing_endpoints"], ["first"])
                        self.req("POST", "/api/generate", json=dict(payload, runtime_endpoint="first"), expected=409)
                    finally:
                        unassign.set()
                    self.assertTrue(future.result().json()["released"])
            finally:
                unassign.set()
                resume.set()
            result = self.s.studio.wait_for_job(job["id"], timeout=8)
            self.assertEqual((result["status"], result["runtime_endpoint"], used), ("done", "second", ["second"]))
            self.req("POST", "/api/release", json={"endpoint": ""}, expected=400)
            self.req("POST", "/api/release", json={"name": "external"}, expected=400)

    def test_json_success_responses_publish_their_shape(self):
        spec = self.app.openapi()
        missing = []
        for path, methods in spec["paths"].items():
            for method, operation in methods.items():
                for code, response in operation["responses"].items():
                    media = response.get("content", {}).get("application/json")
                    if code.startswith("2") and media is not None and not media.get("schema"):
                        missing.append((method, path, code))
        self.assertEqual(missing, [])
        models = spec["components"]["schemas"]
        for name, fields in {"GenerationResult": {"jobs", "ok"}, "Queue": {"current", "history", "queue"},
                             "GalleryPage": {"rounds", "rev", "stats", "total"}}.items():
            self.assertTrue(fields <= set(models[name]["required"]))

    def test_chat_images_stay_scoped_and_generation_requires_approval(self):
        prefix = "/api/workflows/agent"
        scope = "cr_" + "b" * 32
        chat = prefix + "/conversations/" + scope
        raw = png((9, 8))

        def upload(data, mime="image/png"):
            return {"name": "frame", "data_url": f"data:{mime};base64," + base64.b64encode(data).decode()}

        def turn(images, message="look", expected=200):
            return self.req("POST", prefix + "/turn", expected=expected, json={
                "workspace": "image", "composer_scope": scope, "message": message, "images": images,
            })

        with stateful_model(self.root, runtime=self.s, url=self.url):
            before = self.s.studio.refs_report()
            for images in ([upload(raw, "image/jpeg")], [upload(b"broken")], [upload(raw, "image/svg+xml")],
                           [upload(png((4001, 4200)))], [upload(raw.ljust(3 * 1024 * 1024, b"x"))] * 3):
                self.assertEqual(turn(images, expected=400).json()["code"], "media_invalid")
            self.assertEqual(self.req("GET", chat + "/timeline").json()["exchanges"], [])
            message = "USE_CREATIVE_TOOL " + json.dumps(["studio_generation", {
                "op": "submit_image", "idempotency_key": "chat-frame", "spec": {"prompt": "Evening light"},
            }])
            result = json.loads(turn([upload(raw)], message).content.splitlines()[-1])
            self.assertEqual(result["operations"][0]["state"], "awaiting_approval")
            self.assertIsNone(result["operations"][0]["items"][0]["job_id"])
            self.assertEqual(self.s.studio.refs_report(), before)
            ref, = result["attachments"]
            self.assertEqual(self.req("GET", chat).json()["exchanges"][-1]["attachments"], [ref])
            path = chat + "/images/" + ref["id"]
            self.assertEqual(self.req("GET", path).content, raw)
            self.req("GET", path, auth=False, expected=401)
            self.req("GET", path.replace(scope, "as_" + "c" * 32), expected=404)
            self.req("DELETE", chat)
            self.req("GET", path, expected=404)

    def test_harness_operation_and_composer_live_contract(self):
        prefix = "/api/workflows/agent"
        scope = "cr_" + "a" * 32
        revision = "b" * 32
        self.assert_error_envelope(self.req("GET", prefix + "/operations", auth=False, expected=401), "unauthorized")
        source = self.req("POST", "/api/rounds/import?kind=image&name=Sunset", data=png()).json()["id"]
        mask_body = {"source_id": source, "strokes": [{"size": .08, "points": [[.3, .4], [.4, .4]]}]}
        mask = self.req("POST", prefix + "/masks", json=mask_body, expected=201).json()
        self.assertEqual(self.req("GET", prefix + "/masks/" + mask["mask_id"]).json(), mask)
        self.assertEqual(self.req("POST", prefix + "/masks", json={**mask_body, "source_id": "999"}, expected=400).json()["code"], "media_invalid")

        def turn(name, args):
            response = self.req("POST", prefix + "/turn", json={
                "workspace": "image", "composer_scope": scope, "composer": {"prompt": "Blue light", "revision": revision},
                "message": "USE_CREATIVE_TOOL " + json.dumps([name, args]),
            })
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(events[-1]["type"], "done", events)
            tool = next(item for item in events if item["type"] == "tool" and item["ok"] is not None)
            self.assertTrue(tool["ok"], events)
            if "op" in args:
                self.assertEqual(tool["op"], args["op"])
            return tool, events[-1]

        with stateful_model(self.root, runtime=self.s, url=self.url) as (base, provider):
            self.s.studio.llm.save(kind="openai", name="Fixture", base_url_value=base, api_key="model-fixture-key", models=["test"])
            event, edited = turn("studio_generation", {"op": "edit_composer", "spec": {"width": 1010}})
            composer_patch = edited["composer_patch"]
            self.assertEqual(composer_patch, event["composer_patch"])
            self.assertEqual((composer_patch["base_revision"], composer_patch["changes"]["width"]), (revision, 1024))
            event, created = turn("studio_generation", {"op": "submit_image", "idempotency_key": "scene-a",
                                                         "spec": {"mask_id": mask["mask_id"], "count": 2}})
            op, = created["operations"]
            self.assertEqual(event["operations"], [op])
            self.assertEqual((op["scope_key"], op["state"]), (scope, "awaiting_approval"))
            self.assertFalse(self.s.studio.snapshot()["queue"])
            url = prefix + "/operations/" + op["operation_id"]
            self.assertEqual(self.req("GET", prefix + "/operations?scope_key=cr_" + "a" * 32).json()["operations"], [op])
            other_ops = self.req("GET", prefix + "/operations?scope_key=cr_" + "b" * 32).json()
            self.assertEqual(other_ops["operations"], [])
            self.assertTrue(isinstance(other_ops.get("revision"), str) and other_ops["revision"])
            for ref in op["references"]:
                self.req("GET", "/" + ref["thumb"])
            self.assertEqual(self.req("POST", url + "/approve", json={}, expected=400).json()["code"], "colab_unauthed")
            with patch.object(self.s.colab, "has_credentials", return_value=True), \
                 patch.object(self.s.studio, "_runner", SimpleNamespace(is_alive=lambda: True)):
                approved = self.req("POST", url + "/approve", json={}).json()
                self.assertEqual(self.req("POST", url + "/approve", json={}).json(), approved)
                self.assertEqual([item["state"] for item in approved["items"]], ["queued", "queued"])
                first, second = [item["job_id"] for item in approved["items"]]
                with self.s.studio._lock:
                    work = self.s.studio._queue.popleft()
                    work.update(status="done", round_id=source)
                    self.s.studio._remember_job(work)
                    work = self.s.studio._queue.popleft()
                    work.update(status="error", error="fixture")
                    self.s.studio._remember_job(work)
                partial = self.req("GET", url).json()
                self.assertEqual((partial["state"], partial["done"]), ("partial", 1))
                retried = self.req("POST", url + "/retry-failed", json={"item_keys": ["1", "2"]}).json()
                self.assertEqual(retried["items"][0]["job_id"], first)
                self.assertNotEqual(retried["items"][1]["job_id"], second)
                canceled = self.req("POST", url + "/cancel", json={}).json()
                self.assertEqual([i["state"] for i in canceled["items"]], ["done", "canceled"])
            history = self.req("GET", prefix + "/conversations/" + scope).json()["exchanges"]
            self.assertEqual(history[-1]["operation_id"], op["operation_id"])

            _, rewrite = turn("studio_rewrite_prompt", {"instruction": "Warmer shadows"})
            proposal, = rewrite["proposals"]
            adopt = prefix + "/proposals/" + proposal["proposal_id"] + "/composer-apply"
            current = {"workspace": "image", "prompt": "Blue light"}
            self.assertEqual(self.req("POST", adopt, json={**current, "prompt": "New edit"}, expected=409).json()["code"], "shot_conflict")
            written = self.req("POST", adopt, json=current).json()
            self.assertEqual(written["prompt"], proposal["after"][0]["text"])
            undo = prefix + "/undo/" + written["proposal"]["undo_id"] + "/composer"
            self.assertEqual(self.req("POST", undo, json={**current, "prompt": written["prompt"]}).json()["prompt"], "Blue light")
            self.assertEqual(self.req("GET", prefix + "/conversations/" + scope).json()["exchanges"][-1]["proposals"][0]["status"], "undone")

    def test_direct_dsh_turn_shares_the_browser_composer(self):
        scope = "cr_" + uuid.uuid4().hex
        client = uuid.uuid4().hex
        revision = uuid.uuid4().hex
        prompt = "镜头沿着山脊移动" * 100
        context = {"mode": "image", "revision": revision, "prompt": prompt}
        route = f"/api/workflows/agent/conversations/{scope}/composer"

        def sync(rev, **extra):
            return self.req("POST", route, json={"client": client, "workspace": "image", "revision": rev, **extra}).json()

        with stateful_model(self.root, runtime=self.s, url=self.url) as (_, host):
            res = self.req("POST", "/api/workflows/agent/turn", json={
                "workspace": "image", "composer_scope": scope, "composer_client": client, "composer": context,
                "message": 'USE_CREATIVE_TOOL ["studio_read_context",{}]',
            })
            done = json.loads(res.content.splitlines()[-1])
            self.assertEqual(json.loads(done["message"])["composer"]["prompt"], prompt)
            self.assertEqual(host.tool(scope, "studio_generation", {"op": "prepare"})["parameters"]["prompt"], prompt)

            def edit(spec):
                return host.tool(scope, "studio_generation", {"op": "edit_composer", "spec": spec})

            for spec in ({"prompt": "测试"}, {"prompt": "x"}, {"mode": "image", "prompt": "x"},
                         {"prompt": "x", "width": 768, "height": 768}, {"mask_id": None}):
                self.assertEqual(edit(spec)["delivery"], "pending_browser")
            before = host.tool(scope, "studio_read_context", {})
            self.assertEqual((before["workspace"], before["composer"]["prompt"]), ("image", "x"))
            self.assertEqual(host.tool(scope, "studio_generation", {"op": "prepare"})["parameters"]["prompt"], "x")
            # An unrelated session and another tab must not receive this draft.
            self.assertIsNone(host.tool("independent", "studio_read_context", {})["composer"])
            self.assertGreater(sync(revision, client=uuid.uuid4().hex)["retry_after_ms"], 0)
            patch1 = sync(revision)["patch"]
            self.assertEqual(patch1["changes"], {"prompt": "x", "mode": "image", "width": 768, "height": 768, "mask_id": None})
            edit({"negative": "水印"})
            self.assertEqual(sync(revision)["patch"], patch1)  # response lost before the browser acknowledged it
            patch2 = sync(patch1["revision"])["patch"]
            self.assertEqual((patch2["base_revision"], patch2["changes"]), (patch1["revision"], {"negative": "水印"}))
            self.assertEqual(sync(patch2["revision"]), {})
            edit({"prompt": "DSH 改动"})
            manual = {**context, "revision": uuid.uuid4().hex, "prompt": "手动修改"}
            self.assertEqual(sync(manual["revision"], composer=manual), {"conflict": True})
            self.assertEqual(host.tool(scope, "studio_read_context", {})["composer"], manual)
            for tool, args, field in (("studio_generation", {"op": "prepare", "spec": {"negative": []}}, "spec.negative"),
                                      ("studio_read_workflow", {}, "workspace")):
                with self.assertRaises(RuntimeError) as error:
                    host.tool(scope, tool, args)
                details = json.loads(str(error.exception))["details"]
                self.assertIn(field, details["fields"])
                self.assertTrue(details["reason"])
                if field == "workspace":
                    self.assertIn("studio_read_context", details["hint"])

    def test_reopened_composer_can_publish_offline_edits_after_the_previous_tab_closes(self):
        scope = "cr_" + uuid.uuid4().hex
        route = f"/api/workflows/agent/conversations/{scope}/composer"
        old = {"client": uuid.uuid4().hex, "workspace": "image", "revision": uuid.uuid4().hex, "claim": True}
        new = {**old, "client": uuid.uuid4().hex, "revision": uuid.uuid4().hex}

        def sync(tab, prompt=None):
            snapshot = {"mode": "image", "revision": tab["revision"], "prompt": prompt}
            return self.req("POST", route, json={**tab, **({"composer": snapshot} if prompt else {})}).json()

        with stateful_model(self.root, runtime=self.s, url=self.url) as (_, host):
            self.assertEqual(sync(old, "Original"), {})
            self.assertGreater(sync(new, "Edited offline")["retry_after_ms"], 0)
            with patch("draw_studio.workflows.composer_sessions.time", return_value=time.time() + 30):
                self.assertIn("retry_after_ms", sync({**new, "claim": False}, "Stale tab"))
                self.assertEqual(sync(new), {"needs_snapshot": True})
                self.assertEqual(sync(new, "Edited offline"), {})
                self.assertGreater(sync(old, "Original")["retry_after_ms"], 0)
                prepared = host.tool(scope, "studio_generation", {"op": "prepare"})
                self.assertEqual(prepared["parameters"]["prompt"], "Edited offline")
                host.tool(scope, "studio_generation", {"op": "edit_composer", "spec": {"prompt": "Received"}})
                self.assertEqual(sync(new)["patch"]["changes"]["prompt"], "Received")

    def test_inspected_remote_asset_downloads_original(self):
        data = png()
        rid = self.req("POST", "/api/rounds/import?kind=image&name=Frame", data=data).json()["id"]
        original = self.req("GET", "/api/rounds/" + rid).content
        with stateful_model(self.root, runtime=self.s, url=self.url) as (_, host):
            asset = host.tool("dsh-media", "studio_inspect_asset", {"round_id": rid})
        self.assertEqual(asset["media_url"], self.url + "/" + asset["download_path"])
        path = "/" + asset["download_path"]
        response = self.req("GET", path, auth=False)
        self.assertEqual(response.content, original)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.req("HEAD", path, auth=False)
        self.req("GET", "/api/rounds/" + rid, auth=False, expected=401)
        self.req("GET", path.replace(f"/{rid}?", "/999?"), auth=False, expected=401)
        self.req("DELETE", path, auth=False, expected=401)
        with patch("draw_studio.workflows.asset_download.time.time", return_value=time.time() + 301):
            self.req("GET", path, auth=False, expected=401)

    def test_dsh_host_uses_the_run_bound_to_the_conversation(self):
        request_id = uuid.uuid4().hex
        scope = f"wr_{request_id}"
        sessions = "/api/workflows/agent/sessions"
        first = self.req("POST", sessions, json={"scope": scope}).json()
        second = self.req("POST", sessions, json={"scope": scope}).json()
        self.assertEqual(first["key"], scope)
        self.assertTrue(second["key"].startswith("as_"))
        bridge = ToolBridge(runtime=self.s)
        host = {"session_id": second["key"]}
        self.assertEqual(bridge.handle("/context", host)["steps"], [])

        run = self.req("POST", "/api/workflows/runs", json={
            "request_id": request_id, "topic": "Saved topic",
            "workflow": {"name": "Shared run", "steps": [{"id": "script", "type": "llm_script"}]},
        }, expected=201).json()["run"]
        self.assertEqual(self.s.harness_store.get_session(second["key"])["run_id"], run["id"])
        context = bridge.handle("/context", host)
        self.assertEqual([step["id"] for step in context["steps"]], ["script"])
        self.assertEqual(context["revision"], editor_revision(run))
        bridge.handle("/tool", {**host, "name": "studio_edit_workflow", "args": {"operations": [
            {"op": "set_topic", "text": "Edited from the second conversation"},
        ]}})
        first_context = bridge.handle("/context", {"session_id": first["key"]})
        self.assertEqual(first_context["topic"], "Edited from the second conversation")

        other = self.req("POST", "/api/workflows/runs", json={
            "topic": "Other run", "workflow": run["workflow"],
        }, expected=201).json()["run"]
        mismatched = self.req("POST", sessions, json={"scope": scope, "run_id": other["id"]}).json()
        context = bridge.handle("/context", {"session_id": mismatched["key"]})
        self.assertEqual(context["topic"], first_context["topic"])
        self.assertEqual(context["revision"], first_context["revision"])

    def test_prompt_turns_are_visible_in_the_selected_conversation(self):
        agent = "/api/workflows/agent"
        scope = "cr_" + uuid.uuid4().hex
        sessions = agent + "/sessions"
        def choose(scope, workspace):
            self.req("POST", sessions, json={"scope": scope, "workspace": workspace})
            return self.req("POST", sessions, json={"scope": scope, "workspace": workspace}).json()["key"]

        def history(key, *, timeline=True):
            path = f"{agent}/conversations/{key}"
            return self.req("GET", path + ("/timeline" if timeline else "")).json()["exchanges"]

        key = choose(scope, "image")
        body = {"composer_scope": scope, "conversation_key": key, "text": "HOLD_ACTIVE_TURN"}
        with stateful_model(self.root, runtime=self.s, url=self.url) as (_, host), ThreadPoolExecutor() as pool:
            waiting = pool.submit(self.req, "POST", "/api/prompt", json=body)
            try:
                self.assertTrue(host.held.wait(3))
                row, = history(key)
                self.assertEqual(row["state"], "working")
                self.assertEqual(history(key, timeline=False), [])
                self.assertIn("HOLD_ACTIVE_TURN", row["user"])
                self.assertEqual(history(scope), [])
                self.assertIn(row["instructions"], host.requests[-1][-1]["content"])
                read_history = workflow_api.recent_exchanges

                def complete_during_read(root, conversation):
                    rows = read_history(root, conversation)
                    host.release.set()
                    waiting.result(timeout=3)
                    return rows

                with patch.object(workflow_api, "recent_exchanges", side_effect=complete_during_read):
                    crossing, = history(key)
                    self.assertEqual(crossing["id"], row["id"])
            finally:
                host.release.set()
            self.assertEqual(waiting.result().json()["prompt"], "late")
            self.assertEqual(history(key)[0]["answer"], "late")
            self.assertEqual(history(key, timeline=False)[0]["state"], "done")

            self.req("POST", "/api/prompt", json={**body, "text": "MODEL_FAIL"}, expected=502)
            self.assertEqual([row["state"] for row in history(key)], ["done", "error"])
            self.assertEqual([row["state"] for row in history(key, timeline=False)], ["done"])

            run = self.s.workflows.create_run({"topic": "空舞台", "workflow": {"steps": [
                {"id": "stage", "type": "llm_script", "config": {"scene_count": 1}},
                {"id": "motion", "type": "h3_prompt", "config": {"scenes_from": "stage", "workflow": "t2va"}},
            ]}})
            rid = run["id"]
            run_key = choose(rid, "workflow")
            self.req("POST", f"/api/workflows/runs/{rid}/start", json={}, expected=202)
            for _ in range(100):
                run = self.s.workflows.get_run(rid)
                if run["status"] in {"done", "error"}:
                    break
                time.sleep(.05)
            self.assertEqual(run["status"], "done", run["error"])
            board, motion = history(run_key)
            self.assertIn('"scenes"', board["instructions"])
            self.assertEqual(json.loads(board["answer"])["scenes"][0]["keyframe_prompt"], "空舞台的全景")
            self.assertEqual(run["step_states"]["motion"]["output"]["items"][0]["video_prompt"], motion["answer"])
            self.assertEqual(history(rid), [])
            self.assertEqual(len(host.session_history[run_key]), 4)
            self.req("POST", "/api/prompt", json={**body, "conversation_key": run_key}, expected=400)

    def test_timeline_keeps_polling_until_the_shot_proposal_is_saved(self):
        run = self.s.workflows.create_run({"workflow": {"steps": [{"id": "script", "type": "llm_script"}]}})
        rid = run["id"]
        self.s.workflows.update_step_output(rid, "script", {"scenes": [
            {"keyframe_prompt": "Wide stage"}, {"keyframe_prompt": "Close-up"},
        ]})
        path = f"/api/workflows/agent/conversations/{rid}/timeline"
        rewrite = f"/api/workflows/runs/{rid}/steps/script/shots/rewrite"
        saving, release = threading.Event(), threading.Event()
        save = self.s.harness_store.save_proposal

        def delayed_save(proposal):
            saving.set()
            if not release.wait(4):
                raise TimeoutError("test did not release proposal save")
            save(proposal)

        with stateful_model(self.root, runtime=self.s, url=self.url), ThreadPoolExecutor() as pool, \
             patch.object(self.s.harness_store, "save_proposal", side_effect=delayed_save):
            future = pool.submit(self.req, "POST", rewrite, json={"instruction": "Warmer light"})
            try:
                self.assertTrue(saving.wait(3))
                timeline = self.req("GET", path).json()
                self.assertEqual([row["state"] for row in timeline["exchanges"]], ["done", "done"])
                self.assertEqual(timeline["exchanges"][-1]["proposals"], [])
                self.assertTrue(timeline.get("writing", False), "A reader would stop polling before the card exists")
                self.assertEqual(self.req("DELETE", path.removesuffix("/timeline"), expected=409).json()["code"], "session_busy")
            finally:
                release.set()
            proposal = future.result().json()
        timeline = self.req("GET", path).json()
        self.assertFalse(timeline["writing"])
        self.assertEqual([p["proposal_id"] for p in timeline["exchanges"][-1]["proposals"]],
                         [proposal["proposal_id"]])

    def test_stateful_harness_across_turns_and_cancellation(self):
        key = uuid.uuid4().hex
        run_id = "wr_" + key
        wf = {"id": "", "name": "月面", "steps": [
            {"id": "one", "type": "asset_input"}, {"id": "two", "type": "llm_script"},
        ]}

        def turn(message, selected="one", run=None, turn_id=None):
            body = {"message": message, "turn_id": turn_id or uuid.uuid4().hex, "selected_step": selected}
            if run:
                body.update(run_id=run["id"], workflow=run["workflow"], topic=run["topic"])
            else:
                body.update(draft_id=key, workflow=wf, topic="模板草稿")
            with requests.Session() as http:
                http.trust_env = False
                response = http.post(self.url + "/api/workflows/agent/turn", json=body,
                                     headers={"Authorization": "Bearer fixture-token"}, timeout=30)
                response.raise_for_status()
                self.assertEqual(response.headers["Content-Type"], "application/x-ndjson")
                self.assertEqual(response.headers["X-Accel-Buffering"], "no")
                return [json.loads(line) for line in response.iter_lines() if line]

        def result(events, expected):
            self.assertEqual(events[-1]["type"], "done", events)
            session = next(e for e in events if e["type"] == "session")
            self.assertEqual(session["state"], expected)
            value = json.loads(events[-1]["message"])
            self.assertEqual(session["process_id"], value["pid"])
            return value

        with stateful_model(self.root, runtime=self.s, url=self.url) as (gateway, backend):
            self.s.studio.llm.save(kind="openai", name="test", base_url_value=gateway, api_key="fixture", models=["test", "test-v2"])
            first_events = turn("first message")
            first = result(first_events, "new")
            self.assertEqual([(event["name"], event.get("op"), event["ok"]) for event in first_events
                              if event["type"] == "tool"], [("test_counter", "inspect", None), ("test_counter", "inspect", True)])
            submitted_tools = [names for names in backend.tools if names]
            self.assertTrue(submitted_tools)
            self.assertEqual(set(submitted_tools[0]), {"test_counter", "skill", "working_directory", *TOOLS.keys()})
            self.assertEqual((first["count"], first["topic"]), (1, "模板草稿"))
            self.assertTrue(self.s.dsh.stop_turn(run_id))
            run = self.s.workflows.create_run({"request_id": key, "workflow": wf, "topic": "已保存的第二稿"})
            second = result(turn("second message", "two", run), "reused")
            self.assertEqual(second, {"pid": first["pid"], "count": 2, "selected": "two", "topic": run["topic"]})
            self.assertTrue(any("first message" in str(r["content"]) for r in backend.requests[-1] if r["role"] == "user"))

            pending = uuid.uuid4().hex
            stop = "/api/workflows/agent/conversations/" + run_id + "/stop"
            with ThreadPoolExecutor(1) as pool:
                wait = pool.submit(turn, "HOLD_ACTIVE_TURN", "two", run, pending)
                self.assertTrue(backend.held.wait(12))
                self.assertEqual(turn("overlap", run=run)[-1]["code"], "busy")
                other = self.s.workflows.create_run({"workflow": wf, "topic": "另一部作品"})
                independent = result(turn("other session", run=other), "new")
                self.assertEqual(independent["pid"], first["pid"])
                self.assertGreater(independent["count"], 2)
                self.assertFalse(self.req("POST", stop, json={"turn_id": uuid.uuid4().hex}).json()["stopped"])
                self.assertTrue(self.req("POST", stop, json={"turn_id": pending}).json()["stopped"])
                self.assertEqual(wait.result(timeout=8)[-1],
                                 {"type": "error", "code": "turn_stopped", "message": "已停止"})
            backend.release.set()
            self.assertEqual(turn("MODEL_FAIL", run=run)[-1]["code"], "model_error")
            for message in ("HOST_BLOCKED", "HOST_BLOCKED_RPC"):
                self.assertEqual(turn(message, run=run)[-1],
                                 {"type": "error", "code": "model_error", "message": "助手端阻止了这轮对话", "reason": "turn_blocked"})
            self.assertEqual(turn("LEGACY_EMPTY_REPLY", run=run)[-1]["code"], "model_error")
            after_stop = result(turn("continue after stopping", run=run), "reused")
            self.assertEqual(after_stop["pid"], first["pid"])
            self.assertGreater(after_stop["count"], independent["count"])
            history = self.req("GET", "/api/workflows/agent/conversations/"+run_id).json()["exchanges"]
            self.assertEqual([row["user"] for row in history], ["first message", "second message", "continue after stopping"])
            self.assertEqual(
                history[-1]["tools"],
                [{"name": "test_counter", "op": "inspect", "ok": True, "call_id": None, "code": None}],
            )

            self.req("DELETE", "/api/workflows/runs/" + run_id)
            self.assertEqual(self.req("GET", "/api/workflows/agent/conversations/"+run_id).json()["exchanges"], [])
            # Deleting the run also disposed and removed the native dsh session so reusing the draft key starts fresh.
            self.assertEqual(result(turn("after delete"), "new")["topic"], "模板草稿")
            resumed = result(turn("after delete", run=other), "reused")
            self.assertEqual(resumed["topic"], other["topic"])

    def test_agent_http_errors_and_revision_contract(self):
        prefix = "/api/workflows/agent"
        wf = {"name": "Cut", "steps": [{"id": "script", "type": "llm_script"}]}
        turn = {"message": "Read it", "workflow": wf}
        draft_id = uuid.uuid4().hex
        run = self.s.workflows.create_run({"request_id": draft_id, "workflow": wf, "topic": "Saved"})
        run_path = "/api/workflows/runs/" + run["id"]

        cases = [
            (prefix + "/turn", {**turn, "message": " "}, 400, "invalid_argument", {}),
            (prefix + "/turn", {**turn, "run_id": "wr_none"}, 404, "not_found", {}),
            (prefix + "/turn", turn, 409, "host_disconnected", {"reason": "host_disconnected"}),
            (prefix + "/turn", {**turn, "draft_id": draft_id}, 409, "draft_already_saved", {"run_id": run["id"]}),
            (prefix + "/turn", {**turn, "run_id": run["id"], "topic": "Stale"}, 409,
             "revision_conflict", {"current_revision": editor_revision(run)}),
            (prefix + "/dsh/model", {"provider": "unknown", "model": "demo"}, 409, "host_disconnected", {"reason": "host_disconnected"}),
        ]
        for path, payload, status, code, details in cases:
            with self.subTest(code=code, path=path):
                result = self.assert_error_envelope(self.req("POST", path, json=payload, expected=status), code)
                self.assertEqual(result["details"], details)
        self.assertEqual(self.req("POST", prefix + "/turn", json={}, expected=400).json()["details"]["fields"],
                         ["message", "workflow"])
        self.assert_error_envelope(self.req("GET", prefix + "/dsh", auth=False, expected=401), "unauthorized")
        dsh_info = self.req("GET", prefix + "/dsh").json()
        self.assertEqual((dsh_info["enabled"], dsh_info["running"], dsh_info["preset"]), (False, False, ""))
        # Retired /agent/plugins* endpoints return 404 with unified ErrorEnvelope.
        self.assert_error_envelope(self.req("GET", prefix + "/plugins", expected=404), "not_found")
        self.req("HEAD", prefix + "/plugins", expected=404)
        self.assert_error_envelope(
            self.req("POST", prefix + "/plugins/colabreel", json={"action": "enable"}, expected=404),
            "not_found",
        )
        # Live assistant settings API replaces the old settings section in AgentPlugins.
        settings_state = self.req("GET", prefix + "/settings").json()
        self.assertIn("auto_confirm", settings_state)
        self.assertIn("auto_confirm_held_only", settings_state)
        updated = self.req("PATCH", prefix + "/settings", json={"auto_confirm": True, "auto_confirm_held_only": False}).json()
        self.assertEqual((updated["auto_confirm"], updated["auto_confirm_held_only"]), (True, False))
        self.req("PATCH", prefix + "/settings", json={"auto_confirm": False, "auto_confirm_held_only": True})
        self.assertEqual(self.req("POST", prefix + "/conversations/" + run["id"] + "/stop",
                                  json={"turn_id": draft_id}).json(), {"stopped": False})
        self.assert_error_envelope(self.req("GET", prefix + "/conversations/unsupported", expected=400), "invalid_argument")

        with patch.object(self.s.workflows, "_active_run_id", run["id"]):
            response = self.req("PATCH", run_path, json={"if_revision": editor_revision(run)}, expected=409)
            self.assertEqual(response.json()["code"], "running_locked")
        saved = self.req("PATCH", run_path, json={"if_revision": editor_revision(run), "topic": "New"}).json()["run"]
        conflict = self.req("PATCH", run_path, json={"if_revision": editor_revision(run), "topic": "Old"}, expected=409).json()
        self.assertEqual(conflict["details"], {"current_revision": editor_revision(saved)})
        self.assertEqual(self.req("GET", run_path).json()["run"]["topic"], "New")

        self.s.studio.llm.save(kind="openai", name="test", base_url_value="http://127.0.0.1:1/v1",
                               api_key="fixture", models=["test"])

        async def fake_events(editor, *_args, **_kwargs):
            yield {"type": "done", "workflow": editor.editor["workflow"]}

        with patch("draw_studio.api.workflows.turn_events", fake_events), \
             patch.object(type(self.s.dsh), "connected", new_callable=PropertyMock, return_value=True):
            record = self.req("POST", prefix + "/turn", json={**turn, "workflow": {
                "name": "Empty", "steps": [], "default_topic": "Night", "variables": {"look": "film"},
            }}).json()["workflow"]
            self.assertEqual((record["default_topic"], record["variables"]), ("Night", {"look": "film"}))

    def test_dsh_web_companion_mode_skills_global_plugins_and_rewrite(self):
        prefix = "/api/workflows/agent"
        wf = {"name": "Timing", "steps": [
            {"id": "script", "type": "llm_script", "config": {"scene_count": 5}},
            {"id": "video", "type": "video_gen", "config": {"scenes_from": "script", "num_frames": 129}},
        ]}
        run = self.s.workflows.create_run({"workflow": wf})

        def turn(message):
            response = self.req("POST", prefix + "/turn", json={
                "message": message, "workflow": run["workflow"],
                "run_id": run["id"], "topic": run["topic"],
            })
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(events[-1]["type"], "done", events)
            return events

        with stateful_model(self.root, runtime=self.s, url=self.url) as (gateway, backend), patch.dict(os.environ, {
            "HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": "",
        }):
            self.s.studio.llm.save(kind="openai", name="test", base_url_value=gateway, api_key="fixture", models=["test", "test-v2"])
            first = turn("before select")
            pid = next(event["process_id"] for event in first if event["type"] == "session")
            self.assertEqual(json.loads(first[-1]["message"])["count"], 1)

            dsh_status = self.req("GET", prefix + "/dsh").json()
            self.assertTrue(dsh_status["connected"] and dsh_status["running"] and dsh_status["ready"])
            self.assertEqual(dsh_status["host_profile"], "web")
            self.assertTrue(dsh_status["bridge_token"])
            self.assertRegex(dsh_status["web_url"] or "", r"^http://127\.0\.0\.1:\d+/\?token=")
            self.assertEqual(dsh_status["preset"], "standard")
            self.assertIn({"id": "custom", "order": 20, "host_order": 20.1}, dsh_status["presets"])
            self.assertIs(type(dsh_status["presets"][0]["order"]), int)
            self.assertTrue(any(c["name"] == "compact" for c in dsh_status["commands"]))
            skill_names = {s["name"] for s in dsh_status["skills"]}
            self.assertTrue({"h3-prompt-writing", "image-prompt-writing"}.issubset(skill_names), skill_names)
            self.assertIsInstance(dsh_status["plugins"], list)

            self.assert_error_envelope(self.req("GET", prefix + "/plugins", expected=404), "not_found")

            host_provider = next(p for p in dsh_status["routable_providers"] if not p.startswith("studio-"))
            selected = self.req("POST", prefix + "/dsh/model", json={"provider": host_provider, "model": "test"}).json()
            self.assertTrue(selected["routable"])
            self.assertEqual(selected["default_model"]["provider"], host_provider)
            self.assert_error_envelope(
                self.req("POST", prefix + "/dsh/model", json={"provider": host_provider, "model": "absent"}, expected=400),
                "model_unconfigured",
            )

            inspect_turn = turn('USE_CREATIVE_TOOL ' + json.dumps(["studio_read_workflow", {}]))
            session = next(event for event in inspect_turn if event["type"] == "session")
            self.assertEqual(session["process_id"], pid)
            value = json.loads(inspect_turn[-1]["message"])
            self.assertEqual(value["name"], "Timing")

            data = self.req("GET", prefix + "/telemetry").json()
            self.assertEqual(data["by_tool"]["studio_read_workflow"]["total"], 1)

            # Model selection made while a turn is running takes effect on the next implicit-model turn.
            held_results = []
            held_thread = threading.Thread(target=lambda: held_results.append(turn("HOLD_ACTIVE_TURN")))
            held_thread.start()
            try:
                self.assertTrue(backend.held.wait(10))
                with self.s.dsh._lock:
                    self.assertTrue(bool(self.s.dsh._pending_rpcs))
                self.assertEqual(
                    self.req("DELETE", prefix + "/conversations/" + run["id"], expected=409).json()["code"],
                    "session_busy",
                )
                switched_status = self.req("POST", prefix + "/dsh/model", json={"provider": host_provider, "model": "test-v2"}).json()
                self.assertEqual(switched_status["default_model"]["model"], "test-v2")
            finally:
                backend.release.set()
                held_thread.join(timeout=15)
            self.assertEqual(len(held_results), 1)
            turn("after deferred switch")
            self.assertEqual(backend.models[-1], "test-v2")

            routed_rewrite = self.req("POST", "/api/prompt", json={"text": "雨夜街口"}).json()
            self.assertEqual(routed_rewrite["model"], "test-v2")
            self.assertEqual(backend.models[-1], "test-v2")
            with patch.object(self.s.studio.llm, "resolve", side_effect=ValueError("legacy disabled")):
                rewritten = self.req("POST", "/api/prompt", json={"text": "雨夜街口"}).json()
            self.assertIn("camera tracks low", rewritten["prompt"])

            # Command metadata passthrough, sessions API, and token rotation.
            cmd_res = self.req("POST", prefix + "/turn", json={
                "message": "PING_CMD", "workflow": run["workflow"], "run_id": run["id"], "topic": run["topic"],
                "conversation_key": run["id"],
                "command": {"name": "h3-prompt-writing", "args": "雨夜街口", "source": "skill:colabreel"},
            })
            cmd_events = [json.loads(line) for line in cmd_res.iter_lines()]
            self.assertEqual(cmd_events[-1]["type"], "done")
            self.assertEqual(backend.commands[-1], {"name": "h3-prompt-writing", "args": "雨夜街口", "source": "skill:colabreel"})

            sessions_resp = self.req("GET", prefix + "/sessions?scope=" + run["id"]).json()
            self.assertEqual(len(sessions_resp["sessions"]), 1)
            self.assertTrue(sessions_resp["sessions"][0]["active"])
            created_sess = self.req("POST", prefix + "/sessions", json={
                "scope": run["id"], "workspace": "workflow", "run_id": run["id"], "title": "新分支",
            }).json()
            self.assertTrue(created_sess["key"].startswith("as_"))
            self.assertTrue(created_sess["active"])
            extra_turn = self.req("POST", prefix + "/turn", json={
                "message": "secondary session check", "workflow": run["workflow"], "run_id": run["id"],
                "topic": run["topic"], "conversation_key": created_sess["key"],
            })
            extra_events = [json.loads(line) for line in extra_turn.iter_lines()]
            self.assertEqual(extra_events[-1]["type"], "done", extra_events)

            draft_hex = uuid.uuid4().hex
            draft_scope = f"wr_{draft_hex}"
            draft_sess = self.req("POST", prefix + "/sessions", json={
                "scope": draft_scope, "workspace": "workflow", "title": "草稿会话",
            }).json()
            self.assertIsNone(draft_sess["run_id"])
            self.req("POST", "/api/workflows/runs", json={"request_id": draft_hex, "workflow": run["workflow"]}, expected=201)
            saved_sessions = self.req("GET", prefix + "/sessions?scope=" + draft_scope).json()["sessions"]
            self.assertEqual(saved_sessions[0]["run_id"], draft_scope)

            reactivated = self.req("POST", prefix + "/sessions/" + run["id"] + "/activate", json={}).json()
            self.assertTrue(reactivated["active"])
            deleted = self.req("DELETE", prefix + "/conversations/" + run["id"]).json()
            self.assertTrue(deleted["deleted"])
            self.assertEqual(deleted["next_active"]["key"], created_sess["key"])
            self.assertTrue(deleted["next_active"]["active"])
            sessions_path = prefix + "/sessions?scope=" + run["id"]
            self.assertEqual(self.req("GET", sessions_path).json()["sessions"], [deleted["next_active"]])
            last = self.req("DELETE", prefix + "/conversations/" + created_sess["key"]).json()
            self.assertIsNone(last["next_active"])
            self.assertEqual(self.req("GET", sessions_path).json()["sessions"], [])

            old_tok = dsh_status["bridge_token"]
            rotated = self.req("POST", prefix + "/dsh/token/rotate", json={}).json()
            self.assertNotEqual(rotated["bridge_token"], old_tok)
            self.assertFalse(rotated["connected"])

    def test_inline_shot_proposal_apply_reject_undo_and_telemetry(self):
        prefix = "/api/workflows/agent"
        wf = {"name": "Evening cut", "steps": [{"id": "script", "type": "llm_script"}, {"id": "h3", "type": "h3_prompt"}]}
        run = self.req("POST", "/api/workflows/runs", json={"workflow": wf}, expected=201).json()["run"]
        path = "/api/workflows/runs/" + run["id"]
        self.req("POST", path + "/steps/script/output", json={"output": {"scenes": [{"title": "Arrival", "keyframe_prompt": "Blue at dusk"}]}})
        original = "A unique long user prompt about the camera rising beside the sea."
        self.req("POST", path + "/steps/h3/output", json={"output": {"items": [{"title": "Arrival", "video_prompt": original}]}})
        rid = self.req("POST", "/api/rounds/import?kind=image&name=Keyframe.png", data=png()).json()["id"]
        shots = self.req("GET", path + "/shots").json()["shots"]
        self.assertEqual([shot["step_id"] for shot in shots], ["script", "h3"])
        shot = shots[1]
        self.assertRegex(shot["shot_id"], r"^sh_[a-f0-9]{12}$")
        self.assertEqual(self.req("GET", path + "/shots?step_id=h3").json(), {"shots": [shot]})
        self.assertEqual(self.req("GET", path + "/shots?step_id=absent", expected=404).json()["code"], "not_found")
        self.assert_error_envelope(self.req("GET", prefix + "/telemetry", auth=False, expected=401), "unauthorized")

        rewrite = path + "/steps/h3/shots/rewrite"
        instruction = "Keep the camera movement, switch to golden light."
        body = {"shot_ids": [shot["shot_id"]], "instruction": instruction, "reference_round_ids": [rid]}
        error = self.req("POST", rewrite, json=body, expected=400).json()
        self.assertEqual(error["code"], "model_unconfigured")
        self.assertEqual(self.req("POST", rewrite, json={**body, "shot_ids": [False]}, expected=400).json()["code"], "invalid_argument")
        with gateway() as (base, key, calls):
            self.s.studio.llm.save(kind="openai", name="Fixture", base_url_value=base + "/open/v1", api_key=key, models=["open-model"])
            proposal = self.req("POST", rewrite, json=body).json()
            self.assertEqual(proposal["kind"], "shots")
            self.assertEqual(proposal["references_used"][0]["id"], rid)
            self.req("GET", "/" + proposal["references_used"][0]["thumb"])
            self.assertIn(instruction, json.dumps(calls[-1][2], ensure_ascii=False))
            self.assertIn("image_url", json.dumps(calls[-1][2]))
            self.assertEqual(proposal["before"][0]["text"], original)
            candidate = proposal["after"][0]["text"]
            self.assertEqual(candidate, "open result")
            self.assertEqual(proposal["readset"][0], {"shot_id": shot["shot_id"], "field": "video_prompt", "generation": 1, "expected_version": 1})
            self.assertEqual(proposal["writeset"][0]["value"], candidate)
            self.assertEqual(self.req("GET", path + "/shots?step_id=h3").json()["shots"][0], shot)
            action = prefix + "/proposals/" + proposal["proposal_id"]
            adopted = self.req("POST", action + "/apply", json={"atomicity": "all"}).json()
            self.assertEqual(adopted["step_output"]["items"][0]["video_prompt"], candidate)
            self.assertEqual(adopted["applied"][0]["version"], 2)
            self.assertEqual(self.req("POST", action + "/apply", json={}).json(), adopted)
            undo = prefix + "/undo/" + adopted["undo_id"]
            restored = self.req("POST", undo, json={}).json()
            self.assertEqual(restored["run_updated"]["changes"][0]["version"], 3)
            self.assertEqual(restored["step_output"]["items"][0]["video_prompt"], original)
            self.assertEqual(restored["proposal"]["status"], "undone")
            self.assertEqual(self.req("POST", undo, json={}, expected=409).json()["code"], "shot_conflict")
            other = self.req("POST", rewrite, json=body).json()
            reject = prefix + "/proposals/" + other["proposal_id"] + "/reject"
            self.assertEqual(self.req("POST", reject, json={}).json()["status"], "rejected")
            self.assertEqual(self.req("POST", reject, json={}).json()["status"], "rejected")
            self.assertEqual(self.req("POST", reject.replace("/reject", "/apply"), json={}, expected=409).json()["code"], "shot_conflict")

        telemetry = self.req("GET", prefix + "/telemetry").json()
        self.assertEqual(telemetry["total"], 3)
        self.assertAlmostEqual(telemetry["success_rate"], 2 / 3)
        self.assertEqual(telemetry["by_error"], {"model_unconfigured": 1})
        self.assertEqual(telemetry["proposal_outcomes"], {"undone": 1, "rejected": 1})
        self.assertEqual(telemetry["proposal_adoption_rate"], .5)
        self.assertGreater(telemetry["p95_ms"], 0)
        with self.s.harness_store.transaction() as db:
            metrics = json.dumps([dict(row) for row in db.execute("SELECT * FROM tool_telemetry")])
        for confidential in (key, "fixture-token", original, instruction, candidate, "data:image", "api_key", "cookie"):
            self.assertNotIn(confidential, metrics)

    def test_agent_shot_cards_history_updates_and_sdk_cache_stats(self):
        prefix = "/api/workflows/agent"
        wf = {"name": "Cut", "steps": [{"id": "script", "type": "llm_script"}]}
        run = self.s.workflows.create_run({"workflow": wf})
        self.s.workflows.update_step_output(run["id"], "script", {"scenes": [{"title": "Close-up", "keyframe_prompt": "Original"}]})
        shot = self.req("GET", f"/api/workflows/runs/{run['id']}/shots").json()["shots"][0]

        def turn(name, args):
            response = self.req("POST", prefix + "/turn", json={"message": "USE_CREATIVE_TOOL " + json.dumps([name, args]),
                                "run_id": run["id"], "selected_step": "script", "selected_shot": shot["shot_id"],
                                "workflow": run["workflow"], "topic": run["topic"]})
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(events[-1]["type"], "done", events)
            events_for_tool = [item for item in events if item["type"] == "tool"]
            calls = 2 if name == "studio_rewrite_prompt" else 1
            self.assertEqual([(item["name"], item["ok"]) for item in events_for_tool], [(name, None), (name, True)] * calls)
            if "op" in args:
                self.assertEqual([item["op"] for item in events_for_tool], [args["op"]] * 2)
            self.assertTrue(all(not item["type"].startswith("_") for item in events))
            return events[-1]

        with stateful_model(self.root, runtime=self.s, url=self.url) as (base, backend):
            self.s.studio.llm.save(kind="openai", name="test", base_url_value=base, api_key="fixture-model-secret", models=["test"])
            rewrite = turn("studio_rewrite_prompt", {"instruction": "Evening light"})
            self.assertEqual(rewrite["run_updated"], [])
            proposal, = rewrite["proposals"]
            self.assertEqual((proposal["status"], proposal["before"][0]["shot_id"]), ("pending", shot["shot_id"]))
            adopted = turn("studio_apply_shot_edits", {"proposal_id": proposal["proposal_id"]})
            self.assertEqual(adopted["run_updated"][0]["changes"][0]["value"], proposal["after"][0]["text"])
            undo, = adopted["proposals"]
            self.assertEqual(undo["status"], "applied")
            rolled_back = turn("studio_undo_change", {"undo_id": undo["undo_id"]})
            self.assertEqual(rolled_back["run_updated"][0]["changes"][0]["value"], "Original")
            self.assertEqual(rolled_back["proposals"][0]["status"], "undone")
            turn("studio_run_status", {"op": "watch"})
            submitted = [names for names in backend.tools if names]
            self.assertTrue(submitted)
            self.assertCountEqual(submitted[0], [*TOOLS, "skill", "working_directory", "test_counter"])
            self.assertTrue(all(names == submitted[0] for names in submitted))

        rows = self.req("GET", prefix + "/conversations/" + run["id"]).json()["exchanges"]
        self.assertEqual([row["proposals"][0]["status"] for row in rows[:3]], ["undone"] * 3)
        self.assertEqual(rows[-1]["tools"][0]["op"], "watch")
        telemetry = self.req("GET", prefix + "/telemetry").json()
        self.assertEqual(telemetry["total"], 5)
        self.assertEqual(telemetry["proposal_outcomes"], {"undone": 1})
        self.assertEqual((telemetry["cache_hit_tokens"], telemetry["cache_miss_tokens"]), (64, 48))

    def test_login_assets_and_private_api(self):
        index = self.req("GET", "/", auth=False)
        self.assertIn('id="root"', index.text)
        self.assertEqual(index.headers["Cache-Control"], "no-store")
        for asset in re.findall(r'(?:src|href)="\./(assets/[^"]+)"', index.text):
            self.assertIn("immutable", self.req("GET", "/" + asset, auth=False).headers["Cache-Control"])
        self.assertTrue(re.search(r'src="\./assets/[^"]+\.js"', index.text))
        self.assertTrue(re.search(r'href="\./assets/[^"]+\.css"', index.text))
        self.req("GET", "/assets/missing.js", auth=False, expected=404)
        self.req("GET", "/assets/%2e%2e%2findex.html", auth=False, expected=404)
        self.assert_error_envelope(self.req("GET", "/api/llm", auth=False, expected=401), "unauthorized")
        self.assert_error_envelope(self.req("GET", "/api/openapi.json", auth=False, expected=401), "unauthorized")
        for retired in ("/legacy", "/login", "/logout"):
            self.req("GET", retired, auth=False, expected=404)
            self.req("GET", retired, expected=404)
        self.req("POST", "/login", auth=False, data={"password": "fixture-password"}, expected=404)
        self.req("POST", "/logout", auth=False, expected=404)
        self.assert_error_envelope(self.req("GET", "/api/missing", expected=404), "not_found")
        self.assert_error_envelope(self.req("GET", "/api/workflows/agent/plugins", expected=404), "not_found")
        cookie = self.req("POST", "/api/login", auth=False, json={"password": "fixture-password"}).headers["Set-Cookie"]
        for field in ("qp_auth=", "httponly", "secure", "samesite=lax", "max-age=2592000", "path=/"):
            self.assertIn(field, cookie.lower())
        self.req("GET", "/api/config", auth=False, headers={"Cookie": cookie.split(";")[0]})
        self.assertIn("Max-Age=0", self.req("POST", "/api/logout").headers["Set-Cookie"])
        for _ in range(8):
            err = self.assert_error_envelope(
                self.req("POST", "/api/login", auth=False, json={"password": "bad"}, expected=401),
                "unauthorized",
            )
            self.assertEqual(err["error"], "密码不对")
        self.assert_error_envelope(
            self.req("POST", "/api/login", auth=False, json={"password": "fixture-password"}, expected=429),
            "rate_limited",
        )
        self.assert_error_envelope(
            self.req("POST", "/api/llm/providers", json={"kind": "unknown"}, expected=400),
            "invalid_argument",
        )
        spec = self.req("GET", "/api/openapi.json").json()
        self.assertIn("ProviderInput", spec["components"]["schemas"])
        self.assertIn("ErrorEnvelope", spec["components"]["schemas"])
        self.assertIn({"cookie": []}, spec["paths"]["/api/llm"]["get"]["security"])

    def test_bulk_cleanup_rejects_a_changed_preview_without_deleting(self):
        source = self.root / "cleanup.png"
        source.write_bytes(png())
        original = self.s.store.save(source, "image", {"prompt": "original"})
        replacement = self.s.store.save(source, "image", {"prompt": "replacement"})
        self.s.store.set_star(replacement, True)
        path = "/api/rounds/cleanup"
        criteria = {"max_mb": 0, "permanent": True}
        self.req("POST", path, json={**criteria, "keep_latest": 0, "dry_run": True}, expected=400)
        preview = self.req("POST", path, json={**criteria, "dry_run": True}).json()
        self.assertEqual(preview["matched"], [original])
        self.req("POST", path, json=criteria, expected=400)
        self.s.store.set_star(original, True)
        self.s.store.set_star(replacement, False)
        self.req("POST", path, json={**criteria, "expected_ids": preview["matched"]}, expected=409)
        for rid in (original, replacement):
            self.assertEqual(self.req("GET", "/api/rounds/" + rid).content, source.read_bytes())
        self.assertEqual(self.req("GET", "/api/trash").json()["count"], 0)

        soft = {"max_mb": 0, "permanent": False}
        fresh = self.req("POST", path, json={**soft, "dry_run": True}).json()
        self.assertEqual(fresh["matched"], [replacement])
        applied = self.req("POST", path, json={**soft, "expected_ids": fresh["matched"]}).json()
        self.assertEqual(applied["deleted"], [replacement])
        self.req("GET", "/api/rounds/" + original)
        self.req("GET", "/api/trash/" + replacement)

    def test_health_identifies_the_running_build(self):
        for build_id, version in (("", ""), ("12345-2", "v1.2.3-rc.1"), ("12346-1", "git-abcd1234")):
            env = {"QP_BUILD_ID": build_id, "QP_RELEASE_VERSION": version}
            with self.subTest(version=version), patch.dict(os.environ, env):
                health = self.req("GET", "/healthz", auth=False).json()
                self.assertTrue(health["ok"])
                self.assertEqual(health["build_id"], build_id or None)
                self.assertEqual(health["version"], version or "dev")
                self.assertEqual(self.req("GET", "/api/config").json()["version"], health["version"])

    def test_existing_clients_and_media_contract(self):
        preset = self.req("POST", "/api/presets", json={"mode": "image", "name": "我的预设", "model": "qwen-2.1-bf16"}).json()
        self.assertEqual(preset["custom"], [preset["preset"]])
        self.assertEqual(self.req("GET", "/api/status").json()["studio_presets"], preset["custom"])
        self.assertEqual(self.req("DELETE", "/api/presets/"+preset["preset"]["id"]).json()["custom"], [])
        raw = png()
        source = self.root / "fixture.png"
        source.write_bytes(raw)
        rid = self.s.store.save(source, "image", {"prompt": "fixture"})
        path = "/api/rounds/" + rid
        self.assertEqual(self.req("GET", "/api/rounds?limit=0").json()["rounds"][0]["id"], rid)
        self.assertIn("attachment", self.req("GET", path+"?download=1").headers["Content-Disposition"])
        self.req("GET", path, headers={"If-None-Match": self.req("HEAD", path).headers["ETag"]}, expected=304)
        for value in ["bytes=7-2", "bytes=broken", "bytes=-0"]:
            self.assertEqual(self.req("GET", path, headers={"Range": value}, expected=416).headers["Content-Range"], f"bytes */{len(raw)}")
        self.assertTrue(self.req("POST", path+"/use", json={"slot": "first"}).json()["references"]["first"]["set"])
        self.assertEqual(self.req("GET", "/api/reference").content, raw)
        self.req("DELETE", "/api/reference?slot=first")
        self.req("POST", "/api/last-frame", data=raw)
        self.assertEqual(self.req("GET", "/api/reference?slot=last").content, raw)
        self.req("DELETE", "/api/last-frame")
        self.assertEqual(self.req("POST", "/api/rounds/star", json={"ids": [rid], "starred": True}).json()["updated"], [rid])
        self.assertEqual(self.req("POST", "/api/rounds/cleanup", json={"keep_latest": 0, "dry_run": True}).json()["count"], 0)
        self.req("POST", "/api/rounds/delete", json={"ids": [rid]})
        self.assertEqual(self.req("GET", "/api/trash/"+rid).content, raw)
        self.req("POST", "/api/trash/restore", json={"ids": [rid]})
        self.assertEqual(self.req("GET", path+"/meta").json()["id"], rid)
        self.assertEqual(self.req("GET", "/api/storage").json()["rounds"]["count"], 1)
        self.req("DELETE", path+"?permanent=0", json={"permanent": True})
        self.assertEqual(self.req("GET", "/api/trash/"+rid).content, raw)
        self.req("POST", "/api/models/recent", json={"model": "owner/model"})
        self.req("DELETE", "/api/models/recent?model=owner%2Fmodel")
        self.req("POST", "/api/generate", json={"prompt": "test"}, expected=400)
        self.req("POST", "/api/colab/grab", json={}, expected=400)
        self.assertEqual(self.req("GET", "/api/queue").json()["queue"], [])
        self.req("GET", "/api/comfy/presets")
        self.req("POST", "/api/comfy/parse-link", json={"url": "owner/repo :: file.safetensors"})
        self.req("GET", "/api/proxy")
        self.req("POST", "/api/settings", json={"idle_minutes": 0})
        self.assertEqual(self.req("GET", "/api/status").json()["idle_minutes"], 0)

    def test_video_reference_validation_and_replacement(self):
        api = "/api/video-reference"
        raw = mp4(self.root / "silent.mp4").read_bytes()
        clip = self.req("POST", api, data=raw).json()["references"]["video"]
        self.assertEqual((clip["duration_s"], clip["source"]), (2, "upload"))
        path = api + "?id=" + clip["id"]
        self.assertEqual(self.req("GET", path, headers={"Range": "bytes=0-15"}, expected=206).content, raw[:16])
        self.req("POST", api, data=png(), expected=400)
        for seconds in (1, 16):
            self.req("POST", api, data=mp4(self.root / "invalid.mp4", seconds).read_bytes(), expected=400)
        self.assertEqual(self.req("GET", path).content, raw)
        replacement = self.req("POST", api, data=raw).json()["references"]["video"]
        self.req("DELETE", path, expected=409)
        self.req("GET", path, expected=404)
        self.assertIsNone(self.req("DELETE", api + "?id=" + replacement["id"]).json()["references"]["video"])

    def test_import_trim_mute_and_extract_displayed_frames(self):
        route = "/api/rounds"
        src = mp4(self.root / "source.mp4", 3, audio=True)
        rid = self.req("POST", route + "/import?kind=video&name=blocking.mp4", data=src.read_bytes()).json()["id"]
        base = f"{route}/{rid}"
        record = self.req("GET", base + "/meta").json()
        self.assertEqual((record["prompt"], record["width"], record["height"], record["media_duration_s"]), ("blocking.mp4", 64, 48, 3))
        self.assertNotIn("duration_s", record)
        raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(src), "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        size = 64 * 48 * 3
        for position, t, index in [("first", 0, 0), ("time", 1.228, 36), ("last", 0, 89), ("time", 3, 89)]:
            result = self.req("POST", base + "/frame", json={"position": position, "time_s": t}).json()["id"]
            with Image.open(io.BytesIO(self.req("GET", f"{route}/{result}").content)) as frame:
                self.assertEqual(frame.convert("RGB").tobytes(), raw[size*index:size*(index+1)])
            meta = self.req("GET", f"{route}/{result}/meta").json()
            self.assertEqual((meta["kind"], meta["source_rounds"], meta["has_thumb"]), ("image", [rid], True))
        for mute in [False, True]:
            result = self.req("POST", base + "/clip", json={"start_s": .5, "end_s": 2.5, "mute": mute}).json()["id"]
            meta = self.req("GET", f"{route}/{result}/meta").json()
            self.assertEqual((meta["media_duration_s"], meta["source_rounds"], meta["muted"]), (2, [rid], mute))
            found = self.s.store.media_path(result)[1]
            streams = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(found)]).decode().splitlines()
            self.assertEqual(streams, ["h264"] if mute else ["h264", "aac"])
            self.req("POST", f"{route}/{result}/use", json={"slot": "video"})
        short = self.req("POST", base + "/clip", json={"start_s": 2.7, "end_s": 3}).json()["id"]
        self.req("POST", f"{route}/{short}/use", json={"slot": "video"}, expected=400)
        self.req("POST", base + "/clip", json={"start_s": 2, "end_s": 1}, expected=400)
        self.req("POST", base + "/frame", json={"time_s": 9, "position": "time"}, expected=400)
        self.req("POST", route + "/import?kind=image", data=b"bad", expected=400)
        self.req("POST", route + "/import?kind=video", data=png(), expected=400)

    def test_crop_character_sheet_preserves_pixels_and_alpha(self):
        picture = Image.new("RGBA", (60, 40), (10, 20, 60, 0))
        picture.paste((130, 30, 90, 180), (19, 8, 48, 32))
        buf = io.BytesIO()
        picture.save(buf, "PNG")
        rid = self.req("POST", "/api/rounds/import?kind=image", data=buf.getvalue()).json()["id"]
        path = f"/api/rounds/{rid}/crop"
        body = {"x": 17, "y": 5, "width": 18, "height": 24}
        crop = self.req("POST", path, json=body).json()["id"]
        meta = self.req("GET", f"/api/rounds/{crop}/meta").json()
        self.assertEqual((meta["media_operation"], meta["source_rounds"], meta["meta"]["source_crop"]), ("crop", [rid], body))
        self.assertEqual((meta["width"], meta["height"]), (18, 24))
        with Image.open(io.BytesIO(self.req("GET", f"/api/rounds/{crop}").content)) as actual:
            self.assertEqual(actual.mode, "RGBA")
            self.assertEqual(actual.tobytes(), picture.crop((17, 5, 35, 29)).tobytes())
        with Image.open(io.BytesIO(self.req("GET", f"/api/rounds/{rid}").content)) as original:
            self.assertEqual(original.tobytes(), picture.tobytes())
        self.req("POST", path, json={**body, "x": 50}, expected=400)
        self.req("POST", path, json={**body, "width": 0}, expected=400)
        self.assertEqual(self.s.store.list()["total"], 2)

    def test_delete_retryable_job_removes_only_its_record_and_snapshots(self):
        studio = self.s.studio
        raw = png()
        self.req("POST", "/api/reference", data=raw)
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            jobs = self.req("POST", "/api/generate", json={"prompt": "two attempts", "count": 2, "has_image": True},
                            expected=202).json()["jobs"]
        drop, keep = (job["id"] for job in jobs)
        path = f"/api/queue/history/{drop}"
        self.req("DELETE", path, expected=404)  # Both jobs are still queued.
        with patch.object(studio, "_acquire_session", side_effect=RuntimeError("fixture offline")):
            studio._run_loop()

        snapshot = studio._ref_snapshot_path(drop, "first")
        with patch.object(studio, "_save_state_locked", side_effect=OSError("disk full")), self.assertRaises(OSError):
            studio.delete_failed_job(drop)
        self.assertEqual([job["id"] for job in studio.snapshot()["history"]], [keep, drop])
        self.assertEqual(snapshot.read_bytes(), raw)

        self.assertTrue(self.req("DELETE", path).json()["ok"])
        self.assertFalse(snapshot.exists())
        self.assertEqual(studio._ref_snapshot_path(keep, "first").read_bytes(), raw)
        self.assertEqual(self.req("GET", "/api/reference").content, raw)
        studio.recover()
        self.assertEqual([job["id"] for job in self.req("GET", "/api/queue").json()["history"]], [keep])
        self.req("DELETE", path, expected=404)
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            self.req("POST", f"/api/queue/{drop}/retry", expected=400)
            retried = self.req("POST", f"/api/queue/{keep}/retry", expected=202).json()["id"]
            self.req("DELETE", f"/api/queue/history/{keep}", expected=409)
            self.assertEqual(studio._ref_snapshot_path(retried, "first").read_bytes(), raw)

    def test_mask_and_retries_use_original_pixels_after_restart(self):
        route = "/api/rounds"
        src = png((321, 157), "navy")
        rid = self.req("POST", route + "/import?kind=image&name=original.png", data=src).json()["id"]
        self.req("POST", "/api/reference", data=png(color="green"))
        mask = {"source_id": rid, "strokes": [{"size": .001, "points": [[.5, .5]]},
                                              {"size": 2 / 157, "points": [[0, 0]]}]}
        body = {"prompt": "red {dot|spot}", "seed": 0, "edit_mask": mask}
        studio = self.s.studio
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            jid = self.req("POST", "/api/generate", json=body, expected=202).json()["jobs"][0]["id"]
            self.req("POST", "/api/generate", json={**body, "edit_mask": {**mask, "strokes": []}}, expected=400)
            self.req("POST", "/api/generate", json={**body, "reference_round_ids": [rid]}, expected=400)
        self.req("DELETE", route + "/" + rid)
        self.req("POST", "/api/reference", data=png(color="yellow"))
        with patch.object(studio, "_acquire_session", side_effect=RuntimeError("temporary failure")):
            studio._run_loop()
        self.assertTrue(studio.find_job(jid)["retryable"])
        studio.recover()
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            api = f"/api/queue/{jid}/retry"
            with ThreadPoolExecutor(2) as pool:
                retries = list(pool.map(lambda _: self.req("POST", api, json={}, expected=202).json()["id"], range(2)))
            self.assertEqual(retries[0], retries[1])
            self.assertEqual(len(studio.snapshot()["queue"]), 1)
            self.req("POST", "/api/generate", json=body, expected=400)
        with patch.object(self.s.colab, "has_credentials", return_value=False):
            self.assertEqual(studio.recover()["queued"], 1)
        uploads = {}
        session = SimpleNamespace(endpoint="ep-a100", accelerator="A100", machine_shape="test")
        with patch.object(studio, "_acquire_session", return_value=session), \
             patch.object(self.s.colab, "upload_file", side_effect=lambda s, p, dest: uploads.update({dest: p.read_bytes()})), \
             patch.object(self.s.colab, "execute_code"), \
             patch.object(self.s.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(png((700, 700), "red"))):
            studio._run_loop()
        self.assertEqual(studio.find_job(retries[0])["status"], "done")
        self.assertEqual(json.loads(uploads["content/job.json"])["seed"], 0)
        with Image.open(io.BytesIO(uploads["content/reference.bin"])) as crop:
            self.assertLess(crop.width, 321)
            self.assertEqual(crop.getpixel((0, 0)), (0, 0, 128))
        out = self.s.store.latest("image")
        self.assertEqual((out["width"], out["height"], out["source_rounds"], out["edit_source_id"]), (321, 157, [rid], rid))
        self.assertEqual(self.s.store.get(out["id"])["meta"]["edit_mask"], mask)
        expected = Image.open(io.BytesIO(src))
        expected.putpixel((160, 78), (255, 0, 0))
        expected.putpixel((0, 0), (255, 0, 0))
        with Image.open(self.s.store.media_path(out["id"])[1]) as actual:
            self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertFalse(list(studio.queue_refs_dir.iterdir()))

    def test_gallery_references_and_tail_frame_survive_a_failed_job(self):
        studio = self.s.studio
        images = [self.req("POST", "/api/rounds/import?kind=image", data=png(color=c)).json()["id"] for c in ("red", "blue")]
        originals = [self.s.store.media_path(rid)[1].read_bytes() for rid in images]
        video = mp4(self.root / "blocking.mp4").read_bytes()
        rid = self.req("POST", "/api/rounds/import?kind=video", data=video).json()["id"]
        base = {"mode": "video", "prompt": "follow", "seed": 17}
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            def submit(**fields):
                return self.req("POST", "/api/generate", json={**base, **fields}, expected=202).json()["jobs"][0]["id"]
            motion = submit(workflow="ref2va", video_round_id=rid, video_task="motion", reference_round_ids=images[::-1])
            frame = submit(workflow="fl2va", reference_round_ids=[images[0]], last_frame_round_id=images[1])
            self.req("POST", "/api/generate", json={**base, "workflow": "ref2va", "video_round_id": images[0]}, expected=400)
        with patch.object(studio, "_acquire_session", side_effect=RuntimeError("fixture offline")):
            studio._run_loop()
        self.req("POST", "/api/rounds/delete", json={"ids": [rid, *images], "permanent": True})
        studio.recover()
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            def retry(jid):
                return self.req("POST", f"/api/queue/{jid}/retry", json={}, expected=202).json()["id"]
            m, f = retry(motion), retry(frame)
            self.assertEqual(studio._ref_snapshot_path(m, "video").read_bytes(), video)
            self.assertEqual(studio._ref_snapshot_path(m, "first").read_bytes(), originals[1])
            self.assertEqual(studio._ref_snapshot_path(m, "ref_1").read_bytes(), originals[0])
            self.assertEqual(studio._ref_snapshot_path(f, "last").read_bytes(), originals[1])
        # Losing an explicitly requested tail frame must never turn the job into a first-frame-only render.
        studio._ref_snapshot_path(f, "last").unlink()
        with patch.object(self.s.colab, "has_credentials", return_value=False):
            self.assertEqual(studio.recover()["queued"], 1)
        self.assertEqual(studio.find_job(f)["status"], "error")
        self.assertFalse(studio.find_job(f)["retryable"])
        self.assertEqual(studio.refs_report()["items"], [])

    def test_last_frame_only_rewrite_and_generation(self):
        raw = png(color="purple")
        rid = self.req("POST", "/api/rounds/import?kind=image", data=raw).json()["id"]
        self.req("POST", f"/api/rounds/{rid}/use", json={"slot": "last"})
        self.req("POST", "/api/reference", data=png(color="green"))
        with gateway() as (url, key, calls):
            provider = self.s.studio.llm.save(kind="openai", name="fixture", base_url_value=url+"/open/v1",
                                              api_key=key, models=["open-model"])
            self.s.studio.llm.active(provider["providers"][0]["id"], "open-model")
            rewrite = self.req("POST", "/api/prompt", json={"text": "arrive at the gate", "mode": "video",
                               "workflow": "fl2va", "has_image": False, "has_last_image": True}).json()
            self.assertIn("L2VA", rewrite["format"])
            self.assertEqual(rewrite["images_used"], 1)
            self.assertIn("Last Frame at end", str(calls[-1][2]))
            self.assertNotIn("(First Frame at 0.00s)", str(calls[-1][2]))
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(self.s.studio, "_run_loop"):
            data = {"mode": "video", "workflow": "fl2va", "last_frame_round_id": rid, "prompt": "approach"}
            job = self.req("POST", "/api/generate", json=data, expected=202).json()["jobs"][0]
            payload = self.s.studio._queue[0]["payload"]
            self.assertFalse(payload["has_image"])
            self.assertTrue(payload["has_last_image"])
            self.assertTrue(self.s.studio._ref_snapshot_path(job["id"], "last").is_file())
            self.assertFalse(self.s.studio._ref_snapshot_path(job["id"], "first").exists())

    def test_video_edits_keep_the_submitted_clip_across_recovery(self):
        source = mp4(self.root / "previous.mp4", 3, audio=True)
        rid = self.s.store.save(source, "video", {"prompt": "previous", "duration_s": 240})
        studio = self.s.studio
        clip = self.req("POST", f"/api/rounds/{rid}/use", json={"slot": "video"}).json()["references"]["video"]
        self.assertEqual((clip["source"], clip["duration_s"]), (f"round:{rid}", 3))
        body = dict(mode="video", workflow="ref2va", video_reference_id=clip["id"], prompt="follow the turn")
        with patch.object(self.s.colab, "has_credentials", return_value=True), patch.object(studio, "_run_loop"):
            self.req("POST", "/api/generate", json={**body, "workflow": "fl2va"}, expected=400)
            self.req("POST", "/api/generate", json={**body, "video_task": "continue", "num_frames": 360}, expected=202)
            self.req("POST", "/api/generate", json={**body, "video_task": "motion"}, expected=400)
            self.req("POST", "/api/reference", data=png())
            self.req("POST", "/api/generate", json={**body, "video_task": "motion"}, expected=202)
            self.req("POST", "/api/video-reference", data=mp4(self.root / "next.mp4").read_bytes())
            self.req("POST", "/api/generate", json=body, expected=409)
        self.req("DELETE", "/api/rounds/" + rid)
        self.req("DELETE", "/api/reference")
        with patch.object(self.s.colab, "has_credentials", return_value=False):
            self.assertEqual(studio.recover()["queued"], 2)
        uploads, configs = [], []
        def capture(session, path, remote):
            if remote == "content/job.json":
                configs.append(json.loads(path.read_text()))
            elif remote == "content/reference_video.mp4":
                uploads.append(path.read_bytes())
        session = SimpleNamespace(endpoint="ep-a100", accelerator="A100", machine_shape="HIGH_RAM")
        with patch.object(studio, "_acquire_session", return_value=session), \
             patch.object(self.s.colab, "upload_file", side_effect=capture), patch.object(self.s.colab, "execute_code"), \
             patch.object(self.s.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(source.read_bytes()) if r.endswith(".mp4") else None):
            studio._run_loop()
        self.assertEqual(uploads, [source.read_bytes()] * 2)
        self.assertEqual([c["ref_count"] for c in configs], [0, 1])
        self.assertEqual(configs[0]["num_frames"], 345)
        self.assertIn("[video continuation]", configs[0]["prompt"])
        self.assertIn("<Picture 1>", configs[1]["prompt"])
        outputs = self.s.store.list(kind="video")["rounds"]
        self.assertEqual([r["video_task"] for r in outputs], ["motion", "continue"])
        self.assertTrue(all(r["chain_from"] == rid for r in outputs))
        self.assertFalse(list(studio.queue_refs_dir.iterdir()))

    def test_proxy_crud_and_effective_network(self):
        base = "/api/proxy"
        create = base + "/profiles"
        env_keys = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
        before_env = {k: os.environ.get(k) for k in env_keys}
        self.assertEqual(self.req("GET", base).json(), {"active": "", "profiles": [], "last_test": None})
        self.assert_error_envelope(self.req("POST", create, json={"label": "test"}, expected=400), "invalid_argument")
        self.assert_error_envelope(
            self.req("POST", create, json={"label": "bad", "url": "http://proxy.example:invalid"}, expected=400),
            "invalid_argument",
        )
        url = "socks5h://test-user:fixture-password@[::1]:1080"
        created = self.req("POST", create, json={"label": "Primary", "url": url})
        self.assertNotIn("fixture-password", created.text)
        self.assertNotIn("test-user", created.text)
        first = created.json()["active"]
        self.assertEqual(created.json()["profiles"][0]["masked"], "socks5h://***@[::1]:1080")
        self.assertEqual({k: os.environ.get(k) for k in env_keys}, before_env)
        self.assertEqual(stat.S_IMODE(self.s.studio.proxies.path.stat().st_mode), 0o600)
        added = self.req("POST", create, json={"label": "Backup", "url": "http://backup.example:8080"}).json()
        second = added["profiles"][1]["id"]
        self.assertEqual(added["active"], first)
        self.req("POST", base, json={"active": second})
        self.req("POST", create, json={"id": first, "label": "Renamed", "url": ""})
        self.assertEqual({k: os.environ.get(k) for k in env_keys}, before_env)
        response = requests.Response()
        response.status_code = 200
        response._content = b"loc=US\ncolo=EWR"
        response._content_consumed = True
        with patch("requests.Session.get", return_value=response) as probe:
            result = self.req("POST", base + "/test", json={"profile": first}).json()
            if probe.call_args and "proxies" in probe.call_args.kwargs:
                self.assertEqual(probe.call_args.kwargs["proxies"], {"http": url, "https": url})
        self.assertTrue(result["ok"])
        self.assertEqual(result["profile"], first)
        self.assertEqual(self.req("GET", base).json()["active"], second)
        with patch("requests.Session.get", side_effect=requests.exceptions.ProxyError(url)):
            failed = self.req("POST", base + "/test", json={"profile": first})
            self.assertFalse(failed.json()["ok"])
            self.assertNotIn("fixture-password", failed.text)
        with patch("requests.Session.get",
                   side_effect=requests.exceptions.ConnectionError(f"0x02: Connection not allowed by ruleset ({url})")):
            ruleset = self.req("POST", base + "/test", json={"profile": first})
            self.assertFalse(ruleset.json()["ok"])
            self.assertIn("0x02", ruleset.json()["error"])
            self.assertNotIn("fixture-password", ruleset.text)

        self.req("POST", base, json={"active": ""})
        self.assertEqual({k: os.environ.get(k) for k in env_keys}, before_env)
        self.req("POST", create, json={"id": second, "label": "Backup edited"})
        self.assertEqual(self.req("GET", base).json()["active"], "")
        self.req("POST", base, json={"active": first})
        self.req("DELETE", create + "/" + first)
        self.assertEqual(self.req("GET", base).json()["active"], second)
        self.req("DELETE", create + "/" + second)
        self.assertEqual({k: os.environ.get(k) for k in env_keys}, before_env)
        self.assert_error_envelope(self.req("DELETE", create + "/" + first, expected=404), "not_found")
        self.assert_error_envelope(self.req("POST", base, json={"active": first}, expected=404), "not_found")

    def test_proxy_migration_and_durable_selection(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"HTTP_PROXY": "http://system.example:8080"}):
            root = Path(td)
            queue = root / "queue.json"
            queue.write_text(json.dumps({"proxy_profile": "backup"}))
            (root / "proxy_custom.txt").write_text("socks5://custom.example:1080")
            config = {"proxy_url_primary": "http://first.example", "proxy_url_backup": "http://second.example"}

            def reopen():
                return ProxyProfiles(root, config, queue, on_change=lambda: None, log=self.s.log)

            routes = reopen()
            self.assertEqual(routes.state()["active"], "backup")
            self.assertEqual([p["id"] for p in routes.state()["profiles"]], ["primary", "backup", "custom"])
            routes.save("Renamed", "https://replacement.example", "primary")
            routes.configure("primary")
            routes.delete("custom")
            routes.close()
            restarted = reopen()
            self.assertEqual(restarted.state(), routes.state())
            # Proxy selection must never mutate process-global os.environ.
            self.assertEqual(os.environ["HTTP_PROXY"], "http://system.example:8080")
            with patch("draw_studio.proxy.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                restarted.delete("primary")
            self.assertEqual(restarted.state()["active"], "primary")
            self.assertFalse(list(restarted.path.parent.glob(".proxies-*")))
            restarted.delete("backup")
            restarted.delete("primary")
            self.assertEqual(os.environ["HTTP_PROXY"], "http://system.example:8080")
            self.assertEqual(reopen().state()["profiles"], [])
            self.assertTrue((root / "proxy_custom.txt").exists())

    def test_volume_owner_and_chunked_body_limit(self):
        async def open_second():
            other = create_app(root=self.root)
            async with other.router.lifespan_context(other):
                self.fail("second worker acquired the data volume")
        with self.assertRaisesRegex(RuntimeError, "一个 worker"):
            asyncio.run(open_second())
        chunk = b"x" * 1048576
        # Stream a request without Content-Length, as a reverse proxy can do.
        self.req("POST", "/api/reference", data=(chunk for _ in range(17)), expected=413)

    def test_fetch_conflict_preserves_concurrent_edit(self):
        args = {"kind": "openai", "name": "local", "base_url": "http://127.0.0.1/v1", "models": ["old"], "api_key": "test"}
        pid = self.req("POST", "/api/llm/providers", json=args).json()["active"]["provider_id"]
        started, finish = threading.Event(), threading.Event()
        def slow_list(provider):
            started.set()
            if not finish.wait(4):
                raise RuntimeError("timed out")
            return ["stale"]
        with patch("draw_studio.llm.list_models", side_effect=slow_list), ThreadPoolExecutor(1) as pool:
            response = pool.submit(self.req, "POST", f"/api/llm/providers/{pid}/models", expected=409)
            try:
                self.assertTrue(started.wait(3))
                self.req("POST", "/api/llm/providers", json={**args, "id": pid, "models": ["new"]})
            finally:
                finish.set()
            self.assertIn("变化", response.result().json()["error"])
        self.assertEqual(self.req("GET", "/api/llm").json()["active"]["model"], "new")

    def test_native_llm_models_images_selection_and_errors(self):
        self.assertEqual(self.req("GET", "/api/llm").json(), {"active": None, "providers": []})
        self.req("POST", "/api/prompt", json={"text": "画山"}, expected=400)
        self.req("POST", "/api/reference", data=png(), headers={"Content-Type": "image/png"})
        broken_proxy = "http://127.0.0.1:1"
        proxy_env = {"HTTP_PROXY": broken_proxy, "http_proxy": broken_proxy, "HTTPS_PROXY": broken_proxy,
                     "https_proxy": broken_proxy, "NO_PROXY": "", "no_proxy": ""}
        with gateway() as (base, key, calls), patch.dict(os.environ, proxy_env):
            ids = []
            for kind, prefix, model in (("openai", "/open/v1", "open-model"), ("anthropic", "/claude", "anthropic-model"), ("gemini", "/google", "gemini-model")):
                args = dict(kind=kind, base_url=base+prefix+"/", name=kind, api_key=key)
                state = self.req("POST", "/api/llm/providers", json=args).json()
                self.assertNotIn(key, json.dumps(state))
                p = state["providers"][-1]
                self.assertTrue(p["key_set"])
                self.assertIsNone(p["models_fetched_at"])
                self.assertEqual(p["base_url"], base+prefix)
                pid = p["id"]
                ids.append(pid)
                state = self.req("POST", f"/api/llm/providers/{pid}/models", json={}).json()
                self.assertEqual(state["providers"][-1]["models"], [model, "anthropic-alt"] if kind == "anthropic" else [model])
                self.assertIsInstance(state["providers"][-1]["models_fetched_at"], int)
                probe = self.req("POST", f"/api/llm/providers/{pid}/test", json={}).json()
                self.assertTrue(probe["ok"], probe)
                self.assertEqual(probe["model"], model)
                result = self.req("POST", "/api/prompt", json={"text": "画山", "editing": True, "provider_id": pid, "model": model}).json()
                self.assertEqual(result["images_used"], 1)
                self.assertEqual(result["prompt"], {"openai": "open result", "anthropic": "anthropic result", "gemini": "gemini result"}[kind])
                _, _, wire = calls[-1]
                if kind == "openai":
                    self.assertEqual(wire["messages"][0]["role"], "system")
                    self.assertTrue(wire["messages"][-1]["content"][-1]["image_url"]["url"].startswith("data:image/"))
                elif kind == "anthropic":
                    self.assertTrue(wire["system"] and wire["max_tokens"])
                    self.assertEqual(wire["messages"][-1]["content"][-1]["source"]["type"], "base64")
                else:
                    self.assertTrue(wire["systemInstruction"] and wire["generationConfig"]["maxOutputTokens"])
                    self.assertTrue(wire["contents"][-1]["parts"][-1]["inlineData"]["data"])
            active = {"provider_id": ids[2], "model": "gemini-model"}
            self.assertEqual(self.req("POST", "/api/llm/active", json=active).json()["active"], active)
            self.assertEqual(self.req("POST", "/api/prompt", json={"text": "画山"}).json()["model"], "gemini-model")
            self.req("POST", "/api/prompt", json={"text": "画山", "provider_id": ids[0]}, expected=400)
            self.req("POST", "/api/llm/active", json={**active, "model": "unknown"}, expected=400)
            self.req("POST", "/api/llm/providers", json={"id": ids[0], "kind": "openai", "name": "empty", "base_url": base, "models": []})
            state = self.req("DELETE", "/api/llm/providers/"+ids[2]).json()
            self.assertEqual(state["active"]["provider_id"], ids[1])
            edit = {"id": ids[1], "kind": "anthropic", "name": "bad", "base_url": base+"/bad", "api_key": ""}
            state = self.req("POST", "/api/llm/providers", json=edit).json()
            self.assertTrue(state["providers"][-1]["key_set"])
            err = self.req("POST", f"/api/llm/providers/{ids[1]}/models", json={}, expected=502).json()["error"]
            self.assertNotIn(key, err)
            self.assertIn("403", err)
            self.assertEqual(self.req("GET", "/api/llm").json(), state)
            self.assertFalse(self.req("POST", f"/api/llm/providers/{ids[1]}/test", json={}).json()["ok"])
            self.req("POST", "/api/prompt", json={"text": "画山"}, expected=502)
            self.req("POST", "/api/llm/providers", json={**edit, "id": "unknown"}, expected=404)
            self.req("POST", "/api/llm/providers", json={**edit, "base_url": "file:///tmp"}, expected=400)
            self.assertNotIn(key, "\n".join(self.s.log.since(0)[0]))
            self.assertEqual(Providers(self.root).state(), state)

    def test_workflow_uses_selected_model_across_review(self):
        def public_asset(url, **kwargs):
            if url.endswith(".png"):
                return png((320, 240)), "image/png", url
            return b'<img src="/first.png"><img src="/second.png">', "text/html", url

        def wait_for(path, status):
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                run = self.req("GET", path).json()["run"]
                if run["status"] == status:
                    return run
                if run["status"] == "error":
                    self.fail(run["error"])
                time.sleep(.02)
            self.fail(f"工作流没有进入 {status}")

        with gateway() as (upstream, key, calls), patch("draw_studio.workflows.web_assets.fetch_public_bytes", side_effect=public_asset):
            for kind, prefix, model in [("openai", "/open/v1", "open-model"), ("gemini", "/google", "gemini-model")]:
                state = self.req("POST", "/api/llm/providers", json={"kind": kind, "name": kind,
                                 "base_url": upstream+prefix, "api_key": key, "models": [model]}).json()
            r = self.req("POST", "/api/workflows/runs", expected=201, json={"topic": "mountains", "workflow": {
                "name": "模型审核", "steps": [
                    {"id": "script", "type": "llm_script", "pause_after": True, "config": {"output_format": "text"}},
                    {"id": "refs", "type": "web_asset_fetch", "config": {"url": "https://images.example/gallery", "max_images": 1,
                     "instruction": "{{script.text}}"}},
                    {"id": "prompt", "type": "h3_prompt", "config": {"workflow": "ref2va", "extra_ref_sources": ["refs"]}},
                ]}}).json()["run"]
            path = "/api/workflows/runs/"+r["id"]
            self.req("POST", path+"/start", json={}, expected=202)
            script = wait_for(path, "paused")["step_states"]["script"]["output"]
            self.assertEqual((script["model"], script["text"]), ("open-model", "open result"))
            self.req("POST", "/api/llm/active", json={"provider_id": state["providers"][1]["id"], "model": "gemini-model"})
            self.req("POST", path+"/resume", json={}, expected=202)
            end = wait_for(path, "done")["step_states"]
            image = end["refs"]["output"]["images"][0]
            self.assertTrue(image["source_url"].endswith("/second.png"))
            self.req("GET", path+"/assets/"+image["filename"]+"?thumb=1")
            shot = end["prompt"]["output"]["items"][0]
            self.assertEqual((shot["video_prompt"], shot["images_used"]), ("gemini result", 1))
            self.assertEqual(len([c for c in calls if c[0].endswith(":generateContent")]), 2)

    def test_retired_purge_api_preserves_archives_and_never_probes(self):
        archive = self.root / "purge"
        self.assertFalse(self.req("GET", "/api/purge").json()["enabled"])
        self.req("POST", "/api/purge/audit/clear")
        self.assertFalse(archive.exists())
        archive.mkdir()
        tuning = archive / "tuning.json"
        audit = archive / "audit.jsonl"
        tuning.write_text('{"harden": true, "refusal_retry": true}')
        audit.write_text('{"event":"archived"}\n')

        state = self.req("GET", "/api/purge").json()
        self.assertFalse(state["enabled"] or state["settings"]["harden"] or state["settings"]["refusal_retry"])
        self.assertEqual(state["audit"], {"counts": {}, "recent": []})
        self.assertEqual(self.req("POST", "/api/purge", json={"harden": False}).json(), state)
        self.req("POST", "/api/purge", json={"harden": True}, expected=410)
        self.req("POST", "/api/purge/audit/clear", expected=410)
        with patch.object(self.s.studio, "write_prompt_rich") as rewrite:
            probe = self.req("POST", "/api/purge/probe", json={}).json()
            self.assertEqual((probe["ok"], probe["attempts"]), (False, 0))
            self.assertIn("停用", probe["error"])
            result = self.req("POST", "/api/purge/detect", json={"text": "test"}).json()
            self.assertEqual(result["verdict"], "disabled")
            rewrite.assert_not_called()
        self.assertEqual(tuning.read_text(), '{"harden": true, "refusal_retry": true}')
        self.assertEqual(audit.read_text(), '{"event":"archived"}\n')

    def test_rewrite_refusal_is_sent_to_each_model_only_once(self):
        archive = self.root / "purge"
        archive.mkdir()
        (archive / "tuning.json").write_text('{"refusal_retry":true, "harden":true}')
        host = {"routable": True, "default_model": {"provider": "host", "model": "model-a"}}
        with patch.object(self.s.dsh, "status", return_value=host), \
             patch.object(self.s.dsh, "run_turn", return_value="I cannot help with that.") as complete:
            self.req("POST", "/api/prompt", json={"text": "高山"}, expected=502)
            complete.assert_called_once()

        with gateway() as (base, key, _calls):
            provider = self.req("POST", "/api/llm/providers", json={
                "kind": "openai", "name": "Fixture", "base_url": base + "/open/v1",
                "api_key": key, "models": ["open-model"],
            }).json()["providers"][0]["id"]
            refused = {"choices": [{"message": {"refusal": "Declined", "content": None}}]}
            with patch("draw_studio.llm._request", return_value=refused) as request:
                result = self.req("POST", "/api/prompt", expected=502, json={
                    "text": "高山", "provider_id": provider, "model": "open-model",
                })
                self.assertIn("拒绝", result.json()["error"])
                request.assert_called_once()
        self.assertFalse((archive / "audit.jsonl").exists())

    def test_rewrite_preference_and_existing_database(self):
        with gateway() as (base, key, calls):
            payload = {"kind": "openai", "name": "Fixture", "base_url": base+"/open/v1", "api_key": key, "models": ["open-model"]}
            p = self.req("POST", "/api/llm/providers", json=payload).json()["providers"][0]
            self.assertFalse(p["enhanced_rewrite"])
            self.assertFalse(p["legacy_template"])
            self.req("POST", "/api/prompt", json={"text": "高山"})
            normal = calls[-1][2]["messages"][0]["content"]
            payload.update(id=p["id"], enhanced_rewrite=True)
            self.req("POST", "/api/llm/providers", json=payload)
            result = self.req("POST", "/api/prompt", json={"text": "高山"}).json()
            self.assertIn("增强改写", result["format"])
            self.assertTrue(calls[-1][2]["messages"][0]["content"].startswith(normal))
            enhanced = calls[-1][2]["messages"][0]["content"]
            self.assertNotEqual(enhanced, normal)
            registry = Providers(self.root)
            self.assertTrue(registry.state()["providers"][0]["enhanced_rewrite"])
            self.assertEqual(stat.S_IMODE(registry.path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(registry.path.parent.stat().st_mode), 0o700)
            # Simulate the previous schema without the preference column.
            with closing(sqlite3.connect(registry.path)) as db, db:
                db.execute("ALTER TABLE providers DROP COLUMN enhanced_rewrite")
                db.execute("UPDATE providers SET legacy=1")
            registry = Providers(self.root)
            existing = registry.state()["providers"][0]
            self.assertEqual(existing["id"], p["id"])
            self.assertTrue(existing["enhanced_rewrite"] and existing["legacy_template"])
            for enabled in (False, True):
                self.req("POST", "/api/llm/providers", json={**payload, "enhanced_rewrite": enabled})
                updated = registry.state()["providers"][0]
                self.assertEqual(updated["enhanced_rewrite"], enabled)
                self.assertTrue(updated["legacy_template"])
                self.req("POST", "/api/prompt", json={"text": "高山"})
                expected = normal if not enabled else enhanced
                self.assertEqual(calls[-1][2]["messages"][0]["content"], expected)
            registry.delete(p["id"])
            self.assertEqual(Providers(self.root).state(), {"providers": [], "active": None})

    def test_running_summary_and_multiple_paused_runs(self):
        engine = self.s.workflows
        body = {"workflow": {"name": "审核", "steps": [
            {"id": "one", "type": "asset_input", "pause_after": True},
            {"id": "two", "type": "llm_script", "config": {"instruction": "{{one.count}}"}}]}}
        def wait_paused(rid):
            thread = engine._active_thread
            if thread:
                thread.join(3)
            self.assertEqual(engine.get_run(rid)["status"], "paused")
        first = engine.create_run(body)["id"]
        engine.start_run(first)
        wait_paused(first)
        second = engine.create_run(body)["id"]
        entered, finish = threading.Event(), threading.Event()
        def step(run, task):
            entered.set()
            if not finish.wait(4):
                raise RuntimeError("timed out")
            return {}
        with patch.object(engine, "_run_step", side_effect=step):
            engine.start_run(second)
            try:
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.req("GET", "/api/status").json()["workflow_active"]["id"], second)
                self.assertTrue(self.req("GET", "/healthz", auth=False).json()["workflow_running"])
            finally:
                finish.set()
            wait_paused(second)
        self.assertEqual(engine.active_summary()["id"], second)
        self.req("POST", f"/api/workflows/runs/{second}/cancel", json={})
        self.assertEqual(engine.active_summary()["id"], first)
        self.req("DELETE", f"/api/workflows/runs/{first}")
        self.assertIsNone(engine.active_summary())

    def test_recover_interrupted_workflow_at_step_boundary(self):
        engine = self.s.workflows
        run = engine.create_run({"workflow": {"name": "重启恢复", "steps": [
            {"id": "one", "type": "asset_input"}, {"id": "two", "type": "asset_input"}]}})
        path = self.root / "workflows" / "runs" / run["id"] / "run.json"
        on_disk = json.loads(path.read_text())
        on_disk.update(status="running", current_step_id="two")
        on_disk["step_states"]["one"].update(status="done", output={"note": "已审核"})
        on_disk["step_states"]["two"]["status"] = "running"
        path.write_text(json.dumps(on_disk))
        recovered = WorkflowEngine(self.root, self.s.studio, self.s.store, self.s.log)
        self.assertEqual(recovered.active_summary()["done_steps"], 1)
        state = recovered.get_run(run["id"])
        self.assertEqual(state["status"], "paused")
        self.assertIsNone(state["current_step_id"])
        self.assertEqual(state["step_states"]["two"]["status"], "pending")
        self.assertEqual(state["step_states"]["one"]["output"], {"note": "已审核"})

    def test_draft_upload_thumbnail_pause_resume(self):
        create = {"request_id": "b"*32, "workflow": {"name": "审核素材", "steps": [
            {"id": "first", "type": "asset_input", "pause_after": True},
            {"id": "second", "type": "llm_script", "config": {"instruction": "{{first.count}}", "output_format": "text"}}]}}
        run = self.req("POST", "/api/workflows/runs", json=create, expected=201).json()["run"]
        rid = run["id"]
        self.assertEqual(self.req("POST", "/api/workflows/runs", json=create, expected=201).json()["run"]["id"], rid)
        self.assertEqual(len(self.req("GET", "/api/workflows/runs").json()["runs"]), 1)
        base = "/api/workflows/runs/"+rid
        raw = png()
        upload = base+"/assets?step_id=first"
        response = self.req("POST", upload, data=raw).json()
        name = response["asset"]["filename"]
        self.assertEqual(response["filename"], name)
        self.assertEqual(self.req("POST", upload, data=raw).json()["filename"], name)
        self.req("POST", upload, data=b"not an image", expected=400)
        self.req("POST", base+"/assets?step_id=missing", data=raw, expected=400)
        full = self.req("GET", base).json()["run"]
        self.assertEqual(full["status"], "draft")
        self.assertEqual(full["workflow"]["steps"][0]["config"]["asset_files"], [name])
        url = base+"/assets/"+name
        self.assertEqual(self.req("GET", url).content, raw)
        thumb = self.req("GET", url+"?thumb=1")
        self.assertEqual(Image.open(io.BytesIO(thumb.content)).size, (480, 320))
        self.assertEqual(thumb.headers["Content-Type"], "image/jpeg")
        self.assertIn("private", thumb.headers["Cache-Control"])
        self.req("GET", url+"?thumb=1", headers={"If-None-Match": thumb.headers["etag"]}, expected=304)
        self.req("GET", url+"?thumb=1", auth=False, expected=401)
        self.assertEqual(self.req("GET", url, headers={"Range": "bytes=2-6"}, expected=206).content, raw[2:7])
        self.req("GET", url, headers={"Range": "bytes=9999999-"}, expected=416)
        self.assertEqual(self.req("HEAD", url).content, b"")
        self.req("POST", base+"/start", json={"draft_only": True}, expected=202)
        def wait(status):
            end = time.monotonic() + 3
            while time.monotonic() < end:
                state = self.req("GET", base).json()["run"]
                if state["status"] == status:
                    return
                time.sleep(.02)
            self.fail(state)
        wait("paused")
        summary = self.req("GET", "/api/status").json()["workflow_active"]
        self.assertEqual((summary["id"], summary["done_steps"], summary["total_steps"]), (rid, 1, 2))
        self.assertFalse(self.req("GET", "/healthz", auth=False).json()["busy"])
        recovered = WorkflowEngine(self.root, self.s.studio, self.s.store, self.s.log)
        self.assertEqual(recovered.active_summary(), summary)
        self.req("POST", base+"/start", json={"draft_only": True}, expected=409)
        with patch.object(self.s.studio, "call_llm", return_value=("OK", "test")):
            self.req("POST", base+"/resume", json={}, expected=202)
            wait("done")
        self.assertIsNone(self.req("GET", "/api/status").json()["workflow_active"])
        self.req("DELETE", url)
        self.req("GET", url+"?thumb=1", expected=404)
        self.assertFalse((self.root/"workflows"/"runs"/rid/"thumbs"/(name+".jpg")).exists())

    def test_colab_oauth_error_classification_and_retry(self):
        from oauthlib.oauth2 import InvalidGrantError

        self.assertEqual(self.req("POST", "/api/colab/auth/complete", json={"code": "   "}, expected=400).json()["error"],
                         "授权码不能为空")
        self.assertIn("授权会话已失效",
                      self.req("POST", "/api/colab/auth/complete", json={"code": "4/0A-stale"}, expected=400).json()["error"])

        started = self.req("POST", "/api/colab/auth/start").json()
        self.assertIn("https://", started["auth_url"])
        self.assertIsNotNone(self.s.colab._pending_flow)

        cases = [
            (requests.exceptions.ConnectionError("dns failed"), "无法连接 Google 授权服务器", "出口线路"),
            (requests.exceptions.ProxyError("proxy down"), "当前代理", "出口线路"),
            (requests.exceptions.Timeout("timed out"), "超时", "出口线路"),
            (InvalidGrantError("bad code"), "授权码无效", "重新获取授权链接"),
        ]
        for exc, first_hint, second_hint in cases:
            with self.subTest(exc=type(exc).__name__), patch.object(self.s.colab._pending_flow, "fetch_token", side_effect=exc):
                msg = self.req("POST", "/api/colab/auth/complete", json={"code": "4/0A-test"}, expected=400).json()["error"]
                self.assertIn(first_hint, msg)
                self.assertIn(second_hint, msg)
                self.assertIsNotNone(self.s.colab._pending_flow)
        logs, _ = self.s.log.since(0)
        self.assertTrue(any("Google Colab 授权失败" in line for line in logs))

        fake_creds = SimpleNamespace(to_json=lambda: json.dumps({"token": "ok"}))
        with patch.object(self.s.colab._pending_flow, "fetch_token", return_value={"access_token": "ok"}) as fetch_mock, \
             patch.object(type(self.s.colab._pending_flow), "credentials", property(lambda _self: fake_creds), create=True), \
             patch.object(self.s.colab, "_fetch_email", return_value="user@example.com"), \
             patch.object(self.s.colab, "status_report", return_value={**self.s.colab._unauthed_report(), "authed": True, "email": "user@example.com"}):
            done = self.req("POST", "/api/colab/auth/complete", json={"code": "4/0A-good"}).json()
        fetch_mock.assert_called_once_with(code="4/0A-good")
        self.assertTrue(done["authed"])
        self.assertIsNone(self.s.colab._pending_flow)

    def test_proxy_test_loopback_hint_in_docker(self):
        saved = self.s.studio.proxies.save("本地代理", "http://127.0.0.1:7897")
        pid = saved["profiles"][0]["id"]
        with patch("requests.Session.get", side_effect=requests.exceptions.ConnectionError("refused")):
            with patch("draw_studio.proxy._in_docker", return_value=True):
                res = self.req("POST", "/api/proxy/test", json={"profile": pid}).json()
                self.assertFalse(res["ok"])
                self.assertIn("127.0.0.1", res["error"])
            with patch("draw_studio.proxy._in_docker", return_value=False):
                res = self.req("POST", "/api/proxy/test", json={"profile": pid}).json()
                self.assertFalse(res["ok"])
                self.assertEqual(res["error"], "代理连接失败或超时，请检查地址与凭据")

    def test_proxy_test_socks5_remote_dns_hint(self):
        s5 = self.s.studio.proxies.save("S5", "socks5://user:fixture-pass@proxy.example:1080")["profiles"][0]["id"]
        s5h = self.s.studio.proxies.save("S5H", "socks5h://user:fixture-pass@proxy.example:1080")["profiles"][1]["id"]
        s5_local = self.s.studio.proxies.save("S5Local", "socks5://127.0.0.1:7897")["profiles"][2]["id"]
        with patch("draw_studio.proxy.requests.Session.get", side_effect=requests.exceptions.ConnectTimeout("timed out")):
            with patch("draw_studio.proxy._in_docker", return_value=False):
                resp5 = self.req("POST", "/api/proxy/test", json={"profile": s5})
                res5 = resp5.json()
                self.assertFalse(res5["ok"])
                self.assertIn("socks5h://", res5["error"])
                self.assertNotIn("fixture-pass", resp5.text)
                self.assertNotIn("user", resp5.text)

                resp5h = self.req("POST", "/api/proxy/test", json={"profile": s5h})
                res5h = resp5h.json()
                self.assertFalse(res5h["ok"])
                self.assertEqual(res5h["error"], "代理连接失败或超时，请检查地址与凭据")
                self.assertNotIn("fixture-pass", resp5h.text)

            with patch("draw_studio.proxy._in_docker", return_value=True):
                res_local = self.req("POST", "/api/proxy/test", json={"profile": s5_local}).json()
                self.assertFalse(res_local["ok"])
                self.assertIn("127.0.0.1", res_local["error"])

    def test_queue_job_exposes_optional_workflow_identifiers(self):
        from draw_studio.generation.parameters import normalize_job

        with patch.object(self.s.colab, "has_credentials", return_value=True), \
             patch.object(self.s.studio, "_start_runner_locked", return_value=False):
            wf_payload = normalize_job({
                "prompt": "workflow shot",
                "workflow_run_id": "  wr_1234abcd  ",
            })
            wf_payload["workflow_step_id"] = "  keyframes  "
            wf_job = self.s.studio.enqueue_with_refs(wf_payload, [png()])[0]

            standalone_job = self.s.studio.enqueue_with_refs(normalize_job({"prompt": "studio solo"}), [png()])[0]

            status = self.req("GET", "/api/status").json()
            by_id = {j["id"]: j for j in status["queue"]}

        self.assertEqual(wf_job["workflow_run_id"], "wr_1234abcd")
        self.assertEqual(wf_job["workflow_step_id"], "keyframes")
        self.assertEqual(by_id[wf_job["id"]]["workflow_run_id"], "wr_1234abcd")
        self.assertEqual(by_id[wf_job["id"]]["workflow_step_id"], "keyframes")

        self.assertIsNone(standalone_job["workflow_run_id"])
        self.assertIsNone(standalone_job["workflow_step_id"])
        self.assertIsNone(by_id[standalone_job["id"]]["workflow_run_id"])
        self.assertIsNone(by_id[standalone_job["id"]]["workflow_step_id"])

    def test_range_multipart_head_if_range_and_mixed_ranges(self):
        raw = png((64, 64), "navy")
        rid = self.req("POST", "/api/rounds/import?kind=image&name=range.png", data=raw).json()["id"]
        path = f"/api/rounds/{rid}"
        head_full = self.req("HEAD", path)
        etag = head_full.headers["ETag"]
        last_mod = head_full.headers["Last-Modified"]

        # 1. Multipart GET and HEAD must agree on exact non-zero Content-Length.
        mp_headers = {"Range": "bytes=0-15, 20-35"}
        mp_get = self.req("GET", path, headers=mp_headers, expected=206)
        mp_head = self.req("HEAD", path, headers=mp_headers, expected=206)
        self.assertGreater(len(mp_get.content), 0)
        self.assertEqual(int(mp_get.headers["Content-Length"]), len(mp_get.content))
        self.assertEqual(int(mp_head.headers["Content-Length"]), len(mp_get.content))
        self.assertEqual(mp_head.headers["Content-Type"], mp_get.headers["Content-Type"])

        # 2. Mixed range retains satisfiable members instead of failing with 416; >64 ranges rejected with 416.
        mixed = self.req("GET", path, headers={"Range": f"bytes=0-9, {len(raw) + 100}-{len(raw) + 200}"}, expected=206)
        self.assertEqual(mixed.content, raw[:10])
        too_many = "bytes=" + ",".join(f"{i}-{i}" for i in range(65))
        self.req("GET", path, headers={"Range": too_many}, expected=416)

        # 3. If-Range matching strong ETag or Last-Modified yields 206; mismatched/weak validator yields full 200.
        matched_etag = self.req("GET", path, headers={"Range": "bytes=0-15", "If-Range": etag}, expected=206)
        self.assertEqual(matched_etag.content, raw[:16])
        matched_date = self.req("GET", path, headers={"Range": "bytes=0-15", "If-Range": last_mod}, expected=206)
        self.assertEqual(matched_date.content, raw[:16])
        for stale in ('"stale-etag"', f"W/{etag}", "Mon, 01 Jan 2020 00:00:00 GMT", "not-a-date"):
            full = self.req("GET", path, headers={"Range": "bytes=0-15", "If-Range": stale}, expected=200)
            self.assertEqual(full.content, raw)

    def test_reference_upload_rejects_truncated_jpeg(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (180, 90, 40)).save(buf, format="JPEG", quality=90)
        valid_jpeg = buf.getvalue()
        # Strip trailing bytes so Pillow verify() still succeeds on headers while load() detects truncation.
        truncated = valid_jpeg[:-24]
        with Image.open(io.BytesIO(truncated), formats=("JPEG",)) as probe:
            probe.verify()
        bad = self.req("POST", "/api/reference", data=truncated, expected=400)
        self.assert_error_envelope(bad, "invalid_argument")
        ok = self.req("POST", "/api/reference", data=valid_jpeg, expected=200)
        self.assertTrue(ok.json()["ok"])

    def test_strict_extra_forbid_purge_410_contract_and_legacy_scene_index(self):
        # 1. Extra fields rejected on AgentTurn, PurgeSettings, DetectRequest, ProbeRequest.
        for path, payload in (
            ("/api/purge", {"harden": False, "unexpected_flag": True}),
            ("/api/purge/detect", {"text": "hello", "extra_field": 1}),
            ("/api/purge/probe", {"text": "hello", "extra_field": 1}),
            ("/api/workflows/agent/turn", {"workspace": "image", "message": "hi", "unknown_field": 1}),
        ):
            resp = self.req("POST", path, json=payload, expected=400)
            self.assert_error_envelope(resp, "invalid_argument")

        # 2. HTTP 410 declarations in OpenAPI attach ErrorEnvelope schema, and WorkflowRun exposes paused_step_id.
        spec = self.app.openapi()
        for path in ("/api/purge", "/api/purge/audit/clear"):
            r410 = spec["paths"][path]["post"]["responses"]["410"]
            self.assertEqual(
                r410["content"]["application/json"]["schema"]["$ref"],
                "#/components/schemas/ErrorEnvelope",
            )
        self.assertIn("paused_step_id", spec["components"]["schemas"]["WorkflowRun"]["properties"])

        # 3. Legacy empty string scene_index="" normalizes to None on workflow run creation.
        wf = {
            "name": "legacy-scene",
            "steps": [
                {"id": "s1", "type": "llm_script", "config": {"scene_count": 2}},
                {"id": "s2", "type": "image_gen", "config": {"scenes_from": "s1", "scene_index": ""}},
                {"id": "s3", "type": "h3_prompt", "config": {"scenes_from": "s1", "scene_index": ""}},
                {"id": "s4", "type": "video_gen", "config": {"scenes_from": "s1", "scene_index": ""}},
            ],
        }
        created = self.req("POST", "/api/workflows/runs", json={"workflow": wf, "topic": "test"}, expected=201).json()
        self.assertIsNone(created["run"]["workflow"]["steps"][1]["config"]["scene_index"])
        # Non-numeric string or bool scene_index must still be rejected by strict int validation.
        for bad_val in ("abc", True):
            bad_wf = {
                "name": "bad-scene",
                "steps": [{"id": "s1", "type": "image_gen", "config": {"scene_index": bad_val}}],
            }
            self.req("POST", "/api/workflows/runs", json={"workflow": bad_wf, "topic": "test"}, expected=400)

    def test_estimate_offload_propagates_studio_proxy_transport(self):
        from draw_studio.colab.diffusion_estimate import DiffusionEstimate

        captured: dict[str, object] = {}

        def fake_estimate(body, token="", **kwargs):
            captured["body"] = body
            captured["token"] = token
            captured["kwargs"] = kwargs
            return DiffusionEstimate(
                repo="MiniMaxAI/MiniMax-H3",
                revision="main",
                pipeline="test",
                components_gib={"transformer": 1.0},
                weights_gib=1.0,
                resident_gib=2.0,
                component_gib=1.5,
                scope="video_denoise",
                notes=[],
            )

        with patch("draw_studio.api.generation.estimate", side_effect=fake_estimate):
            resp = self.req(
                "POST",
                "/api/offload/estimate",
                json={"mode": "video", "model": "minimax-h3", "width": 768, "height": 1280, "frames": 121},
                expected=200,
            )
            self.assertEqual(resp.json()["repo"], "MiniMaxAI/MiniMax-H3")
        self.assertIs(captured["kwargs"].get("transport"), self.s.studio.proxies)

    def test_w2a_p1_18_latest_image_agrees_with_use_latest_after_cache_stage_failure(self):
        from draw_studio import gallery as gallery_mod

        red_png = png((64, 64), "red")
        green_png = png((64, 64), "green")
        src_red = self.root / "red.png"
        src_green = self.root / "green.png"
        src_red.write_bytes(red_png)
        src_green.write_bytes(green_png)

        r1 = self.s.store.save(src_red, "image", {"prompt": "first red"})
        self.assertEqual(r1, "001")
        self.assertEqual(self.req("GET", "/api/image").content, red_png)

        # Inject OSError when staging latest.png during save of round 002 -> latest.png stays stale!
        orig_stage = gallery_mod._stage_copy

        def fail_latest_stage(src, dest_dir, prefix):
            if prefix.startswith(".latest."):
                raise OSError("ENOSPC staging latest.png")
            return orig_stage(src, dest_dir, prefix)

        with patch.object(gallery_mod, "_stage_copy", side_effect=fail_latest_stage):
            r2 = self.s.store.save(src_green, "image", {"prompt": "second green"})
            self.assertEqual(r2, "002")
            # Even while latest.png repair still fails, /api/image resolves canonical round 002!
            self.assertEqual(self.req("GET", "/api/image").content, green_png)

        # Once disk space returns, /api/image repairs latest.png and agrees with /api/use-latest-image!
        self.assertEqual(self.req("GET", "/api/image").content, green_png)
        self.assertEqual((self.s.store.out / "latest.png").read_bytes(), green_png)
        used = self.req("POST", "/api/use-latest-image").json()
        self.assertEqual(used["id"], "002")
        self.assertEqual(self.req("GET", "/api/reference").content, green_png)

    def test_w2a_p2_02_oversized_range_header_returns_416_not_500(self):
        sample = png((32, 32), "blue")
        rid = self.req("POST", "/api/rounds/import?kind=image", data=sample).json()["id"]
        huge = "9" * 4301
        for bad_range in (f"bytes={huge}-", f"bytes=0-{huge}", f"bytes=-{huge}"):
            resp = self.req("GET", f"/api/rounds/{rid}", headers={"Range": bad_range}, expected=416)
            self.assert_error_envelope(resp, "range_not_satisfiable")
            self.assertEqual(resp.headers.get("content-range"), f"bytes */{len(sample)}")
            head = self.req("HEAD", f"/api/rounds/{rid}", headers={"Range": bad_range}, expected=416)
            self.assertEqual(head.content, b"")
            self.assertEqual(head.headers.get("content-range"), f"bytes */{len(sample)}")

    def test_3a_p1_05_prompt_api_reserves_scope_before_selection_and_blocks_concurrent_delete(self):
        from draw_studio.generation import prompt_service

        scope = "cr_" + "a" * 32
        self.s.harness_store.prompt_session(scope, "image", None)

        # 1. Pause model resolution AFTER /api/prompt selected cr_* -> DELETE must return 409 session_busy!
        orig_resolve = prompt_service.resolve_llm_target
        delete_status: list[int] = []
        delete_code: list[str] = []

        def pause_during_model_resolve(*args, **kwargs):
            resp = self.req("DELETE", f"/api/workflows/agent/conversations/{scope}", expected=409)
            delete_status.append(resp.status_code)
            delete_code.append(resp.json()["code"])
            return orig_resolve(*args, **kwargs)

        host = {"routable": True, "default_model": {"provider": "host", "model": "model-a"}}
        with patch.object(self.s.dsh, "status", return_value=host), \
             patch.object(self.s.dsh, "run_turn", return_value="detailed prompt"), \
             patch.object(prompt_service, "resolve_llm_target", side_effect=pause_during_model_resolve):
            res = self.req("POST", "/api/prompt", json={"text": "日落海港", "composer_scope": scope}, expected=200)
            self.assertEqual(res.json()["prompt"], "detailed prompt")

        self.assertEqual(delete_status, [409])
        self.assertEqual(delete_code, ["session_busy"])
        self.assertIsNotNone(self.s.harness_store.get_session(scope))

        # 2. When active session is an as_* sub-session under cr_*, /api/prompt also reserves the selected as_* key.
        sub = self.s.harness_store.create_session(scope=scope, workspace="image", title="sub", activate=True)
        sub_key = sub["key"]
        sub_delete_codes: list[str] = []

        def pause_for_sub_delete(*args, **kwargs):
            resp = self.req("DELETE", f"/api/workflows/agent/conversations/{sub_key}", expected=409)
            sub_delete_codes.append(resp.json()["code"])
            return orig_resolve(*args, **kwargs)

        with patch.object(self.s.dsh, "status", return_value=host), \
             patch.object(self.s.dsh, "run_turn", return_value="sub prompt"), \
             patch.object(prompt_service, "resolve_llm_target", side_effect=pause_for_sub_delete):
            res = self.req("POST", "/api/prompt", json={"text": "雪夜灯火", "composer_scope": scope}, expected=200)
            self.assertEqual(res.json()["prompt"], "sub prompt")
        self.assertEqual(sub_delete_codes, ["session_busy"])

        # 3. While DELETE holds deletion_guard(scope), /api/prompt fails closed with 409 session_busy BEFORE prompt_session.
        scope2 = "cr_" + "b" * 32
        with self.s.harness_sessions.deletion_guard((scope2,)):
            with patch.object(self.s.harness_store, "prompt_session", side_effect=AssertionError("must not select during delete")):
                resp = self.req("POST", "/api/prompt", json={"text": "海雾", "composer_scope": scope2}, expected=409)
                self.assert_error_envelope(resp, "session_busy")
        self.assertIsNone(self.s.harness_store.get_session(scope2))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
