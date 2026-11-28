"""Runtime regressions across the native adapter, profiles, and the loopback bridge."""
import asyncio
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from draw_studio.logs import redact_secrets
from draw_studio.workflows import agent_plugins as plugins, copilot, dsh_daemon, prompt_rules
from draw_studio.workflows.agent_bridge import ToolBridge
from draw_studio.workflows.agent_tools import TOOLS, EditorTools
from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.harness_store import TELEMETRY_MAX, TELEMETRY_TTL, UNDO_TTL
from draw_studio.workflows.harness_telemetry import TurnTelemetry
from draw_studio.workflows.shot_service import RewriteInput, apply_shot_edits, read_shots, rewrite_prompt, undo_change
from tests.harness_fixture import local_runtime, stateful_model
from tests.test_harness_tools import editor, step

KEY = "wr_" + "a" * 32


def provider(base="https://model.example/v1", **attrs):
    return SimpleNamespace(id="llm_a", kind="openai", base=base, key="fixture-key", **attrs)


class HarnessRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_fixed_tool_registration_order_system_voice_and_skills(self):
        self.assertEqual([tool["name"] for tool in dsh_daemon.tools_payload()], list(TOOLS))
        spec = (Path(__file__).resolve().parents[1] / "docs/harness/ui-motion-spec.md").read_text(encoding="utf-8")
        voice, examples = spec.split("### 4.5", 1)[1].split("```text\n", 1)[1].split("```", 1)
        table = examples[examples.index("| 用户"):].split("\n\n", 1)[0]
        self.assertTrue(dsh_daemon.SYSTEM.endswith(voice + "\n" + table + "\n"))
        self.assertTrue((dsh_daemon.SKILLS_DIR / "h3-prompt-writing" / "SKILL.md").is_file())
        self.assertTrue((dsh_daemon.SKILLS_DIR / "image-prompt-writing" / "SKILL.md").is_file())
        self.assertIn("Video Prompt Writing Guide", prompt_rules.load_h3_guide("i2va"))

    def test_redact_secrets_masks_dsh_web_query_tokens(self):
        line = "dsh web ready at http://127.0.0.1:3080/?token=super-secret-value&access_token=abc123&api_key=xyz789"
        masked = redact_secrets(line)
        self.assertNotIn("super-secret-value", masked)
        self.assertNotIn("abc123", masked)
        self.assertNotIn("xyz789", masked)
        self.assertIn("?token=***", masked)
        self.assertIn("&access_token=***", masked)
        self.assertIn("&api_key=***", masked)

    def test_plugin_events_keep_all_names_and_ops_without_duplicate_builtins(self):
        daemon = dsh_daemon.DshWebDaemon(SimpleNamespace(root=self.root, studio=SimpleNamespace(), log=lambda _: None))
        self.addCleanup(daemon.shutdown)
        bridge = ToolBridge()
        bridge.control_port = 12345
        daemon._bridge = bridge
        daemon._ready.set()

        ndjson = "\n".join(json.dumps(ev) for ev in [
            {"type": "session", "state": "new", "process_id": 99},
            {"type": "tool_call", "name": "studio_read_workflow", "call_id": "builtin"},
            {"type": "tool_result", "name": "studio_read_workflow", "call_id": "builtin", "ok": True},
            {"type": "tool_call", "name": "studio_shot_timing", "call_id": "timing", "args": {}},
            {"type": "tool_call", "name": "another_plugin", "call_id": "plugin", "args": {"op": "inspect"}},
            {"type": "tool_result", "name": "another_plugin", "call_id": "plugin", "args": {"op": "inspect"}, "ok": False},
            {"type": "tool_result", "name": "studio_shot_timing", "call_id": "timing", "args": {}, "ok": True},
            {"type": "usage", "hit": 5, "miss": 3},
            {"type": "done", "message": "Done"},
        ]).splitlines()

        class FakeResp:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_lines(self, decode_unicode=True): return iter(ndjson)

        events = []
        ed = editor()
        with patch.object(daemon, "ensure_started", return_value=bridge), \
             patch.object(dsh_daemon.requests.Session, "post", return_value=FakeResp()):
            answer = daemon.run_turn(ed, KEY, "t1", "hi", [], events.append, threading.Event())
        self.assertEqual(answer, "Done")
        tool_events = [e for e in events if e["type"] == "tool"]
        self.assertEqual([(e["name"], e.get("op"), e["ok"]) for e in tool_events], [
            ("studio_shot_timing", None, None), ("another_plugin", "inspect", None),
            ("another_plugin", "inspect", False), ("studio_shot_timing", None, True),
        ])
        self.assertNotIn("op", tool_events[0])
        self.assertEqual(tool_events[1]["call_id"], tool_events[2]["call_id"])
        self.assertIn({"type": "_usage", "hit": 5, "miss": 3}, events)

    def test_bridge_auth_limits_ready_context_and_failure_events(self):
        bridge = ToolBridge()
        tools = editor(step("script", "llm_script"))
        events = []
        cancel = threading.Event()
        with bridge.serve() as env, requests.Session() as http:
            http.trust_env = False
            url = env["STUDIO_TOOL_URL"].removesuffix("/tool")
            token = env["STUDIO_TOOL_TOKEN"]

            def post(path, *, expected=200, authenticated=True, **kwargs):
                headers = {"Authorization": "Bearer " + token} if authenticated else {}
                res = http.post(url + path, timeout=3, headers=headers, **kwargs)
                self.assertEqual(res.status_code, expected, res.text[:160])
                return res.json()

            self.assertEqual(post("/context", expected=403, authenticated=False, json={})["code"], "invalid_argument")
            post("/context", expected=400, data=b"x" * 1_000_001)
            post("/context", expected=400, data=b'{"n":NaN}')
            post("/ready", json={"port": 12345, "pid": 1})
            post("/ready", expected=400, json={"port": 12345, "pid": 1})
            self.assertEqual(post("/tool", expected=409,
                                  json={"name": "studio_read_workflow", "args": {}})["code"], "busy")
            with bridge.bind(tools, events.append, cancel):
                for _ in range(33):
                    self.assertEqual(post("/context", json={})["selected_step"], "script")
                self.assertEqual(events, [])
                self.assertEqual(tools.calls, [])
                call = {"name": "studio_read_workflow", "args": {"op": "inspect"}}
                post("/tool", expected=400, json=call)
                self.assertEqual([(e["op"], e["ok"]) for e in events], [("inspect", None), ("inspect", False)])
                with patch.object(tools, "call", side_effect=RuntimeError("fixture")), self.assertLogs(
                    "draw_studio.workflows.agent_bridge", level="ERROR",
                ):
                    self.assertEqual(post("/tool", expected=500, json=call)["code"], "internal_error")
                self.assertFalse(events[-1]["ok"])
                cancel.set()
                post("/context", expected=409, json={})
                post("/tool", expected=409, json=call)

    def test_prompt_accepts_an_empty_body_and_tools_keep_the_1mb_allowance(self):
        """Two separate limits: /prompt may be empty, /tool may still be large.

        The purge plugin sends a bare req.end(), which Node writes as
        Content-Length: 0. Relaxing the lower bound must not lower the upper
        one: a big workflow edit is valid JSON and reached the editor before.
        """
        bridge = ToolBridge(reinforcement=lambda: "REINFORCEMENT")
        with bridge.serve() as env, requests.Session() as http:
            http.trust_env = False
            url = env["STUDIO_TOOL_URL"].removesuffix("/tool")
            headers = {"Authorization": "Bearer " + env["STUDIO_PURGE_TOKEN"]}

            empty = http.post(url + "/prompt", timeout=3, headers=headers, data=b"")
            self.assertEqual(empty.status_code, 200, empty.text[:160])
            self.assertEqual(empty.json(), {"text": "REINFORCEMENT"})

            # Valid JSON, so only the size limit can reject it. No lease is held,
            # so an accepted body answers 409 busy; a size rejection is 400.
            def send(pad):
                body = json.dumps({"name": "studio_read_workflow",
                                    "args": {"op": "inspect", "pad": "x" * pad}}).encode()
                return len(body), http.post(url + "/tool", timeout=15, headers=headers, data=body)

            size, res = send(600_000)
            self.assertGreater(size, 100_000)
            self.assertEqual(res.status_code, 409, f"{size} bytes: {res.text[:160]}")

            size, res = send(1_200_000)
            self.assertGreater(size, 1_000_000)
            self.assertEqual(res.status_code, 400, f"{size} bytes: {res.text[:160]}")

    @unittest.skipUnless(shutil.which("node"), "Node is required for the JavaScript bridge contract")
    def test_real_js_stop_bridge_has_three_states(self):
        path = Path(dsh_daemon.__file__).resolve().parents[1] / "dsh_plugin" / "index.mjs"
        js = """
          const { apply } = await import(process.argv[1])
          const states = ['running', 'idle', undefined]
          let cancellations = 0
          const handlers = {}
          await apply({
            root: {
              get(key) {
                if (key === 'agents') {
                  return {
                    get() {
                      const status = states.shift()
                      return status && { status, cancel() { cancellations++ } }
                    },
                    list() { return [] },
                  }
                }
                return null
              },
              on() {},
              off() {},
            },
            on(name, fn) { handlers[name] = fn },
            logger() { return { warn() {} } },
          }, {})
          await handlers.ready?.()
          process.on('SIGTERM', () => process.exit(cancellations === 1 ? 0 : 1))
          console.log('ready')
        """
        bridge = ToolBridge(allow_rebind=True)
        with bridge.serve() as env, subprocess.Popen(
            ["node", "--input-type=module", "-e", js, path.as_uri()], env={**os.environ, **env},
            stdout=subprocess.PIPE, text=True,
        ) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                for _ in range(40):
                    if bridge.control_port:
                        break
                    time.sleep(0.05)
                self.assertTrue(bridge.control_port)
                with requests.Session() as http:
                    http.trust_env = False
                    response = http.post(f"http://127.0.0.1:{bridge.control_port}/stop",
                                         headers={"Authorization": "Bearer wrong"}, json={"session_id": KEY}, timeout=3)
                    self.assertEqual(response.status_code, 403)
                self.assertEqual([bridge.interrupt(KEY) for _ in range(3)], ["cancelled", "idle", "unconfirmed"])
            finally:
                process.terminate()
                self.assertEqual(process.wait(timeout=5), 0)

    def test_recent_exchanges_and_private_file_modes(self):
        conv_dir = plugins.private_dir(plugins.private_dir(plugins.profile_home(self.root)) / "conversations") / KEY
        plugins.private_dir(conv_dir)
        recent = conv_dir / "recent.json"
        recent.write_text("{broken")
        with self.assertLogs(copilot.__name__, level="WARNING"):
            self.assertEqual(copilot.recent_exchanges(self.root, KEY), [])
        copilot._remember(self.root, KEY, {"id": "one", "user": "hi", "answer": "ok", "tools": [], "state": "done"})
        self.assertEqual([row["id"] for row in copilot.recent_exchanges(self.root, KEY)], ["one"])
        recent.write_text('{"bad":"shape"}')
        with self.assertLogs(copilot.__name__, level="WARNING"):
            self.assertEqual(copilot.recent_exchanges(self.root, KEY), [])
        self.assertEqual(stat.S_IMODE(conv_dir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(plugins.profile_home(self.root).stat().st_mode), 0o700)

    def test_ephemeral_bridge_call_and_clean_daemon_shutdown(self):
        with local_runtime(self.root) as runtime:
            bridge = ToolBridge(runtime=runtime, allow_rebind=True)
            with bridge.serve():
                ctx = bridge.handle("/context", {})
                self.assertIn("steps", ctx)
                self.assertIn("topic", ctx)
                res = bridge.handle("/tool", {"name": "studio_get_catalog", "args": {"section": "limits"}})
                self.assertIn("prompt_max", res)
                # Direct dsh-web sessions without an existing ColabReel run_id retain draft edits across calls.
                sid = "dsh-web-draft-1"
                edited = bridge.handle("/tool", {
                    "session_id": sid,
                    "turn_epoch": 0,
                    "name": "studio_edit_workflow",
                    "args": {"operations": [{"op": "set_topic", "text": "保留直连草稿"}]},
                })
                self.assertEqual(edited["staged"], 1)
                read_back = bridge.handle("/tool", {"session_id": sid, "turn_epoch": 0, "name": "studio_read_workflow", "args": {}})
                self.assertEqual(read_back["topic"], "保留直连草稿")
                # Ephemeral tool budget is enforced within a single turn epoch and resets on the next turn while preserving drafts.
                for _ in range(30):
                    bridge.handle("/tool", {"session_id": sid, "turn_epoch": 0, "name": "studio_read_workflow", "args": {}})
                with self.assertRaises(HarnessError) as limited:
                    bridge.handle("/tool", {"session_id": sid, "turn_epoch": 0, "name": "studio_read_workflow", "args": {}})
                self.assertEqual(limited.exception.code, "tool_limit_reached")
                next_turn = bridge.handle("/tool", {"session_id": sid, "turn_epoch": 1, "name": "studio_read_workflow", "args": {}})
                self.assertEqual(next_turn["topic"], "保留直连草稿")
                bridge.forget_ephemeral(sid)
                after_forget = bridge.handle("/tool", {"session_id": sid, "name": "studio_read_workflow", "args": {}})
                self.assertEqual(after_forget["topic"], "")

                # Direct dsh-web edits to an existing run fail with revision_conflict if browser edited concurrently.
                run = runtime.workflows.create_run({
                    "workflow": {"name": "Concurrent", "steps": [{"id": "s1", "type": "llm_script"}]},
                    "topic": "initial",
                })
                real_get_run = runtime.workflows.get_run

                def concurrent_browser_edit(rid):
                    snap = real_get_run(rid)
                    runtime.workflows.update_run_config(rid, {"topic": "browser-edit"})
                    return snap

                with patch.object(runtime.workflows, "get_run", side_effect=concurrent_browser_edit):
                    with self.assertRaises(HarnessError) as conflict:
                        bridge.handle("/tool", {
                            "session_id": run["id"],
                            "name": "studio_edit_workflow",
                            "args": {"operations": [{"op": "set_topic", "text": "stale-direct"}]},
                        })
                self.assertEqual(conflict.exception.code, "revision_conflict")
                self.assertEqual(runtime.workflows.get_run(run["id"])["topic"], "browser-edit")

            # _prepare_bridge_images normalizes large RGBA references and rejects oversized aggregate payloads.
            import base64
            import io
            from PIL import Image
            from draw_studio.errors import LlmError

            buf = io.BytesIO()
            Image.new("RGBA", (1800, 1800), (20, 80, 140, 128)).save(buf, format="PNG")
            encoded = dsh_daemon._prepare_bridge_images([("图1", buf.getvalue())])
            self.assertEqual(len(encoded), 1)
            decoded = Image.open(io.BytesIO(base64.b64decode(encoded[0]["data_b64"])))
            self.assertEqual(decoded.format, "JPEG")
            self.assertLessEqual(max(decoded.size), 1024)
            with patch.object(dsh_daemon, "MAX_BRIDGE_IMAGES_BYTES", 10):
                with self.assertRaises(LlmError):
                    dsh_daemon._prepare_bridge_images([("图1", b"x" * 20)])

            # Real dsh-web daemon reuse across turns + clean child termination on shutdown.
            with stateful_model(self.root, runtime=runtime) as (gateway, _backend):
                runtime.studio.llm.save(kind="openai", name="test", base_url_value=gateway, api_key="fixture", models=["test"])
                provider_obj, model_name = runtime.studio.llm.resolve()
                ed = EditorTools(runtime, {"topic": "probe", "workflow": {"name": "Probe", "steps": []}},
                                 scope=KEY, workspace="workflow")
                first = json.loads(runtime.dsh.run_turn(
                    ed, KEY, "t1", "first", [], lambda _: None, threading.Event(),
                    provider=f"studio-{provider_obj.id}", model=model_name,
                ))
                second = json.loads(runtime.dsh.run_turn(
                    ed, KEY, "t2", "second", [], lambda _: None, threading.Event(),
                    provider=f"studio-{provider_obj.id}", model=model_name,
                ))
                self.assertEqual((first["pid"], first["count"], second["count"]), (second["pid"], 1, 2))
                with self.assertRaises(HarnessError) as timed_out:
                    runtime.dsh.run_turn(
                        ed, KEY, "t-timeout", "HOLD_ACTIVE_TURN", [], lambda _: None, threading.Event(),
                        provider=f"studio-{provider_obj.id}", model=model_name, timeout_seconds=0.35,
                    )
                self.assertEqual(timed_out.exception.code, "turn_timeout")
                _backend.release.set()
                proc = runtime.dsh._proc
                self.assertIsNotNone(proc)
                runtime.dsh.shutdown()
                self.assertIsNotNone(proc.poll())

    def test_proxy_env_private_bypass_and_patch_layout(self):
        environ = {"HTTPS_PROXY": "http://exit", "NO_PROXY": "example.local", "ALL_PROXY": "socks5h://proxy:1080"}
        outside = dsh_daemon._proxy_env(environ)
        self.assertEqual(outside["https_proxy"], "http://exit")
        self.assertEqual(outside["all_proxy"], "")
        self.assertIn("127.0.0.1", outside["no_proxy"])

        bypassed = dsh_daemon._proxy_env(environ, extra_hosts=["host.docker.internal"])
        self.assertIn("host.docker.internal", bypassed["NO_PROXY"])

        with local_runtime(self.root) as runtime:
            saved = runtime.studio.llm.save(kind="openai", name="P1", base_url_value="http://127.0.0.1:9999/v1", api_key="k1", models=["m1"])
            pid = saved["providers"][0]["id"]
            daemon = dsh_daemon.DshWebDaemon(runtime)
            work_dir, env_keys, (patch_path, sig) = daemon._write_patch()
            self.assertEqual(stat.S_IMODE(daemon.home.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(work_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(patch_path.stat().st_mode), 0o600)
            self.assertTrue(env_keys)
            self.assertTrue(sig)
            patch_raw = patch_path.read_text(encoding="utf-8")
            self.assertNotIn("k1", patch_raw)
            patch_data = json.loads(patch_raw)
            insert = patch_data[-1]["insert"]
            preset = next(item for item in insert if item["id"] == "preset-colabreel")
            self.assertEqual(preset["config"]["id"], "colabreel")
            self.assertEqual(insert[-1]["id"], "colabreel-bridge")
            # Rotating API key changes provider signature so running idle daemon refreshes credentials.
            runtime.studio.llm.save(kind="openai", name="P1", base_url_value="http://127.0.0.1:9999/v1", api_key="k2-rotated", models=["m1"], provider_id=pid)
            _, _, (_, sig_rotated) = daemon._write_patch()
            self.assertNotEqual(sig, sig_rotated)

            # QP_HARNESS_CONTEXT_WINDOW / QP_HARNESS_MODEL_MAX_TOKENS populate and clamp imported model budgets.
            with patch.dict(os.environ, {"QP_HARNESS_CONTEXT_WINDOW": "1200", "QP_HARNESS_MODEL_MAX_TOKENS": "5000"}):
                _, _, (budget_patch, sig_budget) = daemon._write_patch()
                self.assertNotEqual(sig_rotated, sig_budget)
                budget_cfg = json.loads(budget_patch.read_text(encoding="utf-8"))[0]["config"]["providers"][f"studio-{pid}"]
                self.assertEqual((budget_cfg["models"][0]["contextWindow"], budget_cfg["models"][0]["maxTokens"]), (1200, 1199))

            # Switching proxy env updates daemon signature and notifies idle daemon to refresh.
            orig_dsh = (runtime.dsh, runtime.studio.dsh)
            try:
                with patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:8888"}):
                    _, _, (_, sig_proxy) = daemon._write_patch()
                    self.assertNotEqual(sig_rotated, sig_proxy)
                    daemon._proc = SimpleNamespace(poll=lambda: None)
                    daemon._provider_signature = sig_rotated
                    with patch.object(daemon, "_stop_proc") as stop_mock, \
                         patch.object(daemon, "start_async") as start_mock:
                        runtime.dsh = daemon
                        runtime.studio.dsh = daemon
                        runtime.studio._proxy_changed()
                    stop_mock.assert_called_once()
                    start_mock.assert_called_once()

                    # Deferred refresh (while an active turn, /llm rewrite, or direct dsh-web turn is in flight) retries once idle.
                    daemon._proc = SimpleNamespace(poll=lambda: None)
                    daemon._provider_signature = sig_rotated
                    daemon._bridge = SimpleNamespace(active_turns={"busy": True})
                    with patch.object(daemon, "_stop_proc") as stop_deferred:
                        daemon.notify_providers_changed()
                    stop_deferred.assert_not_called()
                    daemon._bridge = SimpleNamespace(active_turns={})
                    daemon._inflight_llm = 1
                    with patch.object(daemon, "_stop_proc") as stop_llm_busy:
                        daemon.notify_providers_changed()
                    stop_llm_busy.assert_not_called()
                    daemon._inflight_llm = 0
                    daemon._ready.set()
                    with patch.object(daemon, "_bridge_json", return_value=(200, {"busy": True})), \
                         patch.object(daemon, "_stop_proc") as stop_dsh_busy:
                        daemon.notify_providers_changed()
                    stop_dsh_busy.assert_not_called()
                    daemon._ready.clear()
                    with patch.object(daemon, "_stop_proc") as stop_retry, \
                         patch.object(daemon, "ensure_started", side_effect=HarnessError("busy")):
                        with self.assertRaises(HarnessError):
                            daemon.run_turn(editor(), KEY, "t-sync", "hi", [], lambda _: None, threading.Event())
                    stop_retry.assert_called_once()
            finally:
                daemon._proc = None
                daemon._bridge = None
                daemon._inflight_llm = 0
                daemon._ready.clear()
                daemon._provider_signature = None
                runtime.dsh, runtime.studio.dsh = orig_dsh

    def test_closed_event_loop_stops_the_worker(self):
        stopped = threading.Event()

        def fake_run_turn(editor_arg, session_id, turn_id, message, history, publish, cancel, **kwargs):
            publish({"type": "session", "state": "new", "process_id": 1})
            if cancel.is_set():
                stopped.set()
            raise HarnessError("turn_stopped")

        async def check():
            tools = editor()
            tools.runtime.log = lambda _: None
            tools.runtime.harness_sessions = copilot.HarnessSessions()
            tools.runtime.dsh = SimpleNamespace(
                ensure_started=lambda **kw: None,
                status=lambda **kw: {"routable": True, "default_model": {"provider": "openai", "model": "test"}},
                run_turn=fake_run_turn,
                stop_turn=lambda _k: False,
                forget=lambda _k: None,
            )
            tools.runtime.root = self.root
            loop = asyncio.get_running_loop()
            real_call_soon = loop.call_soon_threadsafe
            calls = 0

            def fail_after_started(fn, *args):
                nonlocal calls
                calls += 1
                if calls >= 2:
                    raise RuntimeError("closed")
                return real_call_soon(fn, *args)

            with patch.object(loop, "call_soon_threadsafe", side_effect=fail_after_started):
                stream = copilot.turn_events(tools, "hello", None)
                self.assertEqual((await anext(stream))["type"], "started")
                self.assertTrue(stopped.wait(2))
                await stream.aclose()
        asyncio.run(check())

    def test_forget_blocks_same_key_and_clears_active_turn(self):
        sessions = copilot.HarnessSessions()
        cancel = threading.Event()
        sessions.register_turn(KEY, "turn", cancel)
        with self.assertRaises(HarnessError) as rejected:
            sessions.register_turn(KEY, "second", threading.Event())
        self.assertEqual(rejected.exception.code, "busy")
        self.assertFalse(sessions.interrupt(KEY, "wrong"))
        self.assertTrue(sessions.interrupt(KEY, "turn"))
        self.assertTrue(cancel.is_set())
        sessions.clear_turn(KEY)
        sessions.register_turn(KEY, "third", threading.Event())
        sessions.shutdown()

    def test_ttl_only_reaps_expired_orphan_drafts(self):
        recent_key, saved_key, active_key = ("wr_" + x * 32 for x in "bcd")
        other = "wr_unrelated"
        sessions = copilot.HarnessSessions()
        folder = plugins.profile_home(self.root) / "conversations"
        for key in (KEY, recent_key, saved_key, active_key, other):
            draft = folder / key
            draft.mkdir(parents=True)
            if key != recent_key:
                old = time.time() - 30
                os.utime(draft, (old, old))
        sessions.register_turn(active_key, "held", threading.Event())
        forgotten = []
        sessions.prune_drafts(self.root, lambda key: key == saved_key, ttl=20, on_forget=forgotten.append)
        sessions.clear_turn(active_key)
        self.assertEqual(forgotten, [KEY])
        self.assertEqual(set(p.name for p in folder.iterdir()), {recent_key, saved_key, active_key, other})
        sessions.shutdown()

        # Offline DshWebDaemon.forget() removes expired native sessions and projcache metadata on disk.
        with local_runtime(self.root) as runtime:
            proj_session = dsh_daemon.dsh_home(self.root) / "sessions" / "proj" / KEY
            proj_cache = dsh_daemon.dsh_home(self.root) / "storages" / "session_projcache" / "sessions" / f"{KEY}.json"
            proj_session.mkdir(parents=True, exist_ok=True)
            proj_cache.parent.mkdir(parents=True, exist_ok=True)
            proj_cache.write_text("{}", encoding="utf-8")
            runtime.dsh.forget(KEY)
            self.assertFalse(proj_session.exists())
            self.assertFalse(proj_cache.exists())

    def test_dsh_inventory_and_legacy_profile_pruning(self):
        home = plugins.profile_home(self.root)
        legacy = plugins.private_dir(plugins.private_dir(home) / "profiles" / "v1")
        self.assertTrue(legacy.is_dir())
        plugins.prune_profiles(self.root)
        self.assertFalse((home / "profiles").exists())

        empty_inv = plugins.inventory(self.root)
        self.assertEqual(empty_inv["preset"], "colabreel")
        self.assertFalse(empty_inv["running"])
        self.assertEqual(tuple(empty_inv["builtin_tools"]), tuple(TOOLS))

        fake_dsh = SimpleNamespace(status=lambda wait=False: {
            "running": True, "web_url": "http://127.0.0.1:3080/?token=x",
            "preset": "colabreel", "plugins": [{"name": "extra"}], "skills": [{"name": "h3-prompt-writing"}],
        })
        live_inv = plugins.inventory(self.root, fake_dsh)
        self.assertTrue(live_inv["running"])
        self.assertEqual(live_inv["skills"][0]["name"], "h3-prompt-writing")
        self.assertEqual(live_inv["plugins"][0]["name"], "extra")


class ShotPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.runtime = self.enterContext(local_runtime(self.root))
        self.engine = self.runtime.workflows
        self.store = self.runtime.harness_store
        self.run = self.engine.create_run({"workflow": {"name": "Cut", "steps": [step("script", "llm_script")]}})
        self.run_id = self.run["id"]
        self.scenes = [{"index": n, "title": f"Shot {n}", "keyframe_prompt": f"Original frame {n}",
                        "video_prompt": f"Original movement {n}"} for n in range(1, 6)]

    def seed(self):
        self.engine.update_step_output(self.run_id, "script", {"scenes": self.scenes})
        return self.shots()

    def shots(self):
        return read_shots(self.runtime, self.run_id, "script")

    def proposal(self, shots, *, instruction="Warm light", text="Candidate"):
        with patch.object(self.runtime.studio.llm, "resolve", return_value=(provider(), "fixture-model")), \
             patch.object(self.runtime.studio, "write_prompt_rich", return_value={"prompt": text}):
            return rewrite_prompt(self.runtime, RewriteInput(shot_ids=[shot["shot_id"] for shot in shots], instruction=instruction),
                                  scope=self.run_id, run_id=self.run_id, step_id="script")

    def adopt(self, proposal, **options):
        return apply_shot_edits(self.runtime, proposal_id=proposal["proposal_id"], **options)

    def edit(self, shot, field, value):
        return {"shot_id": shot["shot_id"], "generation": shot["generation"], "field": field,
                "expected_version": shot["field_versions"][field], "value": value}

    def patch_fields(self, *edits, **options):
        return apply_shot_edits(self.runtime, run_id=self.run_id, step_id="script", patches=list(edits), **options)

    def test_legacy_ids_sync_to_sqlite_and_survive_restart(self):
        legacy = self.run
        legacy["step_states"]["script"]["output"] = {"scenes": self.scenes}
        path = self.engine._run_file(self.run_id)
        path.write_text(json.dumps(legacy), encoding="utf-8")
        shots = self.shots()
        self.assertEqual([shot["seq"] for shot in shots], [1, 2, 3, 4, 5])
        self.assertEqual(len({shot["shot_id"] for shot in shots}), 5)
        for shot in shots:
            self.assertRegex(shot["shot_id"], r"^sh_[a-f0-9]{12}$")
            self.assertEqual(shot["generation"], 1)
            self.assertEqual(set(shot["field_versions"].values()), {1})
        raw = json.loads(path.read_text(encoding="utf-8"))["step_states"]["script"]["output"]["scenes"]
        self.assertEqual([row["shot_id"] for row in raw], [shot["shot_id"] for shot in shots])
        self.assertEqual(self.store.path, self.root / "private/workflow-harness/state.sqlite3")
        self.assertEqual(stat.S_IMODE(self.store.path.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.store.path.stat().st_mode), 0o600)
        with self.store.transaction() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual({row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")},
                             {"shots", "proposals", "undo_records", "tool_telemetry", "masks", "operations", "operation_items"})
            self.assertEqual([row[0] for row in db.execute("SELECT shot_id FROM shots ORDER BY seq")], [shot["shot_id"] for shot in shots])
        proposal = self.proposal(shots[:1])
        self.runtime.shutdown()
        with self.assertRaises(sqlite3.ProgrammingError):
            self.store.db.execute("SELECT 1")
        with local_runtime(self.root) as reopened:
            self.assertEqual(read_shots(reopened, self.run_id), shots)
            result = apply_shot_edits(reopened, proposal_id=proposal["proposal_id"])
            self.assertEqual(result["applied"][0]["version"], 2)
            self.assertEqual(undo_change(reopened, result["undo_id"])["applied"][0]["value"], "Original frame 1")

    def test_concurrent_rewrites_of_shots_three_and_five_merge(self):
        shots = self.seed()
        both = threading.Barrier(2)

        def write(brief, **_):
            both.wait(3)
            index = 3 if "Original frame 3" in brief else 5
            return {"prompt": f"Rewritten frame {index}"}

        def rewrite(shot):
            return rewrite_prompt(self.runtime, RewriteInput(shot_ids=[shot["shot_id"]], instruction="Low camera"),
                                  scope=self.run_id, run_id=self.run_id, step_id="script")

        with ThreadPoolExecutor(2) as pool, patch.object(self.runtime.studio.llm, "resolve", return_value=(provider(), "test")), \
             patch.object(self.runtime.studio, "write_prompt_rich", side_effect=write):
            third, fifth = [job.result(5) for job in (pool.submit(rewrite, shots[2]), pool.submit(rewrite, shots[4]))]
            writes = [job.result(5) for job in (pool.submit(self.adopt, third), pool.submit(self.adopt, fifth))]
        self.assertEqual([item["applied"][0]["n"] for item in writes], [3, 5])
        result = self.shots()
        for old, current in zip(shots, result, strict=True):
            n = current["seq"]
            self.assertEqual(current["shot_id"], old["shot_id"])
            self.assertEqual(current["fields"]["keyframe_prompt"], f"Rewritten frame {n}" if n in (3, 5) else f"Original frame {n}")
            self.assertEqual(current["field_versions"]["keyframe_prompt"], 2 if n in (3, 5) else 1)
            self.assertEqual(current["field_versions"]["video_prompt"], 1)

    def test_atomic_conflicts_skip_whole_shots_in_partial_mode(self):
        first, second, *_ = self.seed()
        proposal = self.proposal([first, second])
        self.patch_fields(self.edit(first, "keyframe_prompt", "Manual cut"))
        with self.assertRaises(HarnessError) as all_error:
            self.adopt(proposal, atomicity="all")
        conflicts = all_error.exception.details["conflicts"]
        self.assertEqual(all_error.exception.code, "shot_conflict")
        self.assertEqual(conflicts, [{"shot_id": first["shot_id"], "field": "keyframe_prompt", "expected_version": 1,
                                      "current_version": 2, "expected_generation": 1, "current_generation": 1, "n": 1}])
        self.assertEqual(self.shots()[1]["fields"]["keyframe_prompt"], "Original frame 2")
        adopted = self.adopt(proposal, atomicity="per_shot")
        self.assertEqual(adopted["conflicts"], conflicts)
        self.assertEqual([item["n"] for item in adopted["applied"]], [2])
        self.assertEqual(adopted["step_output"]["scenes"][0]["keyframe_prompt"], "Manual cut")
        self.assertEqual(self.adopt(proposal)["undo_id"], adopted["undo_id"])

        result = self.patch_fields(self.edit(first, "keyframe_prompt", "Stale"), self.edit(first, "video_prompt", "Skipped"),
                                   self.edit(second, "video_prompt", "New movement"), atomicity="per_shot")
        self.assertEqual([item["n"] for item in result["applied"]], [2])
        self.assertEqual(self.shots()[0]["fields"]["video_prompt"], "Original movement 1")
        result = self.patch_fields(self.edit(first, "video_prompt", "A turn inside the same shot"))
        self.assertEqual(result["applied"][0]["version"], 2)

    def test_engine_rerun_increments_generation_and_rejects_old_proposal(self):
        first, *_ = self.seed()
        self.patch_fields(self.edit(first, "video_prompt", "Hand edit"))
        proposal = self.proposal([first])
        with patch.object(self.engine, "_run_step", return_value={"scenes": self.scenes}):
            with self.engine._lock:
                self.engine.start_run(self.run_id, from_step_id="script", single_step=True)
                thread = self.engine._active_thread
            thread.join(5)
            self.assertFalse(thread.is_alive())
        current = self.shots()[0]
        self.assertEqual(current["generation"], 2)
        self.assertNotEqual(current["shot_id"], first["shot_id"])
        self.assertEqual(set(current["field_versions"].values()), {1})
        with self.assertRaises(HarnessError) as caught:
            self.adopt(proposal)
        self.assertEqual(caught.exception.code, "shot_conflict")
        self.assertEqual(caught.exception.details["conflicts"][0]["shot_id"], first["shot_id"])
        self.assertIsNone(caught.exception.details["conflicts"][0]["current_version"])
        self.assertEqual(self.shots()[0], current)

    def test_undo_rejects_consumed_expired_and_edited_versions(self):
        initial, *_ = self.seed()
        proposal = self.proposal([initial])
        adopted = self.adopt(proposal)
        undo_id = adopted["undo_id"]
        reversed = undo_change(self.runtime, undo_id)
        self.assertEqual((reversed["applied"][0]["value"], reversed["applied"][0]["version"]), ("Original frame 1", 3))
        with self.assertRaises(HarnessError) as consumed:
            undo_change(self.runtime, undo_id)
        self.assertEqual((consumed.exception.code, consumed.exception.details["status"]), ("shot_conflict", "expired"))

        updated = self.patch_fields(self.edit(self.shots()[0], "keyframe_prompt", "New frame"))
        self.patch_fields(self.edit(self.shots()[0], "keyframe_prompt", "One more change"), record_undo=False)
        with self.assertRaises(HarnessError) as blocked:
            undo_change(self.runtime, updated["undo_id"])
        self.assertEqual(blocked.exception.code, "shot_conflict")
        conflict, = blocked.exception.details["conflicts"]
        self.assertEqual((conflict["expected_version"], conflict["current_version"]), (4, 5))

        updated = self.patch_fields(self.edit(self.shots()[0], "keyframe_prompt", "Another frame"))
        with self.store.transaction() as db:
            db.execute("UPDATE undo_records SET created_at = ? WHERE undo_id = ?", (int(time.time()) - UNDO_TTL - 1, updated["undo_id"]))
        with self.assertRaises(HarnessError) as expired:
            undo_change(self.runtime, updated["undo_id"])
        self.assertEqual((expired.exception.code, expired.exception.details["status"]), ("shot_conflict", "expired"))
        self.assertEqual(self.shots()[0]["fields"]["keyframe_prompt"], "Another frame")

    def test_committed_write_and_undo_survive_a_failed_json_mirror(self):
        initial, *_ = self.seed()
        proposal = self.proposal([initial])
        with patch.object(self.engine, "_write_run_locked", side_effect=OSError):
            adopted = self.adopt(proposal)
        self.assertEqual(self.shots()[0]["fields"]["keyframe_prompt"], "Candidate")
        self.assertEqual(self.store.get_proposal(proposal["proposal_id"])["status"], "applied")
        self.assertEqual(undo_change(self.runtime, adopted["undo_id"])["applied"][0]["value"], "Original frame 1")

    def test_telemetry_metadata_retry_percentiles_redaction_and_retention(self):
        turn = TurnTelemetry(self.runtime, "turn-a", self.run_id, "shared-cookie-string", secrets=("shared-cookie-string",))
        info = {"type": "tool", "name": "studio_run_status", "op": "watch", "args": {
            "api_key": "MY-API-KEY", "token": "MY-TOKEN", "cookie": "MY-COOKIE", "prompt": "Full shot description", "image": b"media-bytes",
        }}
        with patch("draw_studio.workflows.harness_telemetry.time.monotonic", side_effect=[0, .01, 1, 1.05, 2, 2.1]):
            turn.observe({**info, "call_id": "one", "ok": None})
            turn.observe({**info, "call_id": "one", "ok": False, "code": "invalid_argument"})
            turn.observe({**info, "call_id": "two", "ok": None})
            turn.observe({**info, "call_id": "two", "ok": True})
            turn.observe({**info, "call_id": "three", "name": "plugin-MY-COOKIE", "op": "MY-TOKEN", "ok": None})
            turn.observe({**info, "call_id": "three", "ok": True})
        turn.observe({"type": "_usage", "hit": 32, "miss": 10})
        turn.finish()
        summary = self.store.telemetry()
        self.assertEqual((summary["total"], summary["p50_ms"], summary["p95_ms"], summary["retries"]), (3, 50, 100, 1))
        self.assertEqual(summary["by_error"], {"invalid_argument": 1})
        self.assertEqual(summary["by_tool"]["plugin"]["total"], 1)
        self.assertEqual((summary["cache_hit_tokens"], summary["cache_miss_tokens"]), (32, 10))
        with self.store.transaction() as db:
            metrics = json.dumps([dict(row) for row in db.execute("SELECT * FROM tool_telemetry")])
            for text in ("MY-TOKEN", "MY-COOKIE", "MY-API-KEY", "Full shot description", "media-bytes", "shared-cookie-string"):
                self.assertNotIn(text, metrics)
            now = int(time.time())
            db.execute("UPDATE tool_telemetry SET created_at=? WHERE call_seq=1", (now - TELEMETRY_TTL - 1,))
        self.store.prune_telemetry()
        self.assertEqual(self.store.telemetry()["total"], 2)
        with self.store.transaction() as db:
            db.executemany("""INSERT INTO tool_telemetry (turn_id, conversation_key, call_seq, model, tool_name, op, ok,
                            retry_in_turn, latency_ms, created_at) VALUES ('cap', '', ?, '', 'studio_read_context', NULL, 1, 0, 0, ?)""",
                           ((i, now) for i in range(TELEMETRY_MAX + 3)))
        self.store.prune_telemetry()
        with self.store.transaction() as db:
            row = db.execute("SELECT COUNT(*) AS kept, MIN(call_seq) AS first FROM tool_telemetry").fetchone()
            self.assertEqual((row["kept"], row["first"]), (TELEMETRY_MAX, 3))


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runtime = self.enterContext(local_runtime(self.root))
        self.studio = self.runtime.studio
        self.ops = self.runtime.operations
        self.scope = "cr_" + "f" * 32
        self.enterContext(patch.object(self.studio, "_runner", SimpleNamespace(is_alive=lambda: True)))
        self.enterContext(patch.object(self.runtime.colab, "has_credentials", return_value=True))

    def ready_image(self, count=1, **fields):
        from draw_studio.generation.parameters import normalize_job
        return normalize_job({"mode": "image", "prompt": "Evening exterior", "count": count, "seed": 43, **fields})

    def image_asset(self, color):
        from tests.http_fixture import png
        source = self.root / (color + ".png")
        source.write_bytes(png((32, 24), color))
        return self.runtime.store.save(source, "image", {}), source.read_bytes()

    def finish(self, job_id, state, rid=None):
        with self.studio._lock:
            job = next(j for j in self.studio._queue if j["id"] == job_id)
            self.studio._queue.remove(job)
            job.update(status=state, round_id=rid)
            self.studio._remember_job(job)
            self.studio._save_state_locked()

    def test_idempotent_submit_freezes_video_and_ordered_images(self):
        from tests.http_fixture import mp4

        first, first_bytes = self.image_asset("navy")
        second, second_bytes = self.image_asset("gold")
        source = mp4(self.root / "clip.mp4", 2.5)
        video_bytes = source.read_bytes()
        video = self.runtime.store.save(source, "video", {})
        self.studio.use_round(first)
        self.studio.use_round(second, append=True)
        self.studio.use_round(video, "video")
        tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "Cut"}}, scope=self.scope)
        payload = {"mode": "video", "workflow": "ref2va", "video_task": "motion",
                   "video_reference_id": self.studio.refs_report()["video"]["id"], "prompt": "Follows the turn"}
        submitted = {"op": "submit_video", "spec": payload, "idempotency_key": "video-1"}
        op = tools.call("studio_generation", submitted)["operation"]
        oid = op["operation_id"]
        self.assertEqual((op["state"], op["total"], len(op["references"])), ("awaiting_approval", 1, 2))
        self.assertTrue(self.studio.ref_count())
        self.assertFalse(self.studio.snapshot()["queue"])
        self.studio.clear_ref("first")
        self.studio.clear_video_ref(payload["video_reference_id"])
        self.runtime.store.delete([first, second, video])
        self.assertEqual(tools.call("studio_generation", submitted)["operation_id"], oid)
        with self.assertRaises(HarnessError) as collision:
            tools.call("studio_generation", {**submitted, "spec": {**payload, "prompt": "Different request"}})
        self.assertEqual(collision.exception.code, "invalid_argument")
        with ThreadPoolExecutor(2) as pool:
            copies = list(pool.map(self.ops.approve, [oid, oid]))
        job_id = copies[0]["items"][0]["job_id"]
        self.assertEqual(copies[1]["items"][0]["job_id"], job_id)
        self.assertEqual(len(self.studio.snapshot()["queue"]), 1)
        self.assertEqual([self.studio._ref_snapshot_path(job_id, slot).read_bytes() for slot in ("first", "ref_1", "video")],
                         [first_bytes, second_bytes, video_bytes])
        thumb = self.ops.ref_thumb(oid, "image0")
        self.assertEqual(stat.S_IMODE(thumb.stat().st_mode), 0o600)

    def test_mask_and_tail_snapshots_survive_changes_before_approval(self):
        from draw_studio.generation.parameters import normalize_job
        from draw_studio.workflows.operation_service import MaskInput

        rid, original = self.image_asset("navy")
        strokes = [{"points": [[.2, .4], [.3, .5]], "size": .08}]
        mask = self.ops.create_mask(MaskInput(source_id=rid, strokes=strokes))
        saved = self.ops.create(self.scope, "masked", self.ready_image(), mask["mask_id"])
        self.studio.use_round(rid, "last")
        video = self.ops.create(self.scope, "tail", normalize_job({
            "mode": "video", "workflow": "fl2va", "has_last_image": True, "has_image": False, "prompt": "A turn",
        }))
        self.studio.clear_ref("last")
        self.runtime.store.delete([rid])
        with self.ops.store.transaction() as db:
            db.execute("UPDATE masks SET expires_at=0 WHERE mask_id=?", (mask["mask_id"],))
        a, b = (self.ops.approve(item["operation_id"])["items"][0]["job_id"] for item in (saved, video))
        self.assertEqual(self.studio._ref_snapshot_path(a, "first").read_bytes(), original)
        self.assertEqual(self.studio._queue[0]["payload"]["edit_mask"]["strokes"], strokes)
        self.assertEqual(self.studio._ref_snapshot_path(b, "last").read_bytes(), original)

    def test_partial_retry_keeps_success_and_survives_shutdown(self):
        op = self.ops.create(self.scope, "batch", self.ready_image(3))
        oid = op["operation_id"]
        job_ids = [i["job_id"] for i in self.ops.approve(oid)["items"]]
        rid, _ = self.image_asset("navy")
        self.finish(job_ids[0], "done", rid)
        for jid in job_ids[1:]:
            self.finish(jid, "error")
        self.assertEqual((self.ops.get(oid)["state"], self.ops.get(oid)["done"]), ("partial", 1))
        tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "Cut"}}, scope=self.scope)
        self.assertTrue(tools.call("studio_jobs", {"op": "retry", "job_id": job_ids[1]})["retry_requires_approval"])
        self.assertFalse(self.studio.snapshot()["queue"])
        retried = self.ops.retry(oid, ["1", "2"])
        current = [i["job_id"] for i in retried["items"]]
        self.assertEqual((current[0], current[2]), (job_ids[0], job_ids[2]))
        self.assertNotEqual(current[1], job_ids[1])
        self.assertEqual(retried["items"][0]["round_id"], rid)
        self.assertEqual(self.studio._queue[0]["payload"]["seed"], 44)
        self.assertEqual(self.ops.retry(oid, ["2"])["items"][1]["job_id"], current[1])
        self.runtime.shutdown()
        with local_runtime(self.root) as restarted:
            restarted.studio.recover()
            recovered, = restarted.operations.list(self.scope)
            self.assertEqual([i["job_id"] for i in recovered["items"]], current)
            self.assertEqual([i["state"] for i in recovered["items"]], ["done", "queued", "failed"])

    def test_approval_failures_and_precise_cancellation(self):
        import collections
        from draw_studio.generation.catalog import QUEUE_MAX

        pending = self.ops.create(self.scope, "cancel", self.ready_image(2))["operation_id"]
        with patch.object(self.runtime.colab, "has_credentials", return_value=False), self.assertRaises(HarnessError) as unauthed:
            self.ops.approve(pending)
        self.assertEqual(unauthed.exception.code, "colab_unauthed")
        with patch.object(self.studio, "_queue", collections.deque([None] * QUEUE_MAX)), self.assertRaises(HarnessError) as full:
            self.ops.approve(pending)
        self.assertEqual(full.exception.code, "queue_full")
        with patch.object(self.studio, "_save_state_locked", side_effect=OSError), self.assertRaises(HarnessError) as failed:
            self.ops.approve(pending)
        self.assertEqual(failed.exception.code, "internal_error")
        self.assertEqual(self.ops.get(pending)["state"], "awaiting_approval")
        self.assertFalse(self.studio.snapshot()["queue"])
        aborted = self.ops.create(self.scope, "future", self.ready_image(1))["operation_id"]
        self.assertEqual(self.ops.cancel(aborted)["state"], "canceled")
        self.assertEqual(self.ops.approve(aborted)["state"], "canceled")
        running = self.ops.approve(pending)
        target, queued = (row["job_id"] for row in running["items"])
        with self.studio._lock:
            self.studio._current = self.studio._queue.popleft()
            self.studio._current["status"] = "running"
        def interrupt():
            self.assertTrue(self.studio._lock._is_owned())
            self.assertEqual(self.studio._current["id"], target)
        with patch.object(self.runtime.colab, "interrupt_active", side_effect=interrupt) as interrupted:
            self.assertFalse(self.studio.cancel_job("j00000000"))
            self.assertTrue(self.studio.cancel_job(queued))
            interrupted.assert_not_called()
            self.assertTrue(self.studio.cancel_job(target))
            interrupted.assert_called_once()

    def test_operation_jobs_are_not_retryable_from_global_queue(self):
        from draw_studio.errors import StateConflict

        op = self.ops.create(self.scope, "no-global-retry", self.ready_image(2))
        oid = op["operation_id"]
        approved = self.ops.approve(oid)
        first_jid, second_jid = (row["job_id"] for row in approved["items"])
        with self.studio._lock:
            first_job = self.studio._queue.popleft()
            second_job = self.studio._queue.popleft()
        self.assertEqual(first_job["payload"]["operation_id"], oid)
        with patch.object(self.studio, "_acquire_session", side_effect=RuntimeError("boom")):
            self.studio._run_job(first_job)
        with self.studio._lock:
            self.studio._remember_job(first_job)
            self.studio._current = second_job
            self.studio._save_state_locked()
        self.assertFalse(self.studio.find_job(first_jid)["retryable"])
        with self.assertRaises(StateConflict):
            self.studio.retry_job(first_jid)

        self.runtime.shutdown()
        with local_runtime(self.root) as restarted, \
             patch.object(restarted.colab, "has_credentials", return_value=True), \
             patch.object(restarted.studio, "_runner", SimpleNamespace(is_alive=lambda: True)):
            restarted.studio.recover()
            self.assertFalse(restarted.studio.find_job(second_jid)["retryable"])
            with self.assertRaises(StateConflict):
                restarted.studio.retry_job(second_jid)
            retried = restarted.operations.retry(oid, ["1"])
            self.assertEqual(retried["items"][0]["state"], "queued")
            self.assertEqual(retried["items"][1]["state"], "failed")

    def test_unknown_items_preserve_completed_state_and_support_cancel_and_failed_retry(self):
        op = self.ops.create(self.scope, "partial-unknown", self.ready_image(3))
        oid = op["operation_id"]
        j1, j2, j3 = (row["job_id"] for row in self.ops.approve(oid)["items"])
        rid, _ = self.image_asset("navy")
        self.finish(j1, "done", rid)
        self.finish(j2, "error")
        with self.studio._lock:
            self.studio._queue.clear()
            self.studio._history.clear()
            self.studio._save_state_locked()
        reconciled = self.ops.get(oid)
        self.assertEqual(reconciled["state"], "partial")
        self.assertEqual([i["state"] for i in reconciled["items"]], ["done", "failed", "unknown"])
        self.assertEqual([r["id"] for r in reconciled["results"]], [rid])
        retried = self.ops.retry(oid)
        self.assertEqual([i["state"] for i in retried["items"]], ["done", "queued", "unknown"])
        self.assertEqual(retried["items"][2]["job_id"], j3)
        canceled = self.ops.cancel(oid)
        self.assertEqual(canceled["state"], "partial")
        self.assertEqual([i["state"] for i in canceled["items"]], ["done", "canceled", "canceled"])
        self.assertEqual([r["id"] for r in canceled["results"]], [rid])

        only_unknown = self.ops.create(self.scope, "only-unknown", self.ready_image(1))["operation_id"]
        self.ops.approve(only_unknown)
        with self.studio._lock:
            self.studio._queue.clear()
            self.studio._history.clear()
            self.studio._save_state_locked()
        self.assertEqual(self.ops.get(only_unknown)["state"], "unknown")
        self.assertEqual(self.ops.cancel(only_unknown)["state"], "canceled")

    def test_turn_events_passes_client_history_or_saved_exchanges(self):
        seen_histories = []

        def fake_run_turn(editor_arg, session_id, turn_id, message, history, publish, cancel, **kwargs):
            seen_histories.append(list(history))
            return "ok"

        async def collect(ed, msg, hist=()):
            out = []
            async for ev in copilot.turn_events(ed, msg, None, KEY, None, hist):
                out.append(ev)
            return out

        ed = editor()
        ed.runtime.root = self.root
        ed.runtime.log = lambda _: None
        ed.runtime.workflows = SimpleNamespace(get_run=lambda _k: None)
        ed.runtime.harness_store = None
        ed.runtime.operations = SimpleNamespace(get=lambda _k: {})
        ed.runtime.harness_sessions = copilot.HarnessSessions()
        ed.runtime.studio = SimpleNamespace(llm=SimpleNamespace(resolve=lambda: (provider(), "demo")))
        ed.runtime.dsh = SimpleNamespace(
            enabled=True, ensure_started=lambda **kw: None,
            status=lambda **kw: {"routable": True, "default_model": {"provider": "openai", "model": "demo"}},
            run_turn=fake_run_turn, stop_turn=lambda _k: False, forget=lambda _k: None,
        )
        copilot._remember(self.root, KEY, {"id": "turn1", "user": "saved user", "answer": "saved reply", "tools": [], "state": "done"})
        asyncio.run(collect(ed, "follow up", [{"role": "user", "text": "client turn"}]))
        asyncio.run(collect(ed, "after reload", ()))
        self.assertEqual(seen_histories[0], [{"role": "user", "text": "client turn"}])
        self.assertEqual([row["text"] for row in seen_histories[1]], ["saved user", "saved reply", "follow up", "ok"])

    def test_approve_inherits_held_gpu_and_cleans_frozen_binaries_on_done(self):
        rid, _ = self.image_asset("navy")
        self.studio.use_round(rid)
        op = self.ops.create(self.scope, "held-gpu", self.ready_image(1, has_image=True))
        oid = op["operation_id"]
        with patch.object(self.runtime.colab, "status_report",
                          return_value={"authed": True, "sessions": [{"gpu": "H100"}]}):
            approved = self.ops.approve(oid)
        jid = approved["items"][0]["job_id"]
        queued = self.studio._queue[0]
        self.assertEqual((queued["payload"]["gpu"], queued["payload"]["gpu_pool"]), ("H100", ["H100"]))
        self.assertTrue((self.ops.inputs / oid / "image0.bin").is_file())
        out_rid, _ = self.image_asset("gold")
        self.finish(jid, "done", out_rid)
        self.assertEqual(self.ops.get(oid)["state"], "done")
        self.assertFalse((self.ops.inputs / oid / "image0.bin").exists())
        self.assertTrue((self.ops.inputs / oid / "image0.jpg").is_file())

    def test_mask_id_can_be_cleared_and_not_inherited_on_ref_or_t2i(self):
        from draw_studio.workflows.operation_service import MaskInput

        rid, _ = self.image_asset("navy")
        mask = self.ops.create_mask(MaskInput(source_id=rid, strokes=[{"points": [[.2, .4], [.3, .5]], "size": .08}]))
        composer = {"mode": "image", "prompt": "Night street", "has_image": True, "mask_id": mask["mask_id"], "revision": "a" * 32}
        tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                            scope=self.scope, workspace="image", composer=composer)
        # Explicit has_image=False must not inherit old mask_id.
        prep = tools.call("studio_generation", {"op": "prepare", "spec": {"has_image": False, "prompt": "Pure t2i"}})
        self.assertFalse(prep["references"]["mask"])
        self.assertFalse(prep["parameters"]["has_image"])
        # Explicit reference_round_ids must not fail due to inherited mask_id.
        prep_ref = tools.call("studio_generation", {"op": "prepare", "spec": {"reference_round_ids": [rid], "prompt": "Ref edit"}})
        self.assertFalse(prep_ref["references"]["mask"])
        self.assertEqual(prep_ref["references"]["images"], 1)
        # Explicit mask_id: None via edit_composer clears mask_id in composer_patch and subsequent prepare.
        patched = tools.call("studio_generation", {"op": "edit_composer", "spec": {"mask_id": None}})
        self.assertIsNone(patched["composer_patch"]["changes"]["mask_id"])
        prep_after = tools.call("studio_generation", {"op": "prepare", "spec": {"has_image": False}})
        self.assertFalse(prep_after["references"]["mask"])

    def test_reconcile_recovers_restart_interrupted_job_from_gallery_and_explicit_forget_waits(self):
        from tests.http_fixture import png

        op = self.ops.create(self.scope, "restart-gallery", self.ready_image(1))
        oid = op["operation_id"]
        jid = self.ops.approve(oid)["items"][0]["job_id"]
        source = self.root / "recovered.png"
        source.write_bytes(png((32, 24), "navy"))
        rid = self.runtime.store.save(source, "image", {"job_id": jid})
        with self.studio._lock:
            job = self.studio._queue.popleft()
            job.update(status="error", error="服务重启，任务已中断", round_id=None)
            self.studio._history.appendleft(job)
            self.studio._save_state_locked()
        reconciled = self.ops.get(oid)
        self.assertEqual((reconciled["state"], reconciled["items"][0]["round_id"]), ("done", rid))

        # Explicit forget(expired=None) racing with prune_drafts(expired=cutoff) still deletes the folder.
        sessions = copilot.HarnessSessions()
        conv_dir = plugins.profile_home(self.root) / "conversations" / KEY
        conv_dir.mkdir(parents=True, exist_ok=True)
        (conv_dir / "recent.json").write_text("[]", encoding="utf-8")
        entered, release = threading.Event(), threading.Event()

        def slow_saved(k):
            entered.set()
            release.wait(5)
            return True

        t_prune = threading.Thread(target=sessions.forget, args=(self.root, KEY), kwargs={"expired": time.time(), "saved": slow_saved})
        t_delete = threading.Thread(target=sessions.forget, args=(self.root, KEY))
        t_prune.start()
        self.assertTrue(entered.wait(3))
        t_delete.start()
        time.sleep(0.05)
        release.set()
        t_prune.join(5)
        t_delete.join(5)
        self.assertFalse(conv_dir.exists())

    def test_partial_comfy_spec_preserves_existing_and_staged_fields(self):
        comfy = {
            "template": "qwen-image-2.1",
            "diffusion": "https://huggingface.co/owner/repo/resolve/main/diff.safetensors",
            "text_encoder": "https://huggingface.co/owner/repo/resolve/main/te.safetensors",
            "vae": "https://huggingface.co/owner/repo/resolve/main/vae.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
        }
        composer = {"mode": "image", "engine": "comfyui", "prompt": "Neon rain", "comfy": comfy, "revision": "a" * 32}
        tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                            scope=self.scope, workspace="image", composer=composer)
        first = tools.call("studio_generation", {"op": "edit_composer", "spec": {"comfy": {"sampler": "heun"}}})
        second = tools.call("studio_generation", {"op": "edit_composer", "spec": {"comfy": {"scheduler": "karras"}}})
        self.assertEqual(first["composer_patch"]["changes"]["comfy"], {"sampler": "heun"})
        self.assertEqual(second["composer_patch"]["changes"]["comfy"], {"sampler": "heun", "scheduler": "karras"})
        prep = tools.call("studio_generation", {"op": "prepare", "spec": {"comfy": {"denoise": 0.75}}})
        self.assertEqual(prep["parameters"]["comfy"]["diffusion"]["basename"], "diff.safetensors")
        self.assertEqual(prep["parameters"]["comfy"]["sampler"], "heun")
        self.assertEqual(prep["parameters"]["comfy"]["scheduler"], "karras")
        self.assertEqual(prep["parameters"]["comfy"]["denoise"], 0.75)
        op = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "comfy-partial",
                                              "spec": {"comfy": {"sampler": "dpmpp_2m"}}})["operation"]
        self.assertEqual(op["model"], "diff.safetensors")

    def test_composer_rewrite_includes_active_refs_mask_chain_and_fl2va_roles(self):
        from draw_studio.workflows.operation_service import MaskInput
        from tests.http_fixture import png

        uploaded_first = png((32, 24), "navy")
        uploaded_last = png((32, 24), "gold")
        self.studio.set_ref("first", uploaded_first, "upload")
        self.studio.set_ref("last", uploaded_last, "upload")
        provider = SimpleNamespace(id="fixture", key="secret")

        # 1. Uploaded image ref with has_image=True.
        tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                            scope=self.scope, workspace="image",
                            composer={"mode": "image", "prompt": "Portrait", "has_image": True, "revision": "a" * 32})
        with patch.object(self.studio.llm, "resolve", return_value=(provider, "demo")), \
             patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "Refined"}) as writer:
            prop = tools.call("studio_rewrite_prompt", {"instruction": "Match lighting"})
        kwargs = writer.call_args.kwargs
        self.assertTrue(kwargs["editing"])
        self.assertEqual(kwargs["override_images"], [("图1", uploaded_first)])
        self.assertEqual(len(prop["references_used"]), 1)

        # 2. Mask source image.
        rid, mask_bytes = self.image_asset("teal")
        mask = self.ops.create_mask(MaskInput(source_id=rid, strokes=[{"points": [[.2, .4], [.3, .5]], "size": .08}]))
        mask_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                                 scope=self.scope, workspace="image",
                                 composer={"mode": "image", "prompt": "Swap coat", "has_image": True, "mask_id": mask["mask_id"]})
        with patch.object(self.studio.llm, "resolve", return_value=(provider, "demo")), \
             patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "Masked"}) as writer:
            mask_tools.call("studio_rewrite_prompt", {"instruction": "Red wool coat"})
        self.assertEqual(writer.call_args.kwargs["override_images"], [("局部改图原图", mask_bytes)])
        self.assertTrue(writer.call_args.kwargs["editing"])

        # 3. Chain latest image.
        chain_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                                  scope=self.scope, workspace="image",
                                  composer={"mode": "image", "prompt": "Next frame", "chain": True})
        with patch.object(self.studio.llm, "resolve", return_value=(provider, "demo")), \
             patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "Chained"}) as writer:
            chain_tools.call("studio_rewrite_prompt", {"instruction": "Pan left"})
        self.assertEqual(writer.call_args.kwargs["override_images"], [("图1（最新生成作品）", mask_bytes)])
        self.assertTrue(writer.call_args.kwargs["chain"])

        # 4. FL2VA first + last frame roles, and L2VA tail-only role.
        fl_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "视频"}},
                               scope=self.scope, workspace="video",
                               composer={"mode": "video", "workflow": "fl2va", "prompt": "Dawn to dusk",
                                         "has_image": True, "has_last_image": True})
        with patch.object(self.studio.llm, "resolve", return_value=(provider, "demo")), \
             patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "FL2VA"}) as writer:
            fl_tools.call("studio_rewrite_prompt", {"instruction": "Smooth pan"})
        self.assertEqual(writer.call_args.kwargs["override_images"], [
            ("<Picture 1> (First Frame at 0.00s)", uploaded_first),
            ("<Picture 2> (Last Frame at end)", uploaded_last),
        ])
        self.assertTrue(writer.call_args.kwargs["has_last_image"])
        self.assertTrue(writer.call_args.kwargs["has_image"])

        tail_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "视频"}},
                                 scope=self.scope, workspace="video",
                                 composer={"mode": "video", "workflow": "fl2va", "prompt": "Arrive at dusk",
                                           "has_image": False, "has_last_image": True})
        with patch.object(self.studio.llm, "resolve", return_value=(provider, "demo")), \
             patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "L2VA"}) as writer:
            tail_tools.call("studio_rewrite_prompt", {"instruction": "Slow reveal"})
        self.assertEqual(writer.call_args.kwargs["override_images"], [
            ("<Picture 1> (Last Frame at end)", uploaded_last),
        ])
        self.assertTrue(writer.call_args.kwargs["has_last_image"])
        self.assertFalse(writer.call_args.kwargs["has_image"])

    def test_edit_composer_chain_or_no_image_clears_inherited_mask_in_same_turn(self):
        from draw_studio.workflows.creative_service import ComposerContext
        from draw_studio.workflows.operation_service import MaskInput

        rid, _ = self.image_asset("navy")
        mask = self.ops.create_mask(MaskInput(source_id=rid, strokes=[{"points": [[.2, .4], [.3, .5]], "size": .08}]))
        composer = {"mode": "image", "prompt": "Night street", "has_image": True, "mask_id": mask["mask_id"], "revision": "a" * 32}

        # 1. edit_composer(chain=True) clears inherited mask_id for subsequent prepare/submit in same turn.
        chain_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                                  scope=self.scope, workspace="image", composer=composer)
        patched = chain_tools.call("studio_generation", {"op": "edit_composer", "spec": {"chain": True}})
        self.assertIsNone(patched["composer_patch"]["changes"]["mask_id"])
        prep = chain_tools.call("studio_generation", {"op": "prepare", "spec": {"prompt": "Next chained frame"}})
        self.assertFalse(prep["references"]["mask"])
        self.assertTrue(prep["parameters"]["chain"])

        # 2. edit_composer(has_image=False) clears inherited mask_id for subsequent prepare/submit_image.
        t2i_tools = EditorTools(self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                                scope=self.scope, workspace="image", composer=composer)
        patched2 = t2i_tools.call("studio_generation", {"op": "edit_composer", "spec": {"has_image": False}})
        self.assertIsNone(patched2["composer_patch"]["changes"]["mask_id"])
        prep2 = t2i_tools.call("studio_generation", {"op": "prepare", "spec": {"prompt": "Pure text image"}})
        self.assertFalse(prep2["references"]["mask"])
        self.assertFalse(prep2["parameters"]["has_image"])
        op = t2i_tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "clear-mask-t2i",
                                                  "spec": {"prompt": "Pure text image"}})["operation"]
        self.assertEqual(op["references"], [])

        # 3. Reverse: edit_composer(mask_id=...) clears inherited chain=True.
        reverse_tools = EditorTools(
            self.runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
            scope=self.scope, workspace="image",
            composer={"mode": "image", "prompt": "Start", "chain": True, "has_image": False, "revision": "a" * 32},
        )
        patched3 = reverse_tools.call("studio_generation", {"op": "edit_composer", "spec": {"mask_id": mask["mask_id"]}})
        self.assertIs(patched3["composer_patch"]["changes"]["chain"], False)
        prep3 = reverse_tools.call("studio_generation", {"op": "prepare", "spec": {"prompt": "Masked edit"}})
        self.assertTrue(prep3["references"]["mask"])
        self.assertFalse(prep3["parameters"]["chain"])

        # 4. ComposerContext backend sanitizer normalizes HF URLs, spaces, excess loras, and long idea.
        ctx = ComposerContext.model_validate({
            "mode": "image",
            "idea": "z" * 900,
            "custom_transformer_repo": "  unsloth/Qwen-Image-2.1-GGUF  ",
            "custom_transformer_file": "  qwen.gguf  ",
            "loras": [
                {"repo_id": "https://huggingface.co/alice/style/resolve/main/film.safetensors", "weight_name": "", "scale": 1.2},
                {"repo_id": "  bob/light  ", "weight_name": "  glow.safetensors  ", "scale": 3.5},
                {"repo_id": "not-a-valid-repo", "weight_name": "", "scale": 1.0},
                {"repo_id": "c/one", "weight_name": "1.safetensors", "scale": 0.5},
                {"repo_id": "d/two", "weight_name": "2.safetensors", "scale": 0.5},
                {"repo_id": "e/three", "weight_name": "3.safetensors", "scale": 0.5},
            ],
        })
        self.assertEqual(len(ctx.idea), 600)
        self.assertEqual(ctx.custom_transformer_repo, "unsloth/Qwen-Image-2.1-GGUF")
        self.assertEqual(ctx.custom_transformer_file, "qwen.gguf")
        self.assertEqual(len(ctx.loras), 4)
        self.assertEqual((ctx.loras[0].repo_id, ctx.loras[0].weight_name), ("alice/style", "film.safetensors"))
        self.assertEqual((ctx.loras[1].repo_id, ctx.loras[1].weight_name, ctx.loras[1].scale), ("bob/light", "glow.safetensors", 2.5))

    def test_multi_gpu_preference_composer_prune_callback_isolation_undo_race_and_delete_order(self):
        from draw_studio.workflows import agent_plugins
        from draw_studio.workflows.shot_service import apply_shot_edits, read_shots, undo_change

        # 1. Multi-GPU approve prioritizes requested gpu when it is already held.
        op = self.ops.create(self.scope, "multi-gpu", self.ready_image(1))
        with patch.object(self.runtime.colab, "status_report",
                          return_value={"authed": True, "sessions": [{"gpu": "T4"}, {"gpu": "A100"}]}):
            self.ops.approve(op["operation_id"])
        queued = self.studio._queue[0]["payload"]
        self.assertEqual((queued["gpu"], queued["gpu_pool"]), ("A100", ["A100", "T4"]))

        # 2. Studio._remember_job records history first and isolates callback/cleanup OSError.
        broken_job = {"id": "j" + "f" * 24, "status": "done", "payload": {}, "created_at": 1}
        with patch.object(self.ops, "_gallery_result", side_effect=OSError("gallery")):
            self.ops.record_terminal({"id": self.studio._queue[0]["id"], "status": "error", "error": "服务重启，任务已中断"})
        with patch.object(self.studio, "on_job_finished", side_effect=OSError("callback boom")):
            self.studio._remember_job(broken_job)
        self.assertEqual(self.studio._history[0]["id"], broken_job["id"])

        # 3. prune_drafts cleans expired cr_* composer conversations and preserves fresh ones.
        conv_root = agent_plugins.profile_home(self.root) / "conversations"
        old_cr = conv_root / ("cr_" + "1" * 32)
        fresh_cr = conv_root / ("cr_" + "2" * 32)
        for d in (old_cr, fresh_cr):
            d.mkdir(parents=True, exist_ok=True)
            (d / "recent.json").write_text("[]", encoding="utf-8")
        old_ts = time.time() - 10 * 86400
        os.utime(old_cr / "recent.json", (old_ts, old_ts))
        os.utime(old_cr, (old_ts, old_ts))
        sessions = copilot.HarnessSessions()
        sessions.prune_drafts(self.root, lambda _: False)
        self.assertFalse(old_cr.exists())
        self.assertTrue(fresh_cr.exists())

        # 4. undo_change returns expired shot_conflict if undo row disappears between lookups.
        run = self.runtime.workflows.create_run({"topic": "race", "workflow": {"name": "Race", "steps": [
            {"id": "script", "type": "llm_script"},
        ]}})
        rid = run["id"]
        self.runtime.workflows.update_step_output(rid, "script", {"scenes": [{"title": "S1", "keyframe_prompt": "old"}]})
        shot = read_shots(self.runtime, rid, "script")[0]
        applied = apply_shot_edits(self.runtime, run_id=rid, step_id="script", patches=[{
            "shot_id": shot["shot_id"], "field": "keyframe_prompt",
            "generation": shot["generation"], "expected_version": shot["field_versions"]["keyframe_prompt"], "value": "new",
        }], scope=rid)
        undo_id = applied["undo_id"]
        orig_shot_run = self.runtime.workflows.shot_run

        @contextmanager
        def deleting_shot_run(*args, **kwargs):
            with self.runtime.harness_store.transaction() as db:
                db.execute("DELETE FROM undo_records WHERE undo_id=?", (undo_id,))
            with orig_shot_run(*args, **kwargs) as value:
                yield value

        with patch.object(self.runtime.workflows, "shot_run", side_effect=deleting_shot_run):
            with self.assertRaises(HarnessError) as ctx:
                undo_change(self.runtime, undo_id, scope=rid)
        self.assertEqual((ctx.exception.code, ctx.exception.details.get("status")), ("shot_conflict", "expired"))

        # 5. delete_run clears shots before deleting run directory so a SQLite error remains retryable.
        with patch.object(self.runtime.harness_store, "clear_shots", side_effect=sqlite3.OperationalError("locked")):
            with self.assertRaises(sqlite3.OperationalError):
                self.runtime.workflows.delete_run(rid)
        self.assertIsNotNone(self.runtime.workflows.get_run(rid))
        self.assertTrue(self.runtime.workflows.delete_run(rid))
        self.assertIsNone(self.runtime.workflows.get_run(rid))

    def test_committed_shot_updates_emitted_on_tool_and_error_events(self):
        run = self.runtime.workflows.create_run({"topic": "sync", "workflow": {"name": "Sync", "steps": [
            {"id": "script", "type": "llm_script"},
        ]}})
        rid = run["id"]
        self.runtime.workflows.update_step_output(rid, "script", {"scenes": [{"title": "S1", "keyframe_prompt": "v1"}]})
        shot = read_shots(self.runtime, rid, "script")[0]

        # 1. ToolBridge emits run_updated & refresh_run immediately on tool completion.
        ed = EditorTools(self.runtime, {"topic": run["topic"], "workflow": run["workflow"]},
                         run_id=rid, selected="script", scope=rid, workspace="workflow")
        bridge = ToolBridge()
        emitted = []
        with bridge.bind(ed, emitted.append, threading.Event()):
            bridge.handle("/tool", {"name": "studio_apply_shot_edits", "args": {"edits": [{
                "shot_id": shot["shot_id"], "field": "keyframe_prompt",
                "generation": shot["generation"], "expected_version": shot["field_versions"]["keyframe_prompt"],
                "value": "v2",
            }]}})
        done_tool = next(ev for ev in emitted if ev["type"] == "tool" and ev["ok"] is True)
        self.assertEqual(done_tool["run_updated"][0]["changes"][0]["value"], "v2")
        self.assertTrue(done_tool["refresh_run"])

        # 2. turn_events preserves committed run_updated & refresh_run on the error event if the turn later times out.
        shot2 = read_shots(self.runtime, rid, "script")[0]
        ed2 = EditorTools(self.runtime, {"topic": run["topic"], "workflow": run["workflow"]},
                          run_id=rid, selected="script", scope=rid, workspace="workflow")

        def timeout_after_write(editor_arg, session_id, turn_id, message, history, publish, cancel, **kwargs):
            editor_arg.call("studio_apply_shot_edits", {"edits": [{
                "shot_id": shot2["shot_id"], "field": "keyframe_prompt",
                "generation": shot2["generation"], "expected_version": shot2["field_versions"]["keyframe_prompt"],
                "value": "v3",
            }]})
            raise TimeoutError("model hung")

        prov = SimpleNamespace(id="p1", kind="openai", base="http://127.0.0.1:9/v1", key="k")

        async def collect():
            out = []
            async for ev in copilot.turn_events(ed2, "edit", None, rid, "t1"):
                out.append(ev)
            return out

        with patch.object(self.runtime.studio.llm, "resolve", return_value=(prov, "demo")), \
             patch.object(self.runtime.dsh, "run_turn", side_effect=timeout_after_write):
            events = asyncio.run(collect())
        err = next(ev for ev in events if ev["type"] == "error")
        self.assertEqual(err["code"], "turn_timeout")
        self.assertEqual(err["run_updated"][0]["changes"][0]["value"], "v3")
        self.assertTrue(err["refresh_run"])
