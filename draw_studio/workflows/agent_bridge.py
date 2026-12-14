"""Authenticated loopback channel between ColabReel and the dsh-web plugin."""
from __future__ import annotations

import copy
import hmac
import json
import logging
import secrets
import threading
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Literal

from .agent_tools import TOOLS, EditorTools, editor_revision
from .composer_sessions import read_composer, stage_composer, sync_composer
from .engine import RUN_ID_RE
from .harness_errors import HarnessError, invalid_argument

StopState = Literal["cancelled", "idle", "unconfirmed"]
EPHEMERAL_CAP = 32
log = logging.getLogger(__name__)


def tool_event(name, args, call_id, ok):
    event = {"type": "tool", "name": name, "call_id": call_id, "ok": ok}
    if isinstance(args, dict) and "op" in args:
        event["op"] = args["op"] if isinstance(args["op"], str) else None
    return event


class ToolBridge:
    def __init__(self, *, runtime=None, allow_rebind=False, on_ready=None):
        self.token = secrets.token_urlsafe(32)
        self.active = None
        self.active_turns = {}
        self._ephemeral_editors: OrderedDict[str, tuple[EditorTools, threading.Lock, list[int | None]]] = OrderedDict()
        self.control_port = None
        self.pid = None
        self.runtime = runtime
        self.allow_rebind = allow_rebind
        self.on_ready = on_ready
        self.lock = threading.Lock()

    @contextmanager
    def bind(self, editor, emit, cancel, session_id=None):
        if (session_id and not session_id.startswith("once-") and editor.workspace in ("image", "video")
                and editor.composer and editor.composer.get("revision") and not editor.writing_only):
            snapshot = {**editor.composer, "mode": editor.workspace}
            synced = sync_composer(editor.runtime.harness_store, session_id, editor.composer_client, snapshot["revision"],
                                   editor.workspace, snapshot, bind=True)
            if synced.get("patch"):
                raise HarnessError("revision_conflict", details={"reason": "创作台还有待接收的 DSH 修改，请在页面同步后重试"})
        with self.lock:
            if session_id:
                self.active_turns[session_id] = (editor, emit, cancel)
            else:
                self.active = editor, emit, cancel
        try:
            yield
        finally:
            with self.lock:
                if session_id:
                    self.active_turns.pop(session_id, None)
                else:
                    self.active = None

    def reset_control(self):
        with self.lock:
            self.control_port = None
            self.pid = None

    def forget_ephemeral(self, session_id: str) -> None:
        if not session_id:
            return
        with self.lock:
            self._ephemeral_editors.pop(session_id, None)
        if self.runtime is not None:
            with self.runtime.harness_store.transaction() as db:
                db.execute("DELETE FROM agent_composers WHERE key = ?", (session_id,))

    def _ephemeral_editor(self, session_id, session):
        if self.runtime is None:
            return None, None, None, None
        run = None
        if session is None or session["workspace"] == "workflow":
            bound_run = session["run_id"] if session else None
            scope = session["scope"] if session else session_id
            # A workflow scope is also its run ID once the draft is saved.
            run_id = scope if RUN_ID_RE.fullmatch(scope) else bound_run
            if run_id and RUN_ID_RE.fullmatch(run_id):
                run = self.runtime.workflows.get_run(run_id)
            if bound_run and run_id == bound_run and run is None:
                raise HarnessError("not_found")
        if run:
            with self.lock:
                self._ephemeral_editors.pop(session_id, None)
            snapshot = {"workflow": copy.deepcopy(run["workflow"]), "topic": run.get("topic", "")}
            return EditorTools(
                self.runtime,
                snapshot,
                run_id=run["id"],
                scope=session_id,
                workspace="workflow",
            ), None, None, editor_revision(run)
        if isinstance(session_id, str) and session_id:
            with self.lock:
                cached = self._ephemeral_editors.get(session_id)
                if cached is not None:
                    self._ephemeral_editors.move_to_end(session_id)
                    return (*cached, None)
                snapshot = {
                    "workflow": {"name": "工作流", "description": "", "default_topic": "", "variables": {}, "steps": []},
                    "topic": "",
                }
                ed = EditorTools(
                    self.runtime,
                    snapshot,
                    run_id=None,
                    scope=session_id,
                    workspace="workflow",
                )
                entry = (ed, threading.Lock(), [None])
                self._ephemeral_editors[session_id] = entry
                while len(self._ephemeral_editors) > EPHEMERAL_CAP:
                    self._ephemeral_editors.popitem(last=False)
                return (*entry, None)
        snapshot = {
            "workflow": {"name": "工作流", "description": "", "default_topic": "", "variables": {}, "steps": []},
            "topic": "",
        }
        return EditorTools(
            self.runtime,
            snapshot,
            run_id=None,
            scope=None,
            workspace="workflow",
        ), None, None, None

    def handle(self, path, body, *, cancel=None):
        if cancel is not None and cancel.is_set():
            raise HarnessError("turn_stopped")
        if not isinstance(body, dict):
            raise HarnessError("invalid_argument")
        ready_callback = None
        with self.lock:
            if path == "/ready":
                port, pid = body.get("port"), body.get("pid")
                if (not self.allow_rebind and self.control_port) or type(port) is not int or not 0 < port < 65536 or type(pid) is not int or pid <= 0:
                    raise HarnessError("invalid_argument")
                self.control_port, self.pid = port, pid
                ready_callback = self.on_ready
        if path == "/ready":
            if callable(ready_callback):
                ready_callback(port, pid)
            return {"ok": True}
        if path not in ("/tool", "/context"):
            raise HarnessError("not_found")

        session_id = body.get("session_id") if isinstance(body.get("session_id"), str) else ""
        with self.lock:
            active = (self.active_turns.get(session_id) if session_id else None) or self.active

        ephemeral = False
        ephemeral_lock = None
        ephemeral_epoch = None
        snapshot_revision = None
        session = None
        if not active:
            # Allow direct tool calls originating inside dsh-web when no Studio turn lease is held.
            if session_id and self.runtime is not None:
                session = self.runtime.harness_store.get_session(session_id)
            editor, ephemeral_lock, ephemeral_epoch, snapshot_revision = self._ephemeral_editor(session_id, session)
            if editor is None:
                raise HarnessError("busy")
            emit = lambda _event: None  # noqa: E731
            ephemeral = True
        else:
            if active[2].is_set():
                raise HarnessError("busy")
            editor, emit, _ = active

        with ephemeral_lock or nullcontext():
            missing_composer = False
            if ephemeral and session_id and not editor.run_id:
                snapshot = read_composer(self.runtime.harness_store, session_id)
                if snapshot:
                    editor.workspace, editor.composer = snapshot["mode"], snapshot
                else:
                    editor.workspace = session["workspace"] if session else "workflow"
                    editor.composer = None
                    missing_composer = session_id.startswith("cr_") or editor.workspace in ("image", "video")
                editor.composer_patch = None
            if path == "/context":
                return editor.context()
            turn_epoch = body.get("turn_epoch")
            if ephemeral and ephemeral_epoch is not None and isinstance(turn_epoch, int) and not isinstance(turn_epoch, bool):
                if ephemeral_epoch[0] != turn_epoch:
                    ephemeral_epoch[0] = turn_epoch
                    with editor.lock:
                        editor.calls.clear()
            name, args = body.get("name"), body.get("args")
            if not isinstance(name, str) or name not in TOOLS:
                raise HarnessError("invalid_argument")
            call_id = secrets.token_hex(8)
            emit(tool_event(name, args, call_id, None))
            ok, code, proposal_id, updates = False, "internal_error", None, {}
            prev_updates = len(editor.run_updates)
            prev_refresh_run = editor.refresh_run
            prev_refresh_library = editor.refresh_library
            prev_created_run_id = getattr(editor, "created_run_id", None)
            try:
                if missing_composer and name == "studio_generation" and isinstance(args, dict) and args.get("op") == "edit_composer":
                    raise invalid_argument("此会话尚未同步创作台草稿", "composer", hint="在图片或视频创作台打开此会话")
                value = editor.call(name, args, cancel=cancel)
                if missing_composer and name == "studio_read_context":
                    value["hint"] = "在图片或视频创作台打开此会话以同步提示词"
                    if not session:
                        value["workspace"] = None
                if ephemeral and name == "studio_generation" and "composer_patch" in value:
                    stage_composer(self.runtime.harness_store, session_id, value["composer_patch"])
                    value["delivery"] = "pending_browser"
                if ephemeral and editor.run_id and editor.editor != editor.original:
                    config_update = {"topic": editor.editor["topic"], "workflow": editor.editor["workflow"]}
                    if snapshot_revision is not None:
                        config_update["if_revision"] = snapshot_revision
                    self.runtime.workflows.update_run_config(editor.run_id, config_update)
                if name == "studio_rewrite_prompt":
                    proposal_id = value.get("proposal_id")
                if name in ("studio_generation", "studio_jobs") and args.get("op") in ("submit_image", "submit_video", "retry"):
                    if "operation" in value:
                        updates["operations"] = [value["operation"]]
                if name == "studio_generation" and "composer_patch" in value:
                    updates["composer_patch"] = value["composer_patch"]
                if len(editor.run_updates) > prev_updates:
                    updates["run_updated"] = editor.run_updates[prev_updates:]
                if editor.refresh_run and not prev_refresh_run:
                    updates["refresh_run"] = True
                if editor.refresh_library and not prev_refresh_library:
                    updates["refresh_library"] = True
                created_run_id = getattr(editor, "created_run_id", None)
                if created_run_id and created_run_id != prev_created_run_id:
                    updates["created_run_id"] = created_run_id
                    if created_run_id != editor.run_id:
                        updates["open_run_id"] = created_run_id
                ok = True
                return value
            except HarnessError as exc:
                code = exc.code
                raise
            finally:
                result = {**tool_event(name, args, call_id, ok), **updates}
                if not ok:
                    result["code"] = code
                if proposal_id:
                    result["_proposal_id"] = proposal_id
                emit(result)

    def interrupt(self, session_id: str | None = None) -> StopState:
        with self.lock:
            port = self.control_port
        if not port:
            return "unconfirmed"
        conn = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            payload = json.dumps({"session_id": session_id or ""}).encode()
            conn.request("POST", "/stop", body=payload, headers={
                "Authorization": "Bearer " + self.token,
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            })
            response = conn.getresponse()
            body = response.read(1024)
            if response.status == 204:
                return "cancelled"
            if response.status == 200 and json.loads(body) == {"state": "idle"}:
                return "idle"
        except (OSError, HTTPException, ValueError):
            pass
        finally:
            conn.close()
        return "unconfirmed"

    @contextmanager
    def serve(self):
        bridge = self
        authorization = ("Bearer " + self.token).encode()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), authorization):
                    self.reply(403, HarnessError("invalid_argument").body())
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 1 <= length <= 1_000_000:
                        raise ValueError("body length")
                    self.connection.settimeout(5)
                    payload = self.rfile.read(length)
                    body = json.loads(payload, parse_constant=reject_constant)
                except (ValueError, OSError):
                    self.reply(400, HarnessError("invalid_argument").body())
                    return
                try:
                    result = bridge.handle(self.path, body)
                    raw = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
                except HarnessError as exc:
                    self.reply(exc.status, exc.body())
                except Exception:
                    log.exception("Workflow tool bridge failed")
                    self.reply(500, HarnessError("internal_error").body())
                else:
                    self.send_json(200, raw)

            def reply(self, status, body):
                self.send_json(status, json.dumps(body, ensure_ascii=False).encode())

            def send_json(self, status, raw):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.1), daemon=True)
            thread.start()
            try:
                yield {"STUDIO_TOOL_URL": f"http://127.0.0.1:{server.server_port}/tool",
                       "STUDIO_TOOL_TOKEN": self.token,
                       "STUDIO_DSH_BRIDGE_TOKEN": self.token}
            finally:
                server.shutdown()
                thread.join()


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")
