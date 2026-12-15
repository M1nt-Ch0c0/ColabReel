"""Authenticated tool dispatch between ColabReel and the host assistant bridge."""
from __future__ import annotations

import copy
import logging
import secrets
import threading
from collections import Counter, OrderedDict
from contextlib import contextmanager, nullcontext

from .agent_tools import TOOLS, EditorTools, editor_revision
from .composer_sessions import read_composer, stage_composer, sync_composer
from .engine import RUN_ID_RE
from .harness_errors import HarnessError, invalid_argument

EPHEMERAL_CAP = 32
log = logging.getLogger(__name__)


def tool_event(name, args, call_id, ok):
    event = {"type": "tool", "name": name, "call_id": call_id, "ok": ok}
    if isinstance(args, dict) and "op" in args:
        event["op"] = args["op"] if isinstance(args["op"], str) else None
    return event


class ToolBridge:
    def __init__(self, *, runtime=None, allow_rebind=False, on_ready=None):
        del allow_rebind, on_ready
        self.token = secrets.token_urlsafe(32)
        self.active = None
        self.active_turns = {}
        self._ephemeral_editors: OrderedDict[str, tuple[EditorTools, threading.Lock, list[int | None]]] = OrderedDict()
        self._ephemeral_in_flight: Counter[str] = Counter()
        self.runtime = runtime
        self.lock = threading.Lock()

    @contextmanager
    def bind(self, editor, emit, cancel, session_id=None):
        if (session_id and not session_id.startswith("once-") and editor.workspace in ("image", "video")
                and editor.composer and editor.composer.get("revision") and not editor.writing_only):
            snapshot = {**editor.composer, "mode": editor.workspace}
            synced = sync_composer(
                editor.runtime.harness_store,
                session_id,
                editor.composer_client,
                snapshot["revision"],
                editor.workspace,
                snapshot,
                bind=True,
            )
            if synced.get("patch"):
                raise HarnessError("revision_conflict", details={"reason": "创作台还有待接收的助手修改，请在页面同步后重试"})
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
                    if self.active_turns.get(session_id) == (editor, emit, cancel):
                        self.active_turns.pop(session_id, None)
                elif self.active == (editor, emit, cancel):
                    self.active = None

    def forget_ephemeral(self, session_id: str) -> None:
        if not session_id:
            return
        with self.lock:
            self._ephemeral_editors.pop(session_id, None)
        if self.runtime is not None:
            with self.runtime.harness_store.transaction() as db:
                db.execute("DELETE FROM agent_composers WHERE key = ?", (session_id,))

    def _evict_ephemeral_locked(self) -> None:
        if len(self._ephemeral_editors) <= EPHEMERAL_CAP:
            return
        for candidate in list(self._ephemeral_editors):
            if len(self._ephemeral_editors) <= EPHEMERAL_CAP:
                break
            if self._ephemeral_in_flight.get(candidate, 0) > 0:
                continue
            self._ephemeral_editors.pop(candidate, None)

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
                    self._ephemeral_in_flight[session_id] += 1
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
                self._ephemeral_in_flight[session_id] += 1
                self._evict_ephemeral_locked()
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
        if path not in ("/tool", "/context"):
            raise HarnessError("not_found")

        session_id = body.get("session_id") if isinstance(body.get("session_id"), str) else ""
        with self.lock:
            active = self.active_turns.get(session_id) if session_id else self.active

        ephemeral = False
        ephemeral_lock = None
        ephemeral_epoch = None
        snapshot_revision = None
        session = None
        tracked_ephemeral_key = ""
        if not active:
            # Allow direct tool calls originating inside the host when no Studio turn lease is held.
            if session_id and self.runtime is not None:
                session = self.runtime.harness_store.get_session(session_id)
            editor, ephemeral_lock, ephemeral_epoch, snapshot_revision = self._ephemeral_editor(session_id, session)
            if editor is None:
                raise HarnessError("busy")
            if ephemeral_lock is not None and session_id:
                tracked_ephemeral_key = session_id
            emit = lambda _event: None  # noqa: E731
            ephemeral = True
        else:
            if active[2].is_set():
                raise HarnessError("busy")
            editor, emit, _ = active

        try:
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
                prev_run_request = editor.run_request
                prev_mask_editor = editor.mask_editor
                try:
                    if (
                        ephemeral
                        and name == "studio_generation"
                        and isinstance(args, dict)
                        and args.get("op") == "edit_composer"
                        and (missing_composer or not session_id)
                    ):
                        raise invalid_argument("此会话尚未同步创作台草稿", "composer", hint="在图片或视频创作台打开此会话")
                    value = editor.call(name, args, cancel=cancel)
                    if missing_composer and name == "studio_read_context":
                        value["hint"] = "在图片或视频创作台打开此会话以同步提示词"
                        if not session:
                            value["workspace"] = None
                    if ephemeral and name == "studio_generation" and "composer_patch" in value:
                        staged_rev = stage_composer(self.runtime.harness_store, session_id, value["composer_patch"])
                        value["delivery"] = "pending_browser"
                        value["composer_patch_revision"] = staged_rev
                    if ephemeral and editor.run_id and editor.editor != editor.original:
                        config_update = {"topic": editor.editor["topic"], "workflow": editor.editor["workflow"]}
                        if snapshot_revision is not None:
                            config_update["if_revision"] = snapshot_revision
                        saved_run = self.runtime.workflows.update_run_config(editor.run_id, config_update)
                        editor.original = copy.deepcopy(editor.editor)
                        editor.revision = editor_revision(saved_run)
                        editor.refresh_run = True
                        editor.refresh_library = True
                    if name == "studio_rewrite_prompt":
                        proposal_id = value.get("proposal_id")
                    if name in ("studio_generation", "studio_jobs") and isinstance(args, dict) and args.get("op") in ("submit_image", "submit_video", "retry"):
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
                    if ephemeral and isinstance(value, dict):
                        if editor.run_request is not None and editor.run_request != prev_run_request:
                            value.setdefault("run_request", copy.deepcopy(editor.run_request))
                        if editor.mask_editor is not None and editor.mask_editor != prev_mask_editor:
                            value.setdefault("mask_editor", copy.deepcopy(editor.mask_editor))
                        for key in ("run_updated", "refresh_run", "refresh_library", "created_run_id", "open_run_id"):
                            if key in updates:
                                value.setdefault(key, updates[key])
                    ok = True
                    return value
                except HarnessError as exc:
                    code = exc.code
                    raise
                except Exception as exc:
                    log.exception("Tool bridge call %s failed", name)
                    raise HarnessError("internal_error") from exc
                finally:
                    result = {**tool_event(name, args, call_id, ok), **updates}
                    if not ok:
                        result["code"] = code
                    if proposal_id:
                        result["_proposal_id"] = proposal_id
                    emit(result)
        finally:
            if tracked_ephemeral_key:
                with self.lock:
                    self._ephemeral_in_flight[tracked_ephemeral_key] -= 1
                    if self._ephemeral_in_flight[tracked_ephemeral_key] <= 0:
                        self._ephemeral_in_flight.pop(tracked_ephemeral_key, None)
                    self._evict_ephemeral_locked()


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")
