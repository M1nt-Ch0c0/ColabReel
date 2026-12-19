"""Authenticated tool dispatch between ColabReel and the host assistant bridge."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import secrets
import threading
from collections import Counter, OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext

from .agent_tools import (
    TOOLS,
    TOOL_CALL_LIMIT,
    EditorTools,
    editor_revision,
    tool_flushes_workflow_edits,
    tool_meta,
    tool_needs_mutation_lock,
    tool_produces_operation,
    tool_stages_composer,
)
from .composer_sessions import (
    STAGE_COMPOSER_KEYS,
    composer_stage_key,
    stage_composer,
    sync_composer,
)
from .harness_errors import HarnessError, invalid_argument
from ..logs import redact_secrets
from .tool_trace import call_identity

EPHEMERAL_CAP = 32
log = logging.getLogger(__name__)


def tool_event(name, args, call_id, ok):
    event = {"type": "tool", "name": name, "call_id": call_identity(call_id), "ok": ok}
    if isinstance(args, dict) and "op" in args:
        event["op"] = args["op"] if isinstance(args["op"], str) else None
    return event


def _summarize_tool_result(value) -> str:
    if isinstance(value, dict):
        parts: list[str] = []
        for k in ("state", "status", "round_id", "operation_id", "proposal_id", "run_id", "created_run_id", "count"):
            v = value.get(k)
            if v not in (None, "", []):
                parts.append(f"{k}={v}")
        if parts:
            return redact_secrets(", ".join(parts))[:200]
    elif isinstance(value, list):
        return f"{len(value)} 项"
    return ""


class _ToolTurn:
    """A bound editor and its receipts live exactly as long as one turn."""

    def __init__(self, turn_id, editor, emit, cancel):
        self.turn_id, self.editor, self.emit, self.cancel = turn_id, editor, emit, cancel
        self._receipts: dict[str, tuple[bytes, Future]] = {}
        self._lock = threading.Lock()

    def execute(self, body, invoke):
        raw_id = body.get("call_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return invoke()
        key = call_identity(raw_id)
        spec = json.dumps([body.get("name"), body.get("args")], sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(spec.encode()).digest()
        with self._lock:
            prior = self._receipts.get(key)
            if prior is None:
                if len(self._receipts) >= TOOL_CALL_LIMIT:
                    raise HarnessError("tool_limit_reached")
                result = Future()
                self._receipts[key] = (digest, result)
        if prior is not None:
            fingerprint, receipt = prior
            if fingerprint != digest:
                raise HarnessError("invalid_argument", details={"reason": "同一次工具调用不能更改参数"})
            return copy.deepcopy(receipt.result())
        try:
            reply = invoke()
            result.set_result(copy.deepcopy(reply))
            return reply
        except BaseException as error:
            result.set_exception(error)
            raise


class ToolBridge:
    def __init__(self, *, runtime=None, allow_rebind=False, on_ready=None):
        del allow_rebind, on_ready
        self.token = secrets.token_urlsafe(32)
        self.active = None
        self.active_turns = {}
        self._ephemeral_editors: OrderedDict[str, tuple[EditorTools, list[int | None]]] = OrderedDict()
        self._ephemeral_gates: OrderedDict[str, threading.Lock] = OrderedDict()
        self._ephemeral_promoted: OrderedDict[str, str] = OrderedDict()
        self._ephemeral_in_flight: Counter[str] = Counter()
        self.runtime = runtime
        self.lock = threading.Lock()

    @contextmanager
    def bind(self, editor, emit, cancel, session_id=None, *, turn_id=None):
        with editor.lock:
            workspace = editor.workspace
            composer = copy.deepcopy(editor.composer) if isinstance(editor.composer, dict) else None
            composer_client, writing_only = editor.composer_client, editor.writing_only
            composer_from_store = bool(getattr(editor, "composer_from_store", False))
            composer_key = editor.scope if isinstance(editor.scope, str) and editor.scope else session_id
        if (composer_key and not composer_key.startswith("once-") and workspace in ("image", "video")
                and composer and composer.get("revision") and not writing_only and not composer_from_store):
            snapshot = {**composer, "mode": workspace}
            stage_key = composer_stage_key(workspace)
            synced = sync_composer(
                editor.runtime.harness_store,
                stage_key,
                composer_client,
                snapshot["revision"],
                workspace,
                snapshot,
                bind=True,
            )
            if synced.get("patch"):
                raise HarnessError("revision_conflict", details={"reason": "创作台还有待接收的助手修改，请在页面同步后重试"})
        binding = _ToolTurn(turn_id, editor, emit, cancel)
        with self.lock:
            if session_id:
                if session_id in self.active_turns:
                    raise HarnessError("busy")
                self.active_turns[session_id] = binding
            else:
                self.active = binding
        try:
            yield
        finally:
            with self.lock:
                if session_id:
                    if self.active_turns.get(session_id) is binding:
                        self.active_turns.pop(session_id, None)
                elif self.active is binding:
                    self.active = None

    def forget_ephemeral(self, session_id: str) -> None:
        if not session_id:
            return
        with self.lock:
            self._ephemeral_editors.pop(session_id, None)
            self._ephemeral_promoted.pop(session_id, None)
            if self._ephemeral_in_flight.get(session_id, 0) <= 0:
                self._ephemeral_gates.pop(session_id, None)
        if self.runtime is not None and session_id not in STAGE_COMPOSER_KEYS:
            with self.runtime.harness_store.transaction() as db:
                db.execute("DELETE FROM agent_composers WHERE key = ?", (session_id,))

    def _evict_ephemeral_locked(self) -> None:
        for mapping in (self._ephemeral_editors, self._ephemeral_gates):
            if len(mapping) <= EPHEMERAL_CAP:
                continue
            for candidate in list(mapping):
                if len(mapping) <= EPHEMERAL_CAP:
                    break
                if self._ephemeral_in_flight.get(candidate, 0) > 0:
                    continue
                mapping.pop(candidate, None)
        while len(self._ephemeral_promoted) > EPHEMERAL_CAP:
            self._ephemeral_promoted.popitem(last=False)

    def _ephemeral_editor(self, session_id, session):
        """Resolve current ephemeral editor via unified ``resolve_session_editor``; caller holds per-session gate."""
        if self.runtime is None:
            return None, None, None
        from .copilot import resolve_session_editor

        promoted_run = cached_ed = None
        if isinstance(session_id, str) and session_id:
            with self.lock:
                promoted_run = self._ephemeral_promoted.get(session_id)
                cached_ed = (self._ephemeral_editors.get(session_id) or (None,))[0]
        if not promoted_run and cached_ed is not None:
            with cached_ed.lock:
                promoted_run = cached_ed.run_id
        ed, rev = resolve_session_editor(
            self.runtime,
            session,
            fallback_key=session_id or None,
            promoted_run_id=promoted_run,
        )
        if getattr(ed, "deleted_run_id", None):
            if session_id:
                with self.lock:
                    self._ephemeral_promoted.pop(session_id, None)
                    self._ephemeral_editors.pop(session_id, None)
            return ed, None, None
        if ed.run_id or ed.workspace in ("image", "video"):
            if session_id:
                with self.lock:
                    self._ephemeral_editors.pop(session_id, None)
            return ed, None, rev
        if isinstance(session_id, str) and session_id:
            with self.lock:
                if (cached := self._ephemeral_editors.get(session_id)) is not None:
                    self._ephemeral_editors.move_to_end(session_id)
                    return cached[0], cached[1], None
                entry = (ed, [None])
                self._ephemeral_editors[session_id] = entry
                self._evict_ephemeral_locked()
                return ed, entry[1], None
        return ed, None, None

    def _flush_editor_edits(
        self, editor: EditorTools, *, ephemeral: bool, snapshot_revision: str | None,
    ) -> tuple[bool, bool, str | None, str | None, list[str]]:
        runtime = self.runtime if self.runtime is not None else getattr(editor, "runtime", None)
        saved_run, outcome = editor.flush_saved_edits(
            runtime=runtime, ephemeral=ephemeral, raise_on_error=ephemeral,
            require_revision=ephemeral, snapshot_revision=snapshot_revision,
        )
        if saved_run is not None:
            rev = outcome.get("editor_revision") if isinstance(outcome, dict) else editor_revision(saved_run)
            stale_steps = [
                step["id"]
                for step in saved_run.get("workflow", {}).get("steps", ())
                if (saved_run.get("step_states", {}).get(step["id"]) or {}).get("stale")
            ]
            return True, False, None, rev, stale_steps
        if isinstance(outcome, dict) and outcome.get("editor_saved") is False:
            return False, bool(outcome.get("editor_conflict")), outcome.get("editor_error_code"), None, []
        return False, False, None, None, []

    def handle(self, path, body, *, cancel=None):
        if cancel is not None and cancel.is_set():
            raise HarnessError("turn_stopped")
        if not isinstance(body, dict):
            raise HarnessError("invalid_argument")
        if path not in ("/tool", "/context"):
            raise HarnessError("not_found")

        session_id = body.get("session_id") if isinstance(body.get("session_id"), str) else ""
        if session_id and self.runtime is not None:
            dsh = getattr(self.runtime, "dsh", None)
            wait_ready = getattr(dsh, "wait_host_turn_ready", None)
            if callable(wait_ready):
                wait_ready(session_id, cancel=cancel, timeout=20.0)
            if cancel is not None and cancel.is_set():
                raise HarnessError("turn_stopped")
        with self.lock:
            active = self.active_turns.get(session_id) if session_id else self.active
        # Identified calls may never fall back to an unrelated ephemeral editor.
        if "turn_id" in body and (not active or not body["turn_id"] or body["turn_id"] != active.turn_id):
            raise HarnessError("turn_stopped")
        if active and active.cancel.is_set():
            raise HarnessError("busy")

        def invoke():
            return self._dispatch(path, body, session_id, active, cancel)

        return active.execute(body, invoke) if active and path == "/tool" else invoke()

    def _dispatch(self, path, body, session_id, active, cancel):
        ephemeral = active is None
        ephemeral_gate = None
        tracked_ephemeral_key = ""
        if ephemeral:
            if self.runtime is None:
                raise HarnessError("busy")
            with self.lock:
                if session_id:
                    gate = self._ephemeral_gates.get(session_id)
                    if gate is None:
                        gate = threading.Lock()
                        self._ephemeral_gates[session_id] = gate
                    else:
                        self._ephemeral_gates.move_to_end(session_id)
                    self._ephemeral_in_flight[session_id] += 1
                    tracked_ephemeral_key = session_id
                    ephemeral_gate = gate

        try:
            with ephemeral_gate or nullcontext():
                ephemeral_epoch = None
                snapshot_revision = None
                session = None
                sessions_mgr = getattr(self.runtime, "harness_sessions", None) if self.runtime is not None else None
                is_deleting = getattr(sessions_mgr, "is_deleting", None)
                is_rebinding = getattr(sessions_mgr, "is_rebinding", None)
                is_run_deleting = getattr(sessions_mgr, "is_run_deleting", None)
                reserve_run = getattr(sessions_mgr, "reserve_run", None)

                def _session_run_id(sess: dict | None) -> str | None:
                    if not isinstance(sess, dict):
                        return None
                    tgt = sess.get("target")
                    if isinstance(tgt, dict) and tgt.get("kind") == "workflow_run" and isinstance(tgt.get("run_id"), str):
                        return tgt["run_id"]
                    rid = sess.get("run_id")
                    return rid if isinstance(rid, str) and rid else None

                if ephemeral:
                    if cancel is not None and cancel.is_set():
                        raise HarnessError("turn_stopped")
                    with self.lock:
                        if session_id and session_id in self.active_turns:
                            raise HarnessError("busy")
                    if (callable(is_deleting) and is_deleting(session_id)) or (
                        callable(is_rebinding) and is_rebinding(session_id)
                    ):
                        raise HarnessError("session_busy")
                    if session_id and self.runtime is not None:
                        session = (
                            self.runtime.harness_store.resolve_session_by_dsh_id(session_id)
                            or self.runtime.harness_store.get_session(session_id)
                        )
                    sess_rid = _session_run_id(session)
                    if session is not None and (
                        (callable(is_deleting) and is_deleting(session.get("key")))
                        or (callable(is_rebinding) and is_rebinding(session.get("key")))
                        or (sess_rid and callable(is_run_deleting) and is_run_deleting(sess_rid))
                    ):
                        raise HarnessError("session_busy")
                    editor, ephemeral_epoch, snapshot_revision = self._ephemeral_editor(session_id, session)
                    if editor is None:
                        raise HarnessError("busy")
                    emit = lambda _event: None  # noqa: E731
                else:
                    editor, emit = active.editor, active.emit

                eff_session_key = session["key"] if session else session_id
                missing_composer = bool(getattr(editor, "missing_composer", False))
                ephemeral_run_id = getattr(editor, "run_id", None) if ephemeral else None
                if ephemeral:
                    if (
                        (callable(is_deleting) and is_deleting(session_id, eff_session_key))
                        or (callable(is_rebinding) and is_rebinding(session_id, eff_session_key))
                        or (ephemeral_run_id and callable(is_run_deleting) and is_run_deleting(ephemeral_run_id))
                    ):
                        raise HarnessError("session_busy")
                    with editor.lock:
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
                meta = tool_meta(name)
                # Older peers have no tool identity. Generate one only for their
                # live start/result pair; never replace an actual host call id.
                call_id = body.get("call_id")
                if not isinstance(call_id, str) or not call_id.strip():
                    call_id = secrets.token_hex(8)
                emit(tool_event(name, args, call_id, None))
                ok, code, err_summary, res_summary, proposal_id, updates = False, "internal_error", "", "", None, {}
                needs_mut = tool_needs_mutation_lock(name, args)
                mut_ctx = getattr(editor, "_mutation_lock", None) if needs_mut else None
                try:
                    @contextmanager
                    def _ephemeral_run_guard():
                        if not (ephemeral and ephemeral_run_id and callable(reserve_run)):
                            yield
                            return
                        try:
                            with reserve_run(ephemeral_run_id):
                                yield
                        except HarnessError as exc:
                            if exc.code == "not_found":
                                raise HarnessError("session_busy") from exc
                            raise

                    with _ephemeral_run_guard(), (mut_ctx or nullcontext()):
                        if ephemeral:
                            cur_rid = getattr(editor, "run_id", None)
                            if (
                                (callable(is_deleting) and is_deleting(session_id, eff_session_key))
                                or (callable(is_rebinding) and is_rebinding(session_id, eff_session_key))
                                or (cur_rid and callable(is_run_deleting) and is_run_deleting(cur_rid))
                            ):
                                raise HarnessError("session_busy")
                            if ephemeral_run_id and self.runtime is not None and not self.runtime.workflows.get_run(ephemeral_run_id):
                                raise HarnessError("session_busy")
                        with editor.lock:
                            prev_updates = len(editor.run_updates)
                            prev_refresh_run, prev_refresh_run_seq = editor.refresh_run, getattr(editor, "_refresh_run_seq", 0)
                            prev_refresh_library, prev_refresh_library_seq = editor.refresh_library, getattr(editor, "_refresh_library_seq", 0)
                            prev_created_run_id = getattr(editor, "created_run_id", None)
                            prev_promoted_run_id = getattr(editor, "promoted_run_id", None)
                            prev_run_request = copy.deepcopy(editor.run_request)
                            prev_mask_editor = copy.deepcopy(editor.mask_editor)
                        if (
                            (ephemeral or missing_composer) and name == "studio_generation"
                            and isinstance(args, dict) and args.get("op") == "edit_composer"
                            and missing_composer
                        ):
                            raise invalid_argument(
                                "此会话尚未同步创作台草稿",
                                "composer",
                                hint="在图片或视频创作台打开此会话",
                                next_step="打开创作台同步草稿后重试 edit_composer",
                            )
                        value = editor.call(name, args, cancel=cancel)
                        if missing_composer and name == "studio_read_context":
                            value["hint"] = "在图片或视频创作台打开此会话以同步提示词"
                            if ephemeral and not session:
                                value["workspace"] = None
                        if ephemeral and tool_stages_composer(name, args) and isinstance(value, dict) and "composer_patch" in value:
                            patch_ws = value["composer_patch"].get("workspace")
                            stage_key = composer_stage_key(patch_ws)
                            try:
                                staged_rev = stage_composer(self.runtime.harness_store, stage_key, value["composer_patch"])
                            except HarnessError as exc:
                                if name == "studio_references" and exc.code == "revision_conflict":
                                    sync_keys = sorted((value["composer_patch"].get("changes") or {}).keys())
                                    field_label = ", ".join(sync_keys) or "has_image"
                                    if set(sync_keys) == {"has_last_image"}:
                                        hint = "无需重复修改参考槽；请重新读取 studio_read_context，若草稿未刷新可在 prepare/submit_video 的 spec 中显式传 has_last_image"
                                    else:
                                        hint = f"无需重复修改参考槽；请重新读取 studio_read_context，必要时用 studio_generation(op='edit_composer') 同步 {field_label}"
                                    raise HarnessError(
                                        "revision_conflict",
                                        details={
                                            **exc.details,
                                            "references_updated": True,
                                            "reason": f"参考槽已更新，但创作台草稿已变化，未能自动同步 {field_label}",
                                            "hint": hint,
                                            "next_step": "调用 studio_read_context({}) 刷新草稿版本",
                                        },
                                    ) from exc
                                raise
                            value["delivery"] = "pending_browser"
                            value["composer_patch_revision"] = staged_rev
                            events = getattr(self.runtime, "events", None)
                            if events is not None:
                                events.publish(
                                    "composer",
                                    {
                                        "session_key": stage_key,
                                        "workspace": patch_ws,
                                        "revision": staged_rev,
                                        "patch": {**value["composer_patch"], "revision": staged_rev},
                                    },
                                    key=stage_key,
                                )
                        flushed_saved, flushed_conflict, flushed_err, flushed_rev, invalidated_steps = (False, False, None, None, [])
                        if tool_flushes_workflow_edits(name, args):
                            flushed_saved, flushed_conflict, flushed_err, flushed_rev, invalidated_steps = self._flush_editor_edits(
                                editor, ephemeral=ephemeral, snapshot_revision=snapshot_revision
                            )
                        with editor.lock:
                            new_run_updates = copy.deepcopy(editor.run_updates[prev_updates:])
                            cur_refresh_run, cur_refresh_run_seq = editor.refresh_run, getattr(editor, "_refresh_run_seq", 0)
                            cur_refresh_library, cur_refresh_library_seq = editor.refresh_library, getattr(editor, "_refresh_library_seq", 0)
                            created_run_id = getattr(editor, "created_run_id", None)
                            promoted_run_id = getattr(editor, "promoted_run_id", None)
                            initial_run_id = getattr(editor, "initial_run_id", editor.run_id)
                            cur_run_request = copy.deepcopy(editor.run_request)
                            cur_mask_editor = copy.deepcopy(editor.mask_editor)
                            cur_revision = editor.revision
                        if ephemeral and session_id and promoted_run_id and promoted_run_id != prev_promoted_run_id:
                            with self.lock:
                                self._ephemeral_editors.pop(session_id, None)
                                self._ephemeral_promoted[session_id] = promoted_run_id
                                self._ephemeral_promoted.move_to_end(session_id)
                                self._evict_ephemeral_locked()
                        if name == "studio_edit_workflow" and isinstance(value, dict) and value.get("state") == "awaiting_editor":
                            if flushed_saved:
                                value = {
                                    **value,
                                    "state": "saved",
                                    "saved": True,
                                    "revision": flushed_rev or cur_revision,
                                    **({"invalidated_steps": invalidated_steps} if invalidated_steps else {}),
                                }
                            elif flushed_conflict:
                                value = {**value, "state": "conflict", "saved": False, "conflict": True, "error_code": flushed_err}
                            elif flushed_err:
                                value = {**value, "saved": False, "error_code": flushed_err}
                        if meta and meta.produces_proposal and isinstance(value, dict):
                            proposal_id = value.get("proposal_id")
                        if tool_produces_operation(name, args) and isinstance(value, dict) and "operation" in value:
                            updates["operations"] = [value["operation"]]
                        if tool_stages_composer(name, args) and isinstance(value, dict) and "composer_patch" in value:
                            updates["composer_patch"] = value["composer_patch"]
                        if new_run_updates:
                            updates["run_updated"] = new_run_updates
                        if flushed_saved or cur_refresh_run_seq > prev_refresh_run_seq or (cur_refresh_run and not prev_refresh_run):
                            updates["refresh_run"] = True
                        if flushed_saved or cur_refresh_library_seq > prev_refresh_library_seq or (cur_refresh_library and not prev_refresh_library):
                            updates["refresh_library"] = True
                        if created_run_id and created_run_id != prev_created_run_id:
                            updates["created_run_id"] = created_run_id
                            if created_run_id != initial_run_id:
                                updates["open_run_id"] = created_run_id
                        if promoted_run_id and promoted_run_id != prev_promoted_run_id:
                            updates["promoted_run_id"] = promoted_run_id
                        if ephemeral and isinstance(value, dict):
                            if cur_run_request is not None and cur_run_request != prev_run_request:
                                value.setdefault("run_request", cur_run_request)
                            if cur_mask_editor is not None and cur_mask_editor != prev_mask_editor:
                                value.setdefault("mask_editor", cur_mask_editor)
                            for key in ("run_updated", "refresh_run", "refresh_library", "created_run_id", "open_run_id", "promoted_run_id"):
                                if key in updates:
                                    value.setdefault(key, updates[key])
                        res_summary = _summarize_tool_result(value)
                        ok = True
                        return value
                except HarnessError as exc:
                    code = exc.code
                    err_summary = redact_secrets(str(exc.details.get("reason") or exc.message or ""))[:200]
                    raise
                except Exception as exc:
                    log.exception("Tool bridge call %s failed", name)
                    err_summary = redact_secrets(str(exc))[:200]
                    raise HarnessError("internal_error") from exc
                finally:
                    result = {**tool_event(name, args, call_id, ok), **updates}
                    if ok and res_summary:
                        result["summary"] = res_summary
                    if not ok:
                        result["code"] = code
                        if err_summary:
                            result["error"] = err_summary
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
