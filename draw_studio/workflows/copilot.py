"""Drive workflow & composer assistant turns via the persistent host assistant bridge."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import secrets
import shutil
import sqlite3
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..logs import redact_secrets
from . import harness_paths
from .agent_tools import EditorTools, editor_revision
from .chat_images import prune_images, save_images
from .composer_sessions import (
    composer_stage_key,
    read_composer,
    read_latest_stage_composer,
    stage_composer,
)
from .dsh_daemon import TURN_IDLE_SECONDS
from .engine import RUN_ID_RE
from .harness_errors import PERSISTED_ERROR_REASONS, HarnessError, host_disconnected_error
from .harness_store import derive_session_target, opt_nonneg_int
from .harness_telemetry import TurnTelemetry
from .workbench_prompt import build_context_note, legacy_workbench_skill

DRAFT_KEY = re.compile(r"wr_[a-f0-9]{32}")
COMPOSER_KEY = re.compile(r"cr_[a-f0-9]{32}")
AGENT_SESSION_KEY = re.compile(r"as_[a-f0-9]{32}")
RECENT_EXCHANGES_CAP = 60
INTERNAL_EXCHANGE_KEYS: frozenset[str] = frozenset({"dsh_created_at", "dsh_start_seq", "dsh_end_seq"})
DRAFT_TTL_SECONDS = 7 * 86400
_DRAFT_CONTEXT_CAP = 128
_PERSISTED_ERROR_REASONS = PERSISTED_ERROR_REASONS
log = logging.getLogger(__name__)


def public_exchange(row: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of an exchange row without internal DSH cursor provenance keys."""
    return {k: v for k, v in row.items() if k not in INTERNAL_EXCHANGE_KEYS}


def _is_valid_studio_key(key: str) -> bool:
    return bool(
        isinstance(key, str)
        and (
            RUN_ID_RE.fullmatch(key)
            or DRAFT_KEY.fullmatch(key)
            or COMPOSER_KEY.fullmatch(key)
            or AGENT_SESSION_KEY.fullmatch(key)
        )
    )


def _error_event(exc: HarnessError) -> dict:
    return exc.event()


def _publish_sse(runtime, topic: str, payload: dict[str, Any], *, key: str | None = None) -> None:
    events = getattr(runtime, "events", None)
    if events is None:
        return
    try:
        events.publish(topic, payload, key=key)
    except Exception:
        log.debug("Failed to publish SSE %s event", topic, exc_info=True)


def hydrate_agent_session(runtime, row: dict, *, run_names: dict[str, str | None] | None = None) -> dict:
    key = row["key"]
    workflow_name: str | None = None
    target = row.get("target")
    lookup_id: str | None = None
    if isinstance(target, dict) and target.get("kind") == "workflow_run" and isinstance(target.get("run_id"), str):
        lookup_id = target["run_id"]
    elif isinstance(row.get("run_id"), str) and row["run_id"]:
        lookup_id = row["run_id"]
    if lookup_id:
        if run_names is not None and lookup_id in run_names:
            workflow_name = run_names[lookup_id]
        else:
            try:
                workflows = getattr(runtime, "workflows", None)
                run = workflows.get_run(lookup_id) if workflows is not None else None
            except Exception:
                run = None
            wf = run.get("workflow") if isinstance(run, dict) else None
            workflow_name = str(wf.get("name") or "").strip() or None if isinstance(wf, dict) else None
            if run_names is not None:
                run_names[lookup_id] = workflow_name
    active_ops = 0
    ops_svc = getattr(runtime, "operations", None)
    if ops_svc is not None:
        try:
            ops = ops_svc.list(key, 20)
            active_ops = sum(1 for op in ops if op.get("state") in {"awaiting_approval", "queued", "running"})
        except (sqlite3.Error, OSError, HarnessError):
            log.debug("Failed to count active operations for session %s", key, exc_info=True)
    sessions = getattr(runtime, "harness_sessions", None)
    return {
        **row,
        "workflow_name": workflow_name,
        "running": sessions.is_turn_active(key) if sessions is not None else False,
        "active_operations": active_ops,
    }


def _publish_session_updated(
    runtime,
    conversation_key: str | None,
    row: dict | None = None,
    *,
    run_names: dict[str, str | None] | None = None,
) -> None:
    if not conversation_key:
        return
    store = getattr(runtime, "harness_store", None)
    target = row if isinstance(row, dict) else (store.get_session(conversation_key) if store is not None else None)
    if target is None:
        return
    hydrated = hydrate_agent_session(runtime, target, run_names=run_names)
    _publish_sse(
        runtime,
        "exchange",
        {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated},
        key=hydrated["key"],
    )


def _editor_run_names_hint(editor: EditorTools) -> dict[str, str | None] | None:
    with editor.lock:
        rid = editor.run_id or getattr(editor, "promoted_run_id", None)
        wf = editor.editor.get("workflow") if isinstance(editor.editor, dict) else None
        wf_name = str(wf.get("name") or "").strip() or None if isinstance(wf, dict) else None
    return {rid: wf_name} if rid else None


@dataclass(slots=True)
class TurnLease:
    """Identity-checked lease for an active assistant or prompt turn."""

    key: str
    scope: str
    generation: int
    turn_id: str
    cancel: threading.Event
    done_event: threading.Event = field(default_factory=threading.Event)
    settled_event: threading.Event = field(default_factory=threading.Event)
    has_worker: bool = False
    thread: threading.Thread | None = None
    scope_deleted_generation: int = 0
    target_run_id: str | None = None
    run_deleted_generation: int = 0


def _row_target_signature(row: dict[str, Any]) -> tuple[str, str | None] | None:
    tgt = row.get("target")
    if isinstance(tgt, dict) and isinstance(tgt.get("kind"), str):
        return (tgt["kind"], tgt.get("run_id") or tgt.get("draft_id"))
    return None


def _strip_superseded_editor_snapshots(rows: list[dict]) -> list[dict]:
    """Strip superseded ``row['editor']`` snapshots while keeping unresolved failure/conflict snapshots."""
    seen_any_for_target: set[tuple[str, str | None]] = set()
    seen_clean_for_target: set[tuple[str, str | None]] = set()
    seen_any_global = False
    seen_clean_global = False
    out_rev: list[dict] = []
    for row in reversed(rows):
        sig = _row_target_signature(row)
        has_editor = isinstance(row.get("editor"), dict)
        is_unresolved = row.get("editor_saved") is False or row.get("editor_conflict") is True
        is_clean_superseder = row.get("editor_saved") is True or bool(row.get("created_run_id"))
        is_any_superseder = has_editor or is_clean_superseder
        if has_editor:
            if is_unresolved:
                should_strip = (sig in seen_clean_for_target) if sig is not None else seen_clean_global
            else:
                should_strip = (sig in seen_any_for_target) if sig is not None else seen_any_global
            if should_strip:
                row = {k: v for k, v in row.items() if k != "editor"}
        out_rev.append(row)
        if is_any_superseder:
            seen_any_global = True
            if sig is not None:
                seen_any_for_target.add(sig)
        if is_clean_superseder:
            seen_clean_global = True
            if sig is not None:
                seen_clean_for_target.add(sig)
    out_rev.reverse()
    return out_rev


def _load_recent_exchanges_strict(root, key) -> list[dict]:
    """Strictly load existing recent.json for read-modify-write.

    Returns ``[]`` only when ``recent.json`` genuinely does not exist. Raises
    ``OSError`` or ``ValueError`` (including ``UnicodeDecodeError`` and
    ``json.JSONDecodeError``) when an existing file is unreadable or corrupt.
    """
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("expected a list of exchanges")
    valid: list[dict] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("state") not in {"done", "error", "stopped"}
            or not all(isinstance(row.get(k), str) for k in ("id", "user", "answer"))
            or not isinstance(row.get("tools"), list)
        ):
            raise ValueError("invalid exchange entry in recent.json")
        valid.append({**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]})
    return valid[-RECENT_EXCHANGES_CAP:]


def recent_exchanges(root, key):
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a list of exchanges")
        return [{**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]}
                for row in rows[-RECENT_EXCHANGES_CAP:] if isinstance(row, dict) and row.get("state") in {"done", "error", "stopped"}
                and all(isinstance(row.get(k), str) for k in ("id", "user", "answer"))
                and isinstance(row.get("tools"), list)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("Could not read workflow conversation history")
        return []


def _write_recent_exchanges(root, key: str, rows: list[dict]) -> list[dict]:
    """Single canonical writer for ``recent.json`` (caller must hold ``finalization_gate(key)``)."""
    trimmed = _strip_superseded_editor_snapshots(rows[-RECENT_EXCHANGES_CAP:])
    directory = harness_paths.private_dir(harness_paths.profile_home(root) / "conversations") / key
    harness_paths.private_dir(directory)
    harness_paths.write_private(
        directory / "recent.json",
        json.dumps(trimmed, ensure_ascii=False),
    )
    prune_images(root, key, trimmed, history_loaded=True)
    return trimmed


def _remember(root, key, exchange):
    existing = _load_recent_exchanges_strict(root, key)
    rows = [*existing[-(RECENT_EXCHANGES_CAP - 1):], exchange]
    _write_recent_exchanges(root, key, rows)


def _history(rows):
    return [msg for row in rows if row["state"] == "done" and not row.get("background")
            for msg in ({"role": "user", "text": row["user"][:3000]},
                        {"role": "assistant", "text": row["answer"][:3000]}) if msg["text"].strip()][-12:]


def _direct_history(rows):
    # Preserve compatibility for older sessions that contained legacy direct turns before upgrade.
    rows = [row for row in rows if not row.get("background")]
    start = len(rows)
    while start and (rows[start - 1].get("direct") or rows[start - 1]["state"] != "done"):
        start -= 1
    return _history(rows[start:])


def _prior_workspace(rows: list[dict]) -> str | None:
    for row in reversed(rows):
        if row.get("background"):
            continue
        ws = row.get("workspace")
        if ws in ("workflow", "image", "video"):
            return ws
    return None


def _prior_run_id(rows: list[dict]) -> str | None:
    for row in reversed(rows):
        if row.get("background"):
            continue
        tgt = row.get("target")
        if isinstance(tgt, dict) and tgt.get("kind") == "workflow_run" and isinstance(tgt.get("run_id"), str):
            return tgt["run_id"]
        if isinstance(row.get("created_run_id"), str) and row["created_run_id"]:
            return row["created_run_id"]
        ws = row.get("workspace")
        if ws in ("image", "video"):
            return None
    return None


def _has_interactive_exchanges(root, key: str) -> bool:
    return any(not row.get("background") and "instructions" not in row for row in recent_exchanges(root, key))


def _workbench_skill(workflow: bool) -> str:
    return legacy_workbench_skill(workflow)


def _context_note(
    editor,
    *,
    prior_workspace: str | None = None,
    prior_run_id: str | None = None,
    dynamic_system_prompt: bool = True,
) -> str:
    return build_context_note(
        editor,
        prior_workspace=prior_workspace,
        prior_run_id=prior_run_id,
        dynamic_system_prompt=dynamic_system_prompt,
    )


def resolve_session_editor(
    runtime,
    session: dict | None,
    *,
    fallback_key: str | None = None,
    promoted_run_id: str | None = None,
) -> tuple[EditorTools, str | None]:
    """Build a fresh ``EditorTools`` for a session (shared by ``run_projected_host_turn`` and ``ToolBridge._ephemeral_editor``).

    Returns ``(editor, snapshot_revision)``. If a session's bound ``workflow_run``
    was deleted, degrades gracefully to target ``none`` with ``editor.deleted_run_id``
    instead of bricking tools or dropping Desktop turns.
    """
    store = getattr(runtime, "harness_store", None)
    workflows = getattr(runtime, "workflows", None)
    eff_key = session["key"] if isinstance(session, dict) and session.get("key") else fallback_key
    blank_wf = {
        "workflow": {"name": "工作流", "description": "", "default_topic": "", "variables": {}, "steps": []},
        "topic": "",
    }

    target_kind = "none"
    target_id: str | None = None
    prefetched_run: dict | None = None
    if isinstance(session, dict):
        tgt = session.get("target")
        if isinstance(tgt, dict) and isinstance(tgt.get("kind"), str):
            target_kind = tgt["kind"]
            target_id = tgt.get("run_id") or tgt.get("draft_id")
        else:
            target_kind, target_id = derive_session_target(
                session.get("workspace"),
                session.get("run_id"),
                session.get("scope"),
                background=bool(session.get("background")),
            )
    elif isinstance(fallback_key, str) and fallback_key:
        if RUN_ID_RE.fullmatch(fallback_key):
            prefetched_run = workflows.get_run(fallback_key) if workflows is not None else None
            if prefetched_run is not None:
                target_kind, target_id = "workflow_run", fallback_key
            elif promoted_run_id and RUN_ID_RE.fullmatch(promoted_run_id):
                target_kind, target_id = "workflow_run", promoted_run_id
            elif DRAFT_KEY.fullmatch(fallback_key):
                target_kind, target_id = "workflow_draft", fallback_key
            else:
                target_kind, target_id = "none", None
        elif COMPOSER_KEY.fullmatch(fallback_key):
            latest = read_latest_stage_composer(store) if store is not None else None
            target_kind = latest[0] if latest else "image"
            target_id = None
        elif promoted_run_id and RUN_ID_RE.fullmatch(promoted_run_id):
            target_kind, target_id = "workflow_run", promoted_run_id
        else:
            target_kind, target_id = "none", None
    elif promoted_run_id and RUN_ID_RE.fullmatch(promoted_run_id):
        target_kind, target_id = "workflow_run", promoted_run_id

    if target_kind in ("image", "video"):
        comp_snap = read_composer(store, composer_stage_key(target_kind)) if store is not None else None
        editor = EditorTools(
            runtime,
            blank_wf,
            run_id=None,
            scope=eff_key,
            revision=None,
            workspace=target_kind,
            composer=comp_snap if isinstance(comp_snap, dict) else None,
        )
        editor.target_kind = target_kind
        editor.target_id = None
        if isinstance(comp_snap, dict):
            editor.composer_from_store = True  # type: ignore[attr-defined]
        else:
            editor.missing_composer = True  # type: ignore[attr-defined]
        return editor, None

    if target_kind == "workflow_run":
        candidate_rid = target_id or promoted_run_id
        if prefetched_run is not None and prefetched_run.get("id") == candidate_rid:
            saved_run = prefetched_run
        else:
            saved_run = (
                workflows.get_run(candidate_rid)
                if (workflows is not None and candidate_rid and RUN_ID_RE.fullmatch(candidate_rid))
                else None
            )
        if (
            saved_run is None
            and workflows is not None
            and promoted_run_id
            and promoted_run_id != candidate_rid
            and RUN_ID_RE.fullmatch(promoted_run_id)
        ):
            saved_run = workflows.get_run(promoted_run_id)
        if saved_run is not None:
            rev = editor_revision(saved_run)
            snap = {"workflow": copy.deepcopy(saved_run["workflow"]), "topic": saved_run.get("topic", "")}
            editor = EditorTools(
                runtime,
                snap,
                run_id=saved_run["id"],
                scope=eff_key,
                revision=rev,
                workspace="workflow",
            )
            editor.target_kind = "workflow_run"
            editor.target_id = saved_run["id"]
            return editor, rev
        # Bound workflow_run was deleted: degrade cleanly to target `none` with deleted_run_id hint.
        editor = EditorTools(
            runtime,
            blank_wf,
            run_id=None,
            scope=eff_key,
            revision=None,
            workspace="workflow",
        )
        editor.target_kind = "none"
        editor.target_id = None
        editor.deleted_run_id = candidate_rid
        return editor, None

    if target_kind == "workflow_draft":
        check_rid = promoted_run_id or target_id
        saved_run = (
            workflows.get_run(check_rid)
            if (workflows is not None and check_rid and RUN_ID_RE.fullmatch(check_rid))
            else None
        )
        if saved_run is not None:
            rev = editor_revision(saved_run)
            snap = {"workflow": copy.deepcopy(saved_run["workflow"]), "topic": saved_run.get("topic", "")}
            editor = EditorTools(
                runtime,
                snap,
                run_id=saved_run["id"],
                scope=eff_key,
                revision=rev,
                workspace="workflow",
            )
            editor.target_kind = "workflow_run"
            editor.target_id = saved_run["id"]
            return editor, rev
        sessions_mgr = getattr(runtime, "harness_sessions", None)
        draft_ctx = (
            sessions_mgr.get_draft_context(eff_key, runtime.root)
            if (sessions_mgr is not None and eff_key)
            else None
        )
        if draft_ctx is not None:
            snap = draft_ctx["snapshot"]
            selected_step = draft_ctx.get("selected_step") or ""
            selected_shot = draft_ctx.get("selected_shot")
        else:
            snap = blank_wf
            selected_step = ""
            selected_shot = None
        editor = EditorTools(
            runtime,
            snap,
            selected=selected_step,
            run_id=None,
            scope=eff_key,
            revision=None,
            workspace="workflow",
            selected_shot=selected_shot,
        )
        editor.target_kind = "workflow_draft"
        editor.target_id = target_id
        return editor, None

    # target_kind == "none"
    editor = EditorTools(
        runtime,
        blank_wf,
        run_id=None,
        scope=eff_key,
        revision=None,
        workspace="workflow",
    )
    editor.target_kind = "none"
    editor.target_id = None
    return editor, None


class HarnessSessions:
    """Coordinate TurnLeases, pending questions, deletion reservations, run deletion guards, and finalization gates."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active_turns: dict[str, TurnLease] = {}
        self._last_turn_settled: dict[str, threading.Event] = {}
        self._draft_contexts: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.prompt_exchanges: dict[str, dict] = {}
        self.pending_questions: dict[str, dict] = {}
        self.shot_rewrites: Counter[str] = Counter()
        self.shot_rewrite_runs: Counter[str] = Counter()
        self._generations: dict[str, int] = {}
        self._deleted_generations: dict[str, int] = {}
        self._deleting: Counter[str] = Counter()
        self._rebinding: Counter[str] = Counter()
        self._scope_reservations: Counter[str] = Counter()
        self._deleting_runs: Counter[str] = Counter()
        self._deleted_run_generations: dict[str, int] = {}
        self._run_reservations: Counter[str] = Counter()
        self._closing: bool = False
        self._fin_locks_guard = threading.Lock()
        self._fin_locks: dict[str, list] = {}

    def set_draft_context(
        self,
        key: str,
        snapshot: dict[str, Any],
        *,
        selected_step: str = "",
        selected_shot: str | None = None,
    ) -> None:
        if not key or not isinstance(snapshot, dict) or not isinstance(snapshot.get("workflow"), dict):
            return
        entry = {
            "snapshot": copy.deepcopy(snapshot),
            "selected_step": str(selected_step or ""),
            "selected_shot": selected_shot,
        }
        with self.lock:
            self._draft_contexts[key] = entry
            self._draft_contexts.move_to_end(key)
            while len(self._draft_contexts) > _DRAFT_CONTEXT_CAP:
                self._draft_contexts.popitem(last=False)

    def get_draft_context(self, key: str, root: Path | None = None) -> dict[str, Any] | None:
        if not key:
            return None
        with self.lock:
            cached = self._draft_contexts.get(key)
            if cached is not None:
                self._draft_contexts.move_to_end(key)
                return copy.deepcopy(cached)
        if root is not None:
            for row in reversed(recent_exchanges(root, key)):
                ed = row.get("editor")
                if isinstance(ed, dict) and isinstance(ed.get("workflow"), dict):
                    return {
                        "snapshot": copy.deepcopy(ed),
                        "selected_step": "",
                        "selected_shot": None,
                    }
        return None

    def clear_draft_context(self, key: str) -> None:
        if not key:
            return
        with self.lock:
            self._draft_contexts.pop(key, None)

    def is_deleting(self, *keys: str | None) -> bool:
        with self.lock:
            return any(self._deleting.get(k, 0) > 0 for k in keys if isinstance(k, str) and k)

    def is_rebinding(self, *keys: str | None) -> bool:
        with self.lock:
            return any(self._rebinding.get(k, 0) > 0 for k in keys if isinstance(k, str) and k)

    def is_run_deleting(self, run_id: str | None) -> bool:
        if not isinstance(run_id, str) or not run_id:
            return False
        with self.lock:
            return self._deleting_runs.get(run_id, 0) > 0

    def is_run_busy(self, run_id: str | None) -> bool:
        if not isinstance(run_id, str) or not run_id:
            return False
        with self.lock:
            return (
                self.shot_rewrite_runs.get(run_id, 0) > 0
                or self._run_reservations.get(run_id, 0) > 0
                or any(lease.target_run_id == run_id for lease in self.active_turns.values())
            )

    def is_deleted_key(self, key: str) -> bool:
        if not key:
            return False
        with self.lock:
            if self._deleting.get(key, 0) > 0:
                return True
            deleted_gen = self._deleted_generations.get(key, 0)
            return deleted_gen > 0 and deleted_gen >= self._generations.get(key, 0)

    def wait_for_turn_slot(
        self,
        key: str,
        *,
        cancel: threading.Event | None = None,
        timeout: float = 20.0,
    ) -> None:
        """Wait outside `self.lock` for any active or settling turn on `key` to complete handoff."""
        if not key:
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if cancel is not None and cancel.is_set():
                raise HarnessError("turn_stopped")
            with self.lock:
                if self._closing:
                    raise HarnessError("busy", message="服务正在关闭，请稍后再试")
                if self._deleting.get(key, 0) > 0 or self._rebinding.get(key, 0) > 0:
                    raise HarnessError("session_busy")
                existing = self.active_turns.get(key)
                settling = self._last_turn_settled.get(key)
            wait_ev = (
                existing.done_event
                if existing is not None
                else (settling if settling is not None and not settling.is_set() else None)
            )
            if wait_ev is None:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            wait_ev.wait(timeout=min(0.05, remaining))

    @contextmanager
    def finalization_gate(self, key: str):
        """Per-key re-entrant gate serializing worker final persistence against deletion/forget."""
        with self._fin_locks_guard:
            entry = self._fin_locks.get(key)
            if entry is None:
                entry = [threading.RLock(), 0]
                self._fin_locks[key] = entry
            entry[1] += 1
            gate = entry[0]
        gate.acquire()
        try:
            yield
        finally:
            gate.release()
            with self._fin_locks_guard:
                entry[1] -= 1
                if entry[1] <= 0 and self._fin_locks.get(key) is entry:
                    self._fin_locks.pop(key, None)

    @contextmanager
    def reserve_scope(self, *keys: str | None):
        """Reserve session keys against concurrent deletion or rebinding while selecting or creating a session."""
        reserved = sorted({k for k in keys if isinstance(k, str) and k})
        if not reserved:
            yield
            return
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if any(self._deleting.get(k, 0) > 0 or self._rebinding.get(k, 0) > 0 for k in reserved):
                raise HarnessError("session_busy")
            for k in reserved:
                self._scope_reservations[k] += 1
        try:
            yield
        finally:
            with self.lock:
                for k in reserved:
                    self._scope_reservations[k] -= 1
                    if self._scope_reservations[k] <= 0:
                        self._scope_reservations.pop(k, None)

    @contextmanager
    def rebind_guard(self, key: str):
        """Atomically serialize ``PATCH /sessions/{key}/target`` against turns, rewrites, deletion, and non-rebind syncs.

        Acquires isolated ``self.lock`` only briefly on enter/exit (never held across ``yield``).
        """
        if not isinstance(key, str) or not key:
            raise HarnessError("invalid_argument")
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if (
                key in self.active_turns
                or key in self.shot_rewrites
                or self._scope_reservations.get(key, 0) > 0
                or self._deleting.get(key, 0) > 0
                or self._rebinding.get(key, 0) > 0
            ):
                raise HarnessError("session_busy")
            self._rebinding[key] += 1
        try:
            yield
        finally:
            with self.lock:
                self._rebinding[key] -= 1
                if self._rebinding[key] <= 0:
                    self._rebinding.pop(key, None)

    @contextmanager
    def reserve_run(self, run_id: str | None):
        """Reserve a workflow run against concurrent deletion while validating a turn or rewrite."""
        if not isinstance(run_id, str) or not run_id:
            yield
            return
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if self._deleting_runs.get(run_id, 0) > 0:
                raise HarnessError("not_found")
            self._run_reservations[run_id] += 1
        try:
            yield
        finally:
            with self.lock:
                self._run_reservations[run_id] -= 1
                if self._run_reservations[run_id] <= 0:
                    self._run_reservations.pop(run_id, None)

    def register_turn(
        self,
        key: str,
        turn_id: str | None,
        cancel: threading.Event,
        exchange=None,
        *,
        scope: str | None = None,
        target_run_id: str | None = None,
        has_worker: bool = False,
    ) -> TurnLease:
        eff_scope = scope or key
        eff_run_id = target_run_id if isinstance(target_run_id, str) and target_run_id else None
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if self._deleting.get(key, 0) > 0 or self._rebinding.get(key, 0) > 0:
                raise HarnessError("session_busy")
            if eff_run_id and self._deleting_runs.get(eff_run_id, 0) > 0:
                raise HarnessError("not_found")
            if key in self.active_turns:
                raise HarnessError("busy")
            next_gen = max(self._generations.get(key, 0), self._deleted_generations.get(key, 0)) + 1
            self._generations[key] = next_gen
            lease = TurnLease(
                key=key,
                scope=eff_scope,
                generation=next_gen,
                turn_id=turn_id or "",
                cancel=cancel,
                has_worker=has_worker,
                scope_deleted_generation=self._deleted_generations.get(eff_scope, 0),
                target_run_id=eff_run_id,
                run_deleted_generation=self._deleted_run_generations.get(eff_run_id, 0) if eff_run_id else 0,
            )
            self.active_turns[key] = lease
            self._last_turn_settled[key] = lease.settled_event
            if exchange is not None:
                self.prompt_exchanges[key] = exchange
            return lease

    @contextmanager
    def track_shot_rewrite(
        self,
        key: str,
        *,
        scope: str | None = None,
        target_run_id: str | None = None,
    ):
        eff_run_id = target_run_id or (scope if isinstance(scope, str) and RUN_ID_RE.fullmatch(scope) else None)
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if self._deleting.get(key, 0) > 0 or self._rebinding.get(key, 0) > 0:
                raise HarnessError("session_busy")
            if eff_run_id and self._deleting_runs.get(eff_run_id, 0) > 0:
                raise HarnessError("not_found")
            self.shot_rewrites[key] += 1
            if eff_run_id:
                self.shot_rewrite_runs[eff_run_id] += 1
        try:
            yield
        finally:
            with self.lock:
                self.shot_rewrites[key] -= 1
                if self.shot_rewrites[key] <= 0:
                    self.shot_rewrites.pop(key, None)
                if eff_run_id:
                    self.shot_rewrite_runs[eff_run_id] -= 1
                    if self.shot_rewrite_runs[eff_run_id] <= 0:
                        self.shot_rewrite_runs.pop(eff_run_id, None)

    def timeline_activity(self, key: str):
        with self.lock:
            return self.prompt_exchanges.get(key), key in self.active_turns or key in self.shot_rewrites

    def pending_question(self, key: str) -> dict | None:
        with self.lock:
            q = self.pending_questions.get(key)
            return copy.deepcopy(q) if isinstance(q, dict) else None

    def set_pending_question(self, key: str, question: dict, *, lease: TurnLease | None = None) -> None:
        with self.lock:
            if lease is not None and self.active_turns.get(key) is not lease:
                return
            self.pending_questions[key] = copy.deepcopy(question)

    def clear_pending_question(self, key: str, request_id: str | None = None) -> None:
        with self.lock:
            existing = self.pending_questions.get(key)
            if existing is None:
                return
            if request_id is None or existing.get("request_id") == request_id:
                self.pending_questions.pop(key, None)

    def publish_exchange(self, key: str, exchange: dict, *, lease: TurnLease | None = None):
        with self.lock:
            if lease is not None and self.active_turns.get(key) is not lease:
                return
            self.prompt_exchanges[key] = exchange

    def _can_persist_locked(self, lease: TurnLease) -> bool:
        if self._deleting.get(lease.key, 0) > 0:
            return False
        if lease.generation <= self._deleted_generations.get(lease.key, 0):
            return False
        if lease.target_run_id:
            if self._deleting_runs.get(lease.target_run_id, 0) > 0:
                return False
            if self._deleted_run_generations.get(lease.target_run_id, 0) > lease.run_deleted_generation:
                return False
        return True

    def bind_lease_target_run(self, lease: TurnLease, run_id: str) -> bool:
        """Atomically attach a promoted ``run_id`` to an active ``TurnLease`` (isolated lock only)."""
        if not isinstance(run_id, str) or not run_id:
            return False
        with self.lock:
            if self.active_turns.get(lease.key) is not lease or not self._can_persist_locked(lease):
                return False
            if lease.target_run_id == run_id:
                return True
            if self._deleting_runs.get(run_id, 0) > 0:
                return False
            lease.target_run_id = run_id
            lease.run_deleted_generation = self._deleted_run_generations.get(run_id, 0)
            return True

    def clear_lease_target_run(self, lease: TurnLease) -> None:
        """Atomically detach ``target_run_id`` from an active ``TurnLease`` when its run was already deleted."""
        with self.lock:
            if self.active_turns.get(lease.key) is lease:
                lease.target_run_id = None
                lease.run_deleted_generation = 0

    def bind_active_lease_target_run(self, key: str, run_id: str) -> bool:
        """If ``key`` currently holds an active ``TurnLease``, atomically update its ``target_run_id``."""
        if not isinstance(key, str) or not key or not isinstance(run_id, str) or not run_id:
            return False
        with self.lock:
            lease = self.active_turns.get(key)
            if lease is None or not self._can_persist_locked(lease):
                return False
            if lease.target_run_id == run_id:
                return True
            if self._deleting_runs.get(run_id, 0) > 0:
                return False
            lease.target_run_id = run_id
            lease.run_deleted_generation = self._deleted_run_generations.get(run_id, 0)
            return True

    def can_persist(self, lease: TurnLease) -> bool:
        """Return True iff the lease's session/target run has not been deleted since this lease was registered."""
        with self.lock:
            return self._can_persist_locked(lease)

    def settle_turn(self, lease: TurnLease) -> None:
        lease.settled_event.set()
        with self.lock:
            if self._last_turn_settled.get(lease.key) is lease.settled_event:
                self._last_turn_settled.pop(lease.key, None)

    def clear_turn(self, key_or_lease: str | TurnLease, *, defer_settle: bool = False):
        lease_to_signal: TurnLease | None = None
        with self.lock:
            if isinstance(key_or_lease, TurnLease):
                lease = key_or_lease
                if self.active_turns.get(lease.key) is lease:
                    self.active_turns.pop(lease.key, None)
                    self.prompt_exchanges.pop(lease.key, None)
                    self.pending_questions.pop(lease.key, None)
                lease_to_signal = lease
            else:
                lease_to_signal = self.active_turns.pop(key_or_lease, None)
                self.prompt_exchanges.pop(key_or_lease, None)
                self.pending_questions.pop(key_or_lease, None)
        if lease_to_signal is not None:
            lease_to_signal.done_event.set()
            if not defer_settle:
                self.settle_turn(lease_to_signal)

    def interrupt(self, key: str, turn_id: str) -> bool:
        with self.lock:
            lease = self.active_turns.get(key)
            if not lease or lease.turn_id != turn_id:
                return False
            lease.cancel.set()
        return True

    def is_turn_active(self, key: str) -> bool:
        with self.lock:
            return key in self.active_turns or key in self.shot_rewrites

    def active_keys(self) -> set[str]:
        with self.lock:
            return (
                self.active_turns.keys()
                | self.shot_rewrites.keys()
                | self._scope_reservations.keys()
                | self._rebinding.keys()
                | self._run_reservations.keys()
                | self.shot_rewrite_runs.keys()
                | {lease.target_run_id for lease in self.active_turns.values() if lease.target_run_id}
            )

    @contextmanager
    def run_deletion_guard(self, run_id: str):
        """Atomically guard deletion of ``run_id`` against active or concurrent turns/rewrites.

        Acquires isolated ``self.lock`` only briefly on enter/exit (never held across ``yield``).
        """
        if not isinstance(run_id, str) or not run_id:
            raise HarnessError("invalid_argument")
        with self.lock:
            if (
                self._deleting_runs.get(run_id, 0) > 0
                or self._run_reservations.get(run_id, 0) > 0
                or self.shot_rewrite_runs.get(run_id, 0) > 0
                or any(lease.target_run_id == run_id for lease in self.active_turns.values())
            ):
                raise HarnessError("session_busy")
            self._deleting_runs[run_id] += 1
        committed = False
        try:
            yield
            committed = True
        finally:
            with self.lock:
                if committed:
                    self._deleted_run_generations[run_id] = self._deleted_run_generations.get(run_id, 0) + 1
                self._deleting_runs[run_id] -= 1
                if self._deleting_runs[run_id] <= 0:
                    self._deleting_runs.pop(run_id, None)

    @contextmanager
    def deletion_guard(self, keys: Iterable[str]):
        """Atomically reserve session keys against new turns, rejecting active turns with 409 session_busy."""
        key_set = sorted({k for k in keys if k})
        key_lookup = set(key_set)
        with self.lock:
            if any(
                k in self.active_turns
                or k in self.shot_rewrites
                or self._scope_reservations.get(k, 0) > 0
                or self._deleting.get(k, 0) > 0
                or self._rebinding.get(k, 0) > 0
                for k in key_lookup
            ):
                raise HarnessError("session_busy")
            for k in key_set:
                self._deleting[k] += 1
        committed = False
        try:
            with ExitStack() as stack:
                for k in key_set:
                    stack.enter_context(self.finalization_gate(k))
                yield
                committed = True
        finally:
            with self.lock:
                for k in key_set:
                    if committed:
                        self._draft_contexts.pop(k, None)
                        self._deleted_generations[k] = max(
                            self._deleted_generations.get(k, 0),
                            self._generations.get(k, 0),
                        ) + 1
                    self._deleting[k] -= 1
                    if self._deleting[k] <= 0:
                        self._deleting.pop(k, None)

    def forget(self, root, key, *, expired=None, saved=None, on_forget=None, wait_timeout: float = 5.0):
        folder = harness_paths.profile_home(root) / "conversations" / key
        if expired is not None:
            with self.lock:
                if (
                    key in self.active_turns
                    or key in self.shot_rewrites
                    or self._scope_reservations.get(key, 0) > 0
                    or self._deleting.get(key, 0) > 0
                    or self._rebinding.get(key, 0) > 0
                ):
                    return
            try:
                last_active = max([folder.stat().st_mtime, *(p.stat().st_mtime for p in folder.iterdir())])
            except FileNotFoundError:
                return
            if last_active >= expired or (saved is not None and saved(key)):
                return
            with self.finalization_gate(key):
                with self.lock:
                    if (
                        key in self.active_turns
                        or key in self.shot_rewrites
                        or self._scope_reservations.get(key, 0) > 0
                        or self._deleting.get(key, 0) > 0
                        or self._rebinding.get(key, 0) > 0
                    ):
                        return
                    self._draft_contexts.pop(key, None)
                    self._deleted_generations[key] = max(
                        self._deleted_generations.get(key, 0),
                        self._generations.get(key, 0),
                    ) + 1
                if folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
            if on_forget is not None:
                on_forget(key)
            return

        # Forced forget: signal any active turn, bump deleted generation, wait outside locks, then clean up.
        lease: TurnLease | None = None
        with self.lock:
            self._deleting[key] += 1
            self._draft_contexts.pop(key, None)
            lease = self.active_turns.get(key)
            if lease is not None:
                lease.cancel.set()
                self._deleted_generations[key] = max(self._deleted_generations.get(key, 0), lease.generation) + 1
            else:
                self._deleted_generations[key] = max(
                    self._deleted_generations.get(key, 0),
                    self._generations.get(key, 0),
                ) + 1
        try:
            if lease is not None and lease.has_worker:
                lease.done_event.wait(timeout=max(0.0, float(wait_timeout)))
            with self.finalization_gate(key):
                if folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
        finally:
            with self.lock:
                self._deleting[key] -= 1
                if self._deleting[key] <= 0:
                    self._deleting.pop(key, None)
        if on_forget is not None:
            on_forget(key)

    def prune_drafts(
        self,
        root,
        saved,
        *,
        ttl=DRAFT_TTL_SECONDS,
        on_forget=None,
        protected_keys: Iterable[str] = (),
    ):
        folder = harness_paths.profile_home(root) / "conversations"
        if not folder.is_dir():
            return
        protected = {k for k in (protected_keys or ()) if k}
        cutoff = time.time() - ttl
        for pattern, regex in (("wr_*", DRAFT_KEY), ("cr_*", COMPOSER_KEY)):
            for draft in folder.glob(pattern):
                if regex.fullmatch(draft.name) and draft.is_dir():
                    if draft.name in protected:
                        continue
                    self.forget(root, draft.name, expired=cutoff, saved=saved, on_forget=on_forget)

    def snapshot_sync_guard(self, key: str) -> dict[str, Any]:
        """Atomically snapshot active/deleting/rebinding/settling/generation counters for SessionSyncCoordinator."""
        with self.lock:
            settling_ev = self._last_turn_settled.get(key)
            settling = settling_ev is not None and not settling_ev.is_set()
            active = key in self.active_turns or key in self.shot_rewrites
            return {
                "closing": self._closing,
                "active": active,
                "deleting": self._deleting.get(key, 0) > 0,
                "rebinding": self._rebinding.get(key, 0) > 0,
                "settling": settling,
                "gen": self._generations.get(key, 0),
                "del_gen": self._deleted_generations.get(key, 0),
            }

    def shutdown(self, *, wait_timeout: float = 15.0) -> bool:
        with self.lock:
            self._closing = True
            leases = list(self.active_turns.values())
            for lease in leases:
                lease.cancel.set()
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        drained = True
        for lease in leases:
            if not lease.has_worker:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not lease.done_event.wait(timeout=remaining):
                drained = False
                continue
            thread = lease.thread
            if thread is not None and thread is not threading.current_thread() and thread.is_alive():
                rem_join = max(0.0, deadline - time.monotonic())
                thread.join(timeout=rem_join)
                if thread.is_alive():
                    drained = False
        return drained


def _resolve_model_for_turn(runtime) -> tuple[str | None, str | None, str, tuple[str, ...]]:
    """Resolve the active model strictly from the connected host DSH instance."""
    dsh = getattr(runtime, "dsh", None)
    if dsh is None or not dsh.connected:
        raise host_disconnected_error()
    st = dsh.status(wait=False)
    dm = st.get("default_model") or {}
    if st.get("routable") and dm.get("provider") and dm.get("model"):
        return None, None, str(dm["model"]), ()
    raise HarnessError("model_unconfigured")


def run_prompt_turn(runtime, conversation, guide, user, images, model, *, timeout):
    """Submit a writing request to the paired DSH host and persist the exchange."""
    store = runtime.harness_store
    turn_id = secrets.token_hex(16)
    cancel = threading.Event() if conversation.cancel is None else conversation.cancel
    text = f"{conversation.title}\n\n{user}"
    target_dict: dict[str, str] = (
        {"kind": "workflow_run", "run_id": conversation.run_id}
        if conversation.run_id
        else ({"kind": conversation.workspace} if conversation.workspace in ("image", "video") else {"kind": "none"})
    )
    row = {
        "id": turn_id,
        "user": text,
        "instructions": guide,
        "images": [label for label, _ in images],
        "answer": "",
        "tools": [],
        "workspace": conversation.workspace,
        "target": target_dict,
        "state": "working",
        "origin": "studio",
    }
    if conversation.parallel_step:
        row["background"] = True
        if conversation.step_id:
            row["step_id"] = conversation.step_id
    if conversation.proposal_id:
        row["proposal_ids"] = [conversation.proposal_id]

    with ExitStack() as stack:
        stack.enter_context(runtime.harness_sessions.reserve_run(conversation.run_id))
        stack.enter_context(runtime.harness_sessions.reserve_scope(conversation.key))
        workflows = getattr(runtime, "workflows", None)
        if conversation.run_id and workflows is not None and not workflows.get_run(conversation.run_id):
            raise HarnessError("not_found")
        if conversation.parallel_step:
            key = store.background_session(
                conversation.scope or conversation.run_id or "",
                conversation.workspace,
                conversation.run_id,
                conversation.title,
            )
        elif conversation.key:
            key = conversation.key
        else:
            target_kind = "workflow_run" if conversation.run_id else conversation.workspace
            key = store.prompt_session(
                target_kind,
                conversation.run_id,
                exclude_keys=runtime.harness_sessions.active_keys(),
            )
        if key != conversation.key:
            stack.enter_context(runtime.harness_sessions.reserve_scope(key))
        try:
            lease = runtime.harness_sessions.register_turn(
                key,
                turn_id,
                cancel,
                row,
                scope=key,
                target_run_id=conversation.run_id,
                has_worker=True,
            )
        except HarnessError as exc:
            if exc.code != "busy" or not conversation.parallel_step:
                raise
            key = store.create_session(
                scope=conversation.scope or conversation.run_id,
                workspace=conversation.workspace,
                run_id=conversation.run_id,
                title=conversation.title,
                background=True,
            )["key"]
            lease = runtime.harness_sessions.register_turn(
                key,
                turn_id,
                cancel,
                row,
                scope=key,
                target_run_id=conversation.run_id,
                has_worker=True,
            )
        try:
            if not runtime.harness_sessions.can_persist(lease):
                raise HarnessError("session_busy")
            if conversation.run_id and workflows is not None and not workflows.get_run(conversation.run_id):
                raise HarnessError("not_found")
            current = store.get_session(key)
            if current is None:
                raise HarnessError("session_busy")
            if conversation.parallel_step and not current.get("background"):
                raise HarnessError("session_busy")
        except BaseException:
            runtime.harness_sessions.clear_turn(lease)
            raise
    conversation.key = key
    session_sync = getattr(runtime, "session_sync", None)
    if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
        session_sync.cancel_followup(key)
    _publish_sse(runtime, "exchange", {"session_key": key, "turn_id": turn_id, "phase": "started", "exchange": copy.deepcopy(row)}, key=key)
    finished = {**row, "state": "error", "answer": ""}
    dsh_meta: dict[str, int] = {}
    touched_session: dict | None = None
    try:
        rows = [] if conversation.parallel_step else recent_exchanges(runtime.root, key)
        prior = _history(rows)
        if cancel.is_set():
            raise HarnessError("turn_stopped", status=409)
        snapshot = {"topic": "", "workflow": {"name": conversation.title, "steps": []}}
        editor = EditorTools(
            runtime,
            snapshot,
            selected=conversation.step_id,
            run_id=conversation.run_id,
            scope=key,
            workspace=conversation.workspace,
        )
        editor.target_kind = target_dict["kind"]
        editor.target_id = conversation.run_id
        editor.writing_only = True

        chars = 0

        def on_event(event):
            nonlocal model, chars
            ev_type = event.get("type")
            if ev_type == "_dsh_meta":
                for mk in ("dsh_created_at", "dsh_start_seq", "dsh_end_seq"):
                    val = opt_nonneg_int(event.get(mk))
                    if val is not None:
                        dsh_meta[mk] = val
                return
            if ev_type == "session" and event.get("model"):
                model = event["model"]
                if conversation.on_progress:
                    conversation.on_progress(model, chars)
            elif ev_type == "text_delta" and event.get("text"):
                chars += len(event["text"])
                if conversation.on_progress:
                    conversation.on_progress(model, chars)

        idle_seconds = min(float(timeout), TURN_IDLE_SECONDS) if conversation.parallel_step else float(timeout)
        dsh_session_id = store.resolve_dsh_session_id(key)
        answer = runtime.dsh.run_turn(
            editor,
            dsh_session_id,
            turn_id,
            text + "\n\n写作要求\n" + guide,
            prior,
            on_event,
            cancel,
            images=images,
            timeout_seconds=idle_seconds,
            max_seconds=timeout,
            context_note="当前是提示词写作回合。使用随消息提供的素材和要求直接回复成稿。",
            local_history=_direct_history(rows),
        )
        if cancel.is_set():
            raise HarnessError("turn_stopped", status=409)
        if not isinstance(answer, str) or not answer.strip():
            raise HarnessError(
                "model_error",
                message="模型没有返回有效内容（可能不支持图片附件）" if images else "助手没有返回提示词",
            )
        finished = {**row, "answer": answer, "state": "done"}
        return answer, model
    except Exception as exc:
        stopped = cancel.is_set() or isinstance(exc, HarnessError) and exc.code == "turn_stopped"
        finished = {**row, "state": "stopped" if stopped else "error", "answer": redact_secrets(str(exc))}
        if isinstance(exc, HarnessError):
            finished["error_code"] = exc.code
            reason = exc.details.get("reason")
            if isinstance(reason, str) and reason in PERSISTED_ERROR_REASONS:
                finished["error_reason"] = reason
        if isinstance(exc, HarnessError) and exc.code == "turn_stopped":
            raise HarnessError("turn_stopped", status=409) from exc
        raise
    finally:
        for mk in ("dsh_created_at", "dsh_start_seq", "dsh_end_seq"):
            if mk in dsh_meta:
                finished[mk] = dsh_meta[mk]
        try:
            with runtime.harness_sessions.finalization_gate(key):
                if runtime.harness_sessions.can_persist(lease):
                    current = store.get_session(key)
                    if current is not None:
                        _remember(runtime.root, key, finished)
                        preview = (
                            f"步骤「{conversation.title or conversation.step_id}」已完成"
                            if conversation.parallel_step and finished["state"] == "done"
                            else finished["answer"]
                        )
                        touched_session = store.touch_session(
                            key,
                            scope=current["scope"],
                            workspace=conversation.workspace,
                            run_id=conversation.run_id,
                            title=conversation.title,
                            preview=preview,
                            increment_count=True,
                            background=bool(conversation.parallel_step),
                            create_if_missing=False,
                            dsh_created_at=dsh_meta.get("dsh_created_at"),
                            last_dsh_seq=dsh_meta.get("dsh_end_seq"),
                        )
        except (OSError, ValueError) as exc:
            log.warning("Could not persist prompt conversation history (%s)", type(exc).__name__)
        finally:
            runtime.harness_sessions.clear_turn(lease)
            _publish_sse(
                runtime,
                "exchange",
                {
                    "session_key": key,
                    "turn_id": turn_id,
                    "phase": finished["state"],
                    "exchange": public_exchange(copy.deepcopy(finished)),
                },
                key=key,
            )
            if not conversation.parallel_step and touched_session is not None:
                _publish_session_updated(runtime, key, touched_session)


class _ComposerStager:
    """Thread-safe one-shot stager for browser composer patches (normal, error, and disconnect paths)."""

    def __init__(self, editor: EditorTools, conversation_key: str | None, disconnected: threading.Event) -> None:
        self.editor = editor
        self.conversation_key = conversation_key
        self.disconnected = disconnected
        self._lock = threading.Lock()
        self._state = "unready"  # unready -> ready -> staging -> staged | failed
        self._staged_revision: str | None = None

    def stage_if_needed(self, *, from_worker: bool = False, force: bool = False) -> tuple[dict | None, str | None]:
        store = getattr(self.editor.runtime, "harness_store", None)
        with self.editor.lock:
            patch = copy.deepcopy(self.editor.composer_patch) if isinstance(self.editor.composer_patch, dict) else None
            composer_client = getattr(self.editor, "composer_client", "")
        if not (self.conversation_key and patch and store is not None):
            return patch, None
        patch_ws = patch.get("workspace")
        if patch_ws not in ("image", "video"):
            return patch, None
        stage_key = composer_stage_key(patch_ws)
        with self._lock:
            if from_worker:
                if self._state == "unready":
                    self._state = "ready"
                if self._state in ("staging", "staged"):
                    return patch, self._staged_revision
                if not (force or composer_client or self.disconnected.is_set()):
                    return patch, None
                self._state = "staging"
            else:
                if self._state != "ready":
                    return patch, (self._staged_revision if self._state == "staged" else None)
                self._state = "staging"
        try:
            staged_rev = stage_composer(store, stage_key, patch)
        except Exception as exc:
            with self._lock:
                self._state = "failed"
            self.editor.runtime.log(f"后台同步创作台修改失败 ({type(exc).__name__})")
            return patch, None
        with self._lock:
            self._staged_revision = staged_rev
            self._state = "staged"
        _publish_sse(
            self.editor.runtime,
            "composer",
            {
                "session_key": stage_key,
                "workspace": patch_ws,
                "revision": staged_rev,
                "patch": {**patch, "revision": staged_rev},
            },
            key=stage_key,
        )
        return patch, staged_rev


class _TurnRecorder:
    """Maintain ordered process blocks, live tools, pending questions, and persisted exchange row."""

    def __init__(
        self,
        *,
        runtime,
        editor: EditorTools,
        lease: TurnLease,
        exchange_id: str,
        session_key: str,
        conversation_key: str | None,
        prompt: str,
        workspace: str,
        command: dict | None,
        origin: str = "studio",
        sse_key: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.editor = editor
        self.lease = lease
        self.exchange_id = exchange_id
        self.session_key = session_key
        self.conversation_key = conversation_key
        self.sse_key = conversation_key or sse_key
        self.tools_used: list[dict] = []
        self.live_tools: list[dict] = []
        self.live_questions: list[dict] = []
        self.blocks: list[dict] = []
        self.dsh_meta: dict[str, int] = {}
        self._seen_block_proposals: set[str] = set()
        self._seen_block_operations: set[str] = set()
        self.row: dict[str, Any] = {
            "id": exchange_id,
            "user": prompt,
            "answer": "",
            "tools": self.tools_used,
            "blocks": self.blocks,
            "workspace": workspace,
            "target": editor.current_target() if hasattr(editor, "current_target") else {"kind": "none"},
            "state": "working",
            "origin": origin if origin in {"studio", "host", "goal", "retry"} else "studio",
        }
        if command is not None:
            self.row["command"] = copy.deepcopy(command)

    def _append_or_update_text_block(self, block_type: str, text: str, block_id: str | None, *, replace: bool = False) -> None:
        if block_id:
            for block in reversed(self.blocks):
                if block.get("type") == block_type and block.get("block_id") == block_id:
                    block["text"] = text if replace else (block["text"] + text)
                    return
        elif self.blocks and self.blocks[-1].get("type") == block_type and not self.blocks[-1].get("block_id"):
            self.blocks[-1]["text"] = text if replace else (self.blocks[-1]["text"] + text)
            return
        entry: dict[str, Any] = {"type": block_type, "text": text}
        if block_id:
            entry["block_id"] = block_id
        self.blocks.append(entry)

    def record_operations(self) -> list[str]:
        with self.editor.lock:
            touched = self.editor.operation_ids.copy()
        deduped = list(dict.fromkeys(touched))
        self.row["operation_ids"] = deduped
        self.row["operation_id"] = touched[-1] if touched else None
        return deduped

    def snapshot(self) -> dict[str, Any]:
        op_ids = self.record_operations()
        with self.editor.lock:
            proposal_ids = list(dict.fromkeys(self.editor.proposal_ids))
            created_run_id = getattr(self.editor, "created_run_id", None)
        snap = {
            **public_exchange(self.row),
            "tools": [dict(tool) for tool in self.live_tools],
            "blocks": copy.deepcopy(self.blocks),
            "operation_ids": op_ids,
            "proposal_ids": proposal_ids,
            "questions": [copy.deepcopy(batch) for batch in self.live_questions],
        }
        if created_run_id:
            snap["created_run_id"] = created_run_id
        return snap

    def publish_snapshot(self, *, sse_phase: str | None = None, sse_event: dict | None = None) -> None:
        if not self.sse_key:
            return
        snap = self.snapshot()
        if self.conversation_key:
            self.runtime.harness_sessions.publish_exchange(self.session_key, snap, lease=self.lease)
        if sse_phase is not None:
            payload: dict[str, Any] = {
                "session_key": self.sse_key,
                "turn_id": self.exchange_id,
                "phase": sse_phase,
            }
            if sse_event is not None:
                payload["event"] = sse_event
            if sse_phase != "delta" or sse_event is None or sse_event.get("type") not in ("text_delta", "thinking_delta"):
                payload["exchange"] = snap
            _publish_sse(self.runtime, "exchange", payload, key=self.sse_key)

    def handle_event(self, event: dict, metrics: TurnTelemetry | None) -> dict | None:
        """Process one bridge/tool stream event, updating blocks/session state and returning wire event (or None)."""
        event_type = event["type"]
        if event_type == "_dsh_meta":
            for mk in ("dsh_created_at", "dsh_start_seq", "dsh_end_seq"):
                val = opt_nonneg_int(event.get(mk))
                if val is not None:
                    self.dsh_meta[mk] = val
            return None
        block_id = event.get("block_id") if isinstance(event.get("block_id"), str) else None

        if event_type == "text_delta":
            text = event["text"]
            self.row["answer"] += text
            self._append_or_update_text_block("text", text, block_id, replace=False)
        elif event_type == "assistant_segment":
            self._append_or_update_text_block("text", event["text"], block_id, replace=True)
        elif event_type == "thinking_delta":
            self._append_or_update_text_block("thinking", event["text"], block_id, replace=False)
        elif event_type == "thinking":
            self._append_or_update_text_block("thinking", event["text"], block_id, replace=True)
        elif event_type == "session" and event.get("model"):
            with self.editor.lock:
                self.editor.model = event["model"]
        elif event_type in ("tool", "_usage"):
            if metrics is not None:
                metrics.observe(event)
            if event_type == "_usage":
                return None
            entry = {k: event[k] for k in ("name", "op", "ok", "call_id", "code", "summary", "error") if k in event}
            call_id = entry.get("call_id")
            index = next((i for i, item in enumerate(self.live_tools) if call_id and item.get("call_id") == call_id), -1)
            if index < 0:
                self.live_tools.append(entry)
            else:
                self.live_tools[index] = entry
            if event["ok"] is not None:
                self.tools_used.append({k: event[k] for k in ("name", "op", "ok") if k in event})
            block_idx = next(
                (i for i, b in enumerate(self.blocks) if b.get("type") == "tool" and call_id and b.get("call_id") == call_id),
                -1,
            )
            tool_block = {"type": "tool", **entry}
            if block_idx < 0:
                self.blocks.append(tool_block)
            else:
                self.blocks[block_idx] = tool_block
            prop_id = event.get("_proposal_id")
            if isinstance(prop_id, str) and prop_id and prop_id not in self._seen_block_proposals:
                self._seen_block_proposals.add(prop_id)
                self.blocks.append({"type": "proposal", "proposal_id": prop_id})
            for op_rec in event.get("operations") or ():
                oid = op_rec.get("operation_id") if isinstance(op_rec, dict) else None
                if isinstance(oid, str) and oid and oid not in self._seen_block_operations:
                    self._seen_block_operations.add(oid)
                    self.blocks.append({"type": "operation", "operation_id": oid})
        elif event_type == "plan":
            items = copy.deepcopy(event.get("items") or [])
            if self.blocks and self.blocks[-1].get("type") == "plan":
                self.blocks[-1]["items"] = items
            else:
                self.blocks.append({"type": "plan", "items": items})
        elif event_type == "host_approval":
            appr_state = event.get("state")
            appr_entry = {k: event[k] for k in ("state", "kind", "summary") if k in event}
            if appr_state == "resolved":
                updated = False
                for block in reversed(self.blocks):
                    if block.get("type") == "host_approval" and block.get("state") == "waiting":
                        block.update(appr_entry)
                        updated = True
                        break
                if not updated:
                    self.blocks.append({"type": "host_approval", **appr_entry})
            else:
                self.blocks.append({"type": "host_approval", **appr_entry})
        elif event_type == "question":
            req_id = event.get("request_id")
            batch = {
                "request_id": req_id,
                "turn_id": self.exchange_id,
                "questions": copy.deepcopy(event.get("questions") or []),
            }
            self.live_questions[:] = [q for q in self.live_questions if q.get("request_id") != req_id] + [batch]
            q_idx = next(
                (i for i, b in enumerate(self.blocks) if b.get("type") == "question" and b.get("request_id") == req_id),
                -1,
            )
            q_block = {"type": "question", **copy.deepcopy(batch)}
            if q_idx < 0:
                self.blocks.append(q_block)
            else:
                self.blocks[q_idx] = q_block
            if self.conversation_key:
                self.runtime.harness_sessions.set_pending_question(self.conversation_key, batch, lease=self.lease)
                _publish_sse(
                    self.runtime,
                    "question",
                    {
                        "session_key": self.conversation_key,
                        "turn_id": self.exchange_id,
                        "request_id": req_id,
                        "questions": batch["questions"],
                        "outcome": None,
                        "answers": None,
                    },
                    key=self.conversation_key,
                )
        elif event_type == "question_resolved":
            req_id = event.get("request_id")
            outcome = event.get("outcome")
            answers = event.get("answers")
            resolved_questions: list[dict] = []
            for q in self.live_questions:
                if q.get("request_id") == req_id:
                    resolved_questions = copy.deepcopy(q.get("questions") or [])
            self.live_questions[:] = [
                {**q, "outcome": outcome, "answers": answers}
                if q.get("request_id") == req_id else q
                for q in self.live_questions
            ]
            for block in self.blocks:
                if block.get("type") == "question" and block.get("request_id") == req_id:
                    block["outcome"] = outcome
                    if answers is not None:
                        block["answers"] = copy.deepcopy(answers)
            if self.conversation_key:
                self.runtime.harness_sessions.clear_pending_question(self.conversation_key, req_id)
                _publish_sse(
                    self.runtime,
                    "question",
                    {
                        "session_key": self.conversation_key,
                        "turn_id": self.exchange_id,
                        "request_id": req_id,
                        "questions": resolved_questions,
                        "outcome": outcome,
                        "answers": answers,
                    },
                    key=self.conversation_key,
                )

        wire = {key: value for key, value in event.items() if key != "_proposal_id"}
        operations_changed = bool(event.get("operations"))
        if operations_changed:
            self.record_operations()
        if self.sse_key and (
            event_type in (
                "session", "text_delta", "assistant_segment", "thinking_delta", "thinking",
                "tool", "plan", "host_approval", "question", "question_resolved",
            )
            or operations_changed
        ):
            self.publish_snapshot(sse_phase="delta", sse_event=wire)
        return wire

    def reconcile_final_answer(self, answer: str) -> None:
        if not answer.strip():
            return
        if self.blocks and self.blocks[-1].get("type") == "text":
            self.blocks[-1]["text"] = answer
        else:
            self.blocks.append({"type": "text", "text": answer})

    def cancel_open_questions(self) -> list[dict]:
        cancelled_batches: list[dict] = []
        if not self.live_questions:
            return cancelled_batches
        updated: list[dict] = []
        for batch in self.live_questions:
            if batch.get("outcome"):
                updated.append(dict(batch))
            else:
                closed = {**batch, "outcome": "cancelled"}
                updated.append(closed)
                cancelled_batches.append(closed)
        self.live_questions[:] = updated
        for block in self.blocks:
            if block.get("type") == "question" and not block.get("outcome"):
                block["outcome"] = "cancelled"
        if self.conversation_key and cancelled_batches:
            for batch in cancelled_batches:
                req_id = batch.get("request_id")
                self.runtime.harness_sessions.clear_pending_question(self.conversation_key, req_id)
                _publish_sse(
                    self.runtime,
                    "question",
                    {
                        "session_key": self.conversation_key,
                        "turn_id": self.exchange_id,
                        "request_id": req_id,
                        "questions": batch.get("questions") or [],
                        "outcome": "cancelled",
                        "answers": None,
                    },
                    key=self.conversation_key,
                )
        return updated


def _snapshot_editor_state(editor: EditorTools) -> dict[str, Any]:
    with editor.lock:
        return {
            "proposal_ids": list(dict.fromkeys(editor.proposal_ids)),
            "operation_ids": list(dict.fromkeys(editor.operation_ids)),
            "composer_patch": copy.deepcopy(editor.composer_patch) if isinstance(editor.composer_patch, dict) else None,
            "mask_editor": copy.deepcopy(editor.mask_editor),
            "run_updates": copy.deepcopy(editor.run_updates),
            "refresh_run": editor.refresh_run,
            "refresh_library": editor.refresh_library,
            "created_run_id": getattr(editor, "created_run_id", None),
            "promoted_run_id": getattr(editor, "promoted_run_id", None),
            "run_id": editor.run_id,
            "workspace": editor.workspace,
            "target_kind": getattr(editor, "target_kind", None),
            "target_id": getattr(editor, "target_id", None),
            "deleted_run_id": getattr(editor, "deleted_run_id", None),
            "revision": editor.revision,
        }


def _flush_editor_edits_for_turn(
    runtime,
    editor: EditorTools,
    lease: TurnLease,
    conversation_key: str | None,
    base_revision: str | None,
) -> tuple[dict | None, dict | None, dict | None, str | None, str | None]:
    saved_run, outcome = (
        editor.flush_saved_edits(
            runtime=runtime,
            snapshot_revision=base_revision,
            can_persist=lambda: runtime.harness_sessions.can_persist(lease),
        )
        if conversation_key
        else (None, None)
    )
    with editor.lock:
        dirty_snap = copy.deepcopy(editor.editor) if editor.editor != editor.original else None
        cur_base_rev = editor.revision or base_revision
        cur_run_id = editor.run_id
    return saved_run, (outcome if isinstance(outcome, dict) else None), dirty_snap, cur_base_rev, cur_run_id


def _validate_and_resolve_turn(
    runtime,
    editor: EditorTools,
    lease: TurnLease,
    eff_scope: str,
    conversation_key: str | None,
    session_key: str,
    auto_pin_target: tuple[str, str | None] | None = None,
) -> tuple[str | None, str | None, str, tuple[str, ...], str, dict | None]:
    resolved = _resolve_model_for_turn(runtime)
    with editor.lock:
        ed_run_id = editor.run_id
        ed_workspace = editor.workspace
        ed_target_kind = getattr(editor, "target_kind", None)
        ed_target_id = getattr(editor, "target_id", None)
    if ed_run_id:
        if runtime.harness_sessions.is_run_deleting(ed_run_id) or not runtime.workflows.get_run(ed_run_id):
            raise HarnessError("not_found")
    elif ed_target_kind == "workflow_draft" and ed_target_id:
        if runtime.workflows.get_run(ed_target_id):
            raise HarnessError("draft_already_saved", details={"run_id": ed_target_id})
    elif ed_workspace == "workflow" and ed_target_kind is None:
        draft_check_key = eff_scope if DRAFT_KEY.fullmatch(eff_scope) else conversation_key
        if draft_check_key and runtime.workflows.get_run(draft_check_key):
            raise HarnessError("draft_already_saved", details={"run_id": draft_check_key})
    if not runtime.harness_sessions.can_persist(lease):
        raise HarnessError("session_busy")
    store = getattr(runtime, "harness_store", None)
    updated_session: dict | None = None
    if conversation_key and store is not None:
        cur_target = editor.current_target() if hasattr(editor, "current_target") else {"kind": "none"}
        init_tk = cur_target.get("kind") or "none"
        init_tid = cur_target.get("run_id") or cur_target.get("draft_id")
        existing = store.get_session_sync_state(conversation_key)
        if existing is None:
            updated_session = store.ensure_session(
                key=conversation_key,
                scope=conversation_key,
                workspace=ed_workspace,
                run_id=ed_run_id,
                target_kind=init_tk,
                target_id=init_tid,
            )
        else:
            if existing.get("background"):
                raise HarnessError("invalid_argument", details={"reason": "不能向后台步骤会话发送对话"})
            cur_tk = existing["target_kind"]
            cur_tid = existing["target_id"]
            if auto_pin_target is not None and auto_pin_target[0] != "none":
                if (
                    auto_pin_target[0] == "workflow_run"
                    and auto_pin_target[1]
                    and cur_tk == "workflow_draft"
                    and cur_tid == auto_pin_target[1]
                ):
                    updated_session = store.update_session_target(
                        conversation_key,
                        "workflow_run",
                        auto_pin_target[1],
                    )
                elif cur_tk == "none":
                    pinned, did_pin = store.pin_session_target_if_none(
                        conversation_key,
                        auto_pin_target[0],
                        auto_pin_target[1],
                    )
                    if not did_pin or pinned is None:
                        raise HarnessError("revision_conflict", details={"reason": "会话工作目标已变化，请重试"})
                    updated_session = pinned
                elif (cur_tk, cur_tid) != (init_tk, init_tid):
                    raise HarnessError("revision_conflict", details={"reason": "会话工作目标已变化，请重试"})
            elif ed_target_kind is not None and (cur_tk, cur_tid) != (init_tk, init_tid):
                raise HarnessError("revision_conflict", details={"reason": "会话工作目标已变化，请重试"})
    hydrated_updated = (
        hydrate_agent_session(runtime, updated_session, run_names=_editor_run_names_hint(editor))
        if updated_session is not None
        else None
    )
    resolved_dsh_sid = (
        store.resolve_dsh_session_id(conversation_key)
        if conversation_key and store is not None
        else session_key
    )
    return (*resolved, resolved_dsh_sid, hydrated_updated)


def _sync_draft_context_after_turn(
    runtime,
    editor: EditorTools,
    conversation_key: str | None,
    dirty_snap: dict[str, Any] | None,
) -> None:
    if not conversation_key:
        return
    with editor.lock:
        has_run = bool(editor.run_id or getattr(editor, "promoted_run_id", None))
        workspace = editor.workspace
        selected_step = editor.selected
        selected_shot = editor.selected_shot
    if has_run:
        runtime.harness_sessions.clear_draft_context(conversation_key)
    elif workspace == "workflow" and dirty_snap is not None:
        runtime.harness_sessions.set_draft_context(
            conversation_key,
            dirty_snap,
            selected_step=selected_step,
            selected_shot=selected_shot,
        )


def _finalize_error_result(
    result: dict[str, Any],
    *,
    runtime,
    editor: EditorTools,
    lease: TurnLease,
    stager: _ComposerStager,
    edits_flushed: bool,
    conversation_key: str | None,
    base_revision: str | None,
    initial_run_id: str | None,
) -> None:
    if not edits_flushed:
        err_saved_run, err_out, err_dirty, err_base_rev, err_run_id = _flush_editor_edits_for_turn(
            runtime, editor, lease, conversation_key, base_revision,
        )
        err_saved = err_out.get("editor_saved") if err_out else None
        err_rev = err_out.get("editor_revision") if err_out else None
        if err_saved is not None:
            result.update(
                editor_saved=err_saved,
                editor_conflict=err_out.get("editor_conflict"),
                editor_error_code=err_out.get("editor_error_code"),
            )
            if err_rev is not None:
                result["editor_revision"] = err_rev
        if err_saved_run is not None or err_saved is True:
            with editor.lock:
                editor.refresh_run = editor.refresh_library = True
            if err_rev or err_base_rev:
                result["base_revision"] = err_rev or err_base_rev
        elif (err_saved is False or (not err_run_id and _snapshot_editor_state(editor)["workspace"] == "workflow")) and err_dirty is not None:
            result["editor"] = err_dirty
            if err_base_rev is not None:
                result["base_revision"] = err_base_rev
        _sync_draft_context_after_turn(runtime, editor, conversation_key, err_dirty)

    # Preserve committed composer patches even when the turn fails/times out/stops later.
    comp_patch, comp_rev = stager.stage_if_needed(from_worker=True, force=True)
    if comp_patch is not None:
        result["composer_patch"] = comp_patch
        if comp_rev:
            result["composer_patch_revision"] = comp_rev

    snap = _snapshot_editor_state(editor)
    if snap["run_updates"]:
        result["run_updated"] = snap["run_updates"]
    if snap["refresh_run"]:
        result["refresh_run"] = True
    if snap["refresh_library"]:
        result["refresh_library"] = True
    if snap["created_run_id"]:
        result["created_run_id"] = snap["created_run_id"]
        if snap["created_run_id"] != initial_run_id:
            result["open_run_id"] = snap["created_run_id"]


def _persist_turn_exchange(
    *,
    runtime,
    editor: EditorTools,
    lease: TurnLease,
    recorder: _TurnRecorder,
    result: dict[str, Any],
    conversation_key: str,
    dsh_session_id: str,
    eff_scope: str,
    prompt: str,
    emit,
) -> dict[str, Any] | None:
    row = recorder.row
    if result["type"] == "done":
        row.update(state="done", answer=result["message"])
        if result.get("run_request") is not None:
            row["run_request"] = result["run_request"]
    else:
        row.update(state="stopped" if result["code"] == "turn_stopped" else "error", error_code=result["code"])
        reason = result.get("reason")
        if isinstance(reason, str) and reason in PERSISTED_ERROR_REASONS:
            row["error_reason"] = reason

    ed_snap = _snapshot_editor_state(editor)
    if result.get("editor") is not None and (not ed_snap["run_id"] and ed_snap["workspace"] == "workflow" or result.get("editor_saved") is False):
        row["editor"] = result["editor"]
    for key_name in ("editor_saved", "editor_conflict", "editor_revision", "editor_error_code"):
        if key_name in result:
            row[key_name] = result[key_name]
    if result.get("base_revision") is not None:
        row["base_revision"] = result["base_revision"]

    recorder.record_operations()
    row["proposal_ids"] = ed_snap["proposal_ids"]
    if hasattr(editor, "current_target"):
        row["target"] = editor.current_target()
    for mk in ("dsh_created_at", "dsh_start_seq", "dsh_end_seq"):
        val = opt_nonneg_int(recorder.dsh_meta.get(mk))
        if val is not None:
            row[mk] = val
    cancelled_questions = recorder.cancel_open_questions()
    if cancelled_questions:
        row["questions"] = cancelled_questions
    final_blocks = copy.deepcopy(recorder.blocks)
    row["blocks"] = final_blocks
    if result.get("type") == "done" or final_blocks:
        result["blocks"] = copy.deepcopy(final_blocks)
    if ed_snap["created_run_id"]:
        row["created_run_id"] = ed_snap["created_run_id"]

    skipped_duplicate = False
    try:
        with runtime.harness_sessions.finalization_gate(conversation_key):
            if runtime.harness_sessions.can_persist(lease):
                store = getattr(runtime, "harness_store", None)
                row_end_seq = opt_nonneg_int(row.get("dsh_end_seq"))
                row_created_at = opt_nonneg_int(row.get("dsh_created_at"))
                if row.get("origin") != "studio" and row_end_seq is not None:
                    existing_rows = _load_recent_exchanges_strict(runtime.root, conversation_key)
                    if any(
                        r.get("dsh_end_seq") == row_end_seq
                        and (
                            r.get("dsh_created_at") is None
                            or row_created_at is None
                            or r.get("dsh_created_at") == row_created_at
                        )
                        for r in existing_rows
                    ):
                        skipped_duplicate = True
                if not skipped_duplicate:
                    _remember(runtime.root, conversation_key, row)
                    if row.get("attachments"):
                        result["attachments"] = row["attachments"]
                    if store is not None:
                        with runtime.harness_sessions.lock:
                            target_scope = lease.scope
                        preview_arg = row["answer"] if (result["type"] == "done" or row["answer"]) else None
                        # Only overwrite persisted target on explicit mid-turn promotion or deleted-run degradation;
                        # otherwise leave SQLite's authoritative SessionTarget untouched (never clobber concurrent promotion/PATCH).
                        explicit_tk: str | None = None
                        explicit_tid: str | None = None
                        if ed_snap["promoted_run_id"]:
                            explicit_tk, explicit_tid = "workflow_run", ed_snap["promoted_run_id"]
                        elif ed_snap["deleted_run_id"]:
                            explicit_tk, explicit_tid = "none", None
                        touched = store.touch_session(
                            conversation_key,
                            scope=target_scope,
                            workspace=ed_snap["workspace"],
                            run_id=explicit_tid if explicit_tk == "workflow_run" else None,
                            title=prompt.strip()[:48],
                            preview=preview_arg,
                            increment_count=True,
                            dsh_session_id=dsh_session_id if dsh_session_id != conversation_key else None,
                            dsh_created_at=row_created_at,
                            last_dsh_seq=row_end_seq,
                            target_kind=explicit_tk,
                            target_id=explicit_tid,
                        )
                        emit({"type": "session_updated", "key": conversation_key, "title": touched["title"]})
    except Exception as exc:
        runtime.log(f"助手对话记录保存失败 ({type(exc).__name__})")

    if row.get("state") == "error" and row.get("error_code") == "host_disconnected":
        dsh = getattr(runtime, "dsh", None)
        record_disc = getattr(dsh, "record_disconnected_session", None)
        if callable(record_disc):
            record_disc(conversation_key)

    if skipped_duplicate:
        return None

    return {
        "session_key": conversation_key,
        "turn_id": recorder.exchange_id,
        "phase": row["state"],
        "exchange": public_exchange(copy.deepcopy(row)),
        "result": copy.deepcopy(result),
    }


def _execute_turn_worker(
    *,
    runtime,
    editor: EditorTools,
    lease: TurnLease,
    stager: _ComposerStager,
    exchange_id: str,
    session_key: str,
    conversation_key: str | None,
    dsh_session_id: str,
    eff_scope: str,
    initial_run_id: str | None,
    base_revision: str | None,
    workspace: str,
    prompt: str,
    command: dict | None,
    origin: str,
    display_model: str,
    secrets_tuple: tuple[str, ...],
    images: Iterable[tuple[Any, bytes]],
    cancel: threading.Event,
    emit: Callable[[dict], None],
    force_stage_composer: bool,
    run_driver: Callable[[Callable[[dict], None]], str],
    ephemeral_sse_key: str | None = None,
) -> None:
    image_list = list(images)
    sse_target_key = conversation_key or ephemeral_sse_key
    recorder = _TurnRecorder(
        runtime=runtime,
        editor=editor,
        lease=lease,
        exchange_id=exchange_id,
        session_key=session_key,
        conversation_key=conversation_key,
        prompt=prompt,
        workspace=workspace,
        command=command,
        origin=origin,
        sse_key=sse_target_key,
    )
    metrics: TurnTelemetry | None = None
    edits_flushed = False
    result: dict[str, Any] = HarnessError("internal_error").event()
    try:
        with editor.lock:
            editor.model = display_model
            scope_for_metrics = editor.scope
        metrics = TurnTelemetry(runtime, exchange_id, scope_for_metrics, display_model, secrets=secrets_tuple)

        if conversation_key:
            if image_list:
                with runtime.harness_sessions.finalization_gate(conversation_key):
                    if runtime.harness_sessions.can_persist(lease):
                        save_images(runtime.root, conversation_key, image_list)
                recorder.row["attachments"] = [ref.model_dump() for ref, _ in image_list]
            recorder.publish_snapshot(sse_phase="started")
            _publish_session_updated(runtime, conversation_key, run_names=_editor_run_names_hint(editor))
        elif sse_target_key:
            recorder.publish_snapshot(sse_phase="started")
        emit({"type": "started", "model": display_model})

        def publish(event: dict) -> None:
            wire = recorder.handle_event(event, metrics)
            if wire is not None:
                emit(wire)

        answer = run_driver(publish)
        if cancel.is_set():
            raise HarnessError("turn_stopped")
        if not answer.strip():
            if not recorder.tools_used and not command and origin == "studio":
                raise HarnessError("model_error")
            with editor.lock:
                has_proposals = bool(editor.proposal_ids)
            if not has_proposals and any(t["ok"] and t["name"] == "studio_rewrite_prompt" for t in recorder.tools_used):
                answer = "已读取改写素材，候选稿还没生成。请发一条消息继续改写。"
                recorder.reconcile_final_answer(answer)
            elif command and not recorder.tools_used:
                answer = f"已执行 /{command['name']}"
                recorder.reconcile_final_answer(answer)
            elif origin != "studio":
                prior_text = "\n\n".join(
                    str(b["text"]).strip()
                    for b in recorder.blocks
                    if b.get("type") == "text" and str(b.get("text") or "").strip()
                )
                if prior_text:
                    answer = prior_text
                elif recorder.tools_used:
                    ok_count = sum(1 for t in recorder.tools_used if t.get("ok"))
                    answer = f"已完成 {ok_count or len(recorder.tools_used)} 项工具调用。"
                    recorder.reconcile_final_answer(answer)
                else:
                    raise HarnessError("model_error")
        else:
            recorder.reconcile_final_answer(answer)

        ed_snap = _snapshot_editor_state(editor)
        store = getattr(runtime, "harness_store", None)
        proposals = [
            store.public_proposal(p)
            for pid in ed_snap["proposal_ids"]
            if store and (p := store.get_proposal(pid))
        ]
        op_ids = recorder.record_operations()
        operations = [runtime.operations.get(oid) for oid in op_ids]
        created_run_id = ed_snap["created_run_id"]
        open_run_id = created_run_id if created_run_id and created_run_id != initial_run_id else None

        edits_flushed = True
        saved_run, outcome, dirty_snap, cur_base_rev, _ = _flush_editor_edits_for_turn(
            runtime, editor, lease, conversation_key, base_revision,
        )
        _sync_draft_context_after_turn(runtime, editor, conversation_key, dirty_snap)
        editor_saved = outcome.get("editor_saved") if outcome else None
        editor_conflict = outcome.get("editor_conflict") if outcome else None
        saved_editor_revision = outcome.get("editor_revision") if outcome else None
        editor_error_code = outcome.get("editor_error_code") if outcome else None
        edits_persisted = saved_run is not None or editor_saved is True

        comp_patch, comp_rev = stager.stage_if_needed(from_worker=True, force=force_stage_composer)
        ed_after = _snapshot_editor_state(editor)
        result = {
            "type": "done",
            "message": answer,
            "blocks": copy.deepcopy(recorder.blocks),
            "proposals": proposals,
            "operations": operations,
            "composer_patch": comp_patch,
            **({"composer_patch_revision": comp_rev} if comp_rev else {}),
            "mask_editor": ed_after["mask_editor"],
            "run_updated": ed_after["run_updates"],
            "refresh_run": ed_after["refresh_run"] or edits_persisted,
            "refresh_library": ed_after["refresh_library"] or edits_persisted,
            "created_run_id": created_run_id,
            "open_run_id": open_run_id,
            "editor": None if edits_persisted else dirty_snap,
            **({"editor_saved": editor_saved, "editor_conflict": editor_conflict, "editor_error_code": editor_error_code} if editor_saved is not None else {}),
            **({"editor_revision": saved_editor_revision} if saved_editor_revision is not None else {}),
            "run_request": editor.final_run_request(),
            "base_revision": saved_editor_revision if edits_persisted else cur_base_rev,
        }
    except HarnessError as exc:
        result = _error_event(exc)
    except TimeoutError:
        result = _error_event(HarnessError("turn_stopped" if cancel.is_set() else "turn_timeout"))
    except Exception as exc:
        runtime.log(f"助手未完成 ({type(exc).__name__})")
        result = _error_event(HarnessError("internal_error"))
    finally:
        terminal_sse_payload: dict | None = None
        try:
            if result.get("type") == "error":
                _finalize_error_result(
                    result,
                    runtime=runtime,
                    editor=editor,
                    lease=lease,
                    stager=stager,
                    edits_flushed=edits_flushed,
                    conversation_key=conversation_key,
                    base_revision=base_revision,
                    initial_run_id=initial_run_id,
                )
            if conversation_key:
                terminal_sse_payload = _persist_turn_exchange(
                    runtime=runtime,
                    editor=editor,
                    lease=lease,
                    recorder=recorder,
                    result=result,
                    conversation_key=conversation_key,
                    dsh_session_id=dsh_session_id,
                    eff_scope=eff_scope,
                    prompt=prompt,
                    emit=emit,
                )
            else:
                recorder.cancel_open_questions()
                if result.get("type") == "done" or recorder.blocks:
                    result["blocks"] = copy.deepcopy(recorder.blocks)
                if sse_target_key:
                    ephemeral_state = (
                        "done"
                        if result.get("type") == "done"
                        else ("stopped" if result.get("code") == "turn_stopped" else "error")
                    )
                    recorder.row["state"] = ephemeral_state
                    if result.get("type") == "done":
                        recorder.row["answer"] = result["message"]
                    terminal_sse_payload = {
                        "session_key": sse_target_key,
                        "turn_id": exchange_id,
                        "phase": ephemeral_state,
                        "exchange": public_exchange(copy.deepcopy(recorder.row)),
                        "result": copy.deepcopy(result),
                    }
            if metrics is not None:
                try:
                    metrics.finish(result.get("code"))
                except Exception as exc:
                    runtime.log(f"助手统计收尾失败 ({type(exc).__name__})")
        except Exception as exc:
            runtime.log(f"助手收尾异常 ({type(exc).__name__})")
            if result.get("type") not in ("done", "error"):
                result = HarnessError("internal_error").event()
        finally:
            try:
                if not conversation_key and getattr(runtime, "dsh", None) is not None:
                    runtime.dsh.forget(session_key)
            except Exception as exc:
                runtime.log(f"清理临时对话失败 ({type(exc).__name__})")
            finally:
                try:
                    runtime.harness_sessions.clear_turn(lease, defer_settle=True)
                    emit(result)
                    if terminal_sse_payload is not None and sse_target_key:
                        _publish_sse(runtime, "exchange", terminal_sse_payload, key=sse_target_key)
                        if conversation_key:
                            _publish_session_updated(
                                runtime,
                                conversation_key,
                                run_names=_editor_run_names_hint(editor),
                            )
                finally:
                    runtime.harness_sessions.settle_turn(lease)


async def start_studio_turn(
    editor: EditorTools,
    prompt: str,
    base_revision: str | None,
    conversation_key: str | None = None,
    turn_id: str | None = None,
    history=(),
    *,
    session_scope: str | None = None,
    command: dict | None = None,
    images=(),
    auto_pin_target: tuple[str, str | None] | None = None,
    on_wire_event: Callable[[dict], None] | None = None,
    disconnected: threading.Event | None = None,
    stager: _ComposerStager | None = None,
) -> dict[str, Any]:
    """Validate, register TurnLease, launch a Studio turn worker, and return 202 acceptance metadata."""
    cancel = threading.Event()
    disc = disconnected if disconnected is not None else threading.Event()
    eff_stager = stager if stager is not None else _ComposerStager(editor, conversation_key, disc)
    emit = on_wire_event if on_wire_event is not None else (lambda _ev: None)
    force_stage_composer = on_wire_event is None

    runtime = editor.runtime
    exchange_id = turn_id or secrets.token_hex(16)
    session_key = conversation_key or ("once-" + secrets.token_hex(16))
    ephemeral_sse_key = session_key if (on_wire_event is None and conversation_key is None) else None
    with editor.lock:
        initial_run_id = getattr(editor, "initial_run_id", editor.run_id)
        workspace = editor.workspace
        eff_scope = session_scope or session_key
        if editor.revision is None and base_revision is not None:
            editor.revision = base_revision
        editor.session_scope = eff_scope
        editor.cancel = cancel
        draft_snap = copy.deepcopy(editor.editor) if (not initial_run_id and workspace == "workflow") else None
        selected_step = editor.selected
        selected_shot = editor.selected_shot

    # Register TurnLease FIRST (blocking concurrent deletion), then offload validation & auto-pin off the event loop.
    lease = runtime.harness_sessions.register_turn(
        session_key,
        exchange_id,
        cancel,
        scope=eff_scope,
        target_run_id=initial_run_id,
        has_worker=True,
    )
    with editor.lock:
        editor.lease = lease

    try:
        dsh_provider, dsh_model, display_model, secrets_tuple, dsh_session_id, hydrated_updated = await asyncio.to_thread(
            _validate_and_resolve_turn,
            runtime,
            editor,
            lease,
            eff_scope,
            conversation_key,
            session_key,
            auto_pin_target,
        )
    except BaseException:
        runtime.harness_sessions.clear_turn(lease)
        raise

    if conversation_key:
        if hydrated_updated is not None:
            _publish_sse(
                runtime,
                "exchange",
                {"session_key": conversation_key, "phase": "session_updated", "session": hydrated_updated},
                key=conversation_key,
            )
        session_sync = getattr(runtime, "session_sync", None)
        if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
            session_sync.cancel_followup(conversation_key)
        if draft_snap is not None:
            runtime.harness_sessions.set_draft_context(
                conversation_key,
                draft_snap,
                selected_step=selected_step,
                selected_shot=selected_shot,
            )

    image_list = list(images)
    history_list = list(history)

    def run_driver(publish: Callable[[dict], None]) -> str:
        rows = recent_exchanges(runtime.root, conversation_key) if conversation_key else []
        prior = history_list or _history(rows)
        has_dyn_prompt = bool(getattr(runtime.dsh, "has_capability", lambda _: False)("dynamic_system_prompt"))
        note = _context_note(
            editor,
            prior_workspace=_prior_workspace(rows),
            prior_run_id=_prior_run_id(rows),
            dynamic_system_prompt=has_dyn_prompt,
        )
        return runtime.dsh.run_turn(
            editor,
            dsh_session_id,
            exchange_id,
            prompt,
            prior,
            publish,
            cancel,
            context_note=note,
            interactive_questions=bool(conversation_key),
            local_history=_direct_history(rows),
            command=command,
            provider=dsh_provider,
            model=dsh_model,
            images=[(ref.name, raw) for ref, raw in image_list],
        )

    def worker() -> None:
        _execute_turn_worker(
            runtime=runtime,
            editor=editor,
            lease=lease,
            stager=eff_stager,
            exchange_id=exchange_id,
            session_key=session_key,
            conversation_key=conversation_key,
            dsh_session_id=dsh_session_id,
            eff_scope=eff_scope,
            initial_run_id=initial_run_id,
            base_revision=base_revision,
            workspace=workspace,
            prompt=prompt,
            command=command,
            origin="studio",
            display_model=display_model,
            secrets_tuple=secrets_tuple,
            images=image_list,
            cancel=cancel,
            emit=emit,
            force_stage_composer=force_stage_composer,
            run_driver=run_driver,
            ephemeral_sse_key=ephemeral_sse_key,
        )

    thread = threading.Thread(target=worker, name="studio-dsh", daemon=True)
    lease.thread = thread
    try:
        thread.start()
    except BaseException:
        runtime.harness_sessions.clear_turn(lease)
        raise

    return {
        "ok": True,
        "turn_id": exchange_id,
        "session_key": session_key,
        "scope": eff_scope,
        "model": display_model,
    }


def run_projected_host_turn(runtime, stream) -> None:
    """Project an inbound host-originated or `/goal` continuation turn through the unified Studio pipeline."""
    dsh_session_id = str(stream.session_id or "").strip()
    turn_id = str(stream.turn_id or "").strip()
    cancel: threading.Event = stream.cancel
    started: dict[str, Any] = stream.started_event
    store = getattr(runtime, "harness_store", None)
    dsh = getattr(runtime, "dsh", None)
    if store is None or dsh is None or not dsh_session_id or not turn_id:
        if dsh is not None:
            dsh.drop_host_turn(dsh_session_id, turn_id)
        return

    session_row = store.resolve_session_by_dsh_id(dsh_session_id)
    if session_row is not None:
        conversation_key = session_row["key"]
    elif _is_valid_studio_key(dsh_session_id):
        conversation_key = dsh_session_id
    else:
        # Foreign non-Studio host session: ignore without mutating HarnessStore.
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return

    try:
        runtime.harness_sessions.wait_for_turn_slot(conversation_key, cancel=cancel, timeout=20.0)
    except HarnessError:
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return
    if stream.dropped.is_set():
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return

    session_row = store.resolve_session_by_dsh_id(dsh_session_id) or store.get_session(conversation_key)
    if session_row is not None:
        conversation_key = session_row["key"]
        eff_scope = session_row["scope"]
    else:
        if (
            runtime.harness_sessions.is_deleted_key(conversation_key)
            or store.is_pending_dsh_forget(conversation_key)
            or store.is_pending_dsh_forget(dsh_session_id)
        ):
            dsh.drop_host_turn(dsh_session_id, turn_id)
            return
        # Strictly reject keys absent from agent_sessions (zero ghost resurrection),
        # allowing only existing saved workflow runs whose default wr_* session has not yet been created.
        saved_probe = runtime.workflows.get_run(conversation_key) if RUN_ID_RE.fullmatch(conversation_key) else None
        if saved_probe is None:
            dsh.drop_host_turn(dsh_session_id, turn_id)
            return
        eff_scope = conversation_key

    # Symmetric live-writer dedup: skip host_turn only when that exact turn was already persisted
    # (or evicted past the 60-row cap), avoiding false drops on DSH's 0ms /goal race where
    # command/run=0, turn/start=1, command/done=2 advances last_dsh_seq=2 before Round 1 wakes.
    started_created_at = opt_nonneg_int(started.get("dsh_created_at"))
    started_start_seq = opt_nonneg_int(started.get("dsh_start_seq"))
    if started_created_at is not None and started_start_seq is not None:
        sync_state = store.get_session_sync_state(conversation_key)
        if (
            sync_state is not None
            and sync_state["dsh_created_at"] is not None
            and sync_state["last_dsh_seq"] is not None
            and sync_state["dsh_created_at"] == started_created_at
            and started_start_seq <= sync_state["last_dsh_seq"]
        ):
            existing_rows = recent_exchanges(runtime.root, conversation_key)
            already_recorded = any(
                r.get("dsh_start_seq") == started_start_seq
                and (r.get("dsh_created_at") is None or r.get("dsh_created_at") == started_created_at)
                for r in existing_rows
            )
            evicted_already = False
            if not already_recorded and len(existing_rows) >= RECENT_EXCHANGES_CAP:
                earliest_epoch_start = next(
                    (
                        opt_nonneg_int(r.get("dsh_start_seq"))
                        for r in existing_rows
                        if r.get("dsh_created_at") == started_created_at
                        and opt_nonneg_int(r.get("dsh_start_seq")) is not None
                    ),
                    None,
                )
                if earliest_epoch_start is not None and earliest_epoch_start > started_start_seq:
                    evicted_already = True
            if already_recorded or evicted_already:
                dsh.drop_host_turn(dsh_session_id, turn_id)
                return

    editor, base_revision = resolve_session_editor(
        runtime,
        session_row,
        fallback_key=conversation_key,
    )
    with editor.lock:
        initial_run_id = editor.run_id
        workspace = editor.workspace

    try:
        lease = runtime.harness_sessions.register_turn(
            conversation_key,
            turn_id,
            cancel,
            scope=eff_scope,
            target_run_id=initial_run_id,
            has_worker=True,
        )
    except HarnessError:
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return

    lease.thread = threading.current_thread()
    if not runtime.harness_sessions.can_persist(lease):
        runtime.harness_sessions.clear_turn(lease)
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return

    # Re-check session & target run AFTER TurnLease is registered so a concurrent
    # DELETE /runs/{id} or PATCH /target in the pre-lease window never executes stale state.
    latest_row = store.get_session(conversation_key)
    if session_row is not None and latest_row is None:
        runtime.harness_sessions.clear_turn(lease)
        dsh.drop_host_turn(dsh_session_id, turn_id)
        return
    if latest_row is not None and (
        session_row is None
        or latest_row.get("target") != session_row.get("target")
        or (initial_run_id and not runtime.workflows.get_run(initial_run_id))
    ):
        prev_run_id = initial_run_id
        editor, base_revision = resolve_session_editor(
            runtime,
            latest_row,
            fallback_key=conversation_key,
        )
        with editor.lock:
            new_run_id = editor.run_id
            workspace = editor.workspace
            if prev_run_id and new_run_id is None and editor.deleted_run_id is None:
                editor.deleted_run_id = prev_run_id
        if new_run_id != initial_run_id:
            if new_run_id:
                if not runtime.harness_sessions.bind_lease_target_run(lease, new_run_id):
                    runtime.harness_sessions.clear_turn(lease)
                    dsh.drop_host_turn(dsh_session_id, turn_id)
                    return
            else:
                runtime.harness_sessions.clear_lease_target_run(lease)
            initial_run_id = new_run_id
    elif initial_run_id and not runtime.workflows.get_run(initial_run_id):
        editor, base_revision = resolve_session_editor(
            runtime,
            latest_row or session_row,
            fallback_key=conversation_key,
        )
        with editor.lock:
            if editor.run_id is None and editor.deleted_run_id is None:
                editor.deleted_run_id = initial_run_id
            workspace = editor.workspace
        runtime.harness_sessions.clear_lease_target_run(lease)
        initial_run_id = None

    with editor.lock:
        editor.session_scope = eff_scope
        editor.cancel = cancel
        editor.lease = lease

    session_sync = getattr(runtime, "session_sync", None)
    if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
        session_sync.cancel_followup(conversation_key)

    raw_model = str(started.get("model") or "").strip()
    if raw_model:
        display_model = raw_model
    else:
        try:
            display_model = _resolve_model_for_turn(runtime)[2]
        except HarnessError:
            display_model = "host"

    prompt = str(started.get("user") or "").strip() or "继续对话"
    raw_origin = started.get("origin")
    origin = raw_origin if raw_origin in ("goal", "host", "retry") else "host"
    command = started.get("command") if isinstance(started.get("command"), dict) else None
    disc = threading.Event()
    disc.set()
    stager = _ComposerStager(editor, conversation_key, disc)

    _execute_turn_worker(
        runtime=runtime,
        editor=editor,
        lease=lease,
        stager=stager,
        exchange_id=turn_id,
        session_key=conversation_key,
        conversation_key=conversation_key,
        dsh_session_id=dsh_session_id,
        eff_scope=eff_scope,
        initial_run_id=initial_run_id,
        base_revision=base_revision,
        workspace=workspace,
        prompt=prompt,
        command=command,
        origin=origin,
        display_model=display_model,
        secrets_tuple=(),
        images=(),
        cancel=cancel,
        emit=lambda _ev: None,
        force_stage_composer=True,
        run_driver=lambda publish: dsh.consume_host_turn(
            editor,
            dsh_session_id,
            turn_id,
            publish,
            cancel,
            interactive_questions=True,
        ),
    )


async def turn_events(
    editor,
    prompt,
    base_revision,
    conversation_key=None,
    turn_id=None,
    history=(),
    *,
    session_scope=None,
    command=None,
    images=(),
):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    disconnected = threading.Event()
    stager = _ComposerStager(editor, conversation_key, disconnected)

    def emit(event):
        if not disconnected.is_set():
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                disconnected.set()
                if not conversation_key:
                    with editor.lock:
                        ev_cancel = getattr(editor, "cancel", None)
                    if ev_cancel is not None:
                        ev_cancel.set()

    try:
        await start_studio_turn(
            editor,
            prompt,
            base_revision,
            conversation_key,
            turn_id,
            history,
            session_scope=session_scope,
            command=command,
            images=images,
            on_wire_event=emit,
            disconnected=disconnected,
            stager=stager,
        )
    except HarnessError as exc:
        yield _error_event(exc)
        return

    done_sent = False
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=5)
            except TimeoutError:
                yield {"type": "heartbeat"}
                continue
            yield event
            if event["type"] in ("error", "done"):
                done_sent = event["type"] == "done"
                break
    finally:
        disconnected.set()
        if not done_sent and conversation_key:
            with editor.lock:
                has_patch = bool(editor.composer_patch)
            if has_patch:
                await asyncio.to_thread(stager.stage_if_needed, from_worker=False)
