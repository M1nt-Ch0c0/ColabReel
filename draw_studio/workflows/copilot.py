"""Drive workflow & composer assistant turns via the persistent host assistant bridge."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import secrets
import shutil
import threading
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from ..logs import redact_secrets
from . import harness_paths
from .agent_tools import EditorTools
from .chat_images import image_folder, prune_images, save_images
from .composer_sessions import stage_composer
from .dsh_daemon import TURN_IDLE_SECONDS
from .harness_errors import HarnessError, host_disconnected_error
from .harness_telemetry import TurnTelemetry

DRAFT_KEY = re.compile(r"wr_[a-f0-9]{32}")
COMPOSER_KEY = re.compile(r"cr_[a-f0-9]{32}")
AGENT_SESSION_KEY = re.compile(r"as_[a-f0-9]{32}")
DRAFT_TTL_SECONDS = 7 * 86400
_PERSISTED_ERROR_REASONS = frozenset({
    "session_archived", "session_blocked", "turn_blocked",
    "question_expired", "host_disconnected", "host_offline", "mid_turn_disconnect",
})
log = logging.getLogger(__name__)


def _error_event(exc: HarnessError) -> dict:
    event = exc.event()
    reason = exc.details.get("reason")
    if "reason" not in event and isinstance(reason, str) and reason in _PERSISTED_ERROR_REASONS:
        event["reason"] = reason
    return event


@dataclass(slots=True)
class TurnLease:
    """Identity-checked lease for an active assistant or prompt turn."""

    key: str
    scope: str
    generation: int
    turn_id: str
    cancel: threading.Event
    done_event: threading.Event = field(default_factory=threading.Event)
    has_worker: bool = False
    thread: threading.Thread | None = None
    scope_deleted_generation: int = 0
    orig_scope: str = ""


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
    return valid[-24:]


def recent_exchanges(root, key):
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a list of exchanges")
        return [{**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]}
                for row in rows[-24:] if isinstance(row, dict) and row.get("state") in {"done", "error", "stopped"}
                and all(isinstance(row.get(k), str) for k in ("id", "user", "answer"))
                and isinstance(row.get("tools"), list)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("Could not read workflow conversation history")
        return []


def _remember(root, key, exchange):
    existing = _load_recent_exchanges_strict(root, key)
    directory = harness_paths.private_dir(harness_paths.profile_home(root) / "conversations") / key
    harness_paths.private_dir(directory)
    rows = [*existing[-23:], exchange]
    harness_paths.write_private(
        directory / "recent.json",
        json.dumps(rows, ensure_ascii=False),
    )
    prune_images(root, key, rows, history_loaded=True)


_FORKED_EXCHANGE_KEEP_FIELDS = (
    "id",
    "user",
    "answer",
    "tools",
    "state",
    "attachments",
    "command",
    "questions",
    "created_run_id",
    "error_code",
    "error_reason",
    "direct",
    "instructions",
)


def _sanitize_forked_exchange(row: dict) -> dict:
    clean = {k: row[k] for k in _FORKED_EXCHANGE_KEEP_FIELDS if k in row}
    clean["tools"] = [dict(tool) for tool in row.get("tools", ()) if isinstance(tool, dict)]
    if isinstance(row.get("attachments"), list):
        clean["attachments"] = [dict(att) for att in row["attachments"] if isinstance(att, dict)]
    if isinstance(row.get("questions"), list):
        clean["questions"] = [dict(q) for q in row["questions"] if isinstance(q, dict)]
    return clean


def _write_copied_conversation(root, source_key: str, target_key: str, rows: list[dict]) -> None:
    copied = rows[-24:]
    directory = harness_paths.private_dir(harness_paths.profile_home(root) / "conversations") / target_key
    harness_paths.private_dir(directory)
    src_images = image_folder(root, source_key)
    dst_images: Path | None = None
    for row in copied:
        for att in row.get("attachments", ()):
            if not isinstance(att, dict) or not isinstance(att.get("id"), str):
                continue
            src_file = src_images / att["id"]
            if not src_file.is_file():
                continue
            if dst_images is None:
                dst_images = harness_paths.private_dir(image_folder(root, target_key))
            dst_file = dst_images / att["id"]
            if not dst_file.exists():
                harness_paths.write_private_bytes(dst_file, src_file.read_bytes())
    harness_paths.write_private(
        directory / "recent.json",
        json.dumps(copied, ensure_ascii=False),
    )
    prune_images(root, target_key, copied, history_loaded=True)


def _fork_session_to_created_run(
    runtime,
    *,
    source_key: str,
    source_dsh_session_id: str,
    created_run_id: str,
    prompt_title: str,
    preview_text: str,
) -> str | None:
    """Fork the host DSH session (unlocked, post-turn) and persist a continuable session for `created_run_id`."""
    store = getattr(runtime, "harness_store", None)
    workflows = getattr(runtime, "workflows", None)
    if store is None or workflows is None:
        return None
    created_run = workflows.get_run(created_run_id)
    if not created_run:
        return None
    fallback_title = prompt_title or str((created_run.get("workflow") or {}).get("name") or "")[:48]

    with runtime.harness_sessions.finalization_gate(source_key):
        source_rows = [
            _sanitize_forked_exchange(r)
            for r in recent_exchanges(runtime.root, source_key)
            if not r.get("background")
        ]
    if not source_rows:
        return None

    dsh = getattr(runtime, "dsh", None)
    fork_fn = getattr(dsh, "fork_session", None)
    forked_dsh_id: str | None = None
    if callable(fork_fn):
        try:
            forked_dsh_id = fork_fn(source_dsh_session_id)
        except Exception as exc:
            log.warning("Host session fork failed for %s (%s)", source_dsh_session_id, type(exc).__name__)
            forked_dsh_id = None

    committed = False
    target_key: str | None = None
    try:
        with runtime.harness_sessions.reserve_scope(created_run_id):
            if not workflows.get_run(created_run_id):
                return None
            forked_session = store.create_session(
                scope=created_run_id,
                workspace="workflow",
                run_id=created_run_id,
                title=fallback_title,
                activate=True,
                message_count=len(source_rows),
                preview=preview_text,
                dsh_session_id=forked_dsh_id,
            )
            target_key = forked_session["key"]
            with runtime.harness_sessions.finalization_gate(target_key):
                _write_copied_conversation(runtime.root, source_key, target_key, source_rows)
            committed = True
    except Exception as exc:
        log.warning("Could not persist forked session for run %s (%s)", created_run_id, type(exc).__name__)
    finally:
        if not committed and forked_dsh_id and dsh is not None:
            try:
                dsh.forget(forked_dsh_id)
            except Exception:
                log.debug("Cleanup forget skipped for uncommitted fork %s", forked_dsh_id)
    return target_key if committed else None


def _history(rows):
    return [msg for row in rows if row["state"] == "done" and not row.get("background")
            for msg in ({"role": "user", "text": row["user"][:3000]},
                        {"role": "assistant", "text": row["answer"][:3000]}) if msg["text"].strip()][-12:]


def _direct_history(rows):
    # Native host already owns past native turns. Only forward subsequent Studio-provider exchanges.
    rows = [row for row in rows if not row.get("background")]
    start = len(rows)
    while start and (rows[start - 1].get("direct") or rows[start - 1]["state"] != "done"):
        start -= 1
    return _history(rows[start:])


def _has_interactive_exchanges(root, key: str) -> bool:
    return any(not row.get("background") and "instructions" not in row for row in recent_exchanges(root, key))


@cache
def _workbench_skill(workflow: bool) -> str:
    folder = Path(__file__).with_name("skills") / "colabreel-workbench"
    skill = (folder / "SKILL.md").read_text(encoding="utf-8")
    section = (folder / ("workflow.md" if workflow else "composer.md")).read_text(encoding="utf-8")
    return f'<skill_content name="colabreel-workbench">\n{skill}\n{section}</skill_content>'


def _context_note(editor) -> str:
    parts = [f"工作区={editor.workspace}"]
    if editor.run_id:
        parts.append(f"运行={editor.run_id}")
    if editor.selected:
        parts.append(f"选中节点={editor.selected}")
    if editor.selected_shot:
        parts.append(f"选中镜头={editor.selected_shot}")
    # The plugin prepends this to the new host message, including on session reuse.
    return "，".join(parts) + "\n\n" + _workbench_skill(editor.workspace == "workflow")


class HarnessSessions:
    """Coordinate TurnLeases, deletion reservations, and finalization gates against resurrection races."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active_turns: dict[str, TurnLease] = {}
        self.prompt_exchanges: dict[str, dict] = {}
        self.shot_rewrites: Counter[str] = Counter()
        self._generations: dict[str, int] = {}
        self._deleted_generations: dict[str, int] = {}
        self._deleting: Counter[str] = Counter()
        self._scope_reservations: Counter[str] = Counter()
        self._closing: bool = False
        self._fin_locks_guard = threading.Lock()
        self._fin_locks: dict[str, list] = {}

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
        """Reserve scope/key against concurrent deletion while selecting or creating a session."""
        reserved = sorted({k for k in keys if isinstance(k, str) and k})
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if any(self._deleting.get(k, 0) > 0 for k in reserved):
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

    def register_turn(
        self,
        key: str,
        turn_id: str | None,
        cancel: threading.Event,
        exchange=None,
        *,
        scope: str | None = None,
        has_worker: bool = False,
    ) -> TurnLease:
        eff_scope = scope or key
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if self._deleting.get(key, 0) > 0 or self._deleting.get(eff_scope, 0) > 0:
                raise HarnessError("session_busy")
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
                orig_scope=eff_scope,
            )
            self.active_turns[key] = lease
            if exchange is not None:
                self.prompt_exchanges[key] = exchange
            return lease

    @contextmanager
    def track_shot_rewrite(self, key: str, *, scope: str | None = None):
        eff_scope = scope or key
        with self.lock:
            if self._closing:
                raise HarnessError("busy", message="服务正在关闭，请稍后再试")
            if self._deleting.get(key, 0) > 0 or self._deleting.get(eff_scope, 0) > 0:
                raise HarnessError("session_busy")
            self.shot_rewrites[key] += 1
        try:
            yield
        finally:
            with self.lock:
                self.shot_rewrites[key] -= 1
                if not self.shot_rewrites[key]:
                    del self.shot_rewrites[key]

    def timeline_activity(self, key: str):
        with self.lock:
            return self.prompt_exchanges.get(key), key in self.active_turns or key in self.shot_rewrites

    def publish_exchange(self, key: str, exchange: dict, *, lease: TurnLease | None = None):
        with self.lock:
            if lease is not None and self.active_turns.get(key) is not lease:
                return
            self.prompt_exchanges[key] = exchange

    def _can_persist_locked(self, lease: TurnLease) -> bool:
        if self._deleting.get(lease.key, 0) > 0 or self._deleting.get(lease.scope, 0) > 0:
            return False
        if lease.generation <= self._deleted_generations.get(lease.key, 0):
            return False
        return self._deleted_generations.get(lease.scope, 0) <= lease.scope_deleted_generation

    def rebind_lease_scope(self, lease: TurnLease, new_scope: str) -> bool:
        """Atomically rebind an active TurnLease to a promoted run scope (isolated lock only)."""
        if not isinstance(new_scope, str) or not new_scope:
            return False
        with self.lock:
            if self.active_turns.get(lease.key) is not lease or not self._can_persist_locked(lease):
                return False
            if lease.scope == new_scope:
                return True
            if self._deleting.get(new_scope, 0) > 0:
                return False
            lease.scope = new_scope
            lease.scope_deleted_generation = self._deleted_generations.get(new_scope, 0)
            return True

    def can_persist(self, lease: TurnLease) -> bool:
        """Return True iff the lease's key/scope has not been deleted since this lease was registered."""
        with self.lock:
            return self._can_persist_locked(lease)

    def clear_turn(self, key_or_lease: str | TurnLease):
        lease_to_signal: TurnLease | None = None
        with self.lock:
            if isinstance(key_or_lease, TurnLease):
                lease = key_or_lease
                if self.active_turns.get(lease.key) is lease:
                    self.active_turns.pop(lease.key, None)
                    self.prompt_exchanges.pop(lease.key, None)
                lease_to_signal = lease
            else:
                lease_to_signal = self.active_turns.pop(key_or_lease, None)
                self.prompt_exchanges.pop(key_or_lease, None)
        if lease_to_signal is not None:
            lease_to_signal.done_event.set()

    def interrupt(self, key: str, turn_id: str) -> bool:
        with self.lock:
            lease = self.active_turns.get(key)
            if not lease or lease.turn_id != turn_id:
                return False
            lease.cancel.set()
        return True

    def is_turn_active(self, key: str) -> bool:
        with self.lock:
            return (
                key in self.active_turns
                or key in self.shot_rewrites
                or any(key in (lease.scope, lease.orig_scope) for lease in self.active_turns.values())
            )

    def active_keys(self) -> set[str]:
        with self.lock:
            return (
                self.active_turns.keys()
                | self.shot_rewrites.keys()
                | self._scope_reservations.keys()
                | {lease.scope for lease in self.active_turns.values() if lease.scope}
                | {lease.orig_scope for lease in self.active_turns.values() if lease.orig_scope}
            )

    @contextmanager
    def deletion_guard(self, keys: Iterable[str]):
        """Atomically reserve keys/scopes against new turns, rejecting active turns with 409 session_busy."""
        key_set = sorted({k for k in keys if k})
        key_lookup = set(key_set)
        with self.lock:
            if any(
                k in self.active_turns
                or k in self.shot_rewrites
                or self._scope_reservations.get(k, 0) > 0
                or self._deleting.get(k, 0) > 0
                for k in key_lookup
            ):
                raise HarnessError("session_busy")
            if any(
                lease.scope in key_lookup or (lease.orig_scope and lease.orig_scope in key_lookup)
                for lease in self.active_turns.values()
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
                    or any(key in (lease.scope, lease.orig_scope) for lease in self.active_turns.values())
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
                        or any(key in (lease.scope, lease.orig_scope) for lease in self.active_turns.values())
                    ):
                        return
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
            # Always release _deleting even if wait_timeout expires; _deleted_generations
            # already blocks the slow worker from resurrecting this key.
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
    """Prefer connected host active model; fall back to legacy Studio provider if configured."""
    dsh = getattr(runtime, "dsh", None)
    if dsh is None or not dsh.connected:
        raise host_disconnected_error()
    st = dsh.status(wait=False)
    dm = st.get("default_model") or {}
    if st.get("routable") and dm.get("provider") and dm.get("model"):
        return None, None, str(dm["model"]), ()
    llm = getattr(runtime.studio, "llm", None)
    if llm is not None:
        try:
            provider, model = llm.resolve()
            return f"studio-{provider.id}", model, model, (provider.key,)
        except ValueError:
            pass
    raise HarnessError("model_unconfigured")


def run_prompt_turn(runtime, conversation, guide, user, images, model, *, timeout, direct=None, native_provider=None):
    """Submit a writing request to the selected conversation and keep its answer for the caller."""
    store = runtime.harness_store
    turn_id = secrets.token_hex(16)
    cancel = threading.Event() if conversation.cancel is None else conversation.cancel
    text = f"{conversation.title}\n\n{user}"
    row = {"id": turn_id, "user": text, "instructions": guide, "images": [label for label, _ in images],
           "answer": "", "tools": [], "state": "working"}
    if conversation.parallel_step:
        row["background"] = True
        if conversation.step_id:
            row["step_id"] = conversation.step_id
    if conversation.proposal_id:
        row["proposal_ids"] = [conversation.proposal_id]
    if direct:
        row["direct"] = True

    # Reserve scope/key BEFORE session selection so concurrent DELETE cannot race selection -> registration,
    # then acquire TurnLease and revalidate the selected session/run under the lease (including scope-equal cr_*/wr_* keys).
    with runtime.harness_sessions.reserve_scope(conversation.scope, conversation.key):
        workflows = getattr(runtime, "workflows", None)
        if conversation.run_id and workflows is not None and not workflows.get_run(conversation.run_id):
            raise HarnessError("not_found")
        if conversation.key:
            key = conversation.key
        else:
            key = store.prompt_session(conversation.scope, conversation.workspace, conversation.run_id)
            if conversation.parallel_step and (
                _has_interactive_exchanges(runtime.root, key)
                or runtime.harness_sessions.is_turn_active(key)
            ):
                key = store.background_session(
                    conversation.scope, conversation.workspace, conversation.run_id, conversation.title
                )
        try:
            lease = runtime.harness_sessions.register_turn(
                key, turn_id, cancel, row, scope=conversation.scope, has_worker=True,
            )
        except HarnessError as exc:
            if exc.code != "busy" or not conversation.parallel_step:
                raise
            # A native chat accepts one turn at a time. Keep simultaneous node turns in
            # separate chats under the same run without changing the selected chat.
            key = store.create_session(scope=conversation.scope, workspace=conversation.workspace,
                                       run_id=conversation.run_id, title=conversation.title,
                                       activate=False, background=True)["key"]
            lease = runtime.harness_sessions.register_turn(
                key, turn_id, cancel, row, scope=conversation.scope, has_worker=True,
            )
        try:
            if not runtime.harness_sessions.can_persist(lease):
                raise HarnessError("session_busy")
            if conversation.run_id and workflows is not None and not workflows.get_run(conversation.run_id):
                raise HarnessError("not_found")
            current = store.get_session(key)
            if current is None or current["scope"] != conversation.scope:
                raise HarnessError("session_busy")
        except BaseException:
            runtime.harness_sessions.clear_turn(lease)
            raise
    conversation.key = key
    finished = {**row, "state": "error", "answer": ""}
    try:
        rows = [] if conversation.parallel_step else recent_exchanges(runtime.root, key)
        prior = _history(rows)
        if cancel.is_set():
            raise HarnessError("turn_stopped", status=409)
        if direct:
            answer = direct(prior)
        else:
            snapshot = {"topic": "", "workflow": {"name": conversation.title, "steps": []}}
            editor = EditorTools(runtime, snapshot, selected=conversation.step_id, run_id=conversation.run_id,
                                 scope=key, workspace=conversation.workspace)
            editor.writing_only = True

            chars = 0

            def on_event(event):
                nonlocal model, chars
                if event["type"] == "session" and event.get("model"):
                    model = event["model"]
                    if conversation.on_progress:
                        conversation.on_progress(model, chars)
                elif event["type"] == "text_delta" and event.get("text"):
                    chars += len(event["text"])
                    if conversation.on_progress:
                        conversation.on_progress(model, chars)

            idle_seconds = min(float(timeout), TURN_IDLE_SECONDS) if conversation.parallel_step else float(timeout)
            dsh_session_id = store.resolve_dsh_session_id(key)
            answer = runtime.dsh.run_turn(editor, dsh_session_id, turn_id, text + "\n\n写作要求\n" + guide,
                                          prior, on_event, cancel, images=images, timeout_seconds=idle_seconds,
                                          # Nested prompt rewrites keep a fixed cap; parallel workflow steps
                                          # retain the idle window while allowing their own total timeout ceiling.
                                          max_seconds=timeout,
                                          context_note="当前是提示词写作回合。使用随消息提供的素材和要求直接回复成稿。",
                                          local_history=_direct_history(rows), provider=native_provider,
                                          model=model if native_provider else None)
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
            if isinstance(reason, str) and reason in _PERSISTED_ERROR_REASONS:
                finished["error_reason"] = reason
        if isinstance(exc, HarnessError) and exc.code == "turn_stopped":
            raise HarnessError("turn_stopped", status=409) from exc
        raise
    finally:
        try:
            with runtime.harness_sessions.finalization_gate(key):
                if runtime.harness_sessions.can_persist(lease):
                    current = store.get_session(key)
                    if current is not None and current["scope"] == conversation.scope:
                        _remember(runtime.root, key, finished)
                        preview = (
                            f"步骤「{conversation.title or conversation.step_id}」已完成"
                            if conversation.parallel_step and finished["state"] == "done"
                            else finished["answer"]
                        )
                        store.touch_session(
                            key,
                            scope=conversation.scope,
                            workspace=conversation.workspace,
                            run_id=conversation.run_id,
                            title=conversation.title,
                            preview=preview,
                            increment_count=True,
                            activate=False,
                            background=bool(conversation.parallel_step and key != conversation.scope),
                            create_if_missing=False,
                        )
        except (OSError, ValueError) as exc:
            log.warning("Could not persist prompt conversation history (%s)", type(exc).__name__)
        finally:
            runtime.harness_sessions.clear_turn(lease)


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
    queue = asyncio.Queue()
    cancel, disconnected = threading.Event(), threading.Event()
    composer_lock = threading.Lock()
    composer_state = "unready"  # unready -> ready -> staging -> staged | failed
    composer_staged_revision: str | None = None

    def stage_composer_if_needed(*, from_worker: bool = False) -> str | None:
        nonlocal composer_state, composer_staged_revision
        store = getattr(editor.runtime, "harness_store", None)
        if not (conversation_key and editor.composer_patch and store is not None):
            return None
        with composer_lock:
            if from_worker:
                if composer_state == "unready":
                    composer_state = "ready"
                if composer_state in ("staging", "staged"):
                    return composer_staged_revision
                if not (getattr(editor, "composer_client", "") or disconnected.is_set()):
                    return None
                composer_state = "staging"
            else:
                if composer_state != "ready":
                    return composer_staged_revision if composer_state == "staged" else None
                composer_state = "staging"
        try:
            staged_rev = stage_composer(store, conversation_key, editor.composer_patch)
        except Exception as exc:
            with composer_lock:
                composer_state = "failed"
            editor.runtime.log(f"后台同步创作台修改失败 ({type(exc).__name__})")
            return None
        with composer_lock:
            composer_staged_revision = staged_rev
            composer_state = "staged"
        return staged_rev

    def emit(event):
        if not disconnected.is_set():
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                disconnected.set()
                if not conversation_key:
                    cancel.set()

    runtime = editor.runtime
    exchange_id = turn_id or secrets.token_hex(16)
    session_key = conversation_key or ("once-" + secrets.token_hex(16))
    initial_run_id = getattr(editor, "initial_run_id", editor.run_id)
    eff_scope = session_scope or initial_run_id or session_key
    if editor.revision is None and base_revision is not None:
        editor.revision = base_revision
    editor.session_scope = eff_scope
    editor.cancel = cancel

    # Register TurnLease FIRST (blocking concurrent deletion), then offload SQLite/run validation off the event loop.
    try:
        lease = runtime.harness_sessions.register_turn(
            session_key, exchange_id, cancel, scope=eff_scope, has_worker=True,
        )
    except HarnessError as exc:
        yield _error_event(exc)
        return
    editor.lease = lease

    def _validate_and_resolve_turn():
        resolved = _resolve_model_for_turn(runtime)
        if editor.run_id:
            if not runtime.workflows.get_run(editor.run_id):
                raise HarnessError("not_found")
        elif editor.workspace == "workflow":
            draft_check_key = eff_scope if DRAFT_KEY.fullmatch(eff_scope) else conversation_key
            if draft_check_key and runtime.workflows.get_run(draft_check_key):
                raise HarnessError("draft_already_saved", details={"run_id": draft_check_key})
        if not runtime.harness_sessions.can_persist(lease):
            raise HarnessError("session_busy")
        store = getattr(runtime, "harness_store", None)
        resolved_dsh_sid = (
            store.resolve_dsh_session_id(conversation_key)
            if conversation_key and store is not None
            else session_key
        )
        return (*resolved, resolved_dsh_sid)

    try:
        dsh_provider, dsh_model, display_model, secrets_tuple, dsh_session_id = await asyncio.to_thread(_validate_and_resolve_turn)
    except HarnessError as exc:
        runtime.harness_sessions.clear_turn(lease)
        yield _error_event(exc)
        return
    except BaseException:
        runtime.harness_sessions.clear_turn(lease)
        raise

    def worker():
        tools_used = []
        live_tools = []
        live_questions = []
        metrics = None
        row = {"id": exchange_id, "user": prompt, "answer": "", "tools": tools_used, "state": "working"}
        edits_flushed = False

        def flush_workflow_edits():
            nonlocal edits_flushed
            edits_flushed = True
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

        def record_operations():
            touched = editor.operation_ids.copy()
            row["operation_ids"] = list(dict.fromkeys(touched))
            # Preserve the last touch separately for older timeline readers.
            row["operation_id"] = touched[-1] if touched else None

        def publish_snapshot():
            if not conversation_key:
                return
            record_operations()
            snapshot = {
                **row,
                "tools": [dict(tool) for tool in live_tools],
                "operation_ids": list(row.get("operation_ids", ())),
                "proposal_ids": list(dict.fromkeys(editor.proposal_ids))[-2:],
                "questions": [dict(batch) for batch in live_questions],
            }
            if getattr(editor, "created_run_id", None):
                snapshot["created_run_id"] = editor.created_run_id
            runtime.harness_sessions.publish_exchange(session_key, snapshot, lease=lease)

        result: dict = HarnessError("internal_error").event()
        try:
            editor.model = display_model
            metrics = TurnTelemetry(runtime, exchange_id, editor.scope, display_model, secrets=secrets_tuple)

            if conversation_key:
                if images:
                    with runtime.harness_sessions.finalization_gate(conversation_key):
                        if runtime.harness_sessions.can_persist(lease):
                            save_images(runtime.root, conversation_key, images)
                    row["attachments"] = [ref.model_dump() for ref, _ in images]
                publish_snapshot()
            emit({"type": "started", "model": display_model})

            def publish(event):
                event_type = event["type"]
                if event_type == "text_delta":
                    row["answer"] += event["text"]
                if event_type == "session" and event.get("model"):
                    editor.model = event["model"]
                if event_type in ("tool", "_usage"):
                    metrics.observe(event)
                    if event_type == "_usage":
                        return
                    entry = {k: event[k] for k in ("name", "op", "ok", "call_id", "code") if k in event}
                    call_id = entry.get("call_id")
                    index = next((i for i, item in enumerate(live_tools) if call_id and item.get("call_id") == call_id), -1)
                    if index < 0:
                        live_tools.append(entry)
                    else:
                        live_tools[index] = entry
                    if event["ok"] is not None:
                        tools_used.append({k: event[k] for k in ("name", "op", "ok") if k in event})
                if event_type == "question":
                    req_id = event.get("request_id")
                    batch = {k: event[k] for k in ("request_id", "questions") if k in event}
                    live_questions[:] = [q for q in live_questions if q.get("request_id") != req_id] + [batch]
                if event_type == "question_resolved":
                    req_id = event.get("request_id")
                    live_questions[:] = [
                        {**q, "outcome": event.get("outcome"), "answers": event.get("answers")}
                        if q.get("request_id") == req_id else q
                        for q in live_questions
                    ]
                operations_changed = bool(event.get("operations"))
                if operations_changed:
                    record_operations()
                if conversation_key and (
                    event_type in ("text_delta", "tool", "question", "question_resolved") or operations_changed
                ):
                    publish_snapshot()
                emit({key: value for key, value in event.items() if key != "_proposal_id"})

            rows = recent_exchanges(runtime.root, conversation_key) if conversation_key else []
            prior = list(history) or _history(rows)

            answer = runtime.dsh.run_turn(
                editor,
                dsh_session_id,
                exchange_id,
                prompt,
                prior,
                publish,
                cancel,
                context_note=_context_note(editor),
                interactive_questions=bool(conversation_key),
                local_history=_direct_history(rows),
                command=command,
                provider=dsh_provider,
                model=dsh_model,
                images=[(ref.name, raw) for ref, raw in images],
            )
            if cancel.is_set():
                raise HarnessError("turn_stopped")
            # Older hosts can acknowledge a blocked turn with an empty success.
            if not answer.strip():
                if not tools_used:
                    raise HarnessError("model_error")
                # A model can exhaust its output after seeing the writing materials.
                if not editor.proposal_ids and any(t["ok"] and t["name"] == "studio_rewrite_prompt" for t in tools_used):
                    answer = "已读取改写素材，候选稿还没生成。请发一条消息继续改写。"
            proposal_ids = list(dict.fromkeys(editor.proposal_ids))[-2:]
            store = getattr(runtime, "harness_store", None)
            proposals = [store.public_proposal(p) for pid in proposal_ids if store and (p := store.get_proposal(pid))]
            record_operations()
            operations = [runtime.operations.get(oid) for oid in row["operation_ids"]]
            created_run_id = getattr(editor, "created_run_id", None)
            open_run_id = created_run_id if created_run_id and created_run_id != initial_run_id else None

            # Persist workflow edits and record explicit save outcomes (never silently swallowed).
            saved_run, outcome, dirty_snap, cur_base_rev, _ = flush_workflow_edits()
            editor_saved = outcome.get("editor_saved") if outcome else None
            editor_conflict = outcome.get("editor_conflict") if outcome else None
            saved_editor_revision = outcome.get("editor_revision") if outcome else None
            editor_error_code = outcome.get("editor_error_code") if outcome else None
            edits_persisted = saved_run is not None or editor_saved is True

            composer_patch_revision = stage_composer_if_needed(from_worker=True)
            result = {
                "type": "done",
                "message": answer,
                "proposals": proposals,
                "operations": operations,
                "composer_patch": editor.composer_patch,
                **({"composer_patch_revision": composer_patch_revision} if composer_patch_revision else {}),
                "mask_editor": editor.mask_editor,
                "run_updated": editor.run_updates,
                "refresh_run": editor.refresh_run or edits_persisted,
                "refresh_library": editor.refresh_library or edits_persisted,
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
            try:
                if result.get("type") == "error":
                    if not edits_flushed:
                        err_saved_run, err_out, err_dirty, err_base_rev, err_run_id = flush_workflow_edits()
                        err_saved = err_out.get("editor_saved") if err_out else None
                        err_rev = err_out.get("editor_revision") if err_out else None
                        if err_saved is not None:
                            result.update(editor_saved=err_saved, editor_conflict=err_out.get("editor_conflict"), editor_error_code=err_out.get("editor_error_code"))
                            if err_rev is not None:
                                result["editor_revision"] = err_rev
                        if err_saved_run is not None or err_saved is True:
                            editor.refresh_run = editor.refresh_library = True
                            if err_rev or err_base_rev:
                                result["base_revision"] = err_rev or err_base_rev
                        elif (err_saved is False or (not err_run_id and editor.workspace == "workflow")) and err_dirty is not None:
                            result["editor"] = err_dirty
                            if err_base_rev is not None:
                                result["base_revision"] = err_base_rev
                    if editor.run_updates:
                        result["run_updated"] = editor.run_updates
                    if editor.refresh_run:
                        result["refresh_run"] = True
                    if editor.refresh_library:
                        result["refresh_library"] = True
                    if getattr(editor, "created_run_id", None):
                        result["created_run_id"] = editor.created_run_id
                        if editor.created_run_id != initial_run_id:
                            result["open_run_id"] = editor.created_run_id

                if conversation_key:
                    if result["type"] == "done":
                        row.update(state="done", answer=result["message"])
                        if result.get("run_request") is not None:
                            row["run_request"] = result["run_request"]
                    else:
                        row.update(state="stopped" if result["code"] == "turn_stopped" else "error", error_code=result["code"])
                        reason = result.get("reason")
                        if isinstance(reason, str) and reason in _PERSISTED_ERROR_REASONS:
                            row["error_reason"] = reason
                    if result.get("editor") is not None and (not editor.run_id and editor.workspace == "workflow" or result.get("editor_saved") is False):
                        row["editor"] = result["editor"]
                    for key_name in ("editor_saved", "editor_conflict", "editor_revision", "editor_error_code"):
                        if key_name in result:
                            row[key_name] = result[key_name]
                    if result.get("base_revision") is not None:
                        row["base_revision"] = result["base_revision"]
                    record_operations()
                    row["proposal_ids"] = list(dict.fromkeys(editor.proposal_ids))[-2:]
                    if live_questions:
                        row["questions"] = [
                            dict(batch) if batch.get("outcome") else {**batch, "outcome": "cancelled"}
                            for batch in live_questions
                        ]
                    if getattr(editor, "created_run_id", None):
                        row["created_run_id"] = editor.created_run_id
                    persisted_source = False
                    persisted_scope = eff_scope
                    try:
                        with runtime.harness_sessions.finalization_gate(conversation_key):
                            if runtime.harness_sessions.can_persist(lease):
                                _remember(runtime.root, conversation_key, row)
                                persisted_source = True
                                if row.get("attachments"):
                                    result["attachments"] = row["attachments"]
                                store = getattr(runtime, "harness_store", None)
                                if store is not None:
                                    with runtime.harness_sessions.lock:
                                        target_scope = lease.scope
                                    persisted_scope = target_scope
                                    target_run_id = editor.run_id or getattr(editor, "promoted_run_id", None)
                                    preview_arg = row["answer"] if (result["type"] == "done" or row["answer"]) else None
                                    touched = store.touch_session(
                                        conversation_key, scope=target_scope,
                                        workspace=editor.workspace, run_id=target_run_id, title=prompt.strip()[:48],
                                        preview=preview_arg, increment_count=True, activate=True,
                                    )
                                    emit({"type": "session", "key": conversation_key, "title": touched["title"]})
                    except Exception as exc:
                        runtime.log(f"助手对话记录保存失败 ({type(exc).__name__})")
                    created_run_for_handoff = getattr(editor, "created_run_id", None)
                    if (
                        persisted_source
                        and created_run_for_handoff
                        and created_run_for_handoff != persisted_scope
                    ):
                        _fork_session_to_created_run(
                            runtime,
                            source_key=conversation_key,
                            source_dsh_session_id=dsh_session_id,
                            created_run_id=created_run_for_handoff,
                            prompt_title=prompt.strip()[:48],
                            preview_text=row["answer"],
                        )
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
                    runtime.harness_sessions.clear_turn(lease)
                    emit(result)

    thread = threading.Thread(target=worker, name="studio-dsh", daemon=True)
    lease.thread = thread
    try:
        thread.start()
    except BaseException:
        runtime.harness_sessions.clear_turn(lease)
        raise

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
        if not done_sent and conversation_key and editor.composer_patch:
            await asyncio.to_thread(stage_composer_if_needed, from_worker=False)
        if not conversation_key:
            cancel.set()
