"""Active turn leases and the session and run lifecycle guards."""
from __future__ import annotations

import copy
import shutil
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import harness_paths
from .harness_errors import HarnessError
from .run_repository import RUN_ID_RE
from .session_history import recent_exchanges
from .session_targets import COMPOSER_KEY, DRAFT_KEY

DRAFT_TTL_SECONDS = 7 * 86400
_DRAFT_CONTEXT_CAP = 128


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

    def begin_close(self) -> None:
        with self.lock:
            self._closing = True
            for lease in self.active_turns.values():
                lease.cancel.set()

    def shutdown(self, *, wait_timeout: float = 15.0) -> bool:
        self.begin_close()
        with self.lock:
            leases = list(self.active_turns.values())
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        drained = True
        for lease in leases:
            if not lease.has_worker:
                continue
            remaining = deadline - time.monotonic()
            if not lease.done_event.wait(timeout=max(0.0, remaining)):
                drained = False
                continue
            thread = lease.thread
            if thread is not None and thread is not threading.current_thread() and thread.is_alive():
                rem_join = max(0.0, deadline - time.monotonic())
                thread.join(timeout=rem_join)
                if thread.is_alive():
                    drained = False
        return drained
