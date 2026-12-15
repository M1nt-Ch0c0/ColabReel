"""Shared cancellation-aware watch/poll helpers for workflow runs and Studio operations."""
from __future__ import annotations

import threading
import time
from typing import Callable, TypeVar

from .harness_errors import HarnessError

T = TypeVar("T")

_POLL_SCHEDULE_S = (0.05, 0.1, 0.2, 0.35, 0.5)


def is_canceled(*events: threading.Event | None) -> bool:
    return any(ev is not None and ev.is_set() for ev in events)


def wait_for_cancel(duration_s: float, *events: threading.Event | None) -> bool:
    """Sleep up to ``duration_s`` seconds, waking promptly if ANY cancel event fires."""
    active = [ev for ev in events if ev is not None]
    if not active:
        if duration_s > 0:
            time.sleep(duration_s)
        return False
    if len(active) == 1:
        return active[0].wait(max(0.0, duration_s))
    if any(ev.is_set() for ev in active):
        return True
    deadline = time.monotonic() + max(0.0, duration_s)
    # Two distinct events: wait in short bounded slices so neither event waits a full tick.
    while True:
        if any(ev.is_set() for ev in active):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if active[0].wait(min(0.05, remaining)):
            return True


def watch_until(
    snapshot: Callable[[], T],
    predicate: Callable[[T], bool],
    *,
    timeout_ms: int,
    cancels: tuple[threading.Event | None, ...] = (),
    clock: Callable[[], float] = time.monotonic,
    initial: T | None = None,
) -> tuple[T, bool]:
    """Poll ``snapshot`` until ``predicate`` matches, timeout expires, or a cancel event fires.

    Raises ``HarnessError("turn_stopped")`` whenever any cancel event is set.
    """
    if is_canceled(*cancels):
        raise HarnessError("turn_stopped")
    current = snapshot() if initial is None else initial
    if predicate(current):
        return current, True
    deadline = clock() + max(0, int(timeout_ms)) / 1000.0
    step_idx = 0
    while True:
        if is_canceled(*cancels):
            raise HarnessError("turn_stopped")
        remaining = deadline - clock()
        if remaining <= 0:
            return current, False
        interval = _POLL_SCHEDULE_S[min(step_idx, len(_POLL_SCHEDULE_S) - 1)]
        step_idx += 1
        if wait_for_cancel(min(interval, remaining), *cancels):
            raise HarnessError("turn_stopped")
        if is_canceled(*cancels):
            raise HarnessError("turn_stopped")
        current = snapshot()
        if predicate(current):
            return current, True
