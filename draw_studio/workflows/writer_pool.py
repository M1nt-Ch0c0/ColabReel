"""Bounded shutdown of background writers, using only the public futures API."""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor


class WriterPool:
    """Track accepted work through completion, including queued and cancelled writes."""

    def __init__(self, *, max_workers: int, thread_name_prefix: str):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
        self._changed = threading.Condition()
        self._pending: set[Future] = set()

    def submit(self, fn: Callable, *args) -> None:
        # Serialise submission against shutdown, including registering the future.
        with self._changed:
            future = self._pool.submit(fn, *args)
            self._pending.add(future)
        future.add_done_callback(self._finished)

    def _finished(self, future: Future) -> None:
        with self._changed:
            self._pending.discard(future)
            self._changed.notify_all()

    def shutdown(self, *, timeout: float, cancel_futures: bool = False) -> bool:
        with self._changed:
            # Cancellation can synchronously invoke _finished. Condition uses an RLock.
            self._pool.shutdown(wait=False, cancel_futures=cancel_futures)
            return self._changed.wait_for(lambda: not self._pending, timeout=max(0.0, timeout))
