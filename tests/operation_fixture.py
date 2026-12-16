"""Reusable fixtures and lock-ordering verification helpers for Operations concurrency tests."""
from __future__ import annotations

from contextlib import contextmanager
import io
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from tests.harness_fixture import local_runtime


def make_png_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (24, 120, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class RankedLockChecker:
    """Tracks per-thread lock acquisition order to catch lock inversions and I/O-under-lock bugs."""

    def __init__(self) -> None:
        self._tls = threading.local()
        self.violations: list[str] = []

    def _stack(self) -> list[tuple[int, str, int]]:
        stack = getattr(self._tls, "stack", None)
        if stack is None:
            stack = []
            self._tls.stack = stack
        return stack

    def held_locks(self) -> list[tuple[int, str]]:
        return [(rank, name) for rank, name, _ in self._stack()]

    def assert_unlocked(self, activity: str) -> None:
        held = self.held_locks()
        if held:
            msg = f"{activity} executed while holding locks: {held}"
            self.violations.append(msg)
            raise AssertionError(msg)

    def wrap(self, lock: Any, *, rank: int, name: str) -> "_TrackedLock":
        return _TrackedLock(self, lock, rank=rank, name=name)


class _TrackedLock:
    def __init__(self, checker: RankedLockChecker, inner: Any, *, rank: int, name: str) -> None:
        self._checker = checker
        self._inner = inner
        self._rank = rank
        self._name = name
        self._id = id(inner)

    def acquire(self, blocking: bool = True, timeout: float = -1):
        stack = self._checker._stack()
        reentrant = any(lock_id == self._id for _, _, lock_id in stack)
        if not reentrant and stack:
            max_rank = max(r for r, _, _ in stack)
            if self._rank <= max_rank:
                msg = f"Lock inversion: acquiring {self._name}(rank={self._rank}) while holding {self._checker.held_locks()}"
                self._checker.violations.append(msg)
                raise AssertionError(msg)
        ok = self._inner.acquire(blocking, timeout) if timeout != -1 else self._inner.acquire(blocking)
        if ok:
            stack.append((self._rank, self._name, self._id))
        return ok

    def release(self) -> None:
        stack = self._checker._stack()
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx][2] == self._id:
                stack.pop(idx)
                break
        self._inner.release()

    def _is_owned(self) -> bool:
        inner_check = getattr(self._inner, "_is_owned", None)
        if callable(inner_check):
            return bool(inner_check())
        return any(lock_id == self._id for _, _, lock_id in self._checker._stack())

    def _release_save(self):
        return self._inner._release_save()

    def _acquire_restore(self, state):
        return self._inner._acquire_restore(state)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@contextmanager
def instrumented_operation_env(root: Path):
    """Yield `(runtime, ops, checker)` with ranked lock wrappers installed across Studio/Store/HarnessStore/Operations."""
    with local_runtime(root) as runtime:
        checker = RankedLockChecker()
        studio = runtime.studio
        store = runtime.store
        hstore = runtime.harness_store
        ops = runtime.operations
        workflows = runtime.workflows

        workflows._lock = checker.wrap(workflows._lock, rank=20, name="WorkflowEngine._lock")
        wrapped_studio_lock = checker.wrap(studio._lock, rank=30, name="Studio._lock")
        studio._lock = wrapped_studio_lock
        studio._work = threading.Condition(wrapped_studio_lock)
        studio.colab.has_credentials = lambda: True
        store._lock = checker.wrap(store._lock, rank=40, name="Store._lock")
        hstore.lock = checker.wrap(hstore.lock, rank=50, name="HarnessStore.lock")

        orig_op_lock = ops._op_lock

        @contextmanager
        def checked_op_lock(op_id: str):
            stack = checker._stack()
            if stack:
                max_rank = max(r for r, _, _ in stack)
                if 5 <= max_rank:
                    msg = f"Lock inversion: acquiring op_lock({op_id}, rank=5) while holding {checker.held_locks()}"
                    checker.violations.append(msg)
                    raise AssertionError(msg)
            with orig_op_lock(op_id):
                stack.append((5, f"op_lock:{op_id}", hash(("op", op_id))))
                try:
                    yield
                finally:
                    stack.pop()

        ops._op_lock = checked_op_lock
        yield runtime, ops, checker


def seed_image_round(runtime: Any, *, prompt: str = "seeded frame", color: tuple[int, int, int] = (30, 140, 210)) -> str:
    tmp = runtime.root / f"seed_{id(color)}_{abs(hash(prompt)) % 100000}.png"
    tmp.write_bytes(make_png_bytes(color=color))
    try:
        return runtime.store.save(tmp, "image", {"prompt": prompt, "model": "qwen-2.1-bf16", "width": 128, "height": 128})
    finally:
        tmp.unlink(missing_ok=True)
