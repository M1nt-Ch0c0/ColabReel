"""Flat, dependency-free notebook event envelope and job-scoped producer."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import threading

PREFIX = "COLABREEL_EVENT "
VERSION = 1
REF_MISMATCH = "ref_hash_mismatch"
INFERENCE_ERROR = "inference_error"


class WorkerFailure(RuntimeError):
    """A code is machine-readable. A message is for people and logs only."""

    def __init__(self, message: str, *, code: str = INFERENCE_ERROR):
        super().__init__(message)
        self.code = code


class ReferenceMismatch(WorkerFailure):
    def __init__(self, message: str):
        super().__init__(message, code=REF_MISMATCH)


class Reporter:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self._lock = threading.Lock()
        self._sequence = 0

    def emit(self, kind: str, data: dict) -> None:
        # The H3 sampling thread and inference thread share one stream.
        with self._lock:
            self._sequence += 1
            record = {"v": VERSION, "job_id": self.job_id, "seq": self._sequence, "kind": kind, "data": data}
            encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            try:
                print(PREFIX + encoded, flush=True)
            except (OSError, ValueError):
                # A lost notebook stream must not interrupt model work or the REST receipt.
                pass


_active: ContextVar[Reporter] = ContextVar("colabreel_reporter", default=Reporter(""))


def current() -> Reporter:
    return _active.get()


@contextmanager
def reporting(job_id: str):
    reporter = Reporter(job_id)
    bound = _active.set(reporter)
    try:
        yield reporter
    finally:
        _active.reset(bound)
