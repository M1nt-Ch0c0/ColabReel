"""Durable queue identities and canonical input digests."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass

JOB_ID_RE = re.compile(r"j[a-z0-9]{1,40}")


def reserve_job_id() -> str:
    return "j" + secrets.token_hex(12)


def outcome_unknown(job: dict | None) -> bool:
    """An interrupted worker or kernel may already have published the product."""
    return bool(job and job.get("status") == "error" and not job.get("round_id")
                and (job.get("outcome_unknown") or job.get("interrupted_restart")))


def input_digest(payload: dict, ref_blobs: Iterable[bytes], last_ref: bytes | None) -> str:
    """Hash the original request, before random seed and wildcard resolution."""
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    for blob in ref_blobs:
        digest.update(b"\0ref:")
        digest.update(hashlib.sha256(blob).digest())
    if last_ref:
        digest.update(b"\0last:")
        digest.update(hashlib.sha256(last_ref).digest())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class JobAttempt:
    """A single queue admission. A retry keeps the task but gets a new job id."""

    job_id: str
    task_id: str
    number: int = 1
    retry_of: str | None = None

    @classmethod
    def first(cls, job_id: str | None = None) -> JobAttempt:
        jid = job_id or reserve_job_id()
        return cls(jid, jid)

    @classmethod
    def restore(cls, record: dict) -> JobAttempt:
        # Old queue records use id. Per-scene reservations and gallery
        # sidecars have always used job_id. Both remain readable.
        jid = record.get("job_id") or record.get("id")
        prior = record.get("retry_of") or (record.get("payload") or {}).get("retry_of")
        number = record.get("attempt_number")
        if type(number) is not int or number < 1:
            number = 2 if prior else 1
        return cls(jid, record.get("task_id") or prior or jid, number, prior)

    def retry(self, job_id: str | None = None) -> JobAttempt:
        return JobAttempt(job_id or reserve_job_id(), self.task_id, self.number + 1, self.job_id)

    def fields(self) -> dict:
        return {"task_id": self.task_id, "attempt_number": self.number,
                **({"retry_of": self.retry_of} if self.retry_of else {})}
