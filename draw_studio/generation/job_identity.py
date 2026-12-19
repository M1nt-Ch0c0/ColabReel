"""Durable queue identities and canonical input digests."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Iterable

JOB_ID_RE = re.compile(r"j[a-z0-9]{1,40}")


def reserve_job_id() -> str:
    return "j" + secrets.token_hex(12)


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
