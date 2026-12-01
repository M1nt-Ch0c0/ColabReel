"""Short-lived GET/HEAD access to one original gallery file for the paired DSH host."""
from __future__ import annotations

import hmac
import re
import time

from ..gallery import Store


DOWNLOAD_TTL = 300


def _signature(secret, rid, expires):
    return hmac.digest(secret.encode(), f"colabreel:round-download:{rid}:{expires}".encode(), "sha256").hex()


def download_path(secret, rid):
    expires = int(time.time()) + DOWNLOAD_TTL
    ticket = f"{expires}.{_signature(secret, rid, expires)}"
    return f"api/rounds/{rid}?download=true&ticket={ticket}"


def valid_download(secret, rid, ticket):
    if not Store.valid_id(rid) or not isinstance(ticket, str):
        return False
    match = re.fullmatch(r"([0-9]{1,12})\.([0-9a-f]{64})", ticket)
    if not match:
        return False
    expires, signature = match.groups()
    now = int(time.time())
    return now < int(expires) <= now + DOWNLOAD_TTL and hmac.compare_digest(signature, _signature(secret, rid, expires))
