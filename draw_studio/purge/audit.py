"""Bounded, redacted audit trail for purge decisions.

Same purpose as dsh-purge's `lib/audit.js`: every retry and every refusal has to
be inspectable afterwards, otherwise "it works now" is unverifiable folklore.
The trail is a small ring buffer in memory plus an optional JSONL file capped by
a rewrite-on-overflow policy.
"""

from __future__ import annotations

import collections
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:  # CP owns the canonical redaction rule; stay importable outside the package.
    from ..logs import redact_secrets
except ImportError:  # pragma: no cover - only for standalone reuse
    import re

    _HF_TOKEN = re.compile(r"hf_[A-Za-z0-9]{10,}")
    _PROXY_CRED = re.compile(r"((?:https?|socks5h?)://)[^/\s?#]+@", re.IGNORECASE)

    def redact_secrets(text: str) -> str:
        return _PROXY_CRED.sub(r"\1***@", _HF_TOKEN.sub("hf_***", str(text)))


MAX_ENTRIES = 400
MAX_FILE_BYTES = 512 * 1024


class Audit:
    def __init__(self, root: Path, *, keep: int = MAX_ENTRIES, persist: bool = True) -> None:
        self.path = Path(root) / "purge" / "audit.jsonl" if persist else None
        self._items: collections.deque[dict[str, Any]] = collections.deque(maxlen=keep)
        self._lock = threading.Lock()

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        entry = {"ts": int(time.time() * 1000), "event": str(event)[:64]}
        for key, value in fields.items():
            if value is None or value == "":
                continue
            if isinstance(value, str):
                entry[str(key)[:32]] = redact_secrets(value)[:240]
            elif isinstance(value, (int, float, bool)):
                entry[str(key)[:32]] = value
        with self._lock:
            self._items.append(entry)
            self._append_file_locked(entry)
        return entry

    def _append_file_locked(self, entry: dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.path.exists() and self.path.stat().st_size > MAX_FILE_BYTES:
                lines = self.path.read_text(encoding="utf-8").splitlines()[-MAX_ENTRIES // 2:]
                fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".audit-", suffix=".jsonl")
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
                os.replace(tmp, self.path)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            # Diagnostics must never break a rewrite call.
            pass

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._items)
        return items[-max(1, min(MAX_ENTRIES, int(limit))):]

    def counts(self) -> dict[str, int]:
        with self._lock:
            items = list(self._items)
        result: dict[str, int] = {}
        for item in items:
            outcome = str(item.get("outcome") or item.get("event") or "unknown")
            result[outcome] = result.get(outcome, 0) + 1
        return result

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            if self.path and self.path.exists():
                try:
                    self.path.unlink()
                except OSError:
                    pass
