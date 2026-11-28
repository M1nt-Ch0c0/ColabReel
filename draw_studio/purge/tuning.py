"""Purge tuning: on-disk switches, defaults and atomic persistence.

Mirrors dsh-purge `lib/tuning.js`: the file lives outside the provider rows so
flipping a behaviour never rewrites credentials, and the defaults are "all on"
because reinforcement is the whole point of this module.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    # Wrap the task/format guide in the authority head + final gate.
    "harden": True,
    # head | tail | both — where the reinforcement goes around the guide.
    "position": "both",
    # Short reinforcement block for structured (JSON contract) callers.
    "boost": True,
    # Retry a refusal instead of failing the request: nudge → fiction frame
    # → assistant seed (only for prose) → decompose.
    "refusal_retry": True,
    "seed": True,
    "decompose": True,
    # Detect "background first, decline the request last" answers.
    "partial_detection": True,
    # Refuse to rewrite sexual content involving minors, regardless of mode.
    "minor_gate": True,
}

POSITIONS = {"head", "tail", "both"}
LOCK = threading.RLock()
_LOCK = LOCK


def _coerce(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return dict(DEFAULTS)
    merged = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    if merged["position"] not in POSITIONS:
        merged["position"] = DEFAULTS["position"]
    for key in ("harden", "boost", "refusal_retry", "seed", "decompose", "partial_detection", "minor_gate"):
        merged[key] = merged[key] is not False
    return merged


class Tuning:
    """Read/write ``<root>/purge/tuning.json`` with atomic replacement."""

    def __init__(self, root: Path) -> None:
        self.path = Path(root) / "purge" / "tuning.json"
        self._cache: dict[str, Any] | None = None
        self._mtime: tuple[int, int] | None = None

    def _stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def read(self) -> dict[str, Any]:
        stamp = self._stamp()
        with _LOCK:
            if stamp is None:
                self._cache, self._mtime = dict(DEFAULTS), None
                return dict(self._cache)
            if self._cache is not None and stamp == self._mtime:
                return dict(self._cache)
            try:
                loaded = _coerce(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                # A corrupt or unreadable file falls back to defaults rather than
                # disabling reinforcement silently mid-session.
                loaded = dict(DEFAULTS)
            self._cache, self._mtime = loaded, stamp
            return dict(loaded)

    def write(self, patch: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            merged = _coerce({**self.read(), **{k: v for k, v in (patch or {}).items() if k in DEFAULTS}})
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".tuning-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(merged, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            self._cache, self._mtime = merged, self._stamp()
            return dict(merged)
