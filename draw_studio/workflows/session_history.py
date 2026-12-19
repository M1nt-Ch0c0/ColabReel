"""Conversation file ownership, history views and retention of editor snapshots."""
from __future__ import annotations

import json
import logging
from typing import Any

from . import harness_paths
from .chat_images import prune_images

RECENT_EXCHANGES_CAP = 60
log = logging.getLogger(__name__)


def _row_target_signature(row: dict[str, Any]) -> tuple[str, str | None] | None:
    tgt = row.get("target")
    if isinstance(tgt, dict) and isinstance(tgt.get("kind"), str):
        return (tgt["kind"], tgt.get("run_id") or tgt.get("draft_id"))
    return None


def _strip_superseded_editor_snapshots(rows: list[dict]) -> list[dict]:
    """Strip superseded ``row['editor']`` snapshots while keeping unresolved failure/conflict snapshots."""
    seen_any_for_target: set[tuple[str, str | None]] = set()
    seen_clean_for_target: set[tuple[str, str | None]] = set()
    seen_any_global = False
    seen_clean_global = False
    out_rev: list[dict] = []
    for row in reversed(rows):
        sig = _row_target_signature(row)
        has_editor = isinstance(row.get("editor"), dict)
        is_unresolved = row.get("editor_saved") is False or row.get("editor_conflict") is True
        is_clean_superseder = row.get("editor_saved") is True or bool(row.get("created_run_id"))
        is_any_superseder = has_editor or is_clean_superseder
        if has_editor:
            if is_unresolved:
                should_strip = (sig in seen_clean_for_target) if sig is not None else seen_clean_global
            else:
                should_strip = (sig in seen_any_for_target) if sig is not None else seen_any_global
            if should_strip:
                row = {k: v for k, v in row.items() if k != "editor"}
        out_rev.append(row)
        if is_any_superseder:
            seen_any_global = True
            if sig is not None:
                seen_any_for_target.add(sig)
        if is_clean_superseder:
            seen_clean_global = True
            if sig is not None:
                seen_clean_for_target.add(sig)
    out_rev.reverse()
    return out_rev


def _load_recent_exchanges_strict(root, key) -> list[dict]:
    """Strictly load existing recent.json for read-modify-write.

    Returns ``[]`` only when ``recent.json`` genuinely does not exist. Raises
    ``OSError`` or ``ValueError`` (including ``UnicodeDecodeError`` and
    ``json.JSONDecodeError``) when an existing file is unreadable or corrupt.
    """
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("expected a list of exchanges")
    valid: list[dict] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("state") not in {"done", "error", "stopped"}
            or not all(isinstance(row.get(k), str) for k in ("id", "user", "answer"))
            or not isinstance(row.get("tools"), list)
        ):
            raise ValueError("invalid exchange entry in recent.json")
        valid.append({**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]})
    return valid[-RECENT_EXCHANGES_CAP:]


def recent_exchanges(root, key):
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a list of exchanges")
        return [{**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]}
                for row in rows[-RECENT_EXCHANGES_CAP:] if isinstance(row, dict) and row.get("state") in {"done", "error", "stopped"}
                and all(isinstance(row.get(k), str) for k in ("id", "user", "answer"))
                and isinstance(row.get("tools"), list)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("Could not read workflow conversation history")
        return []


def _write_recent_exchanges(root, key: str, rows: list[dict]) -> list[dict]:
    """Single canonical writer for ``recent.json`` (caller must hold ``finalization_gate(key)``)."""
    trimmed = _strip_superseded_editor_snapshots(rows[-RECENT_EXCHANGES_CAP:])
    directory = harness_paths.private_dir(harness_paths.profile_home(root) / "conversations") / key
    harness_paths.private_dir(directory)
    harness_paths.write_private(
        directory / "recent.json",
        json.dumps(trimmed, ensure_ascii=False),
    )
    prune_images(root, key, trimmed, history_loaded=True)
    return trimmed


def _remember(root, key, exchange):
    existing = _load_recent_exchanges_strict(root, key)
    rows = [*existing[-(RECENT_EXCHANGES_CAP - 1):], exchange]
    _write_recent_exchanges(root, key, rows)


def _history(rows):
    return [msg for row in rows if row["state"] == "done" and not row.get("background")
            for msg in ({"role": "user", "text": row["user"][:3000]},
                        {"role": "assistant", "text": row["answer"][:3000]}) if msg["text"].strip()][-12:]


def _direct_history(rows):
    # Preserve compatibility for older sessions that contained legacy direct turns before upgrade.
    rows = [row for row in rows if not row.get("background")]
    start = len(rows)
    while start and (rows[start - 1].get("direct") or rows[start - 1]["state"] != "done"):
        start -= 1
    return _history(rows[start:])


def _prior_workspace(rows: list[dict]) -> str | None:
    for row in reversed(rows):
        if row.get("background"):
            continue
        ws = row.get("workspace")
        if ws in ("workflow", "image", "video"):
            return ws
    return None


def _prior_run_id(rows: list[dict]) -> str | None:
    for row in reversed(rows):
        if row.get("background"):
            continue
        tgt = row.get("target")
        if isinstance(tgt, dict) and tgt.get("kind") == "workflow_run" and isinstance(tgt.get("run_id"), str):
            return tgt["run_id"]
        if isinstance(row.get("created_run_id"), str) and row["created_run_id"]:
            return row["created_run_id"]
        ws = row.get("workspace")
        if ws in ("image", "video"):
            return None
    return None
