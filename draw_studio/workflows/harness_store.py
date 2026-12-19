"""Private SQLite records for workflow shots, proposals, undo, operations, and tool metrics."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .harness_errors import HarnessError
from .harness_paths import private_dir, profile_home

SHOT_ID = re.compile(r"sh_[a-f0-9]{12}")
_RUN_ID_TARGET_RE = re.compile(r"^wr_[A-Za-z0-9_-]{4,48}$")
_DRAFT_ID_TARGET_RE = re.compile(r"^wr_[a-f0-9]{32}$")
STAGE_COMPOSER_KEYS: frozenset[str] = frozenset({"composer:image", "composer:video"})
TARGET_KINDS: frozenset[str] = frozenset({"image", "video", "workflow_run", "workflow_draft", "none"})


class SessionTarget(BaseModel):
    """Canonical working target for an interactive assistant session or exchange."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["image", "video", "workflow_run", "workflow_draft", "none"]
    run_id: str | None = Field(default=None, pattern=r"^wr_[A-Za-z0-9_-]{4,48}$")
    draft_id: str | None = Field(default=None, pattern=r"^wr_[a-f0-9]{32}$")

    @model_validator(mode="after")
    def _validate_target_fields(self) -> SessionTarget:
        if self.kind == "workflow_run":
            if not self.run_id or self.draft_id is not None:
                raise ValueError("workflow_run target requires run_id and forbids draft_id")
        elif self.kind == "workflow_draft":
            if not self.draft_id or self.run_id is not None:
                raise ValueError("workflow_draft target requires draft_id and forbids run_id")
        else:
            if self.run_id is not None or self.draft_id is not None:
                raise ValueError(f"{self.kind} target forbids run_id and draft_id")
        return self


def opt_nonneg_int(value) -> int | None:
    """Return a non-negative integer (never bool, never < 0) or None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def derive_session_target(
    workspace: str | None,
    run_id: str | None,
    scope: str | None,
    *,
    background: bool = False,
) -> tuple[str, str | None]:
    """Derive canonical ``(target_kind, target_id)`` from legacy session columns."""
    clean_run = run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
    clean_scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
    if background:
        return ("workflow_run", clean_run) if clean_run else ("none", None)
    if workspace in ("image", "video"):
        return workspace, None
    if clean_run:
        return "workflow_run", clean_run
    if clean_scope and clean_scope.startswith("wr_"):
        return "workflow_draft", clean_scope
    return "none", None


def normalize_session_target(target_kind: str | None, target_id: str | None) -> tuple[str, str | None]:
    kind = str(target_kind or "").strip()
    tid = target_id.strip() if isinstance(target_id, str) and target_id.strip() else None
    if kind in ("image", "video"):
        return kind, None
    if kind == "workflow_run" and tid and _RUN_ID_TARGET_RE.fullmatch(tid):
        return "workflow_run", tid
    if kind == "workflow_draft" and tid and _RUN_ID_TARGET_RE.fullmatch(tid):
        return "workflow_draft", tid
    return "none", None


def session_target_dict(target_kind: str | None, target_id: str | None) -> dict[str, str]:
    """Build a Pydantic-valid ``SessionTarget`` wire dict from DB columns."""
    kind = str(target_kind or "").strip()
    tid = target_id.strip() if isinstance(target_id, str) and target_id.strip() else None
    if kind in ("image", "video"):
        return {"kind": kind}
    if kind == "workflow_run" and tid and _RUN_ID_TARGET_RE.fullmatch(tid):
        return {"kind": "workflow_run", "run_id": tid}
    if kind == "workflow_draft" and tid:
        if _DRAFT_ID_TARGET_RE.fullmatch(tid):
            return {"kind": "workflow_draft", "draft_id": tid}
        if _RUN_ID_TARGET_RE.fullmatch(tid):
            return {"kind": "workflow_run", "run_id": tid}
    return {"kind": "none"}


def target_mirror_fields(
    target_kind: str | None,
    target_id: str | None = None,
) -> tuple[str, str | None, str, str | None]:
    """Normalize ``(target_kind, target_id)`` and derive mirrored ``(workspace, run_id)`` columns."""
    tk, tid = normalize_session_target(target_kind, target_id)
    if tk in ("image", "video"):
        return tk, None, tk, None
    if tk == "workflow_run":
        return tk, tid, "workflow", tid
    if tk == "workflow_draft":
        return tk, tid, "workflow", None
    return "none", None, "workflow", None


SHOT_LISTS = {"llm_script": "scenes", "h3_prompt": "items"}
SHOT_FIELDS = {
    "llm_script": ("keyframe_prompt", "video_prompt", "audio_notes", "search_query", "prompt"),
    "h3_prompt": ("video_prompt", "prompt"),
}
PROPOSAL_TTL = UNDO_TTL = 86400
PROPOSAL_GRACE_TTL = 7 * 86400
AWAITING_OP_TTL = 7 * 86400
FAILED_INPUT_TTL = 7 * 86400
TERMINAL_OP_TTL = 30 * 86400
ORPHAN_DRAFT_TTL = 7 * 86400
ORPHAN_SESSION_TTL = 30 * 86400
TELEMETRY_TTL = 30 * 86400
TELEMETRY_MAX = 20_000
_GC_BATCH_LIMIT = 500
_OP_DIR_RE = re.compile(r"^op_[a-f0-9]{24}$")
_SQLITE_INT64_MAX = (1 << 63) - 1


def _clamp_sqlite_int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        n = int(value)
    except (ValueError, OverflowError):
        return 0
    if n <= 0:
        return 0
    return min(n, _SQLITE_INT64_MAX)


def _frozen_has_complete_digests(frozen_raw: str | dict | None) -> bool:
    if isinstance(frozen_raw, str):
        try:
            frozen = json.loads(frozen_raw)
        except ValueError:
            return False
    elif isinstance(frozen_raw, dict):
        frozen = frozen_raw
    else:
        return False
    if not isinstance(frozen, dict):
        return False
    count = frozen.get("count", 0)
    if type(count) is not int or count < 0:
        return False
    has_last = bool(frozen.get("last"))
    has_video = bool(frozen.get("video"))
    if count == 0 and not has_last and not has_video:
        return True
    digests = frozen.get("digests")
    if not isinstance(digests, dict):
        return False
    if count > 0:
        images = digests.get("images")
        if not isinstance(images, list) or len(images) != count:
            return False
        if any(not isinstance(item, dict) or not isinstance(item.get("sha256"), str) or not item["sha256"] for item in images):
            return False
    if has_last:
        last = digests.get("last")
        if not isinstance(last, dict) or not isinstance(last.get("sha256"), str) or not last["sha256"]:
            return False
    if has_video:
        video = digests.get("video")
        if not isinstance(video, dict) or not isinstance(video.get("sha256"), str) or not video["sha256"]:
            return False
    return True

SCHEMA = """
CREATE TABLE IF NOT EXISTS shots (
    run_id TEXT NOT NULL, step_id TEXT NOT NULL, shot_id TEXT PRIMARY KEY,
    generation INTEGER NOT NULL, seq INTEGER NOT NULL, title TEXT NOT NULL,
    fields_json TEXT NOT NULL, field_versions_json TEXT NOT NULL, updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS shots_step ON shots (run_id, step_id, seq);
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, kind TEXT NOT NULL, run_id TEXT, step_id TEXT,
    target_json TEXT NOT NULL, readset_json TEXT NOT NULL, writeset_json TEXT NOT NULL,
    before_json TEXT NOT NULL, after_json TEXT NOT NULL, refs_json TEXT NOT NULL,
    model TEXT NOT NULL, status TEXT NOT NULL, undo_id TEXT, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS proposals_undo ON proposals (undo_id);
CREATE INDEX IF NOT EXISTS proposals_expires ON proposals (expires_at);
CREATE TABLE IF NOT EXISTS masks (
    mask_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, strokes_json TEXT NOT NULL,
    created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS masks_expires ON masks (expires_at);
CREATE TABLE IF NOT EXISTS operations (
    operation_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, tool TEXT NOT NULL, idempotency_key TEXT NOT NULL,
    spec_hash TEXT NOT NULL, state TEXT NOT NULL, spec_json TEXT NOT NULL, frozen_refs_json TEXT NOT NULL,
    executor_ids_json TEXT NOT NULL, result_json TEXT NOT NULL, error_code TEXT, error_detail TEXT,
    created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
    cancel_reason TEXT, retry_once INTEGER NOT NULL DEFAULT 0,
    inputs_pruned INTEGER NOT NULL DEFAULT 0,
    UNIQUE(scope_key, tool, idempotency_key)
);
CREATE INDEX IF NOT EXISTS operations_scope ON operations (scope_key, created_at DESC);
CREATE INDEX IF NOT EXISTS operations_state_updated ON operations (state, updated_at);
CREATE TABLE IF NOT EXISTS operation_items (
    operation_id TEXT NOT NULL, item_key TEXT NOT NULL, seq INTEGER NOT NULL, frozen_input_json TEXT NOT NULL,
    job_id TEXT, state TEXT NOT NULL, round_id TEXT, error TEXT, updated_at INTEGER NOT NULL,
    error_detail TEXT, retry_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(operation_id, item_key)
);
CREATE UNIQUE INDEX IF NOT EXISTS operation_job ON operation_items (job_id) WHERE job_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS undo_records (
    undo_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, run_id TEXT NOT NULL, step_id TEXT NOT NULL,
    inverse_json TEXT NOT NULL, expected_versions_json TEXT NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS undo_created ON undo_records (created_at);
CREATE TABLE IF NOT EXISTS tool_telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT, turn_id TEXT NOT NULL, conversation_key TEXT NOT NULL,
    call_seq INTEGER NOT NULL, model TEXT NOT NULL, tool_name TEXT NOT NULL, op TEXT, ok INTEGER NOT NULL,
    error_code TEXT, retry_in_turn INTEGER NOT NULL, latency_ms INTEGER NOT NULL,
    cache_hit_tokens INTEGER NOT NULL DEFAULT 0, cache_miss_tokens INTEGER NOT NULL DEFAULT 0,
    proposal_outcome TEXT, created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS telemetry_created ON tool_telemetry (created_at);
CREATE TABLE IF NOT EXISTS agent_composers (
    key TEXT PRIMARY KEY, client TEXT NOT NULL, last_seen INTEGER NOT NULL, context TEXT NOT NULL, pending TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_settings (
    key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_sessions (
    key TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    workspace TEXT NOT NULL DEFAULT 'workflow',
    run_id TEXT,
    target_kind TEXT NOT NULL DEFAULT 'none',
    target_id TEXT,
    dsh_created_at INTEGER,
    last_dsh_seq INTEGER,
    message_count INTEGER NOT NULL DEFAULT 0,
    preview TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 0,
    background INTEGER NOT NULL DEFAULT 0,
    dsh_session_id TEXT,
    updated_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS agent_sessions_updated ON agent_sessions (updated_at DESC);
CREATE TABLE IF NOT EXISTS pending_dsh_forgets (
    session_id TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL
);
"""


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _parse_iso_epoch(text: str | None) -> float | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


_PREVIEW_PREFIX_RE = re.compile(r"^(?:[ \t]*(?:>+|[#]{1,6}(?=[ \t]|$)|[-*+][ \t]+(?:\[[ xX]\][ \t]+)?|\d+[.)][ \t]+)[ \t]*)+")
_PREVIEW_INLINE_RULES = (
    (re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])"), r"\1"),
    (re.compile(r"(?:`{3,}|~{3,})[A-Za-z0-9_+-]*"), ""),
    (re.compile(r"!?\[([^\]\n]*)\]\([^)\n]*\)?"), r"\1"),
    (re.compile(r"!?\[([^\]\n]+)\]\[[^\]\n]*\]"), r"\1"),
    (re.compile(r"<((?:https?://|mailto:)[^>\s]+)>"), r"\1"),
    (re.compile(r"(`+)([^`\n]+?)\1"), r"\2"),
    (re.compile(r"(\*{1,3})(?=\S)([^*\n]+?)(?<=\S)\1"), r"\2"),
    (re.compile(r"~~(?=\S)([^~\n]+?)(?<=\S)~~"), r"\1"),
    (re.compile(r"(?<!\w)(_{1,3})(?=\S)([^_\n]+?)(?<=\S)\1(?!\w)"), r"\2"),
)
_PREVIEW_RESIDUAL_RE = re.compile(r"(?:`+|\*{2,}|~~|(?<!\w)_{2,}(?!\w))")
_PREVIEW_HR_RE = re.compile(r"^(?:[-*_][ \t]*){3,}$")
_PREVIEW_REF_DEF_RE = re.compile(r"^[ \t]*\[[^\]\n]{1,120}\]:[ \t]*\S")
_STUDIO_SESSION_KEY_RE = re.compile(r"(?:wr_[A-Za-z0-9_-]{4,48}|(?:cr|as)_[a-f0-9]{32})")


def _is_table_sep(cell: str) -> bool:
    return len(cell) >= 3 and "-" in cell and set(cell) <= {"-", ":"}


def plain_preview(text: str | None, limit: int = 80) -> str:
    """Strip Markdown to a clean, idempotent single-line snippet (O(1) via 320-char prefix slice)."""
    if not text:
        return ""
    raw = str(text)[:320].replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in raw.split("\n"):
        s = line.strip()
        if not s or _PREVIEW_HR_RE.match(s) or _PREVIEW_REF_DEF_RE.match(line):
            continue
        if s.startswith(("```", "~~~")):
            s = _PREVIEW_INLINE_RULES[1][0].sub("", s).strip()
            if not s:
                continue
        if "|" in s and (s.startswith("|") or s.endswith("|") or s.count("|") >= 2):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cells and any(_is_table_sep(c) for c in cells) and all(not c or _is_table_sep(c) for c in cells):
                continue
            s = " ".join(c for c in cells if c and not _is_table_sep(c))
        is_heading = s.startswith("#")
        s = _PREVIEW_PREFIX_RE.sub("", s)
        if is_heading:
            s = re.sub(r"[ \t]+#{1,6}[ \t]*$", "", s)
        s = s.strip()
        if s:
            lines.append(s)
    cleaned = " ".join(lines)
    for _ in range(3):
        prev = cleaned
        for pat, repl in _PREVIEW_INLINE_RULES:
            cleaned = pat.sub(repl, cleaned)
        if cleaned == prev:
            break
    cleaned = re.sub(r"\s+", " ", _PREVIEW_PREFIX_RE.sub("", _PREVIEW_RESIDUAL_RE.sub("", cleaned))).strip()
    return "" if _PREVIEW_HR_RE.match(cleaned) else cleaned[:limit].rstrip()


def shot_seq(row, position):
    value = row.get("scene_index", row.get("index"))
    return value if type(value) is int and value > 0 else position


def stamp_shots(state, step_type, *, previous=None, replace=False):
    """Give the JSON checkpoint server-owned identities and field versions."""
    key = SHOT_LISTS[step_type]
    output = state.get("output") or {}
    rows = output.get(key)
    generation = state.get("shot_generation", 0)
    if type(generation) is not int or generation < 0:
        generation = 0
    if replace:
        generation += 1
    elif isinstance(rows, list) and generation == 0 and rows:
        generation = 1
    if generation:
        state["shot_generation"] = generation
    if not isinstance(rows, list) or not rows:
        return
    edits = replace or previous is not None
    old = {row["shot_id"]: row for row in previous or () if isinstance(row, dict) and "shot_id" in row}
    # Only an entirely id-less, same-sized legacy edit can rely on position.
    positional = previous is not None and len(previous) == len(rows) and not any(
        isinstance(row, dict) and row.get("shot_id") for row in rows
    )
    used = set()
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        sid = row.get("shot_id")
        prior = None
        if not replace and previous is not None:
            if isinstance(sid, str) and sid in old:
                prior = old[sid]
            elif positional and isinstance(previous[pos], dict):
                prior = previous[pos]
            sid = prior.get("shot_id") if prior else None
        if replace or not isinstance(sid, str) or not SHOT_ID.fullmatch(sid) or sid in used:
            sid = "sh_" + secrets.token_hex(6)
            prior = None
        used.add(sid)
        versions = prior.get("field_versions", {}) if prior else row.get("field_versions", {}) if not edits else {}
        versions = versions if isinstance(versions, dict) else {}
        row.update(shot_id=sid, generation=generation, field_versions={
            field: (versions[field] if type(versions.get(field)) is int and versions[field] > 0 else 1)
                   + int(prior is not None and row.get(field, "") != prior.get(field, ""))
            for field in SHOT_FIELDS[step_type]
        })


class HarnessStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        folder = profile_home(self.root)
        folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        private_dir(folder)
        self.path = folder / "state.sqlite3"
        self.inputs_dir = folder / "operation-inputs"
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        self.lock = threading.RLock()
        self._tx_local = threading.local()
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)
            self._ensure_columns("agent_sessions", {
                "background": "INTEGER NOT NULL DEFAULT 0",
                "dsh_session_id": "TEXT",
                "target_kind": "TEXT NOT NULL DEFAULT ''",
                "target_id": "TEXT",
                "dsh_created_at": "INTEGER",
                "last_dsh_seq": "INTEGER",
            })
            self._backfill_session_targets()
            self.db.execute("DROP INDEX IF EXISTS idx_agent_sessions_scope_active")
            self.db.execute("DROP INDEX IF EXISTS agent_sessions_scope")
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS agent_sessions_dsh_id "
                "ON agent_sessions (dsh_session_id)"
            )
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS agent_sessions_target "
                "ON agent_sessions (target_kind, target_id, updated_at DESC)"
            )
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS agent_sessions_bg_updated "
                "ON agent_sessions (background, updated_at DESC)"
            )
            self._ensure_columns("operations", {
                "cancel_reason": "TEXT",
                "retry_once": "INTEGER NOT NULL DEFAULT 0",
                "inputs_pruned": "INTEGER NOT NULL DEFAULT 0",
            })
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS operations_inputs_pruned "
                "ON operations (inputs_pruned, state, updated_at)"
            )
            self._ensure_columns("operation_items", {
                "error_detail": "TEXT",
                "retry_count": "INTEGER NOT NULL DEFAULT 0",
            })
        except BaseException:
            self.db.close()
            raise

    def _ensure_columns(self, table: str, additions: dict[str, str]):
        cols = {row["name"] for row in self.db.execute(f"PRAGMA table_info({table})")}
        for col, ddl in additions.items():
            if col not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def _backfill_session_targets(self) -> None:
        """One-time migration for legacy rows (target_kind = '') without clobbering explicit 'none'."""
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM agent_sessions WHERE target_kind = '' LIMIT 1").fetchone() is None:
                return
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = CASE WHEN run_id IS NOT NULL AND run_id != '' THEN 'workflow_run' ELSE 'none' END,
                       target_id   = CASE WHEN run_id IS NOT NULL AND run_id != '' THEN run_id ELSE NULL END
                   WHERE target_kind = '' AND background = 1"""
            )
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = workspace, target_id = NULL
                   WHERE target_kind = '' AND workspace IN ('image', 'video')"""
            )
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = 'workflow_run', target_id = run_id
                   WHERE target_kind = '' AND run_id IS NOT NULL AND run_id != ''"""
            )
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = 'workflow_draft', target_id = scope
                   WHERE target_kind = '' AND scope LIKE 'wr_%'"""
            )
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = 'none', target_id = NULL
                   WHERE target_kind = ''"""
            )

    def get_setting(self, key: str, default=None):
        with self.transaction() as db:
            row = db.execute("SELECT value_json FROM agent_settings WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except ValueError:
            return default

    def set_setting(self, key: str, value):
        now = int(time.time())
        with self.transaction() as db:
            db.execute(
                "INSERT INTO agent_settings(key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                (key, dump(value), now),
            )
        return value

    @contextmanager
    def transaction(self):
        with self.lock:
            depth = getattr(self._tx_local, "depth", 0)
            if depth == 0:
                started = not self.db.in_transaction
                if started:
                    self.db.execute("BEGIN")
                self._tx_local.depth = 1
                try:
                    yield self.db
                except BaseException:
                    if started and self.db.in_transaction:
                        self.db.execute("ROLLBACK")
                    raise
                else:
                    if started and self.db.in_transaction:
                        self.db.execute("COMMIT")
                finally:
                    self._tx_local.depth = 0
            else:
                sp = f"harness_sp_{depth}"
                self._tx_local.depth = depth + 1
                self.db.execute(f"SAVEPOINT {sp}")
                try:
                    yield self.db
                except BaseException:
                    self.db.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                    self.db.execute(f"RELEASE SAVEPOINT {sp}")
                    raise
                else:
                    self.db.execute(f"RELEASE SAVEPOINT {sp}")
                finally:
                    self._tx_local.depth = depth

    def close(self):
        with self.lock:
            self.db.close()

    def sync_shots(self, run_id, step_id, state, step_type):
        """Reconcile the workflow checkpoint and SQLite using per-field monotonic versions."""
        key = SHOT_LISTS[step_type]
        rows = (state.get("output") or {}).get(key)
        if not isinstance(rows, list) and not state.get("shot_generation"):
            return False
        before = dump(rows)
        had_generation = state.get("shot_generation")
        stamp_shots(state, step_type)
        shot_rows = rows if isinstance(rows, list) else ()
        with self.transaction() as db:
            stored = {row["shot_id"]: row for row in db.execute(
                "SELECT * FROM shots WHERE run_id=? AND step_id=?", (run_id, step_id),
            )}
            seen = set()
            for position, row in enumerate(shot_rows, 1):
                if not isinstance(row, dict):
                    continue
                sid, generation, versions = row["shot_id"], row["generation"], row["field_versions"]
                fields = {field: row.get(field, "") for field in versions}
                persisted = stored.get(sid)
                if persisted and persisted["generation"] == generation:
                    old_fields = json.loads(persisted["fields_json"])
                    for field, version in json.loads(persisted["field_versions_json"]).items():
                        if field in versions and version > versions[field]:
                            row[field] = fields[field] = old_fields[field]
                            versions[field] = version
                record = (generation, shot_seq(row, position), str(row.get("title") or ""), dump(fields), dump(versions))
                if persisted is None:
                    while db.execute("SELECT 1 FROM shots WHERE shot_id=?", (sid,)).fetchone():
                        sid = row["shot_id"] = "sh_" + secrets.token_hex(6)
                    db.execute("INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               (run_id, step_id, sid, *record, int(time.time())))
                elif record != tuple(persisted[k] for k in ("generation", "seq", "title", "fields_json", "field_versions_json")):
                    db.execute("""UPDATE shots SET generation=?, seq=?, title=?, fields_json=?, field_versions_json=?, updated_at=?
                                  WHERE shot_id=?""", (*record, int(time.time()), sid))
                seen.add(sid)
            db.executemany("DELETE FROM shots WHERE shot_id=?", ((sid,) for sid in stored.keys() - seen))
        return had_generation != state.get("shot_generation") or before != dump(rows)

    def clear_shots(self, run_id, step_ids=None):
        with self.transaction() as db:
            if step_ids is None:
                db.execute("DELETE FROM shots WHERE run_id=?", (run_id,))
            else:
                db.executemany("DELETE FROM shots WHERE run_id=? AND step_id=?", ((run_id, step) for step in step_ids))

    @staticmethod
    def store_fields(db, row):
        versions = row["field_versions"]
        fields = {field: row.get(field, "") for field in versions}
        db.execute("UPDATE shots SET fields_json=?, field_versions_json=?, updated_at=? WHERE shot_id=?",
                   (dump(fields), dump(versions), int(time.time()), row["shot_id"]))

    def save_proposal(self, proposal):
        with self.transaction() as db:
            db.execute("""INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
                proposal["proposal_id"], proposal["scope_key"], proposal["kind"], proposal["run_id"], proposal["step_id"],
                dump(proposal["target"]), dump(proposal["readset"]), dump(proposal["writeset"]),
                dump(proposal["before"]), dump(proposal["after"]), dump(proposal["references_used"]),
                proposal["model"], proposal["status"], proposal["undo_id"], proposal["created_at"], proposal["expires_at"],
            ))

    @staticmethod
    def decode_proposal(row):
        if row is None:
            return None
        proposal = {key: row[key] for key in row.keys() if not key.endswith("_json")}
        for key in ("target", "readset", "writeset", "before", "after"):
            proposal[key] = json.loads(row[key + "_json"])
        proposal["references_used"] = json.loads(row["refs_json"])
        return proposal

    @classmethod
    def read_proposal(cls, db, proposal_id):
        return cls.decode_proposal(db.execute("SELECT * FROM proposals WHERE proposal_id=?", (proposal_id,)).fetchone())

    def get_proposal(self, proposal_id):
        with self.transaction() as db:
            return self.read_proposal(db, proposal_id)

    @staticmethod
    def public_proposal(proposal):
        target = proposal["target"]
        public = {
            **proposal,
            "target": {key: value for key, value in target.items() if key not in ("telemetry", "applied", "_h3_norm")},
        }
        if proposal["status"] == "pending" and proposal["expires_at"] <= time.time():
            public["status"] = "expired"
        return public

    @staticmethod
    def proposal_status(db, proposal, status, *, undo_id=None):
        db.execute("UPDATE proposals SET status=?, undo_id=?, target_json=? WHERE proposal_id=?",
                   (status, undo_id, dump(proposal["target"]), proposal["proposal_id"]))
        proposal.update(status=status, undo_id=undo_id)
        if link := proposal["target"].get("telemetry"):
            db.execute("UPDATE tool_telemetry SET proposal_outcome=? WHERE id=?", (status, link))

    def tool_metric(self, *, turn_id, conversation_key, call_seq, model, tool_name, op, ok, error_code,
                    retry_in_turn, latency_ms, proposal_id=None):
        with self.transaction() as db:
            proposal = self.read_proposal(db, proposal_id) if proposal_id else None
            cursor = db.execute("""INSERT INTO tool_telemetry
                (turn_id, conversation_key, call_seq, model, tool_name, op, ok, error_code, retry_in_turn,
                latency_ms, proposal_outcome, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (turn_id, conversation_key, call_seq, model, tool_name, op, int(ok), error_code, retry_in_turn,
                 latency_ms, proposal["status"] if proposal else None, int(time.time())))
            if proposal:
                proposal["target"]["telemetry"] = cursor.lastrowid
                db.execute("UPDATE proposals SET target_json=? WHERE proposal_id=?",
                           (dump(proposal["target"]), proposal_id))
            return cursor.lastrowid

    def tool_usage(self, metric_id, hit, miss):
        with self.transaction() as db:
            db.execute(
                """UPDATE tool_telemetry SET cache_hit_tokens=?, cache_miss_tokens=?
                   WHERE id=?""",
                (_clamp_sqlite_int(hit), _clamp_sqlite_int(miss), metric_id),
            )

    def turn_usage(self, *, turn_id, conversation_key, model, hit, miss, error_code=None):
        """Record prompt cache usage for turns that completed with zero tool calls."""
        with self.transaction() as db:
            cursor = db.execute(
                """INSERT INTO tool_telemetry
                   (turn_id, conversation_key, call_seq, model, tool_name, op, ok, error_code, retry_in_turn,
                    latency_ms, cache_hit_tokens, cache_miss_tokens, proposal_outcome, created_at)
                   VALUES (?, ?, 0, ?, '_turn', NULL, ?, ?, 0, 0, ?, ?, NULL, ?)""",
                (
                    turn_id,
                    conversation_key,
                    model,
                    0 if error_code else 1,
                    error_code,
                    _clamp_sqlite_int(hit),
                    _clamp_sqlite_int(miss),
                    int(time.time()),
                ),
            )
            return cursor.lastrowid

    def prune_telemetry(self):
        with self.transaction() as db:
            db.execute("DELETE FROM tool_telemetry WHERE created_at < ?", (int(time.time()) - TELEMETRY_TTL,))
            db.execute("DELETE FROM tool_telemetry WHERE id IN (SELECT id FROM tool_telemetry ORDER BY id DESC LIMIT -1 OFFSET ?)",
                       (TELEMETRY_MAX,))

    def _default_saved_run(self, key: str) -> bool:
        if not key or not key.startswith("wr_"):
            return False
        return (self.root / "workflows" / "runs" / key / "run.json").is_file()

    @staticmethod
    def _clean_operation_binaries(folder: Path) -> tuple[int, bool]:
        removed = 0
        remaining = False
        try:
            if not folder.is_dir():
                return 0, False
            for path in folder.iterdir():
                if path.suffix in (".bin", ".mp4"):
                    try:
                        path.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        remaining = True
        except OSError:
            return removed, True
        return removed, remaining

    def mark_inputs_pruned(self, operation_id: str, value: int = 1) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE operations SET inputs_pruned = ? WHERE operation_id = ?",
                (int(value), operation_id),
            )

    def prune_expired(
        self,
        *,
        active_keys: Iterable[str] = (),
        is_saved_run: Callable[[str], bool] | None = None,
        prune_history: bool = False,
        now: int | None = None,
    ) -> dict[str, int]:
        """Run retention cleanup.

        Always reclaims transient records, stale >7d awaiting_approval states,
        heavy frozen binaries (.bin/.mp4) for eligible terminal/expired ops, and
        orphan input directories. Deletes historical SQLite rows (operations,
        sessions, composers) only when ``prune_history=True``.
        """
        now_ts = int(time.time()) if now is None else int(now)
        active_set = {k for k in active_keys if k}
        saved_run_fn = is_saved_run or self._default_saved_run

        counts = {
            "masks": 0,
            "undo_records": 0,
            "proposals": 0,
            "telemetry": 0,
            "expired_awaiting_ops": 0,
            "purged_operations": 0,
            "cleaned_binary_ops": 0,
            "pruned_sessions": 0,
            "pruned_composers": 0,
            "removed_orphan_dirs": 0,
        }
        clean_binary_ops: list[str] = []
        purge_op_dirs: list[str] = []
        existing_op_ids: set[str] = set()

        with self.transaction() as db:
            counts["masks"] = db.execute("DELETE FROM masks WHERE expires_at <= ?", (now_ts,)).rowcount
            counts["undo_records"] = db.execute(
                "DELETE FROM undo_records WHERE created_at < ?", (now_ts - UNDO_TTL,),
            ).rowcount
            deleted_non_applied = db.execute(
                "DELETE FROM proposals WHERE expires_at < ? AND status != 'applied'",
                (now_ts - PROPOSAL_GRACE_TTL,),
            ).rowcount
            deleted_applied = db.execute(
                """DELETE FROM proposals
                   WHERE status = 'applied'
                     AND expires_at < ?
                     AND (undo_id IS NULL OR NOT EXISTS (
                         SELECT 1 FROM undo_records u WHERE u.undo_id = proposals.undo_id
                     ))""",
                (now_ts - PROPOSAL_GRACE_TTL,),
            ).rowcount
            counts["proposals"] = deleted_non_applied + deleted_applied

            deleted_tel_age = db.execute(
                "DELETE FROM tool_telemetry WHERE created_at < ?",
                (now_ts - TELEMETRY_TTL,),
            ).rowcount
            deleted_tel_cap = db.execute(
                "DELETE FROM tool_telemetry WHERE id IN (SELECT id FROM tool_telemetry ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (TELEMETRY_MAX,),
            ).rowcount
            counts["telemetry"] = deleted_tel_age + deleted_tel_cap

            # 1. Always expire stale awaiting_approval operations (>7d) with no active/unknown child items
            # (transitions state to canceled and reclaims heavy binaries while keeping SQLite history rows intact).
            stale_awaiting = db.execute(
                """SELECT o.operation_id, o.frozen_refs_json FROM operations o
                   WHERE o.state = 'awaiting_approval'
                     AND o.updated_at < ?
                     AND NOT EXISTS (
                         SELECT 1 FROM operation_items i
                         WHERE i.operation_id = o.operation_id
                           AND i.state IN ('queued', 'running', 'unknown')
                     )
                   ORDER BY o.updated_at ASC
                   LIMIT ?""",
                (now_ts - AWAITING_OP_TTL, _GC_BATCH_LIMIT),
            ).fetchall()
            for row in stale_awaiting:
                op_id = row["operation_id"]
                db.execute(
                    """UPDATE operation_items SET state = 'canceled', updated_at = ?
                       WHERE operation_id = ? AND state = 'awaiting_approval'""",
                    (now_ts, op_id),
                )
                has_digests = _frozen_has_complete_digests(row["frozen_refs_json"])
                db.execute(
                    """UPDATE operations
                       SET state = 'canceled',
                           cancel_reason = COALESCE(cancel_reason, 'expired'),
                           updated_at = ?,
                           inputs_pruned = CASE WHEN ? THEN inputs_pruned ELSE 2 END
                       WHERE operation_id = ?""",
                    (now_ts, int(has_digests), op_id),
                )
                if has_digests:
                    clean_binary_ops.append(op_id)
            counts["expired_awaiting_ops"] = len(stale_awaiting)

            if prune_history:
                # 2. Identify terminal operations (>30d) with zero active/unknown/awaiting children for full purge.
                purge_rows = [
                    row["operation_id"]
                    for row in db.execute(
                        """SELECT o.operation_id FROM operations o
                           WHERE o.state IN ('done', 'failed', 'canceled', 'partial')
                             AND o.updated_at < ?
                             AND NOT EXISTS (
                                 SELECT 1 FROM operation_items i
                                 WHERE i.operation_id = o.operation_id
                                   AND i.state IN ('awaiting_approval', 'queued', 'running', 'unknown')
                             )
                           ORDER BY o.updated_at ASC
                           LIMIT ?""",
                        (now_ts - TERMINAL_OP_TTL, _GC_BATCH_LIMIT),
                    ).fetchall()
                ]
                for op_id in purge_rows:
                    db.execute("DELETE FROM operation_items WHERE operation_id = ?", (op_id,))
                    db.execute("DELETE FROM operations WHERE operation_id = ?", (op_id,))
                    purge_op_dirs.append(op_id)
                counts["purged_operations"] = len(purge_rows)

                # 4. Prune inactive orphan draft sessions (7d) & inactive orphan sessions (30d),
                # always protecting active_keys, selected/active sessions, saved runs, ops, and undelivered composer patches.
                op_scopes = {
                    row["scope_key"]
                    for row in db.execute("SELECT DISTINCT scope_key FROM operations").fetchall()
                }
                pending_composers = {
                    row["key"]
                    for row in db.execute("SELECT key FROM agent_composers WHERE pending != '[]'").fetchall()
                }
                protected = active_set | op_scopes | pending_composers
                session_rows = db.execute("SELECT key, scope, run_id, active, updated_at FROM agent_sessions").fetchall()
                pruned_keys: list[str] = []
                for row in session_rows:
                    key = row["key"]
                    scope = row["scope"]
                    run_id = row["run_id"] or ""
                    if (
                        row["active"]
                        or key in protected
                        or scope in protected
                        or (run_id and run_id in protected)
                        or saved_run_fn(key)
                        or saved_run_fn(scope)
                        or (run_id and saved_run_fn(run_id))
                    ):
                        continue
                    updated_ts = _parse_iso_epoch(row["updated_at"])
                    if updated_ts is None:
                        continue
                    is_draft_scope = scope.startswith(("wr_", "cr_"))
                    age = now_ts - updated_ts
                    if (is_draft_scope and age > ORPHAN_DRAFT_TTL) or age > ORPHAN_SESSION_TTL:
                        pruned_keys.append(key)
                if pruned_keys:
                    pruned_keys = pruned_keys[:_GC_BATCH_LIMIT]
                    db.executemany("DELETE FROM agent_sessions WHERE key = ?", ((k,) for k in pruned_keys))
                    db.executemany(
                        "DELETE FROM agent_composers WHERE key = ? AND pending = '[]'",
                        ((k,) for k in pruned_keys),
                    )
                    counts["pruned_sessions"] = len(pruned_keys)

                remaining_sessions = {
                    row["key"] for row in db.execute("SELECT key FROM agent_sessions").fetchall()
                }
                composer_rows = db.execute("SELECT key, last_seen, pending FROM agent_composers").fetchall()
                stale_composers: list[str] = []
                for crow in composer_rows:
                    ckey = crow["key"]
                    if (
                        ckey in STAGE_COMPOSER_KEYS
                        or ckey in protected
                        or ckey in remaining_sessions
                        or saved_run_fn(ckey)
                        or crow["pending"] != "[]"
                    ):
                        continue
                    if int(crow["last_seen"] or 0) < now_ts - ORPHAN_DRAFT_TTL:
                        stale_composers.append(ckey)
                if stale_composers:
                    stale_composers = stale_composers[:_GC_BATCH_LIMIT]
                    db.executemany(
                        "DELETE FROM agent_composers WHERE key = ? AND pending = '[]'",
                        ((k,) for k in stale_composers),
                    )
                    counts["pruned_composers"] = len(stale_composers)

            existing_op_ids = {
                row["operation_id"] for row in db.execute("SELECT operation_id FROM operations").fetchall()
            }

        # Post-commit filesystem cleanup (never while holding SQLite lock).
        purged_set = set(purge_op_dirs)
        for op_id in dict.fromkeys(purge_op_dirs):
            shutil.rmtree(self.inputs_dir / op_id, ignore_errors=True)

        # 3. Always reclaim heavy frozen binaries (.bin/.mp4) in bounded batches using inputs_pruned + ORDER BY
        # so already-cleaned `done` operations can never starve older `failed`/`canceled`/`partial` operations.
        expired_to_mark: list[str] = []
        for op_id in dict.fromkeys(clean_binary_ops):
            if op_id in purged_set:
                continue
            removed, remaining = self._clean_operation_binaries(self.inputs_dir / op_id)
            if removed:
                counts["cleaned_binary_ops"] += 1
            if not remaining:
                expired_to_mark.append(op_id)
        if expired_to_mark:
            with self.transaction() as db:
                db.executemany(
                    """UPDATE operations SET inputs_pruned = 1
                       WHERE operation_id = ? AND state IN ('done', 'failed', 'canceled', 'partial')""",
                    ((op_id,) for op_id in expired_to_mark),
                )

        max_binary_batches = 20
        for _ in range(max_binary_batches):
            with self.transaction() as db:
                binary_rows = db.execute(
                    """SELECT o.operation_id, o.frozen_refs_json FROM operations o
                       WHERE o.inputs_pruned = 0
                         AND (
                             o.state = 'done'
                             OR (o.state IN ('failed', 'canceled', 'partial') AND o.updated_at < ?)
                         )
                         AND NOT EXISTS (
                             SELECT 1 FROM operation_items i
                             WHERE i.operation_id = o.operation_id
                               AND i.state IN ('awaiting_approval', 'queued', 'running', 'unknown')
                         )
                       ORDER BY o.updated_at ASC
                       LIMIT ?""",
                    (now_ts - FAILED_INPUT_TTL, _GC_BATCH_LIMIT),
                ).fetchall()
                legacy_ids: list[str] = []
                batch_clean: list[str] = []
                for row in binary_rows:
                    op_id = row["operation_id"]
                    if _frozen_has_complete_digests(row["frozen_refs_json"]):
                        batch_clean.append(op_id)
                    else:
                        legacy_ids.append(op_id)
                if legacy_ids:
                    db.executemany(
                        "UPDATE operations SET inputs_pruned = 2 WHERE operation_id = ?",
                        ((op_id,) for op_id in legacy_ids),
                    )
            if not binary_rows:
                break
            cleaned_ids: list[str] = []
            for op_id in batch_clean:
                if op_id in purged_set:
                    continue
                removed, remaining = self._clean_operation_binaries(self.inputs_dir / op_id)
                if removed:
                    counts["cleaned_binary_ops"] += 1
                if not remaining:
                    cleaned_ids.append(op_id)
            if cleaned_ids:
                with self.transaction() as db:
                    db.executemany(
                        """UPDATE operations SET inputs_pruned = 1
                           WHERE operation_id = ? AND state IN ('done', 'failed', 'canceled', 'partial')""",
                        ((op_id,) for op_id in cleaned_ids),
                    )
            if len(binary_rows) < _GC_BATCH_LIMIT or (not cleaned_ids and not legacy_ids):
                break

        if self.inputs_dir.is_dir():
            candidates: list[Path] = []
            for entry in list(self.inputs_dir.iterdir()):
                name = entry.name
                if entry.is_symlink() or not entry.is_dir() or not _OP_DIR_RE.fullmatch(name):
                    continue
                if name in existing_op_ids:
                    continue
                try:
                    # Leave very fresh staging folders alone so concurrent create() cannot race GC.
                    if now_ts - entry.stat().st_mtime < 60:
                        continue
                except OSError:
                    continue
                candidates.append(entry)

            for entry in candidates:
                name = entry.name
                claimed: Path | None = None
                # Revalidate ownership & atomically claim the orphan dir under the SQLite publication lock
                # so a concurrent Operations.create() commit cannot have its live directory deleted.
                with self.transaction() as db:
                    if db.execute("SELECT 1 FROM operations WHERE operation_id = ?", (name,)).fetchone() is not None:
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_dir():
                            continue
                        if now_ts - entry.stat().st_mtime < 60:
                            continue
                        target = self.inputs_dir / f".orphan-{name}-{secrets.token_hex(4)}"
                        os.rename(entry, target)
                        claimed = target
                    except OSError:
                        continue
                if claimed is not None:
                    shutil.rmtree(claimed, ignore_errors=True)
                    counts["removed_orphan_dirs"] += 1
        return counts

    def telemetry(self):
        with self.transaction() as db:
            rows = db.execute("""SELECT tool_name, op, ok, error_code, retry_in_turn, latency_ms, cache_hit_tokens,
                               cache_miss_tokens, proposal_outcome FROM tool_telemetry WHERE created_at >= ?
                               ORDER BY id DESC LIMIT ?""", (int(time.time()) - TELEMETRY_TTL, TELEMETRY_MAX)).fetchall()
        tool_rows = [row for row in rows if row["tool_name"] != "_turn"]
        groups = defaultdict(list)
        op_groups = defaultdict(list)
        errors, outcomes = Counter(), Counter()
        for row in tool_rows:
            groups[row["tool_name"]].append(row)
            op_key = f"{row['tool_name']}:{row['op']}" if row["op"] else row["tool_name"]
            op_groups[op_key].append(row)
            if row["error_code"]:
                errors[row["error_code"]] += 1
            if row["proposal_outcome"]:
                outcomes[row["proposal_outcome"]] += 1

        def summary(records):
            count = len(records)
            times = sorted(entry["latency_ms"] for entry in records)
            return {"total": count, "success_rate": sum(entry["ok"] for entry in records) / count if count else 0,
                    "p50_ms": times[math.ceil(count * .50) - 1] if count else 0,
                    "p95_ms": times[math.ceil(count * .95) - 1] if count else 0,
                    "retries": sum(entry["retry_in_turn"] for entry in records)}
        adopted = outcomes["applied"] + outcomes["undone"]
        decided = adopted + outcomes["rejected"]
        return {
            **summary(tool_rows),
            "by_tool": {name: summary(group) for name, group in sorted(groups.items())},
            "by_tool_op": {key: summary(group) for key, group in sorted(op_groups.items())},
            "by_error": dict(errors),
            "cache_hit_tokens": sum(row["cache_hit_tokens"] for row in rows),
            "cache_miss_tokens": sum(row["cache_miss_tokens"] for row in rows),
            "proposal_outcomes": dict(outcomes),
            "proposal_adoption_rate": adopted / decided if decided else 0,
        }

    @staticmethod
    def _iso_now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @staticmethod
    def _iso_from_epoch(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @staticmethod
    def _row_target(row) -> tuple[str, str | None]:
        keys = row.keys()
        raw_kind = row["target_kind"] if "target_kind" in keys else ""
        raw_id = row["target_id"] if "target_id" in keys else None
        if raw_kind in TARGET_KINDS:
            return raw_kind, raw_id
        return derive_session_target(
            row["workspace"],
            row["run_id"],
            row["scope"],
            background=bool(row["background"]) if "background" in keys else False,
        )

    @classmethod
    def _session_dict(cls, row) -> dict:
        target_kind, target_id = cls._row_target(row)
        return {
            "key": row["key"],
            "scope": row["scope"],
            "title": row["title"] or "",
            "workspace": row["workspace"] if row["workspace"] in {"workflow", "image", "video"} else "workflow",
            "updated_at": row["updated_at"],
            "message_count": int(row["message_count"] or 0),
            "preview": plain_preview(row["preview"] or ""),
            "active": bool(row["active"]),
            "background": bool(row["background"]) if "background" in row.keys() else False,
            "run_id": row["run_id"],
            "target": session_target_dict(target_kind, target_id),
        }

    @classmethod
    def _session_sync_dict(cls, row) -> dict:
        keys = row.keys()
        base = cls._session_dict(row)
        target_kind, target_id = cls._row_target(row)
        raw_dsh = row["dsh_session_id"] if "dsh_session_id" in keys else None
        resolved_dsh = raw_dsh if isinstance(raw_dsh, str) and raw_dsh else row["key"]
        return {
            **base,
            "target_kind": target_kind,
            "target_id": target_id,
            "dsh_session_id": resolved_dsh,
            "raw_dsh_session_id": raw_dsh if isinstance(raw_dsh, str) and raw_dsh else None,
            "dsh_created_at": opt_nonneg_int(row["dsh_created_at"]) if "dsh_created_at" in keys else None,
            "last_dsh_seq": opt_nonneg_int(row["last_dsh_seq"]) if "last_dsh_seq" in keys else None,
            "created_at": row["created_at"],
        }

    @staticmethod
    def _enqueue_pending_dsh_forgets_db(db, session_ids: Iterable[str]) -> None:
        now = int(time.time())
        unique = [
            sid.strip()
            for sid in dict.fromkeys(session_ids)
            if isinstance(sid, str) and sid.strip() and sid.strip() not in STAGE_COMPOSER_KEYS
        ]
        if unique:
            db.executemany(
                "INSERT INTO pending_dsh_forgets (session_id, created_at) VALUES (?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET created_at = excluded.created_at",
                ((sid, now) for sid in unique),
            )

    @staticmethod
    def _clear_pending_dsh_forgets_db(db, session_ids: Iterable[str | None]) -> int:
        unique = [sid.strip() for sid in dict.fromkeys(session_ids) if isinstance(sid, str) and sid.strip()]
        if not unique:
            return 0
        placeholders = ",".join("?" for _ in unique)
        return db.execute(
            f"DELETE FROM pending_dsh_forgets WHERE session_id IN ({placeholders})",
            tuple(unique),
        ).rowcount

    def enqueue_pending_dsh_forget(self, session_id: str) -> None:
        clean = str(session_id or "").strip()
        if not clean or clean in STAGE_COMPOSER_KEYS:
            return
        with self.transaction() as db:
            self._enqueue_pending_dsh_forgets_db(db, (clean,))

    def clear_pending_dsh_forget(self, session_id: str) -> bool:
        clean = str(session_id or "").strip()
        if not clean:
            return False
        with self.transaction() as db:
            return self._clear_pending_dsh_forgets_db(db, (clean,)) > 0

    def list_pending_dsh_forgets(self, *, limit: int = 256) -> list[str]:
        cap = max(1, min(int(limit), 1024))
        with self.transaction() as db:
            rows = db.execute(
                "SELECT session_id FROM pending_dsh_forgets ORDER BY created_at ASC, session_id ASC LIMIT ?",
                (cap,),
            ).fetchall()
        return [row["session_id"] for row in rows]

    def is_pending_dsh_forget(self, session_id: str) -> bool:
        clean = str(session_id or "").strip()
        if not clean:
            return False
        with self.transaction() as db:
            row = db.execute(
                "SELECT 1 FROM pending_dsh_forgets WHERE session_id = ?",
                (clean,),
            ).fetchone()
        return row is not None

    def get_session_sync_state(self, key: str) -> dict | None:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_sync_dict(row) if row is not None else None

    def list_recent_interactive_sessions(self, *, limit: int = 5, hours: float = 24.0) -> list[dict]:
        cap = max(1, min(int(limit), 100))
        cutoff = datetime.now(timezone.utc) - timedelta(hours=max(0.0, float(hours)))
        cutoff_iso = cutoff.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with self.transaction() as db:
            rows = db.execute(
                """SELECT s.* FROM agent_sessions s
                   WHERE s.background = 0
                     AND s.updated_at >= ?
                     AND NOT EXISTS (
                         SELECT 1 FROM pending_dsh_forgets f
                         WHERE f.session_id = s.key
                            OR f.session_id = COALESCE(NULLIF(s.dsh_session_id, ''), s.key)
                     )
                   ORDER BY s.updated_at DESC
                   LIMIT ?""",
                (cutoff_iso, cap),
            ).fetchall()
        return [self._session_sync_dict(row) for row in rows]

    def commit_session_sync(
        self,
        key: str,
        *,
        dsh_created_at: int | None,
        last_dsh_seq: int | None,
        epoch_reset: bool = False,
        added_count: int = 0,
        upgraded_count: int = 0,
        preview: str | None = None,
        title: str | None = None,
    ) -> dict | None:
        """Advance DSH cursor atomically; only bump drawer metadata when rows were added or upgraded."""
        norm_created = opt_nonneg_int(dsh_created_at)
        norm_seq = opt_nonneg_int(last_dsh_seq)
        add_n = max(0, int(added_count))
        upg_n = max(0, int(upgraded_count))
        with self.transaction() as db:
            existing = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if existing is None:
                return None
            prev_created = opt_nonneg_int(existing["dsh_created_at"])
            prev_seq = opt_nonneg_int(existing["last_dsh_seq"])
            if epoch_reset:
                new_created = norm_created
                new_seq = norm_seq
            else:
                new_created = norm_created if norm_created is not None else prev_created
                if prev_created is not None and norm_created is not None and norm_created != prev_created:
                    new_seq = norm_seq
                elif norm_seq is not None and prev_seq is not None:
                    new_seq = max(prev_seq, norm_seq)
                else:
                    new_seq = norm_seq if norm_seq is not None else prev_seq

            if add_n > 0 or upg_n > 0:
                now = self._iso_now()
                new_count = int(existing["message_count"] or 0) + add_n
                new_title = existing["title"] or ((title or "").strip()[:48])
                new_preview = plain_preview(preview) if preview is not None else plain_preview(existing["preview"])
                db.execute(
                    """UPDATE agent_sessions
                       SET dsh_created_at = ?, last_dsh_seq = ?,
                           message_count = ?, title = ?, preview = ?, updated_at = ?
                       WHERE key = ?""",
                    (new_created, new_seq, new_count, new_title, new_preview, now, key),
                )
            else:
                db.execute(
                    "UPDATE agent_sessions SET dsh_created_at = ?, last_dsh_seq = ? WHERE key = ?",
                    (new_created, new_seq, key),
                )
            updated = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(updated) if updated is not None else None

    def backfill_legacy_sessions_from_disk(self, root: Path, *, workflows=None) -> int:
        """One-time startup scan of ``conversations/*/recent.json`` to index legacy sessions."""
        if self.get_setting("session_index_backfilled_v1"):
            return 0
        conv_root = profile_home(Path(root).resolve()) / "conversations"
        candidates: list[dict] = []
        if conv_root.is_dir():
            try:
                entries = list(conv_root.iterdir())
            except OSError:
                entries = []
            for entry in entries:
                key = entry.name
                if entry.is_symlink() or not entry.is_dir() or not _STUDIO_SESSION_KEY_RE.fullmatch(key):
                    continue
                recent_path = entry / "recent.json"
                if not recent_path.is_file():
                    continue
                try:
                    raw = json.loads(recent_path.read_text(encoding="utf-8"))
                    mtime = recent_path.stat().st_mtime
                except (OSError, ValueError):
                    continue
                if not isinstance(raw, list):
                    continue
                valid = [
                    r for r in raw
                    if isinstance(r, dict)
                    and r.get("state") in {"done", "error", "stopped"}
                    and all(isinstance(r.get(k), str) for k in ("id", "user", "answer"))
                    and isinstance(r.get("tools"), list)
                ]
                if not valid:
                    continue
                is_bg = all(bool(r.get("background")) for r in valid)
                non_bg = [r for r in valid if not r.get("background")]
                ref_rows = non_bg or valid
                ws = next(
                    (
                        r["workspace"]
                        for r in reversed(ref_rows)
                        if r.get("workspace") in ("workflow", "image", "video")
                    ),
                    "image" if key.startswith("cr_") else "workflow",
                )
                run_id = None
                if ws == "workflow" and _RUN_ID_TARGET_RE.fullmatch(key):
                    if workflows is not None:
                        try:
                            if workflows.get_run(key):
                                run_id = key
                        except Exception:
                            run_id = None
                    elif self._default_saved_run(key):
                        run_id = key
                title = next((r["user"].strip()[:48] for r in ref_rows if r["user"].strip()), "")
                preview = plain_preview(ref_rows[-1].get("answer") or "")
                iso_ts = self._iso_from_epoch(mtime)
                target_kind, target_id = derive_session_target(ws, run_id, key, background=is_bg)
                candidates.append({
                    "key": key,
                    "scope": key,
                    "title": title,
                    "workspace": ws,
                    "run_id": run_id,
                    "target_kind": target_kind,
                    "target_id": target_id,
                    "message_count": len(valid),
                    "preview": preview,
                    "background": 1 if is_bg else 0,
                    "updated_at": iso_ts,
                })

        inserted = 0
        now_ts = int(time.time())
        with self.transaction() as db:
            done_row = db.execute(
                "SELECT value_json FROM agent_settings WHERE key = ?",
                ("session_index_backfilled_v1",),
            ).fetchone()
            if done_row is not None:
                return 0
            for item in candidates:
                key = item["key"]
                if db.execute("SELECT 1 FROM agent_sessions WHERE key = ?", (key,)).fetchone() is not None:
                    continue
                if db.execute("SELECT 1 FROM pending_dsh_forgets WHERE session_id = ?", (key,)).fetchone() is not None:
                    continue
                db.execute(
                    """INSERT INTO agent_sessions
                       (key, scope, title, workspace, run_id, target_kind, target_id,
                        dsh_created_at, last_dsh_seq, message_count, preview, active,
                        background, dsh_session_id, updated_at, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 0, ?, NULL, ?, ?)""",
                    (
                        key,
                        item["scope"],
                        item["title"],
                        item["workspace"],
                        item["run_id"],
                        item["target_kind"],
                        item["target_id"],
                        item["message_count"],
                        item["preview"],
                        item["background"],
                        item["updated_at"],
                        item["updated_at"],
                    ),
                )
                inserted += 1
            db.execute(
                "INSERT INTO agent_settings(key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                ("session_index_backfilled_v1", dump({"done": True, "count": inserted, "at": now_ts}), now_ts),
            )
        return inserted

    def list_sessions(
        self,
        *,
        limit: int = 30,
        include_background: bool = False,
        target_kind: str | None = None,
        target_id: str | None = None,
    ) -> list[dict]:
        """List global sessions ordered by ``updated_at DESC`` (interactive-only by default)."""
        cap = max(1, min(int(limit), 100))
        clauses: list[str] = []
        params: list[object] = []
        if not include_background:
            clauses.append("background = 0")
        if target_kind is not None:
            clauses.append("target_kind = ?")
            params.append(target_kind)
            if target_id is None:
                clauses.append("target_id IS NULL")
            else:
                clauses.append("target_id = ?")
                params.append(target_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.transaction() as db:
            rows = db.execute(
                f"SELECT * FROM agent_sessions {where} ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (*params, cap),
            ).fetchall()
        return [self._session_dict(row) for row in rows]

    def get_session(self, key: str) -> dict | None:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(row) if row else None

    def resolve_dsh_session_id(self, key: str) -> str:
        """Return the host DSH session ID bound to `key` (defaults to `key` for non-forked sessions)."""
        with self.transaction() as db:
            row = db.execute("SELECT dsh_session_id FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        dsh_id = row["dsh_session_id"] if row is not None else None
        return dsh_id if isinstance(dsh_id, str) and dsh_id else key

    def resolve_session_by_dsh_id(self, dsh_session_id: str) -> dict | None:
        """Resolve the Studio session bound to host `dsh_session_id`, preferring explicit `dsh_session_id` over `key`."""
        clean = str(dsh_session_id or "").strip()
        if not clean:
            return None
        with self.transaction() as db:
            row = db.execute(
                """SELECT * FROM agent_sessions
                   WHERE dsh_session_id = ?
                      OR (key = ? AND (dsh_session_id IS NULL OR dsh_session_id = ''))
                   ORDER BY CASE WHEN dsh_session_id = ? THEN 0 ELSE 1 END,
                            updated_at DESC
                   LIMIT 1""",
                (clean, clean, clean),
            ).fetchone()
        return self._session_dict(row) if row is not None else None

    def protected_session_keys(self) -> set[str]:
        """Return all persisted session/composer keys, scopes, target IDs, and run IDs that must not be pruned on disk."""
        protected: set[str] = set()
        with self.transaction() as db:
            for row in db.execute("SELECT key, scope, run_id, target_id FROM agent_sessions").fetchall():
                for col in ("key", "scope", "run_id", "target_id"):
                    val = row[col]
                    if isinstance(val, str) and val:
                        protected.add(val)
            for row in db.execute("SELECT key FROM agent_composers").fetchall():
                val = row["key"]
                if isinstance(val, str) and val:
                    protected.add(val)
        return protected

    def prompt_session(
        self,
        target_kind: str,
        target_id: str | None = None,
        *,
        selected: str | None = None,
        exclude_keys: Iterable[str] = (),
    ) -> str:
        """Select or create an interactive global session targeting ``(target_kind, target_id)``."""
        eff_tk, eff_tid, ws, run_id = target_mirror_fields(target_kind, target_id)
        excluded = {k for k in exclude_keys if isinstance(k, str) and k}
        now = self._iso_now()
        with self.transaction() as db:
            if selected:
                row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (selected,)).fetchone()
                if row is not None:
                    if row["background"]:
                        raise HarnessError(
                            "invalid_argument",
                            message="不能将改写写入后台步骤会话",
                            details={"reason": "不能将改写写入后台步骤会话", "fields": ["conversation_key"]},
                        )
                    cur_tk, cur_tid = self._row_target(row)
                    if (cur_tk, cur_tid) == (eff_tk, eff_tid):
                        return selected
                    if cur_tk == "none" and eff_tk != "none":
                        db.execute(
                            """UPDATE agent_sessions
                               SET target_kind = ?, target_id = ?, workspace = ?, run_id = ?, updated_at = ?
                               WHERE key = ?""",
                            (eff_tk, eff_tid, ws, run_id, now, selected),
                        )
                        return selected
                    raise HarnessError(
                        "invalid_argument",
                        message="当前对话不属于这个工作目标",
                        details={"reason": "当前对话不属于这个工作目标", "fields": ["conversation_key"]},
                    )
                self._clear_pending_dsh_forgets_db(db, (selected,))
                db.execute(
                    """INSERT INTO agent_sessions
                       (key, scope, title, workspace, run_id, target_kind, target_id,
                        message_count, preview, active, background, updated_at, created_at)
                       VALUES (?, ?, '', ?, ?, ?, ?, 0, '', 0, 0, ?, ?)""",
                    (selected, selected, ws, run_id, eff_tk, eff_tid, now, now),
                )
                return selected

            if eff_tid is None:
                candidates = db.execute(
                    """SELECT key FROM agent_sessions
                       WHERE background = 0 AND target_kind = ? AND target_id IS NULL
                       ORDER BY updated_at DESC, rowid DESC LIMIT 32""",
                    (eff_tk,),
                ).fetchall()
            else:
                candidates = db.execute(
                    """SELECT key FROM agent_sessions
                       WHERE background = 0 AND target_kind = ? AND target_id = ?
                       ORDER BY updated_at DESC, rowid DESC LIMIT 32""",
                    (eff_tk, eff_tid),
                ).fetchall()
            for cand in candidates:
                if cand["key"] not in excluded:
                    return cand["key"]

            key = f"as_{secrets.token_hex(16)}"
            self._clear_pending_dsh_forgets_db(db, (key,))
            db.execute(
                """INSERT INTO agent_sessions
                   (key, scope, title, workspace, run_id, target_kind, target_id,
                    message_count, preview, active, background, updated_at, created_at)
                   VALUES (?, ?, '', ?, ?, ?, ?, 0, '', 0, 0, ?, ?)""",
                (key, key, ws, run_id, eff_tk, eff_tid, now, now),
            )
            return key

    def background_session(self, scope: str, workspace: str, run_id: str | None, title: str = "") -> str:
        with self.transaction() as db:
            if run_id:
                row = db.execute(
                    """SELECT key FROM agent_sessions
                       WHERE background = 1 AND (run_id = ? OR (target_kind = 'workflow_run' AND target_id = ?) OR scope = ?)
                       ORDER BY updated_at DESC, rowid DESC LIMIT 1""",
                    (run_id, run_id, scope),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT key FROM agent_sessions WHERE scope = ? AND background = 1 ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                    (scope,),
                ).fetchone()
            if row:
                return row["key"]
        return self.create_session(
            scope=scope,
            workspace=workspace,
            run_id=run_id,
            title=title or "后台步骤记录",
            background=True,
        )["key"]

    def create_session(
        self,
        *,
        scope: str | None = None,
        workspace: str | None = None,
        run_id: str | None = None,
        title: str = "",
        preferred_key: str | None = None,
        background: bool = False,
        message_count: int = 0,
        preview: str = "",
        dsh_session_id: str | None = None,
        target_kind: str | None = None,
        target_id: str | None = None,
        dsh_created_at: int | None = None,
        last_dsh_seq: int | None = None,
    ) -> dict:
        now = self._iso_now()
        clean_dsh_id = dsh_session_id.strip() if isinstance(dsh_session_id, str) and dsh_session_id.strip() else None
        clean_preview = plain_preview(preview)
        norm_created = opt_nonneg_int(dsh_created_at)
        norm_seq = opt_nonneg_int(last_dsh_seq)
        if target_kind is not None:
            eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(target_kind, target_id)
        else:
            base_ws = workspace if workspace in {"workflow", "image", "video"} else "workflow"
            derived_tk, derived_tid = derive_session_target(base_ws, run_id, scope, background=background)
            eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(derived_tk, derived_tid)
            if background and workspace in {"workflow", "image", "video"}:
                eff_ws = workspace
        key = preferred_key if isinstance(preferred_key, str) and preferred_key.strip() else f"as_{secrets.token_hex(16)}"
        eff_scope = (scope or eff_run_id or key) if background else key
        with self.transaction() as db:
            self._clear_pending_dsh_forgets_db(db, (key, clean_dsh_id))
            db.execute(
                """INSERT INTO agent_sessions
                   (key, scope, title, workspace, run_id, target_kind, target_id,
                    dsh_created_at, last_dsh_seq, message_count, preview, active,
                    background, dsh_session_id, updated_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET updated_at = excluded.updated_at,
                       dsh_session_id = COALESCE(agent_sessions.dsh_session_id, excluded.dsh_session_id),
                       dsh_created_at = COALESCE(agent_sessions.dsh_created_at, excluded.dsh_created_at),
                       last_dsh_seq = COALESCE(agent_sessions.last_dsh_seq, excluded.last_dsh_seq)""",
                (
                    key,
                    eff_scope,
                    (title or "")[:80],
                    eff_ws,
                    eff_run_id,
                    eff_tk,
                    eff_tid,
                    norm_created,
                    norm_seq,
                    max(0, int(message_count)),
                    clean_preview,
                    1 if background else 0,
                    clean_dsh_id,
                    now,
                    now,
                ),
            )
            row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(row)

    def ensure_session(
        self,
        *,
        key: str,
        scope: str | None = None,
        workspace: str | None = None,
        run_id: str | None = None,
        title: str = "",
        message_count: int = 0,
        preview: str = "",
        background: bool = False,
        target_kind: str | None = None,
        target_id: str | None = None,
    ) -> dict:
        now = self._iso_now()
        if target_kind is not None:
            eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(target_kind, target_id)
        else:
            base_ws = workspace if workspace in {"workflow", "image", "video"} else "workflow"
            derived_tk, derived_tid = derive_session_target(base_ws, run_id, scope or key, background=background)
            eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(derived_tk, derived_tid)
        eff_scope = (scope or eff_run_id or key) if background else (scope or key)
        with self.transaction() as db:
            self._clear_pending_dsh_forgets_db(db, (key,))
            existing = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if existing is not None:
                return self._session_dict(existing)
            db.execute(
                """INSERT INTO agent_sessions
                   (key, scope, title, workspace, run_id, target_kind, target_id,
                    message_count, preview, active, background, updated_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)""",
                (
                    key,
                    eff_scope,
                    (title or "")[:80],
                    eff_ws,
                    eff_run_id,
                    eff_tk,
                    eff_tid,
                    max(0, int(message_count)),
                    plain_preview(preview),
                    1 if background else 0,
                    now,
                    now,
                ),
            )
            row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(row)

    def touch_session(
        self,
        key: str,
        *,
        scope: str | None = None,
        workspace: str = "workflow",
        run_id: str | None = None,
        title: str | None = None,
        preview: str | None = None,
        increment_count: bool = False,
        background: bool = False,
        create_if_missing: bool = True,
        dsh_session_id: str | None = None,
        dsh_created_at: int | None = None,
        last_dsh_seq: int | None = None,
        target_kind: str | None = None,
        target_id: str | None = None,
    ) -> dict | None:
        ws = workspace if workspace in {"workflow", "image", "video"} else "workflow"
        now = self._iso_now()
        clean_dsh_id = dsh_session_id.strip() if isinstance(dsh_session_id, str) and dsh_session_id.strip() else None
        norm_created = opt_nonneg_int(dsh_created_at)
        norm_seq = opt_nonneg_int(last_dsh_seq)
        with self.transaction() as db:
            existing = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if existing is None and not create_if_missing:
                return None
            if existing is None:
                self._clear_pending_dsh_forgets_db(db, (key, clean_dsh_id))
                clean_title = (title or "").strip()[:48]
                clean_preview = plain_preview(preview)
                eff_scope = (scope or run_id or key) if background else (scope or key)
                if target_kind is not None:
                    eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(target_kind, target_id)
                else:
                    derived_tk, derived_tid = derive_session_target(ws, run_id, eff_scope, background=background)
                    eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(derived_tk, derived_tid)
                db.execute(
                    """INSERT INTO agent_sessions
                       (key, scope, title, workspace, run_id, target_kind, target_id,
                        dsh_created_at, last_dsh_seq, message_count, preview, active,
                        background, dsh_session_id, updated_at, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                    (
                        key,
                        eff_scope,
                        clean_title,
                        eff_ws,
                        eff_run_id,
                        eff_tk,
                        eff_tid,
                        norm_created,
                        norm_seq,
                        1 if increment_count else 0,
                        clean_preview,
                        1 if background else 0,
                        clean_dsh_id,
                        now,
                        now,
                    ),
                )
            else:
                new_title = existing["title"] or ((title or "").strip()[:48])
                new_preview = plain_preview(preview) if preview is not None else plain_preview(existing["preview"])
                new_count = int(existing["message_count"] or 0) + (1 if increment_count else 0)
                prev_created = opt_nonneg_int(existing["dsh_created_at"])
                prev_seq = opt_nonneg_int(existing["last_dsh_seq"])
                if norm_created is not None:
                    if prev_created is not None and norm_created != prev_created:
                        new_created = norm_created
                        new_seq = norm_seq
                    else:
                        new_created = norm_created
                        if norm_seq is not None and prev_seq is not None:
                            new_seq = max(prev_seq, norm_seq)
                        else:
                            new_seq = norm_seq if norm_seq is not None else prev_seq
                else:
                    new_created = prev_created
                    if norm_seq is not None and prev_seq is not None:
                        new_seq = max(prev_seq, norm_seq)
                    else:
                        new_seq = norm_seq if norm_seq is not None else prev_seq
                cur_tk, cur_tid = self._row_target(existing)
                new_ws = existing["workspace"] if existing["workspace"] in {"workflow", "image", "video"} else "workflow"
                new_run_id = existing["run_id"]
                if target_kind is not None:
                    cand_tk, cand_tid, cand_ws, cand_run_id = target_mirror_fields(target_kind, target_id)
                    # Never downgrade an already-promoted workflow_run back to the same workflow_draft.
                    if cur_tk == "workflow_run" and cand_tk == "workflow_draft" and cur_tid == cand_tid:
                        new_tk, new_tid = cur_tk, cur_tid
                    else:
                        new_tk, new_tid, new_ws, new_run_id = cand_tk, cand_tid, cand_ws, cand_run_id
                else:
                    new_tk, new_tid = cur_tk, cur_tid
                db.execute(
                    """UPDATE agent_sessions
                       SET title = ?, preview = ?, message_count = ?, workspace = ?, run_id = ?,
                           target_kind = ?, target_id = ?,
                           dsh_created_at = ?, last_dsh_seq = ?,
                           dsh_session_id = COALESCE(dsh_session_id, ?),
                           updated_at = ?
                       WHERE key = ?""",
                    (
                        new_title,
                        new_preview,
                        new_count,
                        new_ws,
                        new_run_id,
                        new_tk,
                        new_tid,
                        new_created,
                        new_seq,
                        clean_dsh_id,
                        now,
                        key,
                    ),
                )
            row = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(row)

    def update_session_target(
        self,
        key: str,
        target_kind: str,
        target_id: str | None = None,
        *,
        bump_updated_at: bool = True,
    ) -> dict | None:
        """Atomically update a session's explicit ``SessionTarget`` and mirrored ``(workspace, run_id)``."""
        eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(target_kind, target_id)
        now = self._iso_now()
        with self.transaction() as db:
            existing = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if existing is None:
                return None
            if bump_updated_at:
                db.execute(
                    """UPDATE agent_sessions
                       SET target_kind = ?, target_id = ?, workspace = ?, run_id = ?, updated_at = ?
                       WHERE key = ?""",
                    (eff_tk, eff_tid, eff_ws, eff_run_id, now, key),
                )
            else:
                db.execute(
                    """UPDATE agent_sessions
                       SET target_kind = ?, target_id = ?, workspace = ?, run_id = ?
                       WHERE key = ?""",
                    (eff_tk, eff_tid, eff_ws, eff_run_id, key),
                )
            updated = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return self._session_dict(updated) if updated is not None else None

    def pin_session_target_if_none(
        self,
        key: str,
        target_kind: str,
        target_id: str | None = None,
    ) -> tuple[dict | None, bool]:
        """Atomically auto-pin ``key`` iff its current target is ``none`` and the new target is concrete."""
        eff_tk, eff_tid, eff_ws, eff_run_id = target_mirror_fields(target_kind, target_id)
        now = self._iso_now()
        with self.transaction() as db:
            existing = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if existing is None:
                return None, False
            cur_tk, _ = self._row_target(existing)
            if cur_tk != "none" or eff_tk == "none":
                return self._session_dict(existing), False
            db.execute(
                """UPDATE agent_sessions
                   SET target_kind = ?, target_id = ?, workspace = ?, run_id = ?, updated_at = ?
                   WHERE key = ?""",
                (eff_tk, eff_tid, eff_ws, eff_run_id, now, key),
            )
            updated = db.execute("SELECT * FROM agent_sessions WHERE key = ?", (key,)).fetchone()
        return (self._session_dict(updated), True) if updated is not None else (None, False)

    def promote_draft_targets(self, draft_ids: Iterable[str | None], run_id: str) -> list[dict]:
        """Atomically promote interactive sessions targeting any ``draft_id`` in ``draft_ids`` to ``workflow_run(run_id)``."""
        if not isinstance(run_id, str) or not _RUN_ID_TARGET_RE.fullmatch(run_id):
            return []
        canonical: list[str] = []
        for raw in draft_ids:
            if not isinstance(raw, str) or not raw.strip():
                continue
            val = raw.strip()
            if re.fullmatch(r"[a-f0-9]{32}", val):
                val = f"wr_{val}"
            if _RUN_ID_TARGET_RE.fullmatch(val) and val not in canonical:
                canonical.append(val)
        if not canonical:
            return []
        now = self._iso_now()
        placeholders = ",".join("?" for _ in canonical)
        with self.transaction() as db:
            rows = db.execute(
                f"""SELECT key FROM agent_sessions
                    WHERE background = 0
                      AND target_kind = 'workflow_draft'
                      AND target_id IN ({placeholders})""",
                tuple(canonical),
            ).fetchall()
            keys = [r["key"] for r in rows]
            if not keys:
                return []
            k_placeholders = ",".join("?" for _ in keys)
            db.execute(
                f"""UPDATE agent_sessions
                    SET target_kind = 'workflow_run', target_id = ?, run_id = ?,
                        workspace = 'workflow', updated_at = ?
                    WHERE key IN ({k_placeholders})""",
                (run_id, run_id, now, *keys),
            )
            updated = db.execute(
                f"SELECT * FROM agent_sessions WHERE key IN ({k_placeholders}) ORDER BY updated_at DESC",
                tuple(keys),
            ).fetchall()
        return [self._session_dict(row) for row in updated]

    def promote_draft_target(self, draft_id: str, run_id: str) -> list[dict]:
        """Convenience wrapper promoting interactive sessions targeting ``draft_id`` to ``workflow_run(run_id)``."""
        return self.promote_draft_targets((draft_id,), run_id)

    @staticmethod
    def _delete_non_active_operations_db(db, scope_keys: list[str]) -> list[str]:
        if not scope_keys:
            return []
        placeholders = ",".join("?" for _ in scope_keys)
        op_rows = db.execute(
            f"""SELECT o.operation_id FROM operations o
                WHERE o.scope_key IN ({placeholders})
                  AND NOT EXISTS (
                      SELECT 1 FROM operation_items i
                      WHERE i.operation_id = o.operation_id
                        AND i.state IN ('queued', 'running', 'unknown')
                  )""",
            tuple(scope_keys),
        ).fetchall()
        deleted_ids = [row["operation_id"] for row in op_rows]
        for op_id in deleted_ids:
            db.execute("DELETE FROM operation_items WHERE operation_id = ?", (op_id,))
            db.execute("DELETE FROM operations WHERE operation_id = ?", (op_id,))
        return deleted_ids

    def delete_session(self, key: str) -> dict | None:
        """Delete a session, enqueue pending DSH forget atomically, cascade owned records, and return newest remaining interactive session."""
        deleted_op_ids: list[str] = []
        with self.transaction() as db:
            row = db.execute("SELECT dsh_session_id FROM agent_sessions WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            dsh_id = row["dsh_session_id"] if isinstance(row["dsh_session_id"], str) and row["dsh_session_id"] else key
            self._enqueue_pending_dsh_forgets_db(db, (dsh_id,))
            if key not in STAGE_COMPOSER_KEYS:
                db.execute("DELETE FROM agent_composers WHERE key = ?", (key,))
            db.execute("DELETE FROM agent_sessions WHERE key = ?", (key,))
            db.execute("DELETE FROM proposals WHERE scope_key = ?", (key,))
            db.execute("DELETE FROM undo_records WHERE scope_key = ?", (key,))
            deleted_op_ids = self._delete_non_active_operations_db(db, [key])
            next_row = db.execute(
                "SELECT * FROM agent_sessions WHERE background = 0 ORDER BY updated_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        for op_id in deleted_op_ids:
            shutil.rmtree(self.inputs_dir / op_id, ignore_errors=True)
        return self._session_dict(next_row) if next_row else None

    def _delete_background_sessions_for_run_db(self, db, run_id: str) -> tuple[list[str], list[str], list[str]]:
        bg_rows = db.execute(
            """SELECT key, dsh_session_id FROM agent_sessions
               WHERE background = 1
                 AND (run_id = ? OR (target_kind = 'workflow_run' AND target_id = ?) OR scope = ?)""",
            (run_id, run_id, run_id),
        ).fetchall()
        bg_keys = [r["key"] for r in bg_rows]
        bg_dsh_ids = list(dict.fromkeys(
            (r["dsh_session_id"] if isinstance(r["dsh_session_id"], str) and r["dsh_session_id"] else r["key"])
            for r in bg_rows
        ))
        deleted_op_ids: list[str] = []
        if bg_dsh_ids:
            self._enqueue_pending_dsh_forgets_db(db, bg_dsh_ids)
        if bg_keys:
            placeholders = ",".join("?" for _ in bg_keys)
            non_stage_keys = [k for k in bg_keys if k not in STAGE_COMPOSER_KEYS]
            if non_stage_keys:
                db.executemany("DELETE FROM agent_composers WHERE key = ?", ((k,) for k in non_stage_keys))
            db.execute(f"DELETE FROM agent_sessions WHERE key IN ({placeholders})", tuple(bg_keys))
            db.execute(f"DELETE FROM proposals WHERE scope_key IN ({placeholders})", tuple(bg_keys))
            db.execute(f"DELETE FROM undo_records WHERE scope_key IN ({placeholders})", tuple(bg_keys))
            deleted_op_ids = self._delete_non_active_operations_db(db, bg_keys)
        return bg_keys, bg_dsh_ids, deleted_op_ids

    def delete_background_sessions_for_run(self, run_id: str) -> tuple[list[str], list[str]]:
        """Delete ONLY ``background = 1`` sessions for ``run_id`` and enqueue their ``pending_dsh_forgets``."""
        with self.transaction() as db:
            bg_keys, bg_dsh_ids, deleted_op_ids = self._delete_background_sessions_for_run_db(db, run_id)
        for op_id in deleted_op_ids:
            shutil.rmtree(self.inputs_dir / op_id, ignore_errors=True)
        return bg_keys, bg_dsh_ids

    def _expire_run_proposals_db(self, db, run_id: str) -> list[dict]:
        rows = db.execute(
            "SELECT * FROM proposals WHERE run_id = ? AND status IN ('pending', 'writing')",
            (run_id,),
        ).fetchall()
        expired: list[dict] = []
        for row in rows:
            proposal = self.decode_proposal(row)
            if proposal is None:
                continue
            self.proposal_status(db, proposal, "expired")
            expired.append(self.public_proposal(proposal))
        return expired

    def expire_run_proposals(self, run_id: str) -> list[dict]:
        """Mark pending/writing proposals targeting ``run_id`` as expired."""
        with self.transaction() as db:
            return self._expire_run_proposals_db(db, run_id)

    def _detach_run_targets_db(self, db, run_id: str) -> list[dict]:
        rows = db.execute(
            """SELECT key FROM agent_sessions
               WHERE background = 0
                 AND ((target_kind = 'workflow_run' AND target_id = ?) OR run_id = ?)""",
            (run_id, run_id),
        ).fetchall()
        keys = [r["key"] for r in rows]
        if not keys:
            return []
        placeholders = ",".join("?" for _ in keys)
        db.execute(
            f"""UPDATE agent_sessions
                SET target_kind = 'none', target_id = NULL, run_id = NULL, workspace = 'workflow'
                WHERE key IN ({placeholders})""",
            tuple(keys),
        )
        updated = db.execute(
            f"SELECT * FROM agent_sessions WHERE key IN ({placeholders}) ORDER BY updated_at DESC",
            tuple(keys),
        ).fetchall()
        return [self._session_dict(row) for row in updated]

    def detach_run_targets(self, run_id: str) -> list[dict]:
        """Detach interactive sessions targeting ``run_id`` to ``target_kind='none'`` without deleting history."""
        with self.transaction() as db:
            return self._detach_run_targets_db(db, run_id)

    def cleanup_deleted_run(self, run_id: str) -> dict:
        """Atomically clean up background step sessions/shots/undo/proposals and detach interactive sessions for a deleted run."""
        with self.transaction() as db:
            bg_keys, bg_dsh_ids, deleted_op_ids = self._delete_background_sessions_for_run_db(db, run_id)
            db.execute("DELETE FROM shots WHERE run_id = ?", (run_id,))
            db.execute("DELETE FROM undo_records WHERE run_id = ?", (run_id,))
            expired_proposals = self._expire_run_proposals_db(db, run_id)
            detached_sessions = self._detach_run_targets_db(db, run_id)
        for op_id in deleted_op_ids:
            shutil.rmtree(self.inputs_dir / op_id, ignore_errors=True)
        return {
            "deleted_bg_keys": bg_keys,
            "deleted_bg_dsh_ids": bg_dsh_ids,
            "detached_sessions": detached_sessions,
            "expired_proposals": expired_proposals,
        }
