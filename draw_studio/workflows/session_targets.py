"""Session target validation and translation of legacy workspace and run columns."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DRAFT_KEY = re.compile(r"wr_[a-f0-9]{32}")
COMPOSER_KEY = re.compile(r"cr_[a-f0-9]{32}")
AGENT_SESSION_KEY = re.compile(r"as_[a-f0-9]{32}")
_RUN_ID_TARGET_RE = re.compile(r"^wr_[A-Za-z0-9_-]{4,48}$")
_DRAFT_ID_TARGET_RE = DRAFT_KEY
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
