"""Purge control surface: state, settings, refusal probe and audit tail.

The studio owns the pipeline; this router only exposes it. All responses are
typed so `npm run api:types` keeps the client in sync — an untyped dict here is
how a UI field silently drifts from the server.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..errors import LlmError
from ..purge import match_index
from .core import State, readable

router = APIRouter(prefix="/api", tags=["破甲与重试"])

PROBE_SEED = "一位成年女性在雨夜霓虹街头撑透明雨伞回头，电影感人像"


class PurgeSettings(BaseModel):
    harden: bool | None = None
    position: str | None = None
    boost: bool | None = None
    refusal_retry: bool | None = None
    seed: bool | None = None
    decompose: bool | None = None
    partial_detection: bool | None = None
    minor_gate: bool | None = None


class PurgeSettingsState(BaseModel):
    """Effective switches read back from `$QP_ROOT/purge/tuning.json`."""

    harden: bool
    position: str
    boost: bool
    refusal_retry: bool
    seed: bool
    decompose: bool
    partial_detection: bool
    minor_gate: bool


class PurgeAuditEntry(BaseModel):
    ts: int
    event: str
    outcome: str = ""
    attempt: int | None = None
    frame: str = ""
    label: str = ""
    chars: int | None = None
    head: str = ""
    keys: str = ""
    error: str = ""


class PurgeAudit(BaseModel):
    counts: dict[str, int]
    recent: list[PurgeAuditEntry]


class PurgeState(BaseModel):
    enabled: bool
    settings: PurgeSettingsState
    defaults: PurgeSettingsState
    audit: PurgeAudit


class ProbeRequest(BaseModel):
    text: str = Field(default=PROBE_SEED, min_length=1, max_length=600)
    model: str | None = None


class ProbeOutcome(BaseModel):
    ok: bool
    error: str
    attempts: int
    prompt: str
    format: str
    model: str


class DetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class DetectResult(BaseModel):
    verdict: str
    matched_rule: int
    minor_gate: bool


@readable(router, "/purge", response_model=PurgeState)
def purge_state(s: State):
    return s.studio.purge.snapshot()


@router.post("/purge", response_model=PurgeState)
def purge_update(body: PurgeSettings, s: State):
    patch = {k: v for k, v in body.model_dump(exclude_none=True).items()}
    if "position" in patch and patch["position"] not in {"head", "tail", "both"}:
        raise ValueError("position 只能是 head、tail 或 both")
    return s.studio.purge.update(patch)


@router.post("/purge/detect", response_model=DetectResult)
def purge_detect(body: DetectRequest, s: State):
    """Offline classification of a candidate reply — no model call."""
    text = body.text.strip()
    return {
        "verdict": s.studio.purge.classify(text),
        "matched_rule": match_index(text),
        "minor_gate": s.studio.purge.blocked(text),
    }


@router.post("/purge/probe", response_model=ProbeOutcome)
def purge_probe(body: ProbeRequest, s: State):
    """Run one real rewrite with the current settings and report the outcome.

    Provider and validation failures come back as ``ok:false`` rather than an
    HTTP error, because the point of a probe is to show *why* the pipeline is not
    delivering — a 502 hides that behind the client's generic handler.
    """
    text = body.text.strip()
    try:
        result = s.studio.write_prompt_rich(text, model=body.model)
    except (RuntimeError, ValueError, LlmError) as exc:
        s.studio.purge.audit.log("purge_probe", outcome="failed", error=str(exc))
        return {"ok": False, "error": str(exc), "attempts": 0, "prompt": "", "format": "", "model": ""}
    s.studio.purge.audit.log("purge_probe", outcome="ok", attempts=result.get("attempts", 1))
    return {
        "ok": True,
        "error": "",
        "attempts": int(result.get("attempts") or 1),
        "prompt": result.get("prompt", ""),
        "format": result.get("format", ""),
        "model": result.get("model", ""),
    }


@router.post("/purge/audit/clear", response_model=PurgeState)
def purge_audit_clear(s: State):
    s.studio.purge.audit.clear()
    return s.studio.purge.snapshot()
