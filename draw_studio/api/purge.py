"""Deprecated HTTP responses for clients bundled with older Studio versions."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .core import State, readable
from .error_models import ErrorEnvelope

router = APIRouter(prefix="/api", tags=["旧版兼容"], deprecated=True)

RETIRED = "工作台的「破甲与重试」已停用"
PROBE_SEED = "一位成年女性在雨夜霓虹街头撑透明雨伞回头，电影感人像"


class PurgeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    harden: bool | None = None
    position: str | None = None
    boost: bool | None = None
    refusal_retry: bool | None = None
    seed: bool | None = None
    decompose: bool | None = None
    partial_detection: bool | None = None
    minor_gate: bool | None = None


class PurgeSettingsState(BaseModel):
    """Switches reported to older clients after local hardening was retired."""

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
    model_config = ConfigDict(extra="forbid")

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
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=8000)


class DetectResult(BaseModel):
    verdict: str
    matched_rule: int
    minor_gate: bool


_DISABLED = PurgeSettingsState(
    harden=False, position="both", boost=False, refusal_retry=False, seed=False,
    decompose=False, partial_detection=False, minor_gate=False,
)


@readable(router, "/purge", response_model=PurgeState)
def purge_state():
    return PurgeState(enabled=False, settings=_DISABLED, defaults=_DISABLED,
                      audit=PurgeAudit(counts={}, recent=[]))


@router.post("/purge", response_model=PurgeState, responses={410: {"description": RETIRED, "model": ErrorEnvelope}})
def purge_update(body: PurgeSettings):
    """Accept idempotent writes of the disabled state from cached clients."""
    if any(value != getattr(_DISABLED, key) for key, value in body.model_dump(exclude_none=True).items()):
        raise HTTPException(410, RETIRED)
    return purge_state()


@router.post("/purge/detect", response_model=DetectResult)
def purge_detect(body: DetectRequest):
    return DetectResult(verdict="disabled", matched_rule=-1, minor_gate=False)


@router.post("/purge/probe", response_model=ProbeOutcome)
def purge_probe(body: ProbeRequest):
    return ProbeOutcome(ok=False, error=RETIRED, attempts=0, prompt="", format="", model="")


@router.post("/purge/audit/clear", response_model=PurgeState, responses={410: {"description": RETIRED, "model": ErrorEnvelope}})
def purge_audit_clear(s: State):
    if (s.root / "purge" / "audit.jsonl").exists():
        raise HTTPException(410, RETIRED + "，历史审计文件已保留")
    return purge_state()
