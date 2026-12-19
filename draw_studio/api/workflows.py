import asyncio
import hashlib
import json
import math
import re
import uuid
from contextlib import ExitStack
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, HTTPException, Path, Query, Request, WebSocket
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..workflows.agent_tools import DRAFT_SIZE_MAX, EditorTools, editor_revision, editor_value
from ..workflows.chat_images import MAX_IMAGES, ChatImageRef, ChatImageUpload, ImageId, image_folder, resolve_images
from ..workflows.composer_sessions import composer_stage_key, read_composer, sync_composer
from ..workflows.copilot import (
    AGENT_SESSION_KEY,
    COMPOSER_KEY,
    DRAFT_KEY,
    hydrate_agent_session,
    public_exchange,
    recent_exchanges,
    start_studio_turn,
)
from ..workflows.creative_service import ComposerContext
from ..workflows.definitions import normalize_workflow_def, workflow_variables
from ..workflows.engine import RUN_ID_RE, RunNotFound
from ..workflows.harness_errors import HarnessError, host_disconnected_error
from ..workflows.harness_store import SessionTarget
from ..workflows.harness_telemetry import TurnTelemetry
from ..workflows.operation_service import (
    OPERATION_ID,
    SCOPE_KEY,
    MaskInput,
    MaskRecord,
    Operation,
    OperationApproval,
    OperationList,
    RetryItems,
)
from ..workflows.shot_service import (
    ComposerPrompt,
    ComposerWriteResult,
    Proposal,
    ProposalAction,
    RewriteInput,
    ShotId,
    Shots,
    ShotWriteResult,
    Telemetry,
    apply_composer,
    apply_shot_edits,
    read_shots,
    reject_proposal,
    rewrite_prompt,
    undo_change,
    undo_composer,
)
from . import responses
from .core import IMAGE_BODY, Raw, State, media_file, media_route, readable
from .error_models import ErrorCode
from .requests.workflows import (
    CreateRunInput,
    RetryStepInput,
    ShotEditsInput,
    StartRunInput,
    StepOutputInput,
    UpdateRunInput,
    WorkflowDraftInput,
    WorkflowTemplateInput,
)

router = APIRouter(prefix="/api/workflows", tags=["工作流"])
re_composer = re.compile(r"cr_[a-f0-9]{32}").fullmatch


def _snapshot_revision(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    return {**run, "editor_revision": editor_revision(run)}


class AssetInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    filename: str
    bytes: int


class UpdatedAssets(responses.Ok):
    assets: list[AssetInfo]


class AssetUpload(BaseModel):
    ok: bool
    filename: str
    asset: AssetInfo
    assets: list[AssetInfo]


class AgentMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    text: str = Field(max_length=3000)


class AgentCommandCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    args: str = Field(default="", max_length=2000)
    source: str = Field(default="command", max_length=80)


class AgentTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(max_length=4000)
    images: list[ChatImageUpload | ChatImageRef] = Field(default_factory=list, max_length=MAX_IMAGES)
    history: list[AgentMessage] = Field(default_factory=list, max_length=12)
    workflow: WorkflowDraftInput
    topic: str = Field(default="", max_length=2000)
    selected_step: str = Field(default="", max_length=48)
    selected_shot: ShotId | None = None
    workspace: Literal["workflow", "image", "video"] = "workflow"
    composer: ComposerContext | None = None
    composer_scope: str | None = Field(default=None, pattern=r"^cr_[a-f0-9]{32}$")
    composer_client: str = Field(default="", pattern=r"^(?:[a-f0-9]{32})?$")
    run_id: str | None = Field(default=None, max_length=80)
    draft_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    conversation_key: str | None = Field(default=None, max_length=80)
    command: AgentCommandCall | None = None
    turn_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")

    @model_validator(mode="before")
    @classmethod
    def composer_workflow(cls, value):
        if isinstance(value, dict) and value.get("workspace") in ("image", "video") and "workflow" not in value:
            return {**value, "workflow": {"steps": []}}
        return value


class AgentTurnAccepted(BaseModel):
    ok: Literal[True] = True
    turn_id: str
    session_key: str
    scope: str
    model: str


class TimelineTool(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    op: Any = None
    ok: bool | None = None
    call_id: str | None = None
    code: ErrorCode | None = None
    summary: str | None = None
    error: str | None = None


class ExchangeContent(BaseModel):
    id: str
    user: str
    answer: str
    tools: list[TimelineTool]
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    command: AgentCommandCall | None = None
    workspace: Literal["workflow", "image", "video"] | None = None
    target: SessionTarget | None = None
    origin: Literal["studio", "host", "goal", "retry"] | None = None
    proposals: list[Proposal] = Field(default_factory=list)
    proposal_ids: list[str] = Field(default_factory=list)
    operation_id: str | None = None
    operation_ids: list[str] = Field(default_factory=list)
    attachments: list[ChatImageRef] = Field(default_factory=list)
    created_run_id: str | None = None
    base_revision: str | None = None
    editor_saved: bool | None = None
    editor_conflict: bool | None = None
    editor_revision: str | None = None
    editor_error_code: ErrorCode | None = None


class AgentExchange(ExchangeContent):
    state: Literal["done"]


class AgentConversation(BaseModel):
    exchanges: list[AgentExchange]


class AgentQuestionAnswer(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    selected: list[str] = Field(max_length=100)
    custom: str | None = Field(default=None, max_length=10000)


class AgentQuestionAnswerInput(AgentQuestionAnswer):
    model_config = ConfigDict(extra="forbid")


class TimelineQuestionOption(BaseModel):
    label: str
    description: str | None = None


class TimelineQuestion(BaseModel):
    id: str
    question: str
    header: str | None = None
    detail: str | None = None
    options: list[TimelineQuestionOption]
    multi_select: bool = False


class TimelineQuestionBatch(BaseModel):
    request_id: str
    turn_id: str | None = None
    questions: list[TimelineQuestion]
    outcome: Literal["answered", "cancelled"] | None = None
    answers: list[AgentQuestionAnswer] | None = None


class TimelineEditorSnapshot(BaseModel):
    workflow: responses.WorkflowDefinition
    topic: str = ""


class TimelineRunRequest(BaseModel):
    step_id: str = ""
    single_step: bool = False


class TimelineExchange(ExchangeContent):
    state: Literal["working", "done", "error", "stopped"]
    instructions: str | None = None
    images: list[str] = Field(default_factory=list)
    error_code: ErrorCode | None = None
    error_reason: str | None = None
    step_id: str | None = None
    background: bool = False
    questions: list[TimelineQuestionBatch] = Field(default_factory=list)
    editor: TimelineEditorSnapshot | None = None
    run_request: TimelineRunRequest | None = None


class ConversationTimeline(BaseModel):
    exchanges: list[TimelineExchange]
    writing: bool = False
    pending_question: TimelineQuestionBatch | None = None
    revision: str | None = None


class InterruptTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(pattern="^[a-f0-9]{32}$")


class StopResult(BaseModel):
    stopped: bool


class AnswerAgentQuestion(InterruptTurn):
    request_id: str = Field(min_length=1, max_length=200)
    answers: list[AgentQuestionAnswerInput] = Field(min_length=1, max_length=100)


class QuestionAnswerResult(BaseModel):
    accepted: bool


class DshModelSelection(BaseModel):
    provider: str
    model: str
    reasoningEffort: str | None = None


class DshModelOption(BaseModel):
    id: str
    name: str


class DshModelGroup(BaseModel):
    id: str
    name: str
    models: list[DshModelOption]


class DshPluginItem(BaseModel):
    name: str
    title: str
    version: str
    description: str
    enabled: bool
    installed: bool
    official: bool
    removable: bool


class DshSkillItem(BaseModel):
    name: str
    description: str
    source: str


class DshPresetItem(BaseModel):
    id: str
    order: int = 0
    host_order: float | None = Field(default=None, description="Exact DSH order when it includes a fraction.")

    @model_validator(mode="before")
    @classmethod
    def preserve_fractional_order(cls, item):
        if isinstance(item, dict):
            order = item.get("order")
            if isinstance(order, float) and math.isfinite(order) and not order.is_integer():
                return {**item, "order": math.floor(order), "host_order": order}
        return item


class DshCommandItem(BaseModel):
    name: str
    description: str
    args_hint: str | None = None
    source: str = "command"


class DshHostApproval(BaseModel):
    state: Literal["waiting", "resolved"]
    session_id: str | None = None
    turn_id: str | None = None
    kind: str | None = None
    summary: str | None = None


class DshStatus(BaseModel):
    enabled: bool
    connected: bool = False
    running: bool
    ready: bool
    host: str
    port: int | None = None
    host_profile: str | None = None
    host_version: str = ""
    plugin_version: str = ""
    min_plugin_version: str = ""
    plugin_outdated: bool = False
    capabilities: dict[str, bool] = Field(default_factory=dict)
    host_approval: DshHostApproval | None = None
    bridge_token: str = ""
    connected_at: str | None = None
    web_url: str | None = None
    preset: str = ""
    default_model: DshModelSelection | None = None
    routable: bool = False
    groups: list[DshModelGroup] = Field(default_factory=list)
    routable_providers: list[str] = Field(default_factory=list)
    presets: list[DshPresetItem] = Field(default_factory=list)
    plugins: list[DshPluginItem] = Field(default_factory=list)
    skills: list[DshSkillItem] = Field(default_factory=list)
    commands: list[DshCommandItem] = Field(default_factory=list)
    builtin_tools: dict[str, str] = Field(default_factory=dict)
    error: str = ""


class AgentSession(BaseModel):
    key: str
    scope: str
    title: str = ""
    workspace: Literal["workflow", "image", "video"] = "workflow"
    target: SessionTarget | None = None
    updated_at: str
    message_count: int = 0
    preview: str = ""
    active: bool = False
    background: bool = False
    running: bool = False
    run_id: str | None = None
    workflow_name: str | None = None
    active_operations: int = 0


class SessionSyncResult(BaseModel):
    synced: bool
    status: Literal[
        "synced",
        "up_to_date",
        "skipped_busy",
        "unsupported",
        "disconnected",
        "not_found",
        "epoch_reset",
    ]
    added_count: int = 0
    upgraded_count: int = 0
    in_progress: bool = False


class AgentSessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: str = Field(min_length=1, max_length=80)
    workspace: Literal["workflow", "image", "video"] = "workflow"
    run_id: str | None = Field(default=None, max_length=80)
    draft_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
    composer_scope: str | None = Field(default=None, pattern=r"^cr_[a-f0-9]{32}$")
    title: str = Field(default="", max_length=80)


class AgentSessionList(BaseModel):
    sessions: list[AgentSession]


class AgentConversationDeleteResult(BaseModel):
    deleted: bool
    next_active: AgentSession | None


def _valid_conversation_key(key: str) -> bool:
    return bool(
        RUN_ID_RE.fullmatch(key)
        or DRAFT_KEY.fullmatch(key)
        or COMPOSER_KEY.fullmatch(key)
        or re_composer(key)
        or AGENT_SESSION_KEY.fullmatch(key)
    )


def _hydrate_session(s: State, row: dict, *, run_names: dict[str, str | None] | None = None) -> dict:
    return hydrate_agent_session(s, row, run_names=run_names)


class DshModelSelect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=120)
    model: str = Field(min_length=1, max_length=200)
    reasoning_effort: str | None = None


@router.websocket("/agent/dsh/bridge")
async def agent_dsh_bridge(websocket: WebSocket):
    runtime = websocket.app.state.runtime
    await runtime.dsh.handle_websocket(websocket)


@readable(router, "/agent/dsh", response_model=DshStatus)
def agent_dsh_status(s: State):
    return s.dsh.status(wait=bool(getattr(s.dsh, "connected", False)))


@router.post("/agent/dsh/model", response_model=DshStatus)
def agent_dsh_select_model(body: DshModelSelect, s: State):
    return s.dsh.select_model(body.provider, body.model, body.reasoning_effort)


class AgentSettings(BaseModel):
    auto_confirm: bool = False
    auto_confirm_held_only: bool = True


class AgentSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_confirm: bool | None = None
    auto_confirm_held_only: bool | None = None


@readable(router, "/agent/settings", response_model=AgentSettings)
def get_agent_settings(s: State):
    return s.agent_settings()


@router.patch("/agent/settings", response_model=AgentSettings)
def patch_agent_settings(body: AgentSettingsPatch, s: State):
    return s.update_agent_settings(body.model_dump(exclude_none=True))


@router.post("/agent/dsh/token/rotate", response_model=DshStatus)
def agent_dsh_rotate_token(s: State):
    return s.dsh.rotate_token()


def _seed_scope_session_if_needed(s: State, scope: str) -> None:
    if not scope or not _valid_conversation_key(scope):
        return
    if s.harness_store.list_sessions(scope=scope, limit=1):
        return
    sessions = s.harness_sessions
    with sessions.lock:
        if sessions._deleting.get(scope, 0) > 0:
            return
        del_gen_before = sessions._deleted_generations.get(scope, 0)
    with sessions.finalization_gate(scope):
        with sessions.lock:
            if sessions._deleting.get(scope, 0) > 0:
                return
            if sessions._deleted_generations.get(scope, 0) != del_gen_before:
                return
        if s.harness_store.list_sessions(scope=scope, limit=1):
            return
        exchanges = recent_exchanges(s.root, scope)
        if not exchanges:
            return
        last = exchanges[-1]
        workspace = "image" if COMPOSER_KEY.fullmatch(scope) else "workflow"
        run_id = scope if RUN_ID_RE.fullmatch(scope) and s.workflows.get_run(scope) else None
        with sessions.lock:
            if sessions._deleting.get(scope, 0) > 0:
                return
            if sessions._deleted_generations.get(scope, 0) != del_gen_before:
                return
        s.harness_store.ensure_session(
            key=scope,
            scope=scope,
            workspace=workspace,
            run_id=run_id,
            title=exchanges[0].get("user", "")[:48],
            message_count=len(exchanges),
            preview=last.get("answer", ""),
            activate=True,
        )


@readable(router, "/agent/sessions", response_model=AgentSessionList)
def agent_sessions(
    s: State,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    scope: Annotated[str | None, Query(max_length=80)] = None,
):
    if scope:
        if not _valid_conversation_key(scope):
            raise HarnessError("invalid_argument")
        _seed_scope_session_if_needed(s, scope)
    rows = s.harness_store.list_sessions(limit=limit, scope=scope)
    run_names: dict[str, str | None] | None = None
    if any(row.get("workspace") == "workflow" for row in rows):
        try:
            run_names = {
                item["id"]: str(item.get("workflow_name") or "").strip() or None
                for item in s.workflows.list_runs()
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
        except Exception:
            run_names = {}
    return {"sessions": [_hydrate_session(s, row, run_names=run_names) for row in rows]}


@router.post("/agent/sessions", response_model=AgentSession)
def create_agent_session(body: AgentSessionCreate, s: State):
    if not _valid_conversation_key(body.scope):
        raise HarnessError("invalid_argument")
    _seed_scope_session_if_needed(s, body.scope)
    eff_run_id = (
        body.scope
        if (body.workspace == "workflow" and RUN_ID_RE.fullmatch(body.scope) and s.workflows.get_run(body.scope))
        else body.run_id
    )
    with s.harness_sessions.reserve_scope(body.scope, eff_run_id):
        existing = s.harness_store.list_sessions(limit=50, scope=body.scope)
        if s.harness_sessions.is_turn_active(body.scope) or any(
            s.harness_sessions.is_turn_active(row["key"]) for row in existing
        ):
            raise HarnessError("session_busy")
        row = s.harness_store.create_session(
            scope=body.scope, workspace=body.workspace, run_id=eff_run_id, title=body.title, activate=True,
        )
    hydrated = _hydrate_session(s, row)
    if getattr(s, "events", None) is not None:
        s.events.publish("exchange", {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated}, key=hydrated["key"])
    return hydrated


@router.post("/agent/sessions/{key}/activate", response_model=AgentSession)
def activate_agent_session(key: str, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    row = s.harness_store.get_session(key)
    if row is None:
        _seed_scope_session_if_needed(s, key)
        row = s.harness_store.get_session(key)
    if row is None:
        raise HarnessError("not_found")
    with s.harness_sessions.reserve_scope(key, row["scope"]):
        row = s.harness_store.get_session(key)
        if row is None:
            raise HarnessError("not_found")
        peers = s.harness_store.list_sessions(limit=50, scope=row["scope"])
        if (
            s.harness_sessions.is_turn_active(key)
            or s.harness_sessions.is_turn_active(row["scope"])
            or any(s.harness_sessions.is_turn_active(r["key"]) for r in peers)
        ):
            raise HarnessError("session_busy")
        activated = s.harness_store.activate_session(key)
    if activated is None:
        raise HarnessError("not_found")
    hydrated = _hydrate_session(s, activated)
    if getattr(s, "events", None) is not None:
        s.events.publish("exchange", {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated}, key=hydrated["key"])
    return hydrated


@router.post("/agent/sessions/{key}/sync", response_model=SessionSyncResult)
async def sync_agent_session(key: str, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    session_sync = getattr(s, "session_sync", None)
    if session_sync is None:
        return SessionSyncResult(synced=False, status="unsupported")
    return await asyncio.to_thread(session_sync.sync_session, key, force=True)


def _conversation_rows(key: str, s: State, *, timeline: bool):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    store = s.harness_store
    # A turn writes history before releasing its activity. Read in the opposite order
    # so a poll across that handoff sees the pending exchange or its persisted reply.
    pending, writing = s.harness_sessions.timeline_activity(key) if timeline else (None, False)
    pending_question = s.harness_sessions.pending_question(key) if timeline else None
    exchanges = [public_exchange(row) for row in recent_exchanges(s.root, key)]
    if timeline:
        if pending and all(row["id"] != pending["id"] for row in exchanges):
            exchanges.append(public_exchange(dict(pending)))
    else:
        exchanges = [row for row in exchanges if row["state"] == "done"]
    for row in exchanges:
        ids = row.get("proposal_ids")
        row["proposals"] = (
            [
                store.public_proposal(proposal)
                for pid in dict.fromkeys(ids)
                if isinstance(pid, str)
                and (proposal := store.get_proposal(pid))
                and proposal["scope_key"] == key
            ]
            if isinstance(ids, list)
            else []
        )
        if "operation_ids" not in row and (operation_id := row.get("operation_id")):
            row["operation_ids"] = [operation_id]
    if timeline:
        payload = {"exchanges": exchanges, "writing": writing, "pending_question": pending_question}
        return {**payload, "revision": _snapshot_revision(payload)}
    return {"exchanges": exchanges}


@readable(router, "/agent/conversations/{key}", response_model=AgentConversation)
def agent_conversation(key: str, s: State):
    return _conversation_rows(key, s, timeline=False)


class ComposerSync(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: bool = False
    client: str = Field(pattern=r"^[a-f0-9]{32}$")
    workspace: Literal["image", "video"]
    revision: str = Field(pattern=r"^[a-f0-9]{32}$")
    composer: ComposerContext | None = None


def _sync_composer_stage(body: ComposerSync, s: State) -> dict[str, Any]:
    stage_key = composer_stage_key(body.workspace)
    snapshot = body.composer.model_dump(exclude_none=True) if body.composer else None
    if snapshot is not None and (snapshot.get("mode") != body.workspace or snapshot.get("revision") != body.revision):
        raise HarnessError("invalid_argument", details={"fields": ["composer"], "reason": "快照的工作区和版本须与请求一致"})
    res = sync_composer(s.harness_store, stage_key, body.client, body.revision, body.workspace, snapshot, claim=body.claim)
    if res.get("patch") and getattr(s, "events", None) is not None:
        s.events.publish(
            "composer",
            {
                "session_key": stage_key,
                "workspace": body.workspace,
                "revision": res["patch"].get("revision") or body.revision,
                "patch": res["patch"],
            },
            key=stage_key,
        )
    return res


@router.post("/agent/composer")
def sync_stage_composer(body: ComposerSync, s: State) -> responses.ComposerSyncResult:
    return _sync_composer_stage(body, s)


@router.post("/agent/conversations/{key}/composer")
def sync_agent_composer(key: str, body: ComposerSync, s: State) -> responses.ComposerSyncResult:
    if not (COMPOSER_KEY.fullmatch(key) or AGENT_SESSION_KEY.fullmatch(key)):
        raise HarnessError("invalid_argument", details={"fields": ["key"], "reason": "需要创作台会话编号"})
    if AGENT_SESSION_KEY.fullmatch(key):
        session = s.harness_store.get_session(key)
        if not session or (
            not COMPOSER_KEY.fullmatch(session["scope"])
            and session.get("workspace") not in ("image", "video")
        ):
            raise HarnessError("not_found")
    return _sync_composer_stage(body, s)


@readable(router, "/agent/conversations/{key}/timeline", response_model=ConversationTimeline)
def conversation_timeline(
    key: str,
    s: State,
    sync: Annotated[bool, Query()] = True,
):
    data = _conversation_rows(key, s, timeline=True)
    if sync:
        session_sync = getattr(s, "session_sync", None)
        if session_sync is not None and callable(getattr(session_sync, "maybe_kick", None)):
            session_sync.maybe_kick(key, reason="timeline")
    return data


@media_route(router, "/agent/conversations/{key}/images/{image_id}", "image/png", "image/jpeg", "image/webp")
def conversation_image(key: str, image_id: ImageId, request: Request, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    path = image_folder(s.root, key) / image_id
    return media_file(request, path, None, not_found=HarnessError("not_found"))


@router.delete("/agent/conversations/{key}", response_model=AgentConversationDeleteResult)
def delete_agent_conversation(key: str, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    session_sync = getattr(s, "session_sync", None)
    if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
        session_sync.cancel_followup(key)
    with s.harness_sessions.deletion_guard((key,)):
        dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
        s.harness_sessions.forget(s.root, key)
        active = s.harness_store.delete_session(key)
    if getattr(s, "dsh", None) is not None:
        s.dsh.forget(dsh_session_id)
    next_active = _hydrate_session(s, active) if active else None
    if getattr(s, "events", None) is not None:
        s.events.publish(
            "exchange",
            {"session_key": key, "phase": "session_deleted", "next_active": next_active},
            key=key,
        )
    return {"deleted": True, "next_active": next_active}


@router.post("/agent/conversations/{key}/stop", response_model=StopResult)
def interrupt_turn(key: str, body: InterruptTurn, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    stopped = s.harness_sessions.interrupt(key, body.turn_id)
    dsh = getattr(s, "dsh", None)
    if stopped and dsh is not None:
        dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
        dsh.stop_turn(dsh_session_id)
    elif not stopped and not s.harness_sessions.is_turn_active(key) and dsh is not None and dsh.connected:
        dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
        stopped = bool(dsh.stop_if_active(dsh_session_id))
    return {"stopped": stopped}


@router.post("/agent/conversations/{key}/answer", response_model=QuestionAnswerResult)
def answer_agent_question(key: str, body: AnswerAgentQuestion, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
    return s.dsh.answer_question(
        dsh_session_id,
        body.turn_id,
        body.request_id,
        [answer.model_dump(exclude_none=True) for answer in body.answers],
    )


def _prepare_agent_turn_input(
    body: AgentTurn, s: State,
) -> tuple[EditorTools, str, str | None, str | None, str | None, dict | None, list[tuple[ChatImageRef, bytes]]]:
    raw = body.workflow.model_dump(exclude_unset=True, by_alias=True)
    if (
        (not body.message.strip() and not body.images)
        or (body.command and body.images)
        or len(json.dumps(raw, ensure_ascii=False, allow_nan=False)) > DRAFT_SIZE_MAX
    ):
        raise HarnessError("invalid_argument")
    if body.run_id is not None and (not RUN_ID_RE.fullmatch(body.run_id) or body.draft_id is not None):
        raise HarnessError("invalid_argument")
    if body.composer_scope and (body.workspace == "workflow" or body.run_id or body.draft_id):
        raise HarnessError("invalid_argument")
    scope_key = body.run_id or (f"wr_{body.draft_id}" if body.draft_id else body.composer_scope)
    if body.conversation_key is not None:
        if not _valid_conversation_key(body.conversation_key):
            raise HarnessError("invalid_argument")
        key = body.conversation_key
    else:
        key = scope_key
    if raw.get("steps") == [] and not body.run_id:
        wf = {
            "name": str(raw.get("name") or "工作流")[:80],
            "steps": [],
            "description": str(raw.get("description") or "")[:400],
            "default_topic": str(raw.get("default_topic") or "")[:600],
            "variables": workflow_variables(raw.get("variables") or {}),
        }
    else:
        wf = normalize_workflow_def({**raw, "id": ""}, validate_graph=False)
    wf.update(id=str(raw.get("id") or "")[:80], builtin=bool(raw.get("builtin")))
    snapshot = {"workflow": wf, "topic": body.topic}
    revision = None
    if body.run_id:
        saved = s.workflows.get_run(body.run_id)
        if not saved:
            raise HarnessError("not_found")
        revision = editor_revision(saved)
        stored = saved["workflow"]
        normalized = normalize_workflow_def({**stored, "id": ""}, validate_graph=False)
        if editor_value({"topic": body.topic.strip(), "workflow": wf}) != editor_value(
            {"topic": saved["topic"], "workflow": normalized}
        ):
            raise HarnessError("revision_conflict", details={"current_revision": revision})
        normalized.update(id=stored["id"], builtin=bool(stored.get("builtin")))
        snapshot = {"workflow": normalized, "topic": saved["topic"]}
    elif body.workspace == "workflow":
        draft_check_key = scope_key if (scope_key and DRAFT_KEY.fullmatch(scope_key)) else key
        if draft_check_key and s.workflows.get_run(draft_check_key):
            raise HarnessError("draft_already_saved", details={"run_id": draft_check_key})

    dsh = getattr(s, "dsh", None)
    if dsh is None or not dsh.connected:
        raise host_disconnected_error()
    if not dsh.has_routable_model():
        raise HarnessError("model_unconfigured")
    if body.workspace != "workflow" and (body.run_id or body.selected_step or body.selected_shot):
        raise HarnessError("invalid_argument")
    composer_payload = body.composer.model_dump(exclude_none=True) if body.composer else None
    composer_from_store = False
    if composer_payload is None and body.workspace in ("image", "video"):
        stage_snap = read_composer(s.harness_store, composer_stage_key(body.workspace))
        if isinstance(stage_snap, dict) and stage_snap.get("mode") == body.workspace:
            composer_payload = stage_snap
            composer_from_store = True
    editor = EditorTools(
        s,
        snapshot,
        selected=body.selected_step,
        run_id=body.run_id,
        scope=key,
        revision=revision,
        workspace=body.workspace,
        selected_shot=body.selected_shot,
        composer=composer_payload,
    )
    editor.composer_client = body.composer_client
    if composer_from_store:
        editor.composer_from_store = True  # type: ignore[attr-defined]
    cmd = body.command.model_dump() if body.command else None
    images = resolve_images(s.root, key, body.images)
    prompt = body.message.strip() or "请看一下这些图片。"
    return editor, prompt, revision, key, scope_key or key, cmd, images


@router.post("/agent/turn", response_model=AgentTurnAccepted, status_code=202)
async def agent_turn(body: AgentTurn, s: State):
    editor, prompt, revision, key, session_scope, cmd, images = await asyncio.to_thread(
        _prepare_agent_turn_input, body, s,
    )
    return await start_studio_turn(
        editor,
        prompt,
        revision,
        key,
        body.turn_id,
        [message.model_dump() for message in body.history],
        session_scope=session_scope,
        command=cmd,
        images=images,
    )


@readable(router, "/agent/operations", response_model=OperationList)
def list_operations(
    s: State,
    scope_key: Annotated[str | None, Query(pattern="^" + SCOPE_KEY + "$")] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 24,
):
    ops = s.operations.list(scope_key, limit)
    return {"operations": ops, "revision": _snapshot_revision(ops)}


OperationId = Annotated[str, Path(pattern="^" + OPERATION_ID + "$")]


@readable(router, "/agent/operations/{operation_id}", response_model=Operation)
def get_operation(operation_id: OperationId, s: State):
    return s.operations.get(operation_id)


@router.post("/agent/operations/{operation_id}/approve", response_model=Operation)
def approve_operation(
    operation_id: OperationId,
    s: State,
    body: OperationApproval = Body(default_factory=OperationApproval),
):
    return s.operations.approve(
        operation_id,
        grab=body.grab,
        wait_for_gpu=body.wait_for_gpu,
        held_only=body.held_only,
    )


@router.post("/agent/operations/{operation_id}/retry-failed", response_model=Operation)
def retry_operation(
    operation_id: OperationId,
    s: State,
    body: RetryItems = Body(default_factory=RetryItems),
):
    return s.operations.retry(
        operation_id,
        body.item_keys,
        grab=body.grab,
        wait_for_gpu=body.wait_for_gpu,
        held_only=body.held_only,
    )


@router.post("/agent/operations/{operation_id}/cancel", response_model=Operation)
def cancel_operation(operation_id: OperationId, s: State):
    return s.operations.cancel(operation_id)


@media_route(router, "/agent/operations/{operation_id}/refs/{slot}", "image/jpeg")
def operation_reference(operation_id: OperationId, slot: str, request: Request, s: State):
    return media_file(request, s.operations.ref_thumb(operation_id, slot), "image/jpeg")


@router.post("/agent/masks", response_model=MaskRecord, status_code=201)
def create_mask(body: MaskInput, s: State):
    return s.operations.create_mask(body)


@readable(router, "/agent/masks/{mask_id}", response_model=MaskRecord)
def read_mask(mask_id: Annotated[str, Path(pattern=r"^mk_[a-f0-9]{24}$")], s: State):
    return s.operations.get_mask(mask_id)


@readable(router, "/runs/{run_id}/shots", response_model=Shots)
def run_shots(run_id: str, s: State, step_id: Annotated[str | None, Query(max_length=48)] = None):
    return {"shots": read_shots(s, run_id, step_id)}


class InlineRewrite(RewriteInput):
    conversation_key: str | None = Field(default=None, pattern=r"^(?:as_[a-f0-9]{32}|wr_[A-Za-z0-9_-]{4,48})$")


@router.post("/runs/{run_id}/steps/{step_id}/shots/rewrite", response_model=Proposal)
def rewrite_shots(run_id: str, step_id: str, body: InlineRewrite, s: State):
    call = {"type": "tool", "call_id": "rewrite", "name": "studio_rewrite_prompt"}
    metrics = TurnTelemetry(s, uuid.uuid4().hex, run_id if RUN_ID_RE.fullmatch(run_id) else "", "")
    metrics.observe({**call, "ok": None})
    code = "internal_error"
    try:
        if not RUN_ID_RE.fullmatch(run_id):
            raise HarnessError("not_found")
        with ExitStack() as stack:
            stack.enter_context(s.harness_sessions.reserve_scope(run_id, body.conversation_key))
            if not s.workflows.get_run(run_id):
                raise HarnessError("not_found")
            key = s.harness_store.prompt_session(run_id, "workflow", run_id, body.conversation_key)
            if key not in {run_id, body.conversation_key}:
                stack.enter_context(s.harness_sessions.reserve_scope(key))
                current = s.harness_store.get_session(key)
                if current is None or current["scope"] != run_id:
                    raise HarnessError("session_busy")
            with s.harness_sessions.track_shot_rewrite(key, scope=run_id):
                proposal = rewrite_prompt(
                    s, body, scope=key, run_id=run_id, step_id=step_id, record_model=metrics.record_model
                )
        metrics.observe({**call, "ok": True, "_proposal_id": proposal["proposal_id"]})
        return proposal
    except HarnessError as exc:
        code = exc.code
        raise
    finally:
        metrics.finish(code)


ProposalId = Annotated[str, Path(pattern=r"^pr_[a-f0-9]{24}$")]
UndoId = Annotated[str, Path(pattern=r"^un_[a-f0-9]{24}$")]


@router.post("/agent/proposals/{proposal_id}/apply", response_model=ShotWriteResult)
def adopt_proposal(
    proposal_id: ProposalId,
    s: State,
    body: ProposalAction = Body(default_factory=ProposalAction),
):
    return apply_shot_edits(s, proposal_id=proposal_id, atomicity=body.atomicity)


@router.post("/agent/proposals/{proposal_id}/reject", response_model=Proposal)
def discard_proposal(proposal_id: ProposalId, s: State):
    return reject_proposal(s, proposal_id)


@router.post("/agent/undo/{undo_id}", response_model=ShotWriteResult)
def undo_proposal(undo_id: UndoId, s: State):
    return undo_change(s, undo_id)


@router.post("/agent/proposals/{proposal_id}/composer-apply", response_model=ComposerWriteResult)
def adopt_composer(proposal_id: ProposalId, body: ComposerPrompt, s: State):
    return apply_composer(s, proposal_id, body)


@router.post("/agent/undo/{undo_id}/composer", response_model=ComposerWriteResult)
def revert_composer(undo_id: UndoId, body: ComposerPrompt, s: State):
    return undo_composer(s, undo_id, body)


@readable(router, "/agent/telemetry", response_model=Telemetry)
def agent_telemetry(s: State):
    return s.harness_store.telemetry()


@readable(router, "")
def workflows(s: State) -> responses.WorkflowCatalog:
    return s.workflows.list_workflows()


@router.post("")
def save_template(body: WorkflowTemplateInput, s: State) -> responses.SavedWorkflow:
    workflow, custom = s.workflows.save_workflow(body.model_dump(exclude_unset=True, by_alias=True))
    return {"ok": True, "workflow": workflow, "custom": custom}


@readable(router, "/runs")
def list_runs(s: State) -> responses.WorkflowRuns:
    return {"runs": s.workflows.list_runs()}


@router.post("/runs", status_code=201)
def create_run(
    s: State,
    body: CreateRunInput = Body(default_factory=CreateRunInput),
) -> responses.UpdatedRun:
    run = s.workflows.create_run(body.model_dump(exclude_unset=True, by_alias=True))
    s.harness_store.bind_scope_run_id(run["id"])
    return {"ok": True, "run": _public_run(run)}


@readable(router, "/runs/{run_id}")
def get_run(run_id: str, s: State) -> responses.RunResult:
    run = s.workflows.get_run(run_id)
    if not run:
        raise HTTPException(404, "工作流运行记录不存在")
    return {"run": _public_run(run)}


@router.patch("/runs/{run_id}")
def update_run(run_id: str, body: UpdateRunInput, s: State) -> responses.UpdatedRun:
    run = s.workflows.update_run_config(run_id, body.model_dump(exclude_unset=True, by_alias=True))
    return {"ok": True, "run": _public_run(run)}


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, s: State) -> responses.Ok:
    if not RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(404, "工作流运行记录不存在")

    def _owned_guard_keys() -> set[str]:
        keys = set(s.harness_store.session_keys_for_run(run_id))
        owner = s.harness_store.get_session(run_id)
        if owner is None or owner["scope"] == run_id or owner["run_id"] == run_id:
            keys.add(run_id)
        return keys

    scope_keys = _owned_guard_keys()
    forget_keys: list[str] = []
    dsh_forget_ids: list[str] = []
    for _ in range(3):
        with s.harness_sessions.deletion_guard(scope_keys):
            latest_keys = _owned_guard_keys()
            if not latest_keys.issubset(scope_keys):
                scope_keys |= latest_keys
                continue
            if not s.workflows.delete_run(run_id):
                raise HTTPException(404, "工作流运行记录不存在")
            dsh_forget_ids = s.harness_store.dsh_session_ids_for_scope(run_id)
            forget_keys = s.harness_store.delete_scope_sessions(run_id)
            for key in forget_keys:
                s.harness_sessions.forget(s.root, key)
            break
    else:
        raise HarnessError("session_busy")
    session_sync = getattr(s, "session_sync", None)
    if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
        for key in forget_keys:
            session_sync.cancel_followup(key)
    dsh_forget = s.dsh.forget if getattr(s, "dsh", None) is not None else None
    if dsh_forget is not None:
        for key in list(dict.fromkeys([*forget_keys, *dsh_forget_ids])):
            dsh_forget(key)
    return {"ok": True}


@router.post("/runs/{run_id}/start", status_code=202)
@router.post("/runs/{run_id}/resume", status_code=202)
def start(
    run_id: str,
    s: State,
    body: StartRunInput = Body(default_factory=StartRunInput),
) -> responses.UpdatedRun:
    try:
        run = s.workflows.start_run(
            run_id,
            from_step_id=body.from_step_id or None,
            single_step=body.single_step,
            draft_only=body.draft_only,
            if_revision=body.if_revision,
            clear_checkpoint=body.clear_checkpoint,
        )
    except RunNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"ok": True, "run": _public_run(run)}


@router.post("/runs/{run_id}/cancel")
def cancel(run_id: str, s: State) -> responses.UpdatedRun:
    try:
        return {"ok": True, "run": _public_run(s.workflows.cancel_run(run_id))}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/runs/{run_id}/steps/{step_id}/retry", status_code=202)
def retry(
    run_id: str,
    step_id: str,
    s: State,
    body: RetryStepInput = Body(default_factory=RetryStepInput),
) -> responses.UpdatedRun:
    try:
        run = s.workflows.start_run(
            run_id,
            from_step_id=step_id,
            single_step=body.single_step,
            if_revision=body.if_revision,
            clear_checkpoint=body.clear_checkpoint,
        )
    except RunNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"ok": True, "run": _public_run(run)}


@router.post("/runs/{run_id}/steps/{step_id}/output")
@router.patch("/runs/{run_id}/steps/{step_id}/output")
def save_output(
    run_id: str,
    step_id: str,
    body: StepOutputInput,
    s: State,
) -> responses.UpdatedRun | ShotWriteResult:
    if isinstance(body, ShotEditsInput):
        edits = [row.model_dump() for row in body.shot_edits]
        return apply_shot_edits(s, run_id=run_id, step_id=step_id, patches=edits, record_undo=False)
    try:
        return {"ok": True, "run": _public_run(s.workflows.update_step_output(run_id, step_id, body.output))}
    except RunNotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/runs/{run_id}/assets", openapi_extra=IMAGE_BODY, response_model=AssetUpload)
def upload_asset(run_id: str, raw: Raw, s: State, step_id: str = "", label: str = "upload"):
    return {"ok": True, **s.workflows.upload_asset(run_id, raw, step_id=step_id, label=label)}


@media_route(router, "/runs/{run_id}/assets/{filename}", "image/png", "image/jpeg", "image/webp")
def asset(run_id: str, filename: str, request: Request, s: State, thumb: bool = False):
    if thumb:
        path = s.workflows.asset_thumbnail(run_id, filename)
        return media_file(request, path, "image/jpeg", "private, max-age=86400")
    path = s.workflows.asset_path(run_id, filename)
    return media_file(request, path, None, "private, max-age=86400", not_found="素材图片不存在")


@router.delete("/runs/{run_id}/assets/{filename}")
def delete_asset(run_id: str, filename: str, s: State) -> UpdatedAssets:
    try:
        return {"ok": True, "assets": s.workflows.delete_asset(run_id, filename)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.delete("/{workflow_id}")
def delete_template(workflow_id: str, s: State) -> responses.ChangedWorkflows:
    removed, custom = s.workflows.delete_workflow(workflow_id)
    if not removed:
        raise HTTPException(404, "未找到该工作流模板")
    return {"ok": True, "custom": custom}
