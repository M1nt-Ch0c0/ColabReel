import asyncio
import hashlib
import json
import math
import uuid
from contextlib import ExitStack
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, HTTPException, Path, Query, Request, WebSocket
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..workflows.agent_tools import DRAFT_SIZE_MAX, EditorTools, editor_revision, editor_value
from ..workflows.chat_images import MAX_IMAGES, ChatImageRef, ChatImageUpload, ImageId, image_folder, resolve_images
from ..workflows.composer_sessions import composer_stage_key, read_composer, sync_composer
from ..workflows.copilot import hydrate_agent_session, public_exchange, start_studio_turn
from ..workflows.session_history import recent_exchanges
from ..workflows.session_targets import AGENT_SESSION_KEY, COMPOSER_KEY, DRAFT_KEY
from ..workflows.creative_service import ComposerContext
from ..workflows.definitions import normalize_workflow_def, workflow_variables
from ..workflows.engine import RUN_ID_RE, RunNotFound
from ..workflows.harness_errors import HarnessError, host_disconnected_error
from ..workflows.session_targets import SessionTarget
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
    ReviewChoiceInput,
    SceneChoiceInput,
    ShotEditsInput,
    StartRunInput,
    StepOutputInput,
    UpdateRunInput,
    WorkflowDraftInput,
    WorkflowTemplateInput,
)

router = APIRouter(prefix="/api/workflows", tags=["工作流"])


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
    workflow: WorkflowDraftInput | None = None
    topic: str = Field(default="", max_length=2000)
    selected_step: str = Field(default="", max_length=48)
    selected_shot: ShotId | None = None
    workspace: Literal["workflow", "image", "video"] = "workflow"
    target: SessionTarget | None = None
    composer: ComposerContext | None = None
    composer_client: str = Field(default="", pattern=r"^(?:[a-f0-9]{32})?$")
    run_id: str | None = Field(default=None, max_length=80)
    draft_id: str | None = Field(default=None, pattern=r"^(?:wr_)?[a-f0-9]{32}$")
    conversation_key: str | None = Field(default=None, max_length=80)
    command: AgentCommandCall | None = None
    turn_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")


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
    target: SessionTarget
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

    target: SessionTarget = Field(default_factory=lambda: SessionTarget(kind="none"))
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


@readable(router, "/agent/sessions", response_model=AgentSessionList)
def agent_sessions(
    s: State,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    include_background: Annotated[bool, Query()] = False,
):
    rows = s.harness_store.list_sessions(limit=limit, include_background=include_background)
    run_names: dict[str, str | None] | None = None
    if any(
        (isinstance(row.get("target"), dict) and row["target"].get("kind") == "workflow_run")
        or row.get("run_id")
        for row in rows
    ):
        try:
            run_names = {
                item["id"]: str(item.get("workflow_name") or "").strip() or None
                for item in s.workflows.list_runs()
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
        except Exception:
            run_names = {}
    return {"sessions": [_hydrate_session(s, row, run_names=run_names) for row in rows]}


def _extract_target_pair(target: SessionTarget) -> tuple[str, str | None]:
    if target.kind == "workflow_run":
        return "workflow_run", target.run_id
    if target.kind == "workflow_draft":
        return "workflow_draft", target.draft_id
    return target.kind, None


@router.post("/agent/sessions", response_model=AgentSession)
def create_agent_session(body: AgentSessionCreate, s: State):
    tk, tid = _extract_target_pair(body.target)
    with s.harness_sessions.reserve_run(tid if tk == "workflow_run" else None):
        if tk == "workflow_run":
            if not tid or not s.workflows.get_run(tid):
                raise HarnessError("not_found")
        row = s.harness_store.create_session(
            target_kind=tk,
            target_id=tid,
            title=body.title,
        )
    hydrated = _hydrate_session(s, row)
    if getattr(s, "events", None) is not None:
        s.events.publish(
            "exchange",
            {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated},
            key=hydrated["key"],
        )
    return hydrated


def _offline_rebind_error() -> HarnessError:
    return HarnessError(
        "host_disconnected",
        status=503,
        message="助手端离线，无法确认已停止远端任务，请连上助手端后再切换目标",
        details={"reason": "host_disconnected"},
    )


def _rebind_session_target(s: State, key: str, new_kind: str, new_id: str | None) -> dict[str, Any]:
    with s.harness_sessions.rebind_guard(key):
        session = s.harness_store.get_session_sync_state(key)
        if session is None:
            raise HarnessError("not_found")
        if session.get("background"):
            raise HarnessError("invalid_argument", details={"reason": "不能修改后台步骤会话的目标"})
        if new_kind == "workflow_run":
            if not new_id or s.harness_sessions.is_run_deleting(new_id) or not s.workflows.get_run(new_id):
                raise HarnessError("not_found")

        dsh = getattr(s, "dsh", None)
        dsh_sid = session["dsh_session_id"]
        if dsh is not None and dsh.has_active_turn_for_session(dsh_sid):
            raise HarnessError("session_busy")

        old_kind = session["target_kind"]
        old_id = session["target_id"]
        if (old_kind, old_id) == (new_kind, new_id):
            return _hydrate_session(s, session)

        has_messages = int(session.get("message_count") or 0) > 0 or bool(recent_exchanges(s.root, key))
        needs_disarm = has_messages and old_kind != "none"
        did_disarm = False
        session_sync = getattr(s, "session_sync", None)

        if needs_disarm:
            if dsh is None or not dsh.connected:
                raise _offline_rebind_error()
            dsh.stop_if_active(dsh_sid, raise_on_disconnect=True)
            did_disarm = True
            if session_sync is not None and dsh.has_capability("session_sync"):
                try:
                    sync_res = session_sync.sync_session(
                        key, force=True, timeout=5.0, allow_rebinding=True,
                    )
                    if isinstance(sync_res, dict):
                        status = sync_res.get("status")
                        if status == "skipped_busy":
                            raise HarnessError("session_busy")
                        if status == "disconnected" and not dsh.connected:
                            raise _offline_rebind_error()
                except HarnessError as exc:
                    if exc.code == "session_busy":
                        raise
                    if exc.code == "host_disconnected" or not dsh.connected:
                        raise _offline_rebind_error() from exc
        elif has_messages and dsh is not None and dsh.connected:
            dsh.stop_if_active(dsh_sid)
            did_disarm = True
            if session_sync is not None and dsh.has_capability("session_sync"):
                try:
                    sync_res = session_sync.sync_session(
                        key, force=True, timeout=5.0, allow_rebinding=True,
                    )
                    if isinstance(sync_res, dict) and sync_res.get("status") == "skipped_busy":
                        raise HarnessError("session_busy")
                except HarnessError as exc:
                    if exc.code == "session_busy":
                        raise

        with s.harness_sessions.finalization_gate(key), s.harness_sessions.reserve_run(
            new_id if new_kind == "workflow_run" else None
        ):
            if dsh is not None and dsh.has_active_turn_for_session(dsh_sid):
                raise HarnessError("session_busy")
            if new_kind == "workflow_run":
                if not new_id or not s.workflows.get_run(new_id):
                    raise HarnessError("not_found")
            latest = s.harness_store.get_session_sync_state(key)
            if latest is None:
                raise HarnessError("not_found")
            if latest.get("background"):
                raise HarnessError("invalid_argument", details={"reason": "不能修改后台步骤会话的目标"})
            latest_kind = latest["target_kind"]
            latest_id = latest["target_id"]
            latest_has_msgs = int(latest.get("message_count") or 0) > 0 or bool(recent_exchanges(s.root, key))
            if latest_has_msgs and latest_kind != "none" and not did_disarm:
                if dsh is None or not dsh.connected:
                    raise _offline_rebind_error()
                raise HarnessError("session_busy")
            updated = s.harness_store.update_session_target(key, new_kind, new_id)
            if updated is None:
                raise HarnessError("not_found")
            if latest_kind == "workflow_draft" and (latest_kind, latest_id) != (new_kind, new_id):
                s.harness_sessions.clear_draft_context(key)

    hydrated = _hydrate_session(s, updated)
    if getattr(s, "events", None) is not None:
        s.events.publish(
            "exchange",
            {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated},
            key=hydrated["key"],
        )
    return hydrated


@router.patch("/agent/sessions/{key}/target", response_model=AgentSession)
async def update_agent_session_target(key: str, body: SessionTarget, s: State):
    if not _valid_conversation_key(key):
        raise HarnessError("invalid_argument")
    new_kind, new_id = _extract_target_pair(body)
    return await asyncio.to_thread(_rebind_session_target, s, key, new_kind, new_id)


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
    dsh = getattr(s, "dsh", None)
    with s.harness_sessions.deletion_guard((key,)):
        dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
        if dsh is not None and dsh.has_active_turn_for_session(dsh_session_id):
            raise HarnessError("session_busy")
        s.harness_sessions.forget(s.root, key)
        active = s.harness_store.delete_session(key)
    if dsh is not None:
        dsh.forget(dsh_session_id)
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
        dsh.stop_turn(dsh_session_id, body.turn_id)
    elif not stopped and not s.harness_sessions.is_turn_active(key) and dsh is not None and dsh.connected:
        dsh_session_id = s.harness_store.resolve_dsh_session_id(key)
        stopped = bool(dsh.stop_if_active(dsh_session_id, turn_id=body.turn_id))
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


def _normalize_turn_workflow(raw: dict[str, Any] | None, *, allow_empty_steps: bool) -> dict[str, Any]:
    if raw is None or (raw.get("steps") == [] and allow_empty_steps):
        src = raw or {}
        wf = {
            "name": str(src.get("name") or "工作流")[:80],
            "steps": [],
            "description": str(src.get("description") or "")[:400],
            "default_topic": str(src.get("default_topic") or "")[:600],
            "variables": workflow_variables(src.get("variables") or {}),
        }
    else:
        wf = normalize_workflow_def({**raw, "id": ""}, validate_graph=False)
    src = raw or {}
    wf.update(id=str(src.get("id") or "")[:80], builtin=bool(src.get("builtin")))
    return wf


def _resolve_requested_turn_target(body: AgentTurn) -> tuple[str, str | None, str | None]:
    if body.run_id is not None and (not RUN_ID_RE.fullmatch(body.run_id) or body.draft_id is not None):
        raise HarnessError("invalid_argument")
    canon_draft = (
        (body.draft_id if body.draft_id.startswith("wr_") else f"wr_{body.draft_id}")
        if body.draft_id
        else None
    )
    if body.workspace != "workflow" and (body.run_id or canon_draft or body.selected_step or body.selected_shot):
        raise HarnessError("invalid_argument")
    if body.target is not None:
        tk, tid = _extract_target_pair(body.target)
        if body.run_id is not None and (tk != "workflow_run" or tid != body.run_id):
            raise HarnessError("invalid_argument")
        if canon_draft is not None and (tk != "workflow_draft" or tid != canon_draft):
            raise HarnessError("invalid_argument")
        if "workspace" in body.model_fields_set:
            expected_ws = tk if tk in ("image", "video") else "workflow"
            if body.workspace != expected_ws:
                raise HarnessError("invalid_argument")
        return tk, tid, canon_draft
    if body.run_id:
        return "workflow_run", body.run_id, None
    if canon_draft:
        return "workflow_draft", canon_draft, canon_draft
    if body.workspace in ("image", "video"):
        return body.workspace, None, None
    return "none", None, None


def _prepare_agent_turn_input(
    body: AgentTurn, s: State,
) -> tuple[
    EditorTools,
    str,
    str | None,
    str | None,
    str | None,
    dict | None,
    list[tuple[ChatImageRef, bytes]],
    tuple[str, str | None] | None,
]:
    raw_wf = body.workflow.model_dump(exclude_unset=True, by_alias=True) if body.workflow is not None else None
    if (
        (not body.message.strip() and not body.images)
        or (body.command and body.images)
        or (raw_wf is not None and len(json.dumps(raw_wf, ensure_ascii=False, allow_nan=False)) > DRAFT_SIZE_MAX)
    ):
        raise HarnessError("invalid_argument")

    req_kind, req_id, canon_draft = _resolve_requested_turn_target(body)

    if body.conversation_key is not None:
        if not _valid_conversation_key(body.conversation_key):
            raise HarnessError("invalid_argument")
        key: str | None = body.conversation_key
    elif body.run_id:
        key = body.run_id
    elif canon_draft:
        key = canon_draft
    else:
        key = None

    existing = s.harness_store.get_session_sync_state(key) if key else None
    if existing is not None and existing.get("background"):
        raise HarnessError("invalid_argument", details={"reason": "不能向后台步骤会话发送对话"})

    if existing is not None and existing["target_kind"] != "none":
        if (
            existing["target_kind"] == "workflow_draft"
            and req_kind == "workflow_run"
            and req_id
            and existing["target_id"] == req_id
            and s.workflows.get_run(req_id) is not None
        ):
            eff_kind, eff_id = "workflow_run", req_id
            auto_pin_target: tuple[str, str | None] | None = ("workflow_run", req_id)
            caller_matches_pinned = True
        else:
            # Already pinned: ALWAYS execute against the session's persisted target (never drift silently).
            eff_kind = existing["target_kind"]
            eff_id = existing["target_id"]
            auto_pin_target = None
            caller_matches_pinned = (req_kind, req_id) == (eff_kind, eff_id)
    else:
        eff_kind, eff_id = req_kind, req_id
        auto_pin_target = (eff_kind, eff_id) if (key is not None and eff_kind != "none") else None
        caller_matches_pinned = True

    eff_workspace = eff_kind if eff_kind in ("image", "video") else "workflow"
    eff_run_id = eff_id if eff_kind == "workflow_run" else None

    revision: str | None = None
    selected_step = ""
    selected_shot: str | None = None
    composer_payload: dict[str, Any] | None = None
    composer_from_store = False
    composer_client = ""

    if eff_kind == "workflow_run":
        if not eff_run_id or s.harness_sessions.is_run_deleting(eff_run_id):
            raise HarnessError("not_found")
        saved = s.workflows.get_run(eff_run_id)
        if not saved:
            raise HarnessError("not_found")
        revision = editor_revision(saved)
        stored = saved["workflow"]
        normalized = normalize_workflow_def({**stored, "id": ""}, validate_graph=False)
        if caller_matches_pinned and raw_wf is not None:
            wf = _normalize_turn_workflow(raw_wf, allow_empty_steps=False)
            if editor_value({"topic": body.topic.strip(), "workflow": wf}) != editor_value(
                {"topic": saved["topic"], "workflow": normalized}
            ):
                raise HarnessError("revision_conflict", details={"current_revision": revision})
            selected_step = body.selected_step
            selected_shot = body.selected_shot
        normalized.update(id=stored["id"], builtin=bool(stored.get("builtin")))
        snapshot = {"workflow": normalized, "topic": saved["topic"]}
    elif eff_kind == "workflow_draft":
        if eff_id and s.workflows.get_run(eff_id):
            raise HarnessError("draft_already_saved", details={"run_id": eff_id})
        if caller_matches_pinned and raw_wf is not None:
            snapshot = {"workflow": _normalize_turn_workflow(raw_wf, allow_empty_steps=True), "topic": body.topic}
            selected_step = body.selected_step
            selected_shot = body.selected_shot
        else:
            draft_ctx = s.harness_sessions.get_draft_context(key, s.root) if key else None
            if draft_ctx is not None:
                snapshot = draft_ctx["snapshot"]
                selected_step = draft_ctx.get("selected_step") or ""
                selected_shot = draft_ctx.get("selected_shot")
            else:
                snapshot = {"workflow": _normalize_turn_workflow(None, allow_empty_steps=True), "topic": ""}
    elif eff_kind in ("image", "video"):
        snapshot = {"workflow": _normalize_turn_workflow(None, allow_empty_steps=True), "topic": ""}
        if caller_matches_pinned and body.composer is not None:
            composer_payload = body.composer.model_dump(exclude_none=True)
            composer_client = body.composer_client
        else:
            stage_snap = read_composer(s.harness_store, composer_stage_key(eff_kind))
            if isinstance(stage_snap, dict) and stage_snap.get("mode") == eff_kind:
                composer_payload = stage_snap
                composer_from_store = True
            composer_client = body.composer_client if caller_matches_pinned else ""
    else:
        snapshot = {
            "workflow": _normalize_turn_workflow(raw_wf, allow_empty_steps=True),
            "topic": body.topic if raw_wf is not None else "",
        }
        if raw_wf is not None:
            selected_step = body.selected_step
            selected_shot = body.selected_shot

    dsh = getattr(s, "dsh", None)
    if dsh is None or not dsh.connected:
        raise host_disconnected_error()
    if not dsh.has_routable_model():
        raise HarnessError("model_unconfigured")

    editor = EditorTools(
        s,
        snapshot,
        selected=selected_step,
        run_id=eff_run_id,
        scope=key,
        revision=revision,
        workspace=eff_workspace,
        selected_shot=selected_shot,
        composer=composer_payload,
    )
    editor.target_kind = eff_kind
    editor.target_id = eff_id
    editor.composer_client = composer_client
    if composer_from_store:
        editor.composer_from_store = True  # type: ignore[attr-defined]
    cmd = body.command.model_dump() if body.command else None
    images = resolve_images(s.root, key, body.images)
    prompt = body.message.strip() or "请看一下这些图片。"
    return editor, prompt, revision, key, key, cmd, images, auto_pin_target


@router.post("/agent/turn", response_model=AgentTurnAccepted, status_code=202)
async def agent_turn(body: AgentTurn, s: State):
    editor, prompt, revision, key, session_scope, cmd, images, auto_pin_target = await asyncio.to_thread(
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
        auto_pin_target=auto_pin_target,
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
    conversation_key: str | None = Field(
        default=None,
        pattern=r"^(?:as_[a-f0-9]{32}|cr_[a-f0-9]{32}|wr_[A-Za-z0-9_-]{4,48})$",
    )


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
            stack.enter_context(s.harness_sessions.reserve_run(run_id))
            if body.conversation_key:
                stack.enter_context(s.harness_sessions.reserve_scope(body.conversation_key))
                if s.harness_sessions.is_turn_active(body.conversation_key):
                    raise HarnessError("busy")
                dsh = getattr(s, "dsh", None)
                if dsh is not None:
                    dsh_sid = s.harness_store.resolve_dsh_session_id(body.conversation_key)
                    if dsh.has_active_turn_for_session(dsh_sid):
                        raise HarnessError("busy")
            if not s.workflows.get_run(run_id):
                raise HarnessError("not_found")
            exclude_keys = s.harness_sessions.active_keys() if not body.conversation_key else ()
            key = s.harness_store.prompt_session(
                "workflow_run",
                run_id,
                selected=body.conversation_key,
                exclude_keys=exclude_keys,
            )
            if key != body.conversation_key:
                stack.enter_context(s.harness_sessions.reserve_scope(key))
                if s.harness_store.get_session(key) is None:
                    raise HarnessError("session_busy")
            with s.harness_sessions.track_shot_rewrite(key, target_run_id=run_id):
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
    run = s.workflows.create_run(body.model_dump(exclude={"draft_id"}, exclude_unset=True, by_alias=True))
    rid = run["id"]
    promoted: list[dict[str, Any]] = []
    try:
        with s.harness_sessions.reserve_run(rid):
            if s.workflows.get_run(rid) is not None:
                promoted = s.harness_store.promote_draft_targets((rid, body.draft_id), rid)
                for sess in promoted:
                    s.harness_sessions.bind_active_lease_target_run(sess["key"], rid)
                    s.harness_sessions.clear_draft_context(sess["key"])
    except HarnessError as exc:
        if exc.code != "not_found":
            raise
    if promoted and getattr(s, "events", None) is not None:
        wf = run.get("workflow") if isinstance(run, dict) else None
        wf_name = str(wf.get("name") or "").strip() or None if isinstance(wf, dict) else None
        run_names = {rid: wf_name}
        for sess in promoted:
            hydrated = _hydrate_session(s, sess, run_names=run_names)
            s.events.publish(
                "exchange",
                {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated},
                key=hydrated["key"],
            )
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

    with s.harness_sessions.run_deletion_guard(run_id):
        if not s.workflows.delete_run(run_id):
            raise HTTPException(404, "工作流运行记录不存在")
        cleanup = s.harness_store.cleanup_deleted_run(run_id)
        for bg_key in cleanup["deleted_bg_keys"]:
            s.harness_sessions.forget(s.root, bg_key)

    session_sync = getattr(s, "session_sync", None)
    if session_sync is not None and callable(getattr(session_sync, "cancel_followup", None)):
        for bg_key in cleanup["deleted_bg_keys"]:
            session_sync.cancel_followup(bg_key)
    dsh = getattr(s, "dsh", None)
    if dsh is not None:
        for dsh_id in cleanup["deleted_bg_dsh_ids"]:
            dsh.forget(dsh_id)
    events = getattr(s, "events", None)
    if events is not None:
        for sess in cleanup["detached_sessions"]:
            hydrated = _hydrate_session(s, sess)
            events.publish(
                "exchange",
                {"session_key": hydrated["key"], "phase": "session_updated", "session": hydrated},
                key=hydrated["key"],
            )
        for prop in cleanup["expired_proposals"]:
            events.publish("proposal", prop, key=prop.get("proposal_id"))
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


@router.post("/runs/{run_id}/steps/{step_id}/review")
def accept_review(run_id: str, step_id: str, body: ReviewChoiceInput, s: State) -> responses.UpdatedRun:
    run = s.workflows.accept_review(run_id, step_id, **body.model_dump())
    return {"ok": True, "run": _public_run(run)}


@router.post("/runs/{run_id}/steps/{step_id}/adoption")
def choose_scene(run_id: str, step_id: str, body: SceneChoiceInput, s: State) -> responses.UpdatedRun:
    run = s.workflows.adopt_scene(run_id, step_id, **body.model_dump())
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
        run = s.workflows.update_step_output(
            run_id, step_id, body.output, if_revision=body.if_revision, if_output_version=body.if_output_version,
        )
        return {"ok": True, "run": _public_run(run)}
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
