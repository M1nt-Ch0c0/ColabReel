"""Public JSON responses shared by the Studio, queue, workflow, and media library."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel
from typing_extensions import NotRequired, TypedDict

from .error_models import ErrorCode
from .proxies import ProxyState


Mode = Literal["image", "video"]
Engine = Literal["diffusers", "comfyui"]
VideoWorkflow = Literal["t2va", "fl2va", "ref2va"]
VideoTask = Literal["edit", "continue", "motion"]
OffloadMode = Literal["auto", "component", "group", "none"]
H3Precision = Literal["bf16", "int8_encoder", "int8_denoiser", "int8_both", "auto_int8"]
JobStatus = Literal["queued", "running", "done", "error", "canceled"]
JobStage = Literal["queued", "waiting_for_gpu", "provisioning", "uploading", "generating", "downloading", "done"]
StepType = Literal[
    "asset_input",
    "llm_script",
    "web_asset_fetch",
    "image_gen",
    "h3_prompt",
    "video_gen",
    "video_stitch",
]
RunStatus = Literal["draft", "running", "paused", "done", "error", "canceled"]
StepStatus = Literal["pending", "running", "done", "error", "skipped", "canceled"]


class Ok(BaseModel):
    ok: bool


class OpenRecord(TypedDict):
    # Persisted records and host metadata can carry additional fields from other versions.
    __pydantic_config__ = ConfigDict(extra="allow")


class Health(TypedDict):
    ok: bool
    backend: str
    version: str
    build_id: str | None
    workflow_running: bool
    queue_len: int
    busy: bool


class ItemId(TypedDict):
    id: str


class OkId(ItemId):
    ok: bool


class JobProgress(OpenRecord):
    label: str
    pct: int | float | None
    detail: str
    rate: str


class QueueJob(OpenRecord):
    id: str
    status: JobStatus
    mode: Mode
    engine: Engine
    comfy: ComfySavedConfig | None
    model: str
    workflow: VideoWorkflow | None
    gpu: str
    held_only: bool
    runtime_endpoint: str
    width: int
    height: int
    steps: int
    seed: int
    prompt: str
    created_at: int | float
    started_at: int | float | None
    finished_at: int | float | None
    stage: JobStage | None
    progress: JobProgress | None
    round_id: str | None
    boot_s: int | float | None
    infer_s: int | float | None
    error: str
    retryable: bool
    retried_as: str | None
    runtime_ownership: NotRequired[Literal["managed", "borrowed"]]
    allocation_id: NotRequired[str]
    task_id: NotRequired[str]
    attempt_number: NotRequired[int]
    retry_of: NotRequired[str]
    outcome_unknown: NotRequired[bool]
    workflow_run_id: NotRequired[str | None]
    workflow_step_id: NotRequired[str | None]


class GenerationResult(TypedDict):
    ok: bool
    jobs: list[QueueJob]


class Queue(TypedDict):
    current: QueueJob | None
    running: list[QueueJob]
    queue: list[QueueJob]
    history: list[QueueJob]


class ClearedQueue(TypedDict):
    ok: bool
    removed: int


class MemoryAttempts(TypedDict):
    job_id: str
    attempts: list[dict[str, Any]]


class Lora(TypedDict):
    repo_id: str
    weight_name: str
    revision: NotRequired[str]
    scale: float


class MediaItem(OpenRecord):
    id: str
    kind: Mode
    prompt: str
    model: str
    created_at: int
    bytes: int
    starred: bool
    has_thumb: bool
    mtime: int
    prompt_template: NotRequired[str]
    negative: NotRequired[str]
    engine: NotRequired[Engine]
    comfy: NotRequired[ComfySavedConfig | None]
    custom_transformer_repo: NotRequired[str]
    custom_transformer_file: NotRequired[str]
    workflow: NotRequired[str | None]
    gpu: NotRequired[str]
    width: NotRequired[int]
    height: NotRequired[int]
    steps: NotRequired[int]
    cfg: NotRequired[float]
    seed: NotRequired[int]
    num_frames: NotRequired[int | None]
    loras: NotRequired[list[Lora]]
    has_image: NotRequired[bool]
    has_last_image: NotRequired[bool]
    chain: NotRequired[bool]
    offload_mode: NotRequired[OffloadMode]
    auto_offload: NotRequired[bool]
    h3_precision: NotRequired[H3Precision]
    h3_attempt: NotRequired[str]
    h3_plan: NotRequired[str]
    h3_peak_gib: NotRequired[float]
    duration_s: NotRequired[float]
    boot_s: NotRequired[float]
    infer_s: NotRequired[float]
    job_id: NotRequired[str]
    task_id: NotRequired[str]
    attempt_number: NotRequired[int]
    retry_of: NotRequired[str]
    idea: NotRequired[str]
    chain_from: NotRequired[str]
    workflow_run_id: NotRequired[str]
    workflow_step_id: NotRequired[str]
    source_rounds: NotRequired[list[str]]
    transition: NotRequired[str]
    video_task: NotRequired[VideoTask]
    video_reference_source: NotRequired[str]
    media_duration_s: NotRequired[float]
    media_operation: NotRequired[str]
    source_range_s: NotRequired[list[float]]
    source_time_s: NotRequired[float]
    muted: NotRequired[bool]
    edit_source_id: NotRequired[str]
    deleted_at: NotRequired[int]
    purge_at: NotRequired[int]


class MediaDetails(MediaItem):
    meta: dict[str, Any]


class MediaStats(TypedDict):
    count: int
    images: int
    videos: int
    starred: int
    bytes: int


class GalleryPage(TypedDict):
    rounds: list[MediaItem]
    total: int
    rev: int
    stats: MediaStats


class TrashStats(TypedDict):
    count: int
    bytes: int
    retention_days: int


class TrashPage(TrashStats):
    items: list[MediaItem]
    now: int


class Storage(TypedDict):
    rounds: MediaStats
    trash: TrashStats
    total_bytes: int
    disk_free_bytes: int
    disk_total_bytes: int


class DeletedMedia(TypedDict):
    deleted: list[str]
    missing: list[str]
    bytes: int
    permanent: bool


class RestoredMedia(TypedDict):
    restored: list[str]
    missing: list[str]


class PurgedMedia(TypedDict):
    purged: list[str]
    bytes: int


class Cleanup(TypedDict):
    dry_run: bool
    matched: list[str]
    count: int
    bytes: int
    deleted: NotRequired[list[str]]
    permanent: NotRequired[bool]


class StarredMedia(OkId):
    starred: bool


class StarredItems(TypedDict):
    ok: bool
    updated: list[str]
    starred: bool


class ReferenceSlot(OpenRecord):
    set: bool
    bytes: int
    source: str
    updated_at: int | float


class RefItem(OpenRecord):
    id: str
    bytes: int
    source: str
    updated_at: int | float


class VideoReference(OpenRecord):
    id: str
    bytes: int
    source: str
    duration_s: float


class References(TypedDict):
    first: ReferenceSlot
    last: ReferenceSlot
    items: list[RefItem]
    max: int
    video: VideoReference | None


class UpdatedReferences(TypedDict):
    ok: bool
    references: References


class SelectedReference(UpdatedReferences):
    slot: str


class UploadedReference(SelectedReference):
    id: str
    bytes: int


class GpuInfo(OpenRecord):
    id: str
    label: str
    hint: str
    vram: NotRequired[int]


class VideoFramePreset(TypedDict):
    frames: int
    label: str
    duration_s: float


class VideoFrameAlignment(TypedDict):
    fps: int
    step: int
    offset: int
    min: int
    max: int
    valid_values: list[int]


class ModelInfo(OpenRecord):
    id: str
    label: str
    hint: str
    repo: NotRequired[str]
    supports_gguf: NotRequired[bool]
    frame_alignment: NotRequired[VideoFrameAlignment]
    frame_presets: NotRequired[list[VideoFramePreset]]
    default_frames: NotRequired[int]
    workflows: NotRequired[list[VideoWorkflow]]
    precisions: NotRequired[list[str]]


class VideoWorkflowInfo(OpenRecord):
    id: VideoWorkflow
    label: str
    needs: list[str]


class OffloadInfo(OpenRecord):
    id: OffloadMode
    label: str
    hint: str


class ComfyTemplateDefaults(OpenRecord):
    diffusion: str
    text_encoder: str
    vae: str
    sampler: str
    scheduler: str
    steps: int
    cfg: float
    width: int
    height: int


class ComfyTemplate(OpenRecord):
    id: str
    label: str
    clip_type: str
    defaults: ComfyTemplateDefaults


class ComfyPreset(OpenRecord):
    id: str
    name: str
    builtin: NotRequired[bool]
    template: str
    clip_type: NotRequired[str]
    diffusion: str
    text_encoder: str
    vae: str
    sampler: str
    scheduler: str
    denoise: NotRequired[float]
    steps: int
    cfg: float
    width: int
    height: int
    loras: list[Lora]
    updated_at: NotRequired[int]


class StudioPreset(OpenRecord):
    id: str
    name: str
    builtin: NotRequired[bool]
    mode: Mode
    gpu: NotRequired[str]
    width: int
    height: int
    steps: int
    cfg: float
    negative: NotRequired[str]
    hint: NotRequired[str]
    loras: NotRequired[list[Lora]]
    engine: NotRequired[Engine]
    model: NotRequired[str]
    comfy: NotRequired[ComfySavedConfig | None]
    workflow: NotRequired[VideoWorkflow]
    video_task: NotRequired[VideoTask]
    num_frames: NotRequired[int]
    offload_mode: NotRequired[OffloadMode]
    h3_precision: NotRequired[H3Precision]
    auto_offload: NotRequired[bool]
    updated_at: NotRequired[int]


class Presets(TypedDict):
    builtin: list[StudioPreset]
    custom: list[StudioPreset]


class ChangedPresets(TypedDict):
    ok: bool
    custom: list[StudioPreset]


class SavedPreset(ChangedPresets):
    preset: StudioPreset


class RecentModels(TypedDict):
    recent_models: list[str]


class UpdatedModels(RecentModels):
    ok: bool


class StudioSettings(TypedDict):
    ok: bool
    idle_minutes: NotRequired[int]


class ModelLink(OpenRecord):
    raw: str
    source: str
    repo_id: str
    filename: str
    revision: str
    url: str
    basename: str
    ext: str
    format: str


class SavedModelLinkObject(OpenRecord):
    raw: NotRequired[str]
    source: NotRequired[str]
    repo_id: NotRequired[str]
    filename: NotRequired[str]
    revision: NotRequired[str]
    url: NotRequired[str]
    basename: NotRequired[str]
    ext: NotRequired[str]
    format: NotRequired[str]


SavedModelLink = str | SavedModelLinkObject | None


class ComfySavedConfig(OpenRecord):
    template: NotRequired[str]
    clip_type: NotRequired[str]
    diffusion: NotRequired[SavedModelLink]
    text_encoder: NotRequired[SavedModelLink]
    vae: NotRequired[SavedModelLink]
    sampler: NotRequired[str]
    scheduler: NotRequired[str]
    denoise: NotRequired[float]


class ParsedLink(TypedDict):
    ok: bool
    spec: ModelLink


class ComfyCatalog(TypedDict):
    templates: list[ComfyTemplate]
    samplers: list[str]
    schedulers: list[str]
    clip_types: list[str]
    builtin_presets: list[ComfyPreset]
    presets: list[ComfyPreset]


class ComfyPresets(TypedDict):
    presets: list[ComfyPreset]
    builtin_presets: list[ComfyPreset]


class ChangedComfyPresets(TypedDict):
    ok: bool
    presets: list[ComfyPreset]


class SavedComfyPreset(ChangedComfyPresets):
    preset: ComfyPreset


class LoraCheck(TypedDict):
    repo_id: str
    weight_name: str
    revision: str
    status: Literal["compatible", "mismatch", "unknown"]
    reason: str


class LoraChecks(TypedDict):
    checks: list[LoraCheck]


class RecentLoras(TypedDict):
    recent_loras: list[Lora]


class ModelFiles(TypedDict):
    files: list[str]


class ColabSession(OpenRecord):
    name: str
    gpu: str
    shape: str
    endpoint: str
    variant: NotRequired[str]


class GpuHealth(OpenRecord):
    status: Literal["ok", "unavailable", "error"]
    at: int | float
    code: NotRequired[int]


class ColabStatus(OpenRecord):
    authed: bool
    ok: bool
    email: str
    balance: float | None
    rate_per_hour: float | None
    checked_at: NotRequired[int | float | None]
    assignments_count: NotRequired[int]
    sessions: list[ColabSession]
    any_running: bool
    eligible_gpus: list[str]
    eligible_tpus: list[str]
    gpu_health: dict[str, GpuHealth]
    hf_token_set: bool
    refreshing: bool
    error: str
    grabbing: NotRequired[bool]
    grab_gpu: NotRequired[str | None]
    grab_round: NotRequired[int | None]
    grab_rounds: NotRequired[int | None]
    grab_route: NotRequired[str | None]


class AuthorizationURL(TypedDict):
    auth_url: str


class GrabResult(TypedDict):
    ok: bool
    gpu_pool: list[str]
    poll_rounds: int
    poll_all_proxies: bool


class TokenState(TypedDict):
    ok: bool
    set: bool


class StudioLimits(OpenRecord):
    size_min: int
    size_max: int
    size_step: int
    steps_min: int
    steps_max: int
    cfg_min: float
    cfg_max: float
    frames_min: int
    frames_max: int
    count_max: int
    loras_max: int
    lora_scale_max: float
    refs_max: int
    idle_minutes_min: int
    idle_minutes_max: int
    poll_rounds_min: int
    poll_rounds_max: int
    prompt_max: int
    negative_max: int
    upload_max_mb: int
    video_upload_max_mb: int
    queue_max: int


class ImageDefaults(OpenRecord):
    width: int
    height: int
    steps: int
    cfg: float
    model: str


class VideoDefaults(OpenRecord):
    width: int
    height: int
    steps: int
    cfg: float
    num_frames: int
    workflow: VideoWorkflow
    offload_mode: OffloadMode
    h3_precision: H3Precision
    model: str


class StudioDefaults(OpenRecord):
    image: ImageDefaults
    video: VideoDefaults
    gpu: str
    gpu_pool: NotRequired[list[str]]
    poll_rounds: NotRequired[int]
    poll_all_proxies: NotRequired[bool]
    idle_minutes: int


class PortEqualsCondition(TypedDict):
    field: str
    equals: str


class PortEmptyCondition(TypedDict):
    field: str
    empty: Literal[True]


PortCondition = PortEqualsCondition | PortEmptyCondition


class PortSpec(TypedDict):
    source_types: list[StepType]
    multiple: bool
    active_when: PortCondition | None


class StepCatalogItem(OpenRecord):
    type: StepType
    label: str
    icon: str
    category: str
    hint: str
    default_config: dict[str, Any]
    input_ports: dict[str, PortSpec]
    template_fields: list[str]


class ImageSizePreset(TypedDict):
    label: str
    width: int
    height: int


class H3PrecisionInfo(OpenRecord):
    id: H3Precision
    label: str
    hint: str
    ui_allow_quant: NotRequired[bool]


class StudioConfig(TypedDict):
    version: str
    gpus: list[GpuInfo]
    image_models: list[ModelInfo]
    image_sizes: list[ImageSizePreset]
    video_models: list[ModelInfo]
    recent_models: list[str]
    video_workflows: list[VideoWorkflowInfo]
    video_offload_modes: list[OffloadInfo]
    video_h3_precisions: list[H3PrecisionInfo]
    video_frame_presets: list[VideoFramePreset]
    video_fps: int
    video_frame_alignment: VideoFrameAlignment
    video_tasks: list[VideoTask]
    comfy: ComfyCatalog
    studio_presets: Presets
    workflow_step_catalog: list[StepCatalogItem]
    ffmpeg_available: bool
    proxy: ProxyState
    limits: StudioLimits
    defaults: StudioDefaults
    trash_retention_days: int


class RunSummary(OpenRecord):
    id: str
    status: RunStatus
    topic: str
    current_step_id: str | None
    done_steps: int
    total_steps: int
    workflow_id: str
    workflow_name: str
    final_round_id: str | None
    created_at: int | float
    updated_at: int | float
    pause_reason: NotRequired[str]
    error: str


class GrabProgress(TypedDict):
    gpu: str
    round: int
    rounds: int
    route: str


class StudioStatus(Queue):
    grab: NotRequired[GrabProgress | None]
    releasing_endpoints: list[str]
    phase: Literal["idle", "starting", "ready", "generating", "stopping", "error"]
    error: str
    error_id: str | None
    active_gpu: str
    managed_endpoints: NotRequired[list[str]]
    idle_minutes: int
    idle_deadline: int | None
    logs: list[str]
    log_seq: int
    event_seq: NotRequired[int]
    gallery_rev: int
    latest: MediaItem | None
    references: References
    recent_loras: list[Lora]
    recent_models: list[str]
    comfy_presets: list[ComfyPreset]
    studio_presets: list[StudioPreset]
    workflow_active: RunSummary | None
    proxy: ProxyState
    colab: ColabStatus
    server_time: int


class ReleaseResult(TypedDict):
    ok: bool
    endpoint: NotRequired[str]
    released: NotRequired[bool]


class ComposerSyncResult(TypedDict, total=False):
    needs_snapshot: bool
    retry_after_ms: int
    conflict: bool
    patch: dict[str, Any]


class WorkflowStep(OpenRecord):
    id: str
    type: StepType
    name: str
    enabled: bool
    pause_after: bool
    config: dict[str, Any]
    position: NotRequired[dict[str, int | float]]


class WorkflowDefinition(OpenRecord):
    id: NotRequired[str]
    builtin: NotRequired[bool]
    graph_version: NotRequired[int]
    name: str
    description: NotRequired[str]
    default_topic: NotRequired[str]
    steps: list[WorkflowStep]
    variables: NotRequired[dict[str, str | int | float | bool]]
    updated_at: NotRequired[int]


class WorkflowCatalog(TypedDict):
    builtin: list[WorkflowDefinition]
    custom: list[WorkflowDefinition]
    step_catalog: list[StepCatalogItem]
    ffmpeg_available: bool
    runs: list[RunSummary]


class ChangedWorkflows(TypedDict):
    ok: bool
    custom: list[WorkflowDefinition]


class SavedWorkflow(ChangedWorkflows):
    workflow: WorkflowDefinition


class PendingAdoption(TypedDict):
    shot_id: str
    round_id: str


class StepState(OpenRecord):
    status: StepStatus
    started_at: int | float | None
    finished_at: int | float | None
    progress: str
    output: dict[str, Any]
    error: str
    stale: NotRequired[bool]
    input_version: NotRequired[str]
    input_reads: NotRequired[list[str]]
    output_version: NotRequired[str]
    pending_adoptions: NotRequired[list[PendingAdoption]]
    review_version: NotRequired[str]
    output_source: NotRequired[Literal["generated", "edited", "bound", "adopted"]]
    invalidated_by: NotRequired[list[str]]
    error_code: NotRequired[str]
    unconfirmed_job_id: NotRequired[str]
    active_job_id: NotRequired[str]
    progress_preparing: NotRequired[bool]


class WorkflowAsset(OpenRecord):
    filename: str
    bytes: int
    width: NotRequired[int | None]
    height: NotRequired[int | None]
    updated_at: NotRequired[int]
    source: NotRequired[str]


class WorkflowRun(OpenRecord):
    id: str
    topic: str
    workflow: WorkflowDefinition
    status: RunStatus
    current_step_id: str | None
    paused_step_id: NotRequired[str]
    paused_step_ids: NotRequired[list[str]]
    pause_reason: str
    error: str
    step_states: dict[str, StepState]
    logs: list[str]
    created_at: int | float
    updated_at: int | float
    assets: list[WorkflowAsset]
    execution_scope: NotRequired[dict[str, Any]]
    log_count: NotRequired[int]
    editor_revision: NotRequired[str]


class WorkflowRuns(TypedDict):
    runs: list[RunSummary]


class RunResult(TypedDict):
    run: WorkflowRun


class UpdatedRun(RunResult):
    ok: bool


class AgentEventStarted(BaseModel):
    type: Literal["started"]
    model: str


class AgentEventSession(BaseModel):
    type: Literal["session"]
    state: Literal["new", "reused", "resumed"] | None = None
    process_id: int | None = None
    model: str | None = None


class AgentEventSessionUpdated(BaseModel):
    type: Literal["session_updated"]
    key: str
    title: str


class AgentEventTool(BaseModel):
    type: Literal["tool"]
    name: str
    op: Any = None
    ok: bool | None = None
    call_id: str | None = None
    code: ErrorCode | None = None
    summary: str | None = None
    error: str | None = None
    operations: list[dict[str, Any]] | None = None
    composer_patch: dict[str, Any] | None = None
    run_updated: list[dict[str, Any]] | None = None
    refresh_run: bool | None = None
    refresh_library: bool | None = None
    created_run_id: str | None = None
    promoted_run_id: str | None = None
    open_run_id: str | None = None


class AgentEventHeartbeat(BaseModel):
    type: Literal["heartbeat"]


class AgentEventQuestionAnswer(BaseModel):
    id: str
    selected: list[str]
    custom: str | None = None


class AgentEventQuestion(BaseModel):
    type: Literal["question"]
    request_id: str
    questions: list[dict[str, Any]]
    outcome: Literal["answered", "cancelled"] | None = None
    answers: list[AgentEventQuestionAnswer] | None = None


class AgentEventQuestionResolved(BaseModel):
    type: Literal["question_resolved"]
    request_id: str
    outcome: Literal["answered", "cancelled"]
    answers: list[AgentEventQuestionAnswer] | None = None


class AgentEventTextDelta(BaseModel):
    type: Literal["text_delta"]
    text: str
    block_id: str | None = None


class AgentEventThinkingDelta(BaseModel):
    type: Literal["thinking_delta"]
    text: str
    block_id: str | None = None


class AgentEventThinking(BaseModel):
    type: Literal["thinking"]
    text: str
    block_id: str | None = None


class AgentEventAssistantSegment(BaseModel):
    type: Literal["assistant_segment"]
    text: str
    block_id: str | None = None


class AgentPlanItem(BaseModel):
    id: str | None = None
    content: str
    status: str = "pending"


class AgentEventPlan(BaseModel):
    type: Literal["plan"]
    items: list[AgentPlanItem]


class AgentEventHostApproval(BaseModel):
    type: Literal["host_approval"]
    state: Literal["waiting", "resolved"]
    kind: str | None = None
    summary: str | None = None


class AgentEventError(BaseModel):
    type: Literal["error"]
    code: ErrorCode
    message: str
    reason: str | None = None
    blocks: list[dict[str, Any]] | None = None
    editor: dict[str, Any] | None = None
    base_revision: str | None = None
    editor_saved: bool | None = None
    editor_conflict: bool | None = None
    editor_revision: str | None = None
    editor_error_code: ErrorCode | None = None
    composer_patch: dict[str, Any] | None = None
    composer_patch_revision: str | None = None
    attachments: list[dict[str, Any]] | None = None
    run_updated: list[dict[str, Any]] | None = None
    refresh_run: bool | None = None
    refresh_library: bool | None = None
    created_run_id: str | None = None
    open_run_id: str | None = None


class AgentEventDone(BaseModel):
    type: Literal["done"]
    message: str
    blocks: list[dict[str, Any]] | None = None
    editor: dict[str, Any] | None = None
    run_request: dict[str, Any] | None = None
    base_revision: str | None = None
    editor_saved: bool | None = None
    editor_conflict: bool | None = None
    editor_revision: str | None = None
    editor_error_code: ErrorCode | None = None
    proposals: list[dict[str, Any]] | None = None
    run_updated: list[dict[str, Any]] | None = None
    refresh_run: bool | None = None
    refresh_library: bool | None = None
    created_run_id: str | None = None
    open_run_id: str | None = None
    operations: list[dict[str, Any]] | None = None
    composer_patch: dict[str, Any] | None = None
    composer_patch_revision: str | None = None
    mask_editor: dict[str, Any] | None = None
    attachments: list[dict[str, Any]] | None = None


class AgentEvent(
    RootModel[
        Annotated[
            AgentEventStarted
            | AgentEventSession
            | AgentEventSessionUpdated
            | AgentEventTool
            | AgentEventHeartbeat
            | AgentEventQuestion
            | AgentEventQuestionResolved
            | AgentEventTextDelta
            | AgentEventThinkingDelta
            | AgentEventThinking
            | AgentEventAssistantSegment
            | AgentEventPlan
            | AgentEventHostApproval
            | AgentEventError
            | AgentEventDone,
            Field(discriminator="type"),
        ]
    ]
):
    pass


SseTopic = Literal[
    "ready",
    "reset",
    "run",
    "operation",
    "proposal",
    "question",
    "exchange",
    "composer",
    "host",
    "studio",
    "round",
]


class StudioSseEvent(BaseModel):
    seq: int
    topic: SseTopic
    key: str | None = None
    ts: float
    data: dict[str, Any] | None = None
    reason: Literal["history_gap", "queue_overflow", "server_restarted"] | None = None
    oldest_seq: int | None = None
    latest_seq: int | None = None
