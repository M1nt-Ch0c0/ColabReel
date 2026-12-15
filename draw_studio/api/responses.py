"""Public JSON responses shared by the Studio, queue, and media library."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from typing_extensions import NotRequired, TypedDict

from .proxies import ProxyState


class Ok(BaseModel):
    ok: bool


class OpenRecord(TypedDict):
    # Persisted records and plugin metadata can carry additional fields from other versions.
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
    status: str
    mode: str
    engine: str
    comfy: dict[str, Any] | None
    model: str
    workflow: str | None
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
    stage: str | None
    progress: JobProgress | None
    round_id: str | None
    boot_s: int | float | None
    infer_s: int | float | None
    error: str
    retryable: bool
    retried_as: str | None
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


class MediaItem(OpenRecord):
    id: str
    kind: Literal["image", "video"]
    prompt: str
    model: str
    created_at: int
    bytes: int
    starred: bool
    has_thumb: bool
    mtime: int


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


class References(TypedDict):
    first: ReferenceSlot
    last: ReferenceSlot
    items: list[dict[str, Any]]
    max: int
    video: dict[str, Any] | None


class UpdatedReferences(TypedDict):
    ok: bool
    references: References


class SelectedReference(UpdatedReferences):
    slot: str


class UploadedReference(SelectedReference):
    id: str
    bytes: int


class Presets(TypedDict):
    builtin: list[dict[str, Any]]
    custom: list[dict[str, Any]]


class ChangedPresets(TypedDict):
    ok: bool
    custom: list[dict[str, Any]]


class SavedPreset(ChangedPresets):
    preset: dict[str, Any]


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


class ParsedLink(TypedDict):
    ok: bool
    spec: ModelLink


class ComfyPresets(TypedDict):
    presets: list[dict[str, Any]]
    builtin_presets: list[dict[str, Any]]


class ChangedComfyPresets(TypedDict):
    ok: bool
    presets: list[dict[str, Any]]


class SavedComfyPreset(ChangedComfyPresets):
    preset: dict[str, Any]


class Lora(TypedDict):
    repo_id: str
    weight_name: str
    revision: NotRequired[str]
    scale: float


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


class ColabStatus(OpenRecord):
    authed: bool
    ok: bool
    email: str
    balance: float | None
    rate_per_hour: float | None
    sessions: list[dict[str, Any]]
    any_running: bool
    eligible_gpus: list[str]
    eligible_tpus: list[str]
    gpu_health: dict[str, Any]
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


class StudioConfig(TypedDict):
    version: str
    gpus: list[dict[str, Any]]
    image_models: list[dict[str, Any]]
    video_models: NotRequired[list[dict[str, Any]]]
    recent_models: list[str]
    video_workflows: list[dict[str, Any]]
    video_offload_modes: list[dict[str, Any]]
    comfy: dict[str, Any]
    studio_presets: Presets
    workflow_step_catalog: list[dict[str, Any]]
    ffmpeg_available: bool
    proxy: ProxyState
    limits: dict[str, Any]
    defaults: dict[str, Any]
    trash_retention_days: int


class RunSummary(OpenRecord):
    id: str
    status: str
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
    phase: str
    error: str
    error_id: str | None
    active_gpu: str
    idle_minutes: int
    idle_deadline: int | None
    logs: list[str]
    log_seq: int
    gallery_rev: int
    latest: MediaItem | None
    references: References
    recent_loras: list[Lora]
    recent_models: list[str]
    comfy_presets: list[dict[str, Any]]
    studio_presets: list[dict[str, Any]]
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


class WorkflowDefinition(OpenRecord):
    name: str
    steps: list[dict[str, Any]]


class WorkflowCatalog(TypedDict):
    builtin: list[WorkflowDefinition]
    custom: list[WorkflowDefinition]
    step_catalog: list[dict[str, Any]]
    ffmpeg_available: bool
    runs: list[RunSummary]


class ChangedWorkflows(TypedDict):
    ok: bool
    custom: list[WorkflowDefinition]


class SavedWorkflow(ChangedWorkflows):
    workflow: WorkflowDefinition


class WorkflowRun(OpenRecord):
    id: str
    topic: str
    workflow: WorkflowDefinition
    status: str
    step_states: dict[str, dict[str, Any]]


class WorkflowRuns(TypedDict):
    runs: list[RunSummary]


class RunResult(TypedDict):
    run: WorkflowRun


class UpdatedRun(RunResult):
    ok: bool
