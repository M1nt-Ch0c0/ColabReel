"""Pydantic v2 request models for workflow templates, runs, and step outputs."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, ConfigDict, Field

from ...workflows.shot_service import ReviewChoice, SceneChoice, ShotEdit
from . import StrictFloat, StrictInt, StrictRequest
from .generation import ComfyConfigInput, LoraInput


def _normalize_legacy_scene_index(value: Any) -> Any:
    if value == "":
        return None
    return value


ReviewChoiceInput = ReviewChoice
SceneChoiceInput = SceneChoice
OptionalSceneIndex = Annotated[StrictInt | None, BeforeValidator(_normalize_legacy_scene_index)]


class StepPositionInput(StrictRequest):
    x: StrictFloat
    y: StrictFloat


class AutoChainInput(StrictRequest):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=True)

    enabled: bool = False
    from_: str = Field(default="previous_segment", alias="from")


class AssetInputConfig(StrictRequest):
    role: str | None = None
    asset_files: list[str] | None = None
    round_ids: list[str] | None = None
    note: str | None = None


class LlmScriptConfig(StrictRequest):
    scene_count: StrictInt | None = None
    output_format: str | None = None
    instruction: str | None = None


class WebAssetFetchConfig(StrictRequest):
    url: str | None = None
    search_query: str | None = None
    scenes_from: str | None = None
    instruction: str | None = None
    max_images: StrictInt | None = None


class ImageGenConfig(StrictRequest):
    scenes_from: str | None = None
    ref_sources: list[str] | None = None
    scene_index: OptionalSceneIndex = None
    prompt_template: str | None = None
    prompt_prefix: str | None = None
    engine: Literal["diffusers", "comfyui"] | None = None
    model: str | None = None
    comfy: ComfyConfigInput | None = None
    custom_transformer_repo: str | None = None
    custom_transformer_file: str | None = None
    runtime_endpoint: str | None = None
    negative: str | None = None
    seed: StrictInt | None = None
    gpu: str | None = None
    gpu_pool: list[str] | None = None
    poll_rounds: StrictInt | None = None
    poll_all_proxies: bool | None = None
    auto_fallback: bool | None = None
    width: StrictInt | None = None
    height: StrictInt | None = None
    steps: StrictInt | None = None
    cfg: StrictFloat | None = None
    max_scenes: StrictInt | None = None
    loras: list[LoraInput | str] | None = None
    lint: Any = None
    pose_guard: Any = None


class H3PromptConfig(StrictRequest):
    scenes_from: str | None = None
    keyframe_from: str | None = None
    extra_ref_sources: list[str] | None = None
    scene_index: OptionalSceneIndex = None
    workflow: Literal["t2va", "fl2va", "ref2va"] | None = None
    video_from: str | None = None
    video_round_id: str | None = None
    video_task: Literal["edit", "continue", "motion"] | None = None
    last_frame_round_id: str | None = None
    num_frames: StrictInt | None = None
    instruction: str | None = None
    scene_lock: Any = None


class VideoGenConfig(StrictRequest):
    scenes_from: str | None = None
    keyframe_from: str | None = None
    prompts_from: str | None = None
    extra_ref_sources: list[str] | None = None
    scene_index: OptionalSceneIndex = None
    model: str | None = None
    workflow: Literal["t2va", "fl2va", "ref2va"] | None = None
    video_from: str | None = None
    video_round_id: str | None = None
    video_task: Literal["edit", "continue", "motion"] | None = None
    auto_chain: bool | AutoChainInput | None = None
    last_frame_round_id: str | None = None
    runtime_endpoint: str | None = None
    negative: str | None = None
    seed: StrictInt | None = None
    gpu: str | None = None
    gpu_pool: list[str] | None = None
    poll_rounds: StrictInt | None = None
    poll_all_proxies: bool | None = None
    auto_fallback: bool | None = None
    width: StrictInt | None = None
    height: StrictInt | None = None
    num_frames: StrictInt | None = None
    h3_precision: str | None = None
    steps: StrictInt | None = None
    cfg: StrictFloat | None = None
    offload_mode: Literal["auto", "component", "group", "none"] | None = None
    auto_offload: bool | None = None
    loras: list[LoraInput | str] | None = None


class VideoStitchConfig(StrictRequest):
    clips_from: list[str] | str | None = None
    clip_round_ids: list[str] | None = None
    transition: str | None = None
    fade_s: StrictFloat | None = None
    target_width: StrictInt | None = None
    target_height: StrictInt | None = None
    fps: StrictInt | None = None


class _StepBase(StrictRequest):
    id: str | None = None
    name: str | None = None
    enabled: bool = True
    pause_after: bool = False
    position: StepPositionInput | None = None


class AssetInputStep(_StepBase):
    type: Literal["asset_input"]
    config: AssetInputConfig = Field(default_factory=AssetInputConfig)


class LlmScriptStep(_StepBase):
    type: Literal["llm_script"]
    config: LlmScriptConfig = Field(default_factory=LlmScriptConfig)


class WebAssetFetchStep(_StepBase):
    type: Literal["web_asset_fetch"]
    config: WebAssetFetchConfig = Field(default_factory=WebAssetFetchConfig)


class ImageGenerationStep(_StepBase):
    type: Literal["image_gen"]
    config: ImageGenConfig = Field(default_factory=ImageGenConfig)


class H3PromptStep(_StepBase):
    type: Literal["h3_prompt"]
    config: H3PromptConfig = Field(default_factory=H3PromptConfig)


class VideoGenerationStep(_StepBase):
    type: Literal["video_gen"]
    config: VideoGenConfig = Field(default_factory=VideoGenConfig)


class VideoStitchStep(_StepBase):
    type: Literal["video_stitch"]
    config: VideoStitchConfig = Field(default_factory=VideoStitchConfig)


WorkflowStepInput = Annotated[
    AssetInputStep
    | LlmScriptStep
    | WebAssetFetchStep
    | ImageGenerationStep
    | H3PromptStep
    | VideoGenerationStep
    | VideoStitchStep,
    Field(discriminator="type"),
]

WorkflowVariableValue = str | StrictInt | StrictFloat | bool


class WorkflowTemplateInput(StrictRequest):
    id: str | None = None
    graph_version: StrictInt | None = None
    builtin: bool | None = None
    name: str
    description: str = ""
    default_topic: str = ""
    steps: list[WorkflowStepInput]
    variables: dict[str, WorkflowVariableValue] | None = None
    updated_at: StrictInt | None = None


class WorkflowDraftInput(StrictRequest):
    id: str | None = None
    graph_version: StrictInt | None = None
    builtin: bool | None = None
    name: str | None = None
    description: str | None = None
    default_topic: str | None = None
    steps: list[WorkflowStepInput]
    variables: dict[str, WorkflowVariableValue] | None = None
    updated_at: StrictInt | None = None


class CreateRunInput(StrictRequest):
    request_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    draft_id: str | None = Field(default=None, pattern=r"^(?:wr_)?[a-f0-9]{32}$")
    workflow_id: str | None = None
    workflow: WorkflowDraftInput | None = None
    topic: str | None = None


class UpdateRunInput(StrictRequest):
    topic: str | None = None
    workflow: WorkflowDraftInput | None = None
    if_revision: str | None = None


class StartRunInput(StrictRequest):
    from_step_id: str | None = None
    single_step: bool = False
    draft_only: bool = False
    if_revision: str | None = None
    clear_checkpoint: bool = False


class RetryStepInput(StrictRequest):
    single_step: bool = False
    if_revision: str | None = None
    clear_checkpoint: bool = False


class OutputPatchInput(StrictRequest):
    output: dict[str, Any] = Field(min_length=1)
    if_revision: str | None = None
    if_output_version: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class ShotEditsInput(StrictRequest):
    shot_edits: list[ShotEdit] = Field(min_length=1, max_length=32)


StepOutputInput = OutputPatchInput | ShotEditsInput
