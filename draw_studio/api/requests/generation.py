"""Pydantic v2 request models for Studio generation, presets, LoRAs, and Colab routes."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from . import StrictFloat, StrictInt, StrictRequest


class ModelLinkObjectInput(StrictRequest):
    raw: str | None = None
    source: str | None = None
    repo_id: str | None = None
    filename: str | None = None
    revision: str | None = None
    url: str | None = None
    basename: str | None = None
    ext: str | None = None
    format: str | None = None


ModelLinkValue = str | ModelLinkObjectInput | None


class LoraInput(StrictRequest):
    repo_id: str = ""
    weight_name: str = ""
    revision: str | None = None
    scale: StrictFloat | None = None
    url: str | None = None


class ComfyConfigInput(StrictRequest):
    template: str | None = None
    clip_type: str | None = None
    diffusion: ModelLinkValue = None
    text_encoder: ModelLinkValue = None
    vae: ModelLinkValue = None
    sampler: str | None = None
    scheduler: str | None = None
    denoise: StrictFloat | None = None


class EditMaskStrokeInput(StrictRequest):
    size: StrictFloat = Field(gt=0, le=1)
    points: list[tuple[StrictFloat, StrictFloat]] = Field(min_length=1, max_length=12000)


class EditMaskInput(StrictRequest):
    source_id: str
    strokes: list[EditMaskStrokeInput] = Field(min_length=1, max_length=256)


class GrabInput(StrictRequest):
    gpu: str | None = None
    gpu_pool: list[str] | None = None
    poll_rounds: StrictInt | None = None
    poll_all_proxies: bool | None = None


class GenerationParameters(StrictRequest):
    mode: Literal["image", "video"] = "image"
    prompt: str = ""
    negative: str = ""
    idea: str = ""
    model: str | None = None
    width: StrictInt | None = None
    height: StrictInt | None = None
    steps: StrictInt | None = None
    cfg: StrictFloat | None = None
    seed: StrictInt | None = None
    count: StrictInt | None = None
    engine: Literal["diffusers", "comfyui"] | None = None
    comfy: ComfyConfigInput | None = None
    comfy_template: str | None = None
    clip_type: str | None = None
    diffusion: ModelLinkValue = None
    text_encoder: ModelLinkValue = None
    vae: ModelLinkValue = None
    sampler: str | None = None
    scheduler: str | None = None
    denoise: StrictFloat | None = None
    loras: list[LoraInput | str] | None = None
    custom_transformer_repo: str | None = None
    custom_transformer_file: str | None = None
    workflow: Literal["t2va", "fl2va", "ref2va"] | None = None
    num_frames: StrictInt | None = None
    h3_precision: str | None = None
    offload_mode: Literal["auto", "component", "group", "none"] | None = None
    auto_offload: bool | None = None
    has_image: bool | None = None
    has_last_image: bool | None = None
    chain: bool | None = None
    reference_round_ids: list[str] | None = None
    last_frame_round_id: str | None = None
    edit_mask: EditMaskInput | None = None
    video_task: Literal["edit", "continue", "motion"] | None = None
    video_reference_id: str | None = None
    video_round_id: str | None = None


class ComputeSelection(StrictRequest):
    gpu: str | None = None
    gpu_pool: list[str] | None = None
    runtime_endpoint: str | None = None
    held_only: bool | None = None
    wait_for_gpu: bool | None = None
    grab: GrabInput | None = None
    poll_rounds: StrictInt | None = None
    poll_all_proxies: bool | None = None
    auto_fallback: bool | None = None
    idle_minutes: StrictInt | None = None
    workflow_run_id: str | None = None
    workflow_step_id: str | None = None


class GenerateInput(GenerationParameters, ComputeSelection):
    pass


class StudioPresetInput(StrictRequest):
    id: str | None = None
    builtin: bool | None = None
    name: str
    mode: Literal["image", "video"] = "image"
    gpu: str | None = None
    width: StrictInt | None = None
    height: StrictInt | None = None
    steps: StrictInt | None = None
    cfg: StrictFloat | None = None
    negative: str | None = None
    hint: str | None = None
    loras: list[LoraInput | str] | None = None
    engine: Literal["diffusers", "comfyui"] | None = None
    model: str | None = None
    comfy: ComfyConfigInput | None = None
    comfy_template: str | None = None
    clip_type: str | None = None
    diffusion: ModelLinkValue = None
    text_encoder: ModelLinkValue = None
    vae: ModelLinkValue = None
    sampler: str | None = None
    scheduler: str | None = None
    denoise: StrictFloat | None = None
    workflow: Literal["t2va", "fl2va", "ref2va"] | None = None
    video_task: Literal["edit", "continue", "motion"] | None = None
    num_frames: StrictInt | None = None
    offload_mode: Literal["auto", "component", "group", "none"] | None = None
    h3_precision: str | None = None
    auto_offload: bool | None = None
    updated_at: StrictInt | None = None


class RecentModelInput(StrictRequest):
    model: str


class RemoveRecentModelInput(StrictRequest):
    model: str | None = None


class StudioSettingsInput(StrictRequest):
    idle_minutes: StrictInt | None = None


class StopInput(StrictRequest):
    clear_queue: bool = False


class ReleaseInput(StrictRequest):
    endpoint: str | None = None


class ParseModelLinkInput(StrictRequest):
    url: ModelLinkValue = None
    raw: str | None = None
    repo_id: str | None = None
    filename: str | None = None
    revision: str | None = None
    label: str | None = None


class ComfyPresetInput(StrictRequest):
    id: str | None = None
    builtin: bool | None = None
    name: str
    template: str | None = None
    comfy_template: str | None = None
    clip_type: str | None = None
    diffusion: ModelLinkValue = None
    text_encoder: ModelLinkValue = None
    vae: ModelLinkValue = None
    comfy: ComfyConfigInput | None = None
    sampler: str | None = None
    scheduler: str | None = None
    denoise: StrictFloat | None = None
    steps: StrictInt | None = None
    cfg: StrictFloat | None = None
    width: StrictInt | None = None
    height: StrictInt | None = None
    loras: list[LoraInput | str] | None = None
    updated_at: StrictInt | None = None


class LoraCheckInput(StrictRequest):
    mode: Literal["image", "video"] = "image"
    engine: Literal["diffusers", "comfyui"] | None = None
    model: str | None = None
    comfy: ComfyConfigInput | None = None
    loras: list[LoraInput | str] = Field(default_factory=list)


class LoraListInput(StrictRequest):
    repo_id: str
    revision: str | None = "main"


class OAuthCompleteInput(StrictRequest):
    code: str


class HfTokenInput(StrictRequest):
    token: str = ""
