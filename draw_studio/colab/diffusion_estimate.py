"""Auto Offload V2 static estimates for Diffusers. No model downloads or GPU session."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import image_offload as image
from .memory_planner import GIB, H3Shape, h3_activation
from .model_registry import DEFAULT_IMAGE_MODEL_ID, DEFAULT_VIDEO_MODEL_ID, MODEL_SPECS_BY_ID, resolve_model_spec


_WORKFLOW_ALIASES: dict[str, Literal["t2va", "fl2va", "ref2va"]] = {
    "t2va": "t2va",
    "fl2va": "fl2va",
    "ref2va": "ref2va",
    "t2v": "t2va",
    "i2v": "fl2va",
    "flf2v": "fl2va",
}


def canonical_video_workflow(workflow: str | None) -> Literal["t2va", "fl2va", "ref2va"]:
    if not workflow:
        return "t2va"
    return _WORKFLOW_ALIASES.get(workflow, "t2va")


class EstimateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    model: str = Field(min_length=1, max_length=160)
    mode: Literal["image", "video"]
    width: int = Field(ge=32, le=8192)
    height: int = Field(ge=32, le=8192)
    frames: int | None = Field(default=None, ge=1, le=4096)
    guidance: bool = True
    available_gib: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    gguf_repo: str = Field(default="", max_length=160)
    gguf_file: str = Field(default="", max_length=200)
    workflow: Literal["t2va", "fl2va", "ref2va", "t2v", "i2v", "flf2v"] | None = None

    @model_validator(mode="after")
    def require_frames(self):
        if self.mode == "video" and self.frames is None:
            raise ValueError("视频显存预估需要提供帧数")
        return self


class DiffusionEstimate(BaseModel):
    repo: str
    revision: str
    pipeline: str
    components_gib: dict[str, float]
    weights_gib: float | None
    resident_gib: float | None
    component_gib: float | None
    scope: Literal["weights_only", "image_stages", "video_denoise"] = "weights_only"
    resident_headroom_gib: float | None = None
    component_headroom_gib: float | None = None
    notes: list[str]


@dataclass(frozen=True)
class Metadata:
    revision: str
    pipeline: str
    roles: dict[str, str]
    configs: dict[str, dict]
    sizes: dict[str, int]
    notes: tuple[str, ...]


def _positive(n):
    return n if type(n) is int and 0 < n <= 1_000_000 else 0


def _component(name, role, size, config):
    text = config.get("text_config")
    cfg = text if isinstance(text, dict) else config
    hidden = (_positive(cfg.get("hidden_size")) or _positive(cfg.get("d_model"))
              or _positive(cfg.get("num_attention_heads")) * _positive(cfg.get("attention_head_dim")))
    layers = _positive(cfg.get("num_hidden_layers")) or _positive(cfg.get("num_layers"))
    return image.Component(name, size, role, "", size, hidden, layers)


def _is_minimax_h3(repo, meta, components):
    h3_spec = MODEL_SPECS_BY_ID[DEFAULT_VIDEO_MODEL_ID]
    if meta.pipeline == "MiniMaxH3ModularPipeline":
        return True
    if any(
        meta.configs.get(name, {}).get("_class_name") == h3_spec.transformer_class
        for name, c in components.items()
        if c.role == "denoise"
    ):
        return True
    spec = resolve_model_spec(repo, mode="video")
    return spec is not None and spec.id == h3_spec.id


def _video_workspace(params, repo, meta, components):
    """A dense, memory-efficient-attention scenario for the denoising phase only."""
    if not params.frames:
        return None
    if _is_minimax_h3(repo, meta, components):
        width = max(32, ((params.width + 31) // 32) * 32)
        height = max(32, ((params.height + 31) // 32) * 32)
        canonical_wf = canonical_video_workflow(params.workflow)
        workflow = "ref2va" if (canonical_wf == "ref2va" or "transformer_ref" in components) else canonical_wf
        shape = H3Shape(width, height, params.frames, steps=30, workflow=workflow)
        feats = shape.features()
        _, den_act = h3_activation(feats["enc"], feats["den"], chunk=0, capture=True)
        return {name: den_act for name, c in components.items() if c.role == "denoise"}

    vae = meta.configs.get("vae", {})
    spatial = _positive(vae.get("spatial_compression_ratio")) or _positive(vae.get("scale_factor_spatial"))
    temporal = _positive(vae.get("temporal_compression_ratio")) or _positive(vae.get("scale_factor_temporal"))
    if vae.get("_class_name") == "AutoencoderKLWan":
        downs = vae.get("temperal_downsample", vae.get("temporal_downsample"))
        if isinstance(downs, list) and 0 < len(downs) <= 8 and all(type(x) is bool for x in downs):
            spatial = spatial or 2**len(downs)
            temporal = temporal or 2**sum(downs)
    if vae.get("_class_name") == "AutoencoderKLLTXVideo":
        downs = vae.get("spatio_temporal_scaling")
        if isinstance(downs, list) and 0 < len(downs) <= 8 and all(type(x) is bool for x in downs):
            raw_pt = vae.get("patch_size_t")
            patch_t = 1 if raw_pt is None else _positive(raw_pt)
            spatial = spatial or _positive(vae.get("patch_size")) * 2**sum(downs)
            temporal = temporal or patch_t * 2**sum(downs)
    if not spatial or not temporal or any(
            "2D" in str(meta.configs.get(n, {}).get("_class_name")) for n, role in meta.roles.items() if role == "denoise"):
        return None
    stages = {}
    for name, c in components.items():
        if c.role != "denoise":
            continue
        cfg = meta.configs.get(name, {})
        patch = cfg.get("patch_size")
        if _positive(patch):
            raw_pt = cfg.get("patch_size_t")
            patch = [1 if raw_pt is None else raw_pt, patch, patch]
        if not (c.hidden and isinstance(patch, list) and len(patch) == 3 and all(map(_positive, patch))):
            return None
        t, h, w = patch
        rows = (math.ceil((math.ceil((params.frames - 1) / temporal) + 1) / t)
                * math.ceil(params.height / (spatial * h)) * math.ceil(params.width / (spatial * w)))
        stages[name] = 2 + (rows + 256) * c.hidden * 2 * 16 * (1 + params.guidance) / GIB
    return stages


def estimate_from_metadata(params: EstimateInput, repo: str, meta: Metadata) -> DiffusionEstimate:
    """Compare full and one-component residency. Leave gaps unknown if inputs are incomplete."""
    sizes = {name: size / GIB for name, size in meta.sizes.items()}
    result = DiffusionEstimate(repo=repo, revision=meta.revision, pipeline=meta.pipeline,
                               components_gib=sizes, weights_gib=None, resident_gib=None,
                               component_gib=None, notes=list(meta.notes))
    if not sizes or sizes.keys() != meta.roles.keys() or "denoise" not in meta.roles.values():
        result.notes.append("只列已知组件，未将缺失项按零计算。")
        return result
    total = sum(sizes.values())
    result.weights_gib = total
    comps = {n: _component(n, role, sizes[n], meta.configs.get(n, {})) for n, role in meta.roles.items()}
    vae = meta.configs.get("vae", {})
    if params.mode == "video":
        work = _video_workspace(params, repo, meta, comps)
        if not work:
            result.notes.append("无法确认视频压缩比例、分块或隐藏维度，仅列权重。")
            return result
        result.notes.append("只估去噪阶段，假设使用节省显存的注意力算子，未计视频解码和音频。")
    else:
        scale = _positive(vae.get("spatial_compression_ratio")) or _positive(vae.get("scale_factor_spatial"))
        blocks = vae.get("block_out_channels")
        if not scale and isinstance(blocks, list) and 1 <= len(blocks) <= 10:
            scale = 2 ** (len(blocks) - 1)
        if not scale or any("3D" in str(meta.configs.get(n, {}).get("_class_name"))
                            for n, c in comps.items() if c.role == "denoise"):
            result.notes.append("无法确认图像管线的空间压缩比例或模型类型，仅列权重。")
            return result
        if any(not meta.configs.get(n) for n, c in comps.items() if c.role in ("encode", "denoise")):
            result.notes.append("部分组件配置不可读，仅列权重。")
            return result
        adapter = image.DEFAULT_ADAPTER
        qwen_roles = frozenset(MODEL_SPECS_BY_ID[DEFAULT_IMAGE_MODEL_ID].component_roles)
        if meta.pipeline == "QwenImage21Pipeline" and qwen_roles <= comps.keys():
            adapter = image.qwen_image
        profile = image.Profile(comps, (), frozenset(), scale, adapter, (), False)
        shape = image.ImageShape(params.width, params.height, (), 256, 1, params.guidance)
        work = {s.component: s.activation for s in adapter.stages(shape, profile, "kv-1")}
    result.scope = "video_denoise" if params.mode == "video" else "image_stages"
    result.resident_gib = total + max(work.values())
    result.component_gib = max(sizes[n] + v for n, v in work.items())
    if params.available_gib is not None:
        result.resident_headroom_gib = params.available_gib - result.resident_gib
        result.component_headroom_gib = params.available_gib - result.component_gib
    return result
