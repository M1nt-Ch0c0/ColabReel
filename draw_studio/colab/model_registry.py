"""Dependency-free single source of truth for ColabReel model specifications.

Safe to import both as ``draw_studio.colab.model_registry`` on the host and as
a flat top-level ``model_registry`` module on remote Colab GPU kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


QWEN21_FAMILY = "Qwen-Image 2.1"
QWEN_FAMILY = "Qwen-Image"
FLUX1_FAMILY = "FLUX.1"
FLUX2_FAMILY = "FLUX.2"
H3_FAMILY = "MiniMax-H3"
SDXL_FAMILY = "SDXL"
SD1_FAMILY = "SD 1.x"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    label: str
    hint: str
    repo: str
    family: str
    mode: str
    aliases: tuple[str, ...] = ()
    transformer_class: str = ""
    query_width: int | None = None
    attention_width: int | None = None
    ffn_width: int | None = None
    fused_qkv_width: int | None = None
    gate_output_width: int | None = None
    supported_workflows: tuple[str, ...] = ()
    component_roles: tuple[str, ...] = ()
    gguf_default_repo: str = ""
    gguf_default_file: str = ""
    expose_repo: bool = False
    loader_capabilities: tuple[str, ...] = ()

    def to_catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": self.id, "label": self.label, "hint": self.hint}
        if self.expose_repo:
            entry["repo"] = self.repo
        if "gguf" in self.loader_capabilities:
            entry["supports_gguf"] = True
        return entry


BUILTIN_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen-2.1-bf16",
        label="Qwen-Image-2.1 · BF16",
        hint="保留 BF16 精度，Auto Offload V2 按画幅和参考图规划显存",
        repo="Qwen/Qwen-Image-2.1",
        family=QWEN21_FAMILY,
        mode="image",
        aliases=("qwen-2.1-bf16", "qwen/qwen-image-2.1", "Qwen/Qwen-Image-2.1"),
        transformer_class="QwenImage21Transformer2DModel",
        query_width=4096,
        gate_output_width=12288,
        component_roles=("transformer", "text_encoder", "vae"),
        loader_capabilities=("diffusers", "image_offload_v2"),
    ),
    ModelSpec(
        id="qwen-2.1-q5",
        label="Qwen-Image-2.1 · Q5 GGUF",
        hint="Auto Offload V2 使用所选 GGUF 去噪器，支持自定义权重",
        repo="Qwen/Qwen-Image-2.1",
        family=QWEN21_FAMILY,
        mode="image",
        aliases=("qwen-2.1-q5",),
        transformer_class="QwenImage21Transformer2DModel",
        query_width=4096,
        gate_output_width=12288,
        component_roles=("transformer", "text_encoder", "vae"),
        gguf_default_repo="unsloth/Qwen-Image-2.1-GGUF",
        gguf_default_file="qwen-image-2.1-Q5_K_M.gguf",
        loader_capabilities=("diffusers", "gguf", "image_offload_v2"),
    ),
    ModelSpec(
        id="flux2-dev",
        label="FLUX.2 [dev] · 32B",
        hint="Auto Offload V2 按画幅、参考图和当前可用显存规划卸载",
        repo="black-forest-labs/FLUX.2-dev",
        family=FLUX2_FAMILY,
        mode="image",
        aliases=("flux2-dev", "black-forest-labs/flux.2-dev", "black-forest-labs/FLUX.2-dev"),
        transformer_class="Flux2Transformer2DModel",
        query_width=6144,
        component_roles=("transformer", "text_encoder", "vae"),
        loader_capabilities=("diffusers", "image_offload_v2"),
    ),
    ModelSpec(
        id="minimax-h3",
        label="MiniMax-H3",
        hint="默认视频+音频生成模型，支持 t2va / fl2va / ref2va",
        repo="MiniMaxAI/MiniMax-H3",
        family=H3_FAMILY,
        mode="video",
        aliases=("minimax-h3", "MiniMax-H3", "minimaxai/minimax-h3", "MiniMaxAI/MiniMax-H3"),
        transformer_class="MiniMaxH3Transformer3DModel",
        query_width=5376,
        attention_width=7168,
        ffn_width=14336,
        fused_qkv_width=21504,
        supported_workflows=("t2va", "fl2va", "ref2va"),
        component_roles=("transformer", "transformer_ref", "text_encoder", "vae", "audio_vae"),
        expose_repo=True,
        loader_capabilities=("diffusers", "modular", "h3_v2"),
    ),
)

MODEL_SPECS_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in BUILTIN_MODEL_SPECS}
IMAGE_MODEL_SPECS: tuple[ModelSpec, ...] = tuple(spec for spec in BUILTIN_MODEL_SPECS if spec.mode == "image")
VIDEO_MODEL_SPECS: tuple[ModelSpec, ...] = tuple(spec for spec in BUILTIN_MODEL_SPECS if spec.mode == "video")

DEFAULT_IMAGE_MODEL_ID = "qwen-2.1-bf16"
DEFAULT_VIDEO_MODEL_ID = "minimax-h3"
DEFAULT_VIDEO_REPO = MODEL_SPECS_BY_ID[DEFAULT_VIDEO_MODEL_ID].repo

# Lowercase repo -> (family, attn.to_q input width or None) shared by compatibility & estimation.
KNOWN_REPO_ARCHITECTURES: dict[str, tuple[str, int | None]] = {
    "qwen/qwen-image-2.1": (QWEN21_FAMILY, 4096),
    "qwen/qwen-image": (QWEN_FAMILY, 3072),
    "qwen/qwen-image-edit": (QWEN_FAMILY, 3072),
    "black-forest-labs/flux.1-dev": (FLUX1_FAMILY, 3072),
    "black-forest-labs/flux.1-schnell": (FLUX1_FAMILY, 3072),
    "black-forest-labs/flux.2-dev": (FLUX2_FAMILY, 6144),
    "black-forest-labs/flux.2-klein-4b": (FLUX2_FAMILY, 3072),
    "minimaxai/minimax-h3": (H3_FAMILY, 5376),
    "stabilityai/stable-diffusion-xl-base-1.0": (SDXL_FAMILY, None),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": (SD1_FAMILY, None),
    "runwayml/stable-diffusion-v1-5": (SD1_FAMILY, None),
}

TRANSFORMER_CLASS_FAMILIES: dict[str, str] = {
    "QwenImage21Transformer2DModel": QWEN21_FAMILY,
    "QwenImageTransformer2DModel": QWEN_FAMILY,
    "FluxTransformer2DModel": FLUX1_FAMILY,
    "Flux2Transformer2DModel": FLUX2_FAMILY,
    "MiniMaxH3Transformer3DModel": H3_FAMILY,
}

_ALIAS_INDEX: dict[tuple[str | None, str], ModelSpec] = {}
for _spec in BUILTIN_MODEL_SPECS:
    for _alias in (_spec.id, _spec.repo, *_spec.aliases):
        _low = _alias.lower()
        _ALIAS_INDEX.setdefault((_spec.mode, _low), _spec)
        _ALIAS_INDEX.setdefault((None, _low), _spec)


def resolve_model_spec(raw: str | None, *, mode: str | None = None) -> ModelSpec | None:
    clean = str(raw or "").strip().strip("/")
    if not clean:
        return None
    return _ALIAS_INDEX.get((mode, clean.lower()))


def model_engine(raw: str | None, *, mode: str = "image") -> str | None:
    """Derive the canonical inference engine ('diffusers' or 'comfyui') from model_registry SSOT."""
    clean = str(raw or "").strip()
    if not clean:
        return None
    if mode == "image" and clean.lower().startswith("comfyui:"):
        return "comfyui"
    spec = resolve_model_spec(clean, mode=mode)
    if spec is not None:
        if "comfyui" in spec.loader_capabilities:
            return "comfyui"
        if "diffusers" in spec.loader_capabilities:
            return "diffusers"
    return None


def canonical_video_model_id(raw: str | None) -> str:
    clean = str(raw or "").strip().strip("/")
    if not clean:
        return DEFAULT_VIDEO_MODEL_ID
    spec = resolve_model_spec(clean, mode="video")
    return spec.id if spec is not None else clean


def resolve_video_repo(raw: str | None) -> str:
    clean = str(raw or "").strip().strip("/")
    if not clean:
        return DEFAULT_VIDEO_REPO
    spec = resolve_model_spec(clean, mode="video")
    return spec.repo if spec is not None else clean


def catalog_entries(mode: str) -> list[dict[str, Any]]:
    specs = IMAGE_MODEL_SPECS if mode == "image" else VIDEO_MODEL_SPECS
    return [spec.to_catalog_entry() for spec in specs]
