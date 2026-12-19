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
class VideoTiming:
    """The model's accepted window, its actual samples and the display timebase."""
    fps: int
    step: int
    offset: int
    minimum: int
    maximum: int
    default: int
    presets: tuple[int, ...] = ()

    def __post_init__(self):
        if self.fps <= 0 or self.step <= 0 or not 0 <= self.offset < self.step or self.minimum <= 0:
            raise ValueError("invalid frame timing")
        if not self.accepts(self.default) or not all(self.accepts(n) for n in self.presets):
            raise ValueError("default and presets must be valid model frame counts")

    @property
    def formula(self) -> str:
        return f"{self.step}*n + {self.offset}"

    def round_up(self, frames: int) -> int:
        return frames + (self.offset - frames) % self.step

    @property
    def first(self) -> int:
        return self.round_up(self.minimum)

    @property
    def last(self) -> int:
        return self.maximum - (self.maximum - self.offset) % self.step

    def accepts(self, frames: object) -> bool:
        return type(frames) is int and self.minimum <= frames <= self.maximum and self.round_up(frames) == frames

    def align(self, frames: int) -> int:
        return min(self.last, self.round_up(max(self.minimum, int(frames))))

    def bracket(self, frames: int) -> tuple[int, int]:
        high = self.align(frames)
        return (high if high <= frames else max(self.first, high - self.step), high)

    def duration(self, frames: int) -> float:
        return self.align(frames) / self.fps

    def alignment(self) -> dict[str, Any]:
        return {"fps": self.fps, "step": self.step, "offset": self.offset,
                "min": self.first, "max": self.last, "valid_values": list(range(self.first, self.last + 1, self.step))}

    def catalog_presets(self) -> list[dict[str, Any]]:
        return [{"frames": n, "label": f"{round(n / self.fps)} 秒", "duration_s": round(n / self.fps, 2)}
                for n in self.presets]


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    """Trusted adapter, its bundle and optional capabilities. Never supplied by job JSON."""
    mode: str
    engine: str
    runner: str
    modules: tuple[str, ...] = ()
    workflows: tuple[str, ...] = ()
    workflow_aliases: tuple[tuple[str, str], ...] = ()
    timing: VideoTiming | None = None
    precisions: tuple[str, ...] = ()
    planner: str = ""

    def workflow(self, raw: str | None, *, preferred: str = "") -> str:
        fallback = preferred if preferred in self.workflows else self.workflows[0]
        name = str(raw or fallback)
        canonical = dict(self.workflow_aliases).get(name, name)
        if canonical not in self.workflows:
            raise ValueError("所选视频模型不支持此工作流")
        return canonical

    def __post_init__(self):
        if self.mode == "video" and (not self.timing or not self.workflows):
            raise ValueError("a video model needs timing and at least one workflow")
        if self.mode not in {"image", "video"} or not self.runner.isidentifier():
            raise ValueError("invalid execution profile")


H3_TIMING = VideoTiming(fps=24, step=17, offset=5, minimum=120, maximum=345, default=124,
                        presets=(124, 175, 243, 345))
H3_VIDEO = RuntimeProfile(
    mode="video", engine="diffusers", runner="h3_runner", planner="h3_v2",
    modules=("memory_planner", "h3_telemetry", "h3_execution", "h3_loras", "h3_inference"),
    workflows=("t2va", "fl2va", "ref2va"), workflow_aliases=(("i2va", "fl2va"),), timing=H3_TIMING,
    precisions=("bf16", "int8_encoder", "int8_denoiser", "int8_both", "auto_int8"),
)
DIFFUSERS_IMAGE = RuntimeProfile(
    mode="image", engine="diffusers", runner="worker_image", planner="image_offload_v2",
    modules=("memory_planner", "h3_telemetry", "image_offload", "qwen_image"),
)
COMFY_IMAGE = RuntimeProfile(mode="image", engine="comfyui", runner="worker_comfy")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    label: str
    hint: str
    repo: str
    family: str
    profile: RuntimeProfile
    pipeline_class: str = "DiffusionPipeline"
    aliases: tuple[str, ...] = ()
    transformer_class: str = ""
    query_width: int | None = None
    attention_width: int | None = None
    ffn_width: int | None = None
    fused_qkv_width: int | None = None
    gate_output_width: int | None = None
    component_roles: tuple[str, ...] = ()
    gguf_default_repo: str = ""
    gguf_default_file: str = ""
    expose_repo: bool = False
    loader_capabilities: tuple[str, ...] = ()

    @property
    def mode(self) -> str:
        return self.profile.mode

    @property
    def supported_workflows(self) -> tuple[str, ...]:
        return self.profile.workflows

    def required_width(self, name: str) -> int:
        value = getattr(self, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"missing {name} for {self.id}")
        return value

    def to_catalog_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": self.id, "label": self.label, "hint": self.hint}
        if self.expose_repo:
            entry["repo"] = self.repo
        if "gguf" in self.loader_capabilities:
            entry["supports_gguf"] = True
        if timing := self.profile.timing:
            entry.update(frame_alignment=timing.alignment(), frame_presets=timing.catalog_presets(),
                         default_frames=timing.default, workflows=list(self.supported_workflows),
                         precisions=list(self.profile.precisions))
        return entry


BUILTIN_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen-2.1-bf16",
        label="Qwen-Image-2.1 · BF16",
        hint="保留 BF16 精度，Auto Offload V2 按画幅和参考图规划显存",
        repo="Qwen/Qwen-Image-2.1",
        family=QWEN21_FAMILY,
        profile=DIFFUSERS_IMAGE,
        aliases=("qwen-2.1-bf16", "qwen/qwen-image-2.1", "Qwen/Qwen-Image-2.1"),
        pipeline_class="QwenImage21Pipeline",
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
        profile=DIFFUSERS_IMAGE,
        aliases=("qwen-2.1-q5",),
        pipeline_class="QwenImage21Pipeline",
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
        profile=DIFFUSERS_IMAGE,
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
        profile=H3_VIDEO,
        aliases=("minimax-h3", "MiniMax-H3", "minimaxai/minimax-h3", "MiniMaxAI/MiniMax-H3"),
        transformer_class="MiniMaxH3Transformer3DModel",
        query_width=5376,
        attention_width=7168,
        ffn_width=14336,
        fused_qkv_width=21504,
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
    **{s.repo.lower(): (s.family, s.query_width) for s in BUILTIN_MODEL_SPECS},
    "qwen/qwen-image": (QWEN_FAMILY, 3072),
    "qwen/qwen-image-edit": (QWEN_FAMILY, 3072),
    "black-forest-labs/flux.1-dev": (FLUX1_FAMILY, 3072),
    "black-forest-labs/flux.1-schnell": (FLUX1_FAMILY, 3072),
    "black-forest-labs/flux.2-klein-4b": (FLUX2_FAMILY, 3072),
    "stabilityai/stable-diffusion-xl-base-1.0": (SDXL_FAMILY, None),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": (SD1_FAMILY, None),
    "runwayml/stable-diffusion-v1-5": (SD1_FAMILY, None),
}

TRANSFORMER_CLASS_FAMILIES: dict[str, str] = {
    **{s.transformer_class: s.family for s in BUILTIN_MODEL_SPECS if s.transformer_class},
    "QwenImageTransformer2DModel": QWEN_FAMILY,
    "FluxTransformer2DModel": FLUX1_FAMILY,
}

def resolve_model_spec(raw: str | None, *, mode: str | None = None) -> ModelSpec | None:
    clean = str(raw or "").strip().strip("/").casefold()
    if clean:
        for spec in BUILTIN_MODEL_SPECS:
            if mode is None or spec.mode == mode:
                if any(alias.casefold() == clean for alias in (spec.id, spec.repo, *spec.aliases)):
                    return spec
    return None


def runtime_profile(mode: str, model: str | None = None, *, engine: str = "diffusers") -> RuntimeProfile:
    if mode == "image" and engine == "comfyui":
        return COMFY_IMAGE
    spec = resolve_model_spec(model)
    if spec is not None:
        profile = spec.profile
    elif mode == "video":
        # Existing owner/repository jobs are custom checkpoints of the default
        # video architecture. This does not imply evidence of LoRA compatibility.
        profile = H3_VIDEO
    else:
        profile = DIFFUSERS_IMAGE
    if profile.mode != mode or profile.engine != engine:
        raise ValueError("所选模型不支持当前生成方式或引擎")
    return profile


def video_timings() -> dict[str, VideoTiming]:
    return {alias.casefold(): spec.profile.timing
            for spec in BUILTIN_MODEL_SPECS if spec.profile.timing is not None
            for alias in (spec.id, spec.repo, *spec.aliases)}


def video_timing(model: str | None = None) -> VideoTiming:
    timing = runtime_profile("video", model).timing
    assert timing is not None
    return timing


def model_engine(raw: str | None, *, mode: str = "image") -> str | None:
    """Derive the canonical inference engine ('diffusers' or 'comfyui') from model_registry SSOT."""
    clean = str(raw or "").strip()
    if not clean:
        return None
    if mode == "image" and clean.lower().startswith("comfyui:"):
        return "comfyui"
    spec = resolve_model_spec(clean, mode=mode)
    return spec.profile.engine if spec else None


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
    return [spec.to_catalog_entry() for spec in BUILTIN_MODEL_SPECS if spec.mode == mode]
