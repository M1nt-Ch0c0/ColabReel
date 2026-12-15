"""Host-side Colab client and standalone code uploaded to the GPU."""
from __future__ import annotations

from pathlib import Path

WORKER_SCRIPT = Path(__file__).with_name("worker.py")

COMMON_WORKER_MODULES: tuple[str, ...] = (
    "model_registry",
    "worker_cache",
    "worker_loras",
    "worker_media",
    "worker_comfy",
)
DIFFUSERS_COMMON_MODULES: tuple[str, ...] = ("memory_planner", "h3_telemetry")
VIDEO_WORKER_MODULES: tuple[str, ...] = ("h3_execution", "h3_runner")
IMAGE_WORKER_MODULES: tuple[str, ...] = ("image_offload", "qwen_image")
COMFY_WORKER_MODULES: tuple[str, ...] = ("worker_comfy",)


def worker_module_names_for(mode: str | None = None, engine: str = "diffusers") -> tuple[str, ...]:
    names: list[str] = list(COMMON_WORKER_MODULES)
    if engine == "comfyui":
        names.extend(COMFY_WORKER_MODULES)
        if mode is None:
            names.extend(DIFFUSERS_COMMON_MODULES)
            names.extend(VIDEO_WORKER_MODULES)
            names.extend(IMAGE_WORKER_MODULES)
    else:
        names.extend(DIFFUSERS_COMMON_MODULES)
        if mode in (None, "video"):
            names.extend(VIDEO_WORKER_MODULES)
        if mode in (None, "image"):
            names.extend(IMAGE_WORKER_MODULES)
        if mode is None:
            names.extend(COMFY_WORKER_MODULES)
    return tuple(dict.fromkeys(names))


def worker_modules_for(mode: str | None = None, engine: str = "diffusers") -> list[Path]:
    base = WORKER_SCRIPT.parent
    return [base / f"{name}.py" for name in worker_module_names_for(mode, engine)]
