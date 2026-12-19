"""Host-side Colab client and standalone code uploaded to the GPU."""
from __future__ import annotations

from pathlib import Path

from . import model_registry

WORKER_SCRIPT = Path(__file__).with_name("worker.py")

COMMON_WORKER_MODULES: tuple[str, ...] = (
    "model_registry",
    "worker_cache",
    "worker_weights",
    "worker_events",
    "worker_loras",
    "worker_media",
    "worker_comfy",
)
# Independent kernel operators are never added to the per-job upload.
STANDALONE_REMOTE_SCRIPTS: tuple[Path, ...] = ()


def worker_module_names_for(
    mode: str | None = None, engine: str = "diffusers", *, model: str | None = None,
) -> tuple[str, ...]:
    if mode is None:
        profiles = [spec.profile for spec in model_registry.BUILTIN_MODEL_SPECS] + [model_registry.COMFY_IMAGE]
    else:
        profiles = [model_registry.runtime_profile(mode, model, engine=engine)]
    names = list(COMMON_WORKER_MODULES)
    for profile in profiles:
        names.extend((*profile.modules, profile.runner))
    return tuple(dict.fromkeys(names))


def worker_modules_for(
    mode: str | None = None, engine: str = "diffusers", *, model: str | None = None,
) -> list[Path]:
    base = WORKER_SCRIPT.parent
    return [base / f"{name}.py" for name in worker_module_names_for(mode, engine, model=model)]
