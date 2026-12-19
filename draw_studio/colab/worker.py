#!/usr/bin/env python3
"""Remote Colab worker façade executed inside a persistent Jupyter kernel.

Models stay cached in module-level ``_CACHE`` across consecutive generations on the same
Colab runtime so follow-up edits/renders skip re-downloading and re-loading weights.
Delegates cache lifecycle, LoRA transactions, ComfyUI execution, and media I/O to sibling
flat-importable ``worker_*.py`` modules via ``_worker_module(...)`` so both package
imports on the host and flat ``/content/*.py`` uploads on Colab work identically.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ENV_MARKER = Path("/content/.playground_env_v2")
COMFY_DIR = Path("/content/ComfyUI")
COMFY_ENV_MARKER = Path("/content/.comfy_env_v1")
COMFY_GGUF_MARKER = Path("/content/.comfy_gguf_v1")
COMFY_CACHE_DIR = Path("/content/comfy_cache")
COMFY_LOG_PATH = Path("/content/comfyui.log")
COMFY_PID_PATH = Path("/content/comfyui.pid")
COMFY_PORT = 8188
COMFY_BASE_URL = f"http://127.0.0.1:{COMFY_PORT}"
MODELS_DIR = Path("/content/models")
LORAS_DIR = Path("/content/loras")
REF_CACHE_DIR = Path("/content/ref_cache")
JOB_STATUS_PATH = Path("/content/.job_status.json")
IMAGE_PATH = Path("/content/generated.png")
STALE_OUTPUT_PATHS = (
    IMAGE_PATH,
    Path("/content/generated.mp4"),
    Path("/content/generated_thumb.jpg"),
)

if "_CACHE" not in globals():
    _CACHE: dict[str, Any] = {
        "key": None,
        "pipe": None,
        "manager": None,
        "plan": None,
        "loras": [],
        "comfy_sig": None,
    }
else:
    _CACHE.setdefault("comfy_sig", None)
if "_COMFY_PROC" not in globals():
    _COMFY_PROC: subprocess.Popen | None = None


def _worker_module(name: str):
    return importlib.import_module("." + name, __package__) if __package__ else importlib.import_module(name)


def _sh(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip()
        if text:
            print(text, flush=True)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Command failed ({code}): {' '.join(cmd)}")


def _apply_hf_env_policy() -> None:
    """Shared conservative HF/CUDA env policy for remote GPU workers (protects against Xet 429s)."""
    os.environ["PYTHONUNBUFFERED"] = "1"
    # High-performance Xet concurrency aggressively hammers HF CAS from shared Colab GCP IPs
    # and triggers 429 Too Many Requests on 30B+ models like MiniMax-H3.
    os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "8")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def ensure_env() -> None:
    _apply_hf_env_policy()
    if ENV_MARKER.exists():
        return
    print("正在初始化 Colab Python 依赖（首次约 1–2 分钟）…", flush=True)
    pkgs = [
        "huggingface_hub", "hf_xet", "accelerate", "safetensors", "sentencepiece",
        "protobuf", "gguf", "transformers", "peft", "imageio[ffmpeg]", "av", "scipy", "soundfile",
    ]
    _sh([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs])
    _sh([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/diffusers.git"])
    ENV_MARKER.write_text("ok\n", encoding="utf-8")
    print("Colab 依赖准备完成", flush=True)


# ── Thin façade delegates (preserve all late-bound monkeypatch surfaces) ──

def _clear_last_exception() -> None: _worker_module("worker_cache").clear_last_exception()
def _clear_cache() -> None: _worker_module("worker_cache").clear_cache(sys.modules[__name__])
def _release_transient_vram(pipe: Any = None, plan: dict[str, Any] | None = None) -> None: _worker_module("worker_cache").release_transient_vram(pipe, plan)
def _iter_pipeline_modules(pipe: Any) -> dict[str, Any]: return _worker_module("worker_cache").iter_pipeline_modules(pipe)
def _sys_ram_gb() -> tuple[float, float]: return _worker_module("worker_cache").sys_ram_gb()
def _gpu_vram_gb() -> tuple[float, float]: return _worker_module("worker_cache").gpu_vram_gb()
def _list_other_gpu_processes() -> list[tuple[int, str, str]]: return _worker_module("worker_cache").list_other_gpu_processes()

def _normalize_loras(raw_loras: list[dict] | None) -> list[dict]: return _worker_module("worker_loras").normalize_loras(raw_loras)
def _split_dim0(tensor: Any, chunks: int) -> list[Any]: return _worker_module("h3_loras").split_dim0(tensor, chunks)
def _cat_dim0(parts: list[Any]) -> Any: return _worker_module("h3_loras").cat_dim0(parts)
def _is_minimax_h3_comfy_lora(keys: Any) -> bool: return _worker_module("h3_loras").is_minimax_h3_comfy_lora(keys)
def _lora_targets(pipe: Any) -> list[Any]: return _worker_module("worker_loras").lora_targets(pipe)
def _apply_loras(pipe: Any, loras: list[dict], hf_token: str | None, *, safetensors_loader=None) -> None:
    _worker_module("worker_loras").apply_loras(
        sys.modules[__name__], pipe, loras, hf_token, safetensors_loader=safetensors_loader,
    )


def _convert_minimax_h3_comfy_lora(state_dict: dict[str, Any], valid_modules: set[str] | None = None) -> dict[str, Any]:
    return _worker_module("h3_loras").convert_minimax_h3_comfy_lora(state_dict, valid_modules=valid_modules, cat_fn=_cat_dim0)


def _valid_sha256_hex(value: Any) -> str: return _worker_module("worker_media").valid_sha256_hex(value)
def _cache_ref_blob(src: Path, expected_hash: str) -> Path: return _worker_module("worker_media").cache_ref_blob(sys.modules[__name__], src, expected_hash)
def _load_ref_paths(job: dict) -> list[Path]: return _worker_module("worker_media").load_ref_paths(sys.modules[__name__], job)
def _load_last_ref_path(job: dict) -> Path: return _worker_module("worker_media").load_last_ref_path(sys.modules[__name__], job)
def _save_thumb(img: Any) -> None: _worker_module("worker_media").save_thumb(sys.modules[__name__], img)
def _save_video_with_audio(frames: Any, audio: Any, sample_rate: int | None, out_path: Path, fps: int) -> None: _worker_module("worker_media").save_video_with_audio(sys.modules[__name__], frames, audio, sample_rate, out_path, fps=fps)
def _h3_video_reference(path: Path, continuation_frames: int, audio_rate: int): return _worker_module("worker_media").h3_video_reference(path, continuation_frames, audio_rate)
def _h3_reference_inputs(images: list, video: Path | None, inputs: set[str], continuation_frames: int = 0, audio_rate: int = 32000) -> dict: return _worker_module("worker_media").h3_reference_inputs(images, video, inputs, continuation_frames=continuation_frames, audio_rate=audio_rate)

def _comfy_http(path: str, data: dict | None = None, timeout: float = 20.0) -> Any: return _worker_module("worker_comfy").comfy_http(sys.modules[__name__], path, data=data, timeout=timeout)
def _comfy_is_up() -> bool: return _worker_module("worker_comfy").comfy_is_up(sys.modules[__name__])
def _pid_alive(pid: int) -> bool: return _worker_module("worker_comfy").pid_alive(pid)
def _pid_start_ticks(pid: int) -> int | None: return _worker_module("worker_comfy").pid_start_ticks(pid)
def _pid_cmdline(pid: int) -> str: return _worker_module("worker_comfy").pid_cmdline(pid)
def _is_comfy_cmdline(cmd: str) -> bool: return _worker_module("worker_comfy").is_comfy_cmdline(sys.modules[__name__], cmd)
def _pid_matches_comfy(pid: int, expected_start_ticks: int | None = None) -> bool: return _worker_module("worker_comfy").pid_matches_comfy(sys.modules[__name__], pid, expected_start_ticks)
def _read_comfy_pid_file() -> tuple[int, int | None] | None: return _worker_module("worker_comfy").read_comfy_pid_file(sys.modules[__name__])
def _find_comfy_pids() -> list[int]: return _worker_module("worker_comfy").find_comfy_pids(sys.modules[__name__])
def _signal_pid_or_group(pid: int, sig: int) -> None: _worker_module("worker_comfy").signal_pid_or_group(pid, sig)
def _stop_comfy_server(reason: str = "", wait_s: float = 8.0) -> bool: return _worker_module("worker_comfy").stop_comfy_server(sys.modules[__name__], reason=reason, wait_s=wait_s)
def _comfy_free_vram() -> None: _stop_comfy_server(reason="切换到 Diffusers")
def ensure_comfy_env(*, require_gguf: bool = False) -> None: _worker_module("worker_comfy").ensure_comfy_env(sys.modules[__name__], require_gguf=require_gguf)
def _ensure_comfy_server(vram_gb: float) -> None: _worker_module("worker_comfy").ensure_comfy_server(sys.modules[__name__], vram_gb)
def _comfy_asset_name(spec: dict) -> str: return _worker_module("worker_comfy").comfy_asset_name(spec)
def _download_comfy_asset(spec: dict, subdir: str, label: str, hf_token: str | None) -> str: return _worker_module("worker_comfy").download_comfy_asset(sys.modules[__name__], spec, subdir, label, hf_token)
def _run_comfy_image_job(job: dict, hf_token: str | None, vram_gb: float) -> None: _worker_module("worker_comfy").run_comfy_image_job(sys.modules[__name__], job, hf_token, vram_gb)


def _build_comfy_prompt(job: dict, files: dict[str, Any], has_ref: bool, ref_image_name: str = "colab_ref.png", ref_image_names: list[str] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    return _worker_module("worker_comfy").build_comfy_prompt(job, files, has_ref, ref_image_name=ref_image_name, ref_image_names=ref_image_names)


# ── Image pipelines ───────────────────────────────────────────────────


def _read_image_pipeline(model_key: str, job: dict, hf_token: str | None) -> Any:
    return _worker_module("worker_image").read_pipeline(sys.modules[__name__], model_key, job, hf_token)


def _run_image_job(job: dict, hf_token: str | None) -> None:
    _worker_module("worker_image").run(sys.modules[__name__], job, hf_token)


def _disable_hf_xet() -> None:
    """Disable huggingface_hub Xet backend at runtime (works even after import)."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
    try:
        import huggingface_hub.constants as _hf_const

        _hf_const.HF_HUB_DISABLE_XET = True
    except ImportError:
        pass
    try:
        import huggingface_hub.file_download as _hf_fd

        if hasattr(_hf_fd, "HF_HUB_DISABLE_XET"):
            _hf_fd.HF_HUB_DISABLE_XET = True
        if hasattr(_hf_fd, "constants") and hasattr(_hf_fd.constants, "HF_HUB_DISABLE_XET"):
            _hf_fd.constants.HF_HUB_DISABLE_XET = True
    except ImportError:
        pass
    for mod_name in ("huggingface_hub.utils._xet", "huggingface_hub.utils"):
        mod = sys.modules.get(mod_name)
        fn = getattr(mod, "is_xet_available", None) if mod is not None else None
        if fn is not None and hasattr(fn, "cache_clear"):
            try:
                fn.cache_clear()
            except AttributeError:
                pass


def _resolve_video_repo(model: str | None) -> str:
    return _worker_module("model_registry").resolve_video_repo(model)


def _read_h3_components(*args, **kwargs):
    return _worker_module("h3_inference").read_components(sys.modules[__name__], *args, **kwargs)


def _run_video_job(job: dict, hf_token: str | None, *, attempt) -> None:
    _worker_module("h3_inference").infer(sys.modules[__name__], job, hf_token, attempt=attempt)


def dispatch_job(job: dict, hf_token: str) -> None:
    """Resolve only registered entry points. Never import a module named by a payload."""
    profile = _worker_module("model_registry").runtime_profile(
        job.get("mode") or "image", job.get("model"), engine=job.get("engine") or "diffusers",
    )
    _worker_module(profile.runner).run(sys.modules[__name__], job, hf_token)


def _write_job_status(job_id: str, state: str, **extra: Any) -> None:
    reporter = _worker_module("worker_events").current()
    if not job_id:
        reporter.emit("status", {"state": state, **extra})
        return
    payload: dict[str, Any] = {
        "job_id": job_id,
        "state": state,
        "updated_at": round(time.time(), 3),
        **extra,
    }
    try:
        JOB_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = JOB_STATUS_PATH.with_name(f"{JOB_STATUS_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, JOB_STATUS_PATH)
    except OSError:
        pass
    reporter.emit("status", {"state": state, **extra})


def run_job(job_path: str = "/content/job.json") -> None:
    _clear_last_exception()
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    hf_token = os.environ.get("HF_TOKEN") or ""
    job_id = str(job.get("job_id") or "").strip()
    with _worker_module("worker_events").reporting(job_id):
        _execute(job, job_id, hf_token)


def _execute(job: dict, job_id: str, hf_token: str) -> None:
    mode = str(job.get("mode") or "image")
    engine = str(job.get("engine") or "diffusers")
    for stale in STALE_OUTPUT_PATHS:
        stale.unlink(missing_ok=True)
    _write_job_status(job_id, "running", mode=mode)

    try:
        if engine == "diffusers":
            _comfy_free_vram()
            ensure_env()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("当前 Colab 运行时没有检测到 CUDA GPU")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) · 引擎={engine}", flush=True)
        dispatch_job(job, hf_token)
    except KeyboardInterrupt:
        _write_job_status(job_id, "canceled")
        raise
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        if hf_token:
            err_text = err_text.replace(hf_token, "[REDACTED]")
        events = _worker_module("worker_events")
        code = exc.code if isinstance(exc, events.WorkerFailure) else events.INFERENCE_ERROR
        _write_job_status(job_id, "error", code=code, error=err_text[:500])
        raise

    _write_job_status(
        job_id,
        "done",
        output="generated.mp4" if mode == "video" else "generated.png",
    )


if __name__ == "__main__":
    run_job()
