#!/usr/bin/env python3
"""Remote Colab worker façade executed inside a persistent Jupyter kernel.

Models stay cached in module-level ``_CACHE`` across consecutive generations on the same
Colab runtime so follow-up edits/renders skip re-downloading and re-loading weights.
Delegates cache lifecycle, LoRA transactions, ComfyUI execution, and media I/O to sibling
flat-importable ``worker_*.py`` modules via ``_worker_module(...)`` so both package
imports on the host and flat ``/content/*.py`` uploads on Colab work identically.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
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
STALE_OUTPUT_PATHS = (
    Path("/content/generated.png"),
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
def _save_video_with_audio(frames: Any, audio: Any, sample_rate: int | None, out_path: Path, fps: int = 24) -> None: _worker_module("worker_media").save_video_with_audio(sys.modules[__name__], frames, audio, sample_rate, out_path, fps=fps)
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
    import torch

    registry = _worker_module("model_registry")
    spec = registry.resolve_model_spec(model_key, mode="image")

    if spec is not None and spec.id == "qwen-2.1-bf16":
        from diffusers import QwenImage21Pipeline

        print(f"加载 {spec.repo} 满血 BF16…", flush=True)
        return QwenImage21Pipeline.from_pretrained(
            spec.repo,
            torch_dtype=torch.bfloat16,
            token=hf_token or None,
        )

    if spec is not None and spec.id == "qwen-2.1-q5":
        from diffusers import (
            GGUFQuantizationConfig,
            QwenImage21Pipeline,
            QwenImage21Transformer2DModel,
        )
        from huggingface_hub import hf_hub_download, snapshot_download

        gguf_repo = str(job.get("custom_transformer_repo") or "").strip() or spec.gguf_default_repo
        gguf_file = str(job.get("custom_transformer_file") or "").strip() or spec.gguf_default_file
        qdir = MODELS_DIR / "quant"
        bdir = MODELS_DIR / "Qwen-Image-2.1"
        print(f"下载/检查 GGUF 权重：{gguf_repo} :: {gguf_file}", flush=True)
        gguf_path = hf_hub_download(
            gguf_repo,
            gguf_file,
            local_dir=str(qdir),
            token=hf_token or None,
        )
        print(f"下载/检查 {spec.repo} 基础组件…", flush=True)
        snapshot_download(
            spec.repo,
            local_dir=str(bdir),
            ignore_patterns=["transformer/*.safetensors", "transformer/*.index.json", "assets/*"],
            token=hf_token or None,
        )
        quantization = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)
        # RMSNorm multiplies by its weight directly, so unpack its GGUF vectors at load time.
        quantization.modules_to_not_convert = ["text_norm", "norm_q", "norm_k"]
        transformer = QwenImage21Transformer2DModel.from_single_file(
            gguf_path,
            quantization_config=quantization,
            config=str(bdir),
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
        )
        return QwenImage21Pipeline.from_pretrained(
            str(bdir),
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )

    if spec is not None and spec.id == "flux2-dev":
        from diffusers import DiffusionPipeline

        print(f"加载 {spec.repo} (32B)…", flush=True)
        return DiffusionPipeline.from_pretrained(
            spec.repo,
            torch_dtype=torch.bfloat16,
            token=hf_token or None,
        )

    if "/" in model_key:
        from diffusers import DiffusionPipeline

        print(f"加载自定义 Hugging Face Diffusers 模型：{model_key}…", flush=True)
        try:
            return DiffusionPipeline.from_pretrained(
                model_key,
                torch_dtype=torch.bfloat16,
                token=hf_token or None,
            )
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            print(f"bfloat16 加载提示（{exc}），尝试 float16…", flush=True)
            traceback.clear_frames(exc.__traceback__)
        # The failed loader's traceback must release its partially built model first.
        return DiffusionPipeline.from_pretrained(
            model_key,
            torch_dtype=torch.float16,
            token=hf_token or None,
        )

    raise RuntimeError(f"未知生图模型：{model_key}")


def _estimate_step_seconds(dts: list[float], *, window: int = 6) -> float | None:
    """Estimate steady-state per-step seconds, excluding step 0 encoding/prefill warmup."""
    if len(dts) < 2:
        return None
    return statistics.median(dts[1:][-window:])


def _format_step_rate(step_s: float | None) -> str:
    if step_s is None or step_s <= 0:
        return ""
    return f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}step/s"


def _run_image_job(job: dict, hf_token: str | None) -> None:
    import torch
    from PIL import Image

    registry = _worker_module("model_registry")
    model_key = str(job.get("model") or registry.DEFAULT_IMAGE_MODEL_ID)
    refs: list[Any] = []
    for rp in _load_ref_paths(job):
        with Image.open(rp) as im:
            refs.append(im.copy())
    if refs:
        sizes = ", ".join(str(im.size) for im in refs)
        print(f"启用参考图编辑（{len(refs)} 张）：{sizes}", flush=True)

    width = int(job.get("width") or 768)
    height = int(job.get("height") or 1152)
    steps = int(job.get("steps") or 35)
    cfg = float(job.get("cfg") or 5.0)
    seed = int(job["seed"]) if job.get("seed") is not None else 42
    prompt = str(job["prompt"])
    negative = str(job.get("negative") or " ")

    def call_once(pipe, w: int, h: int, variant: str, adapter):
        sig = inspect.signature(pipe.__call__)
        params = set(sig.parameters.keys())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": w,
            "height": h,
            "num_inference_steps": steps,
            "generator": torch.Generator(device="cuda").manual_seed(seed),
        }
        kwargs.update(adapter.inputs(params, has_var_kw, refs, w, h, cfg, negative, variant))
        step_state = {"last_t": time.monotonic(), "dts": []}

        def on_step_end(*cb_args, **cb_kwargs):
            if len(cb_args) >= 4:
                step_idx, ret = cb_args[1], cb_args[3]
            elif len(cb_args) == 3:
                step_idx, ret = cb_args[0], cb_args[2]
            else:
                step_idx = cb_kwargs.get("step", cb_kwargs.get("step_index", 0))
                ret = cb_kwargs.get("callback_kwargs", {})
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            now = time.monotonic()
            dt = max(0.001, now - step_state["last_t"])
            step_state["last_t"] = now
            step_state["dts"].append(dt)
            try:
                done = max(1, min(steps, int(step_idx) + 1))
            except (TypeError, ValueError):
                done = len(step_state["dts"])
            pct = max(0, min(100, round(100 * done / max(1, steps))))
            rate_str = _format_step_rate(_estimate_step_seconds(step_state["dts"]))
            payload = {
                "stage": "image_denoise",
                "label": "图像去噪",
                "pct": pct,
                "detail": f"{done}/{steps}",
                "rate": rate_str,
            }
            print("IMGPROGRESS " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)
            return ret if isinstance(ret, dict) else {}

        if "callback_on_step_end" in params or has_var_kw:
            kwargs["callback_on_step_end"] = on_step_end
        try:
            return pipe(**kwargs).images[0]
        except TypeError as exc:
            if "callback_on_step_end" in kwargs and "callback_on_step_end" in str(exc):
                kwargs.pop("callback_on_step_end", None)
                return pipe(**kwargs).images[0]
            raise

    torch.cuda.reset_peak_memory_stats()
    planner = _worker_module("image_offload")
    # Conservative character-level upper bound on prompt tokens (avoids 3x-5x UTF-8 byte inflation on CJK).
    text = 64 + len(prompt)
    neg_text = 64 + len(negative) if cfg > 1 else 0
    shape = planner.ImageShape(width, height, tuple(im.size for im in refs), text, steps, cfg > 1, neg_text=neg_text)
    image = planner.run(sys.modules[__name__], model_key, job, hf_token, shape, call_once)

    out_path = Path("/content/generated.png")
    image.save(out_path)
    _save_thumb(image)
    peak = round(max(torch.cuda.max_memory_allocated() / 1024**3, _CACHE["plan"]["peak_gib"]), 2)
    print(f"saved_image {image.size} peak_mem_gb={peak}", flush=True)
    image = None
    refs = []
    _release_transient_vram(_CACHE.get("pipe"), _CACHE.get("plan"))


# ── Video + Audio pipeline (MiniMax-H3 33B · H3 v2) ───────────────────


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


def _missing_minimax_components(pipe: Any, workflow: str) -> list[str]:
    """Return core MiniMax-H3 component names that failed to load (remained None)."""
    comps = getattr(pipe, "components", None)
    denoiser = "transformer_ref" if workflow == "ref2va" and "transformer_ref" in (comps or {}) else "transformer"
    core = ("text_encoder", denoiser, "vae", "audio_vae", "scheduler", "audio_scheduler", "tokenizer", "processor")
    missing: list[str] = []
    if isinstance(comps, dict):
        for name in core:
            if name in comps and comps[name] is None:
                missing.append(name)
    else:
        for name in core:
            if hasattr(pipe, name) and getattr(pipe, name) is None:
                missing.append(name)
    return missing


def _resolve_video_repo(model: str | None) -> str:
    return _worker_module("model_registry").resolve_video_repo(model)


def _read_h3_components(
    workflow,
    hf_token,
    precision="bf16",
    early_disk=(),
    spool=None,
    trim=False,
    quant_backend="torchao",
    trace=None,
    repo: str | None = None,
):
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    manager = ComponentsManager()
    repo = _resolve_video_repo(repo)
    common = dict(token=hf_token or None, components_manager=manager)

    def _note_load(substage: str, msg: str) -> None:
        print(msg, flush=True)
        if trace is not None and hasattr(trace, "report_progress"):
            trace.report_progress(substage=substage)

    tqdm_ctx = _worker_module("h3_telemetry").bridge_tqdm(trace) if trace is not None else nullcontext()
    with tqdm_ctx:
        _note_load("解析模型配置", f"正在加载 MiniMax-H3（{repo} · workflow={workflow} · precision={precision}）…")
        try:
            pipe = ModularPipeline.from_pretrained(repo, workflow=workflow, **common)
            load_args = {}
        except TypeError as exc:
            if "workflow" not in str(exc):
                raise
            pipe = ModularPipeline.from_pretrained(repo, **common)
            load_args = {"workflow": workflow}
        if precision != "bf16":
            _note_load(f"量化 {precision}", f"正在加载并量化 MiniMax-H3（{precision} · {quant_backend}）…")
            with trace.cost("load_and_quantize") if trace else nullcontext():
                _worker_module("h3_execution").quantized_components(
                    pipe, workflow, precision, repo, torch.bfloat16, hf_token or None, quant_backend
                )
        for name in early_disk:
            _note_load(f"加载 {name}", f"正在加载组件 {name}（准备落盘卸载）…")
            pipe.load_components(names=[name], dtype=torch.bfloat16)
            module = getattr(pipe, name, None)
            if module is None:
                raise RuntimeError(f"H3 未能加载需落盘的组件 {name}")
            if name == "text_encoder" and trim:
                _worker_module("h3_execution").trim_conditioner(pipe)
            _note_load(f"落盘 {name}", f"正在为 {name} 建立磁盘卸载布局…")
            with trace.cost("prepare_backing_" + name) if trace else nullcontext():
                _worker_module("h3_execution").install_group(module, name, "disk", spool, repo=repo)
        if trim and "text_encoder" not in early_disk:
            if getattr(pipe, "text_encoder", None) is None:
                _note_load("加载 text_encoder", "正在加载组件 text_encoder…")
                pipe.load_components(names=["text_encoder"], dtype=torch.bfloat16)
            if getattr(pipe, "text_encoder", None) is not None:
                _worker_module("h3_execution").trim_conditioner(pipe)
        _note_load("加载剩余权重", "正在加载 MiniMax-H3 剩余权重组件…")
        with trace.cost("remaining_checkpoint") if trace else nullcontext():
            pipe.load_components(dtype=torch.bfloat16, **load_args)

        missing = _missing_minimax_components(pipe, workflow)
        if missing:
            _disable_hf_xet()
            load_sig = inspect.signature(pipe.load_components).parameters
            for attempt_idx, delay in enumerate((6, 15, 30), start=1):
                _note_load(
                    f"补拉组件 {attempt_idx}/3",
                    f"MiniMax-H3 组件下载不完整（缺失：{', '.join(missing)}），已关闭 Xet 加速，{delay}s 后第 {attempt_idx}/3 次重试补拉…",
                )
                time.sleep(delay)
                retry_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
                if "names" in load_sig:
                    retry_kwargs["names"] = missing
                elif "workflow" in load_sig:
                    retry_kwargs["workflow"] = workflow
                pipe.load_components(**retry_kwargs)
                missing = _missing_minimax_components(pipe, workflow)
                if not missing:
                    print("MiniMax-H3 缺失组件补拉成功", flush=True)
                    break

        if missing:
            _clear_cache()
            raise RuntimeError(
                f"MiniMax-H3 组件加载失败（缺失：{', '.join(missing)}），"
                "通常是 Hugging Face 对 Colab 共享 IP 限流 (429) 导致，请稍等 1 分钟后重试"
            )

        if trim and "text_encoder" not in early_disk:
            _worker_module("h3_execution").trim_conditioner(pipe)
    return pipe, manager


def _run_video_job(job: dict, hf_token: str | None, *, attempt) -> None:
    import torch

    if attempt is None:
        raise ValueError("H3 v2 执行需要提供 Attempt 实例")

    workflow = str(job.get("workflow") or "t2va").strip()
    if workflow not in {"t2va", "fl2va", "ref2va"}:
        workflow = "t2va"

    ref_paths = _load_ref_paths(job)
    has_video_ref = bool(
        job.get("has_video")
        or (job.get("video_task") and job.get("video_task") != "images")
        or job.get("video_reference_source")
        or job.get("video_reference_id")
        or job.get("video_round_id")
    )
    video_path = Path("/content/reference_video.mp4") if has_video_ref else None
    if video_path is not None:
        if workflow != "ref2va" or not video_path.is_file():
            raise RuntimeError("Ref2VA 任务缺少指定的参考视频")
        if len(ref_paths) != int(job.get("ref_count") or 0):
            raise RuntimeError("Ref2VA 任务缺少指定的参考图")
    last_path = _load_last_ref_path(job) if job.get("has_last_image") else Path("/content/last_frame.bin")
    has_first = bool(ref_paths)
    has_last = bool(job.get("has_last_image")) and last_path.exists()

    if workflow == "fl2va" and ((not has_first and not has_last) or (job.get("has_last_image") and not has_last)):
        raise RuntimeError("首尾帧任务缺少指定的输入图片")
    if workflow == "ref2va" and not has_first and video_path is None:
        raise RuntimeError("Ref2VA 任务缺少参考图或视频")

    loras = _normalize_loras(job.get("loras"))
    denoiser_name = "transformer_ref" if workflow == "ref2va" else "transformer"
    pipe, plan = attempt.prepare(ref_paths, video_path, last_path, hf_token, loras)
    denoiser = getattr(pipe, denoiser_name)

    width = int(job.get("width") or 768)
    height = int(job.get("height") or 1280)
    # Older queued jobs could request 360, which aligns to 362 and exceeds H3's 15-second limit.
    num_frames = min(345, int(job.get("num_frames") or 121))
    steps = int(job.get("steps") or 30)
    cfg = float(job.get("cfg") or 5.0)
    seed = int(job["seed"]) if job.get("seed") is not None else 42
    prompt = str(job["prompt"])
    negative = str(job.get("negative") or "").strip()

    input_names: set[str] = set()
    try:
        if hasattr(pipe, "input_names"):
            input_names = set(pipe.input_names)
        elif hasattr(pipe, "blocks") and hasattr(pipe.blocks, "input_names"):
            input_names = set(pipe.blocks.input_names)
    except (AttributeError, TypeError):
        pass
    if input_names:
        print("pipeline input_names: " + ", ".join(sorted(input_names)), flush=True)

    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_frames": num_frames,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
    }
    if not input_names or "width" in input_names:
        kwargs["width"] = width
    if not input_names or "height" in input_names:
        kwargs["height"] = height
    if not input_names or "num_inference_steps" in input_names:
        kwargs["num_inference_steps"] = steps
    if not input_names or "guidance_scale" in input_names:
        kwargs["guidance_scale"] = cfg
    if negative and (not input_names or "negative_prompt" in input_names):
        kwargs["negative_prompt"] = negative

    trace = attempt.trace
    media_mod = _worker_module("worker_media")
    with trace.stage("media"):
        kwargs.update(
            media_mod.load_video_media_inputs(
                sys.modules[__name__],
                workflow,
                job,
                ref_paths,
                video_path,
                last_path,
                has_first=has_first,
                has_last=has_last,
                input_names=input_names,
                num_frames=num_frames,
                audio_rate=getattr(pipe, "audio_sampling_rate", 32000),
            )
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(
        f"开始 MiniMax-H3 生成：workflow={workflow}, {width}x{height}, frames={num_frames}, steps={steps}, cfg={cfg}",
        flush=True,
    )

    def invoke():
        try:
            return pipe(**kwargs, output=["videos", "audio", "sampling_rate"])
        except TypeError as exc:
            if "unexpected keyword" not in str(exc) or "output" not in str(exc):
                raise
            return pipe(**kwargs)

    with _worker_module("h3_execution").activation_policy(pipe, denoiser, plan, trace):
        with _worker_module("h3_telemetry").trace_pipeline(pipe, trace, denoiser, _CACHE["h3_layout"]):
            results = invoke()
    layout = _CACHE["h3_layout"]
    layout.release()
    trace.emit(
        "component_copy",
        h2d_bytes=layout.h2d,
        d2h_bytes=layout.d2h,
        native_group_bytes="unmeasured" if layout.grouped else None,
    )
    layout.h2d = layout.d2h = 0
    if layout.swap is not None:
        trace.emit("copy", role="denoiser", h2d_bytes=layout.swap.last_transfer, **(layout.swap.timing or {}))
        layout.swap.last_transfer = 0

    frames, audio, sample_rate = media_mod.extract_video_outputs(results)
    out_path = Path("/content/generated.mp4")
    with trace.stage("export"):
        _save_video_with_audio(frames, audio, sample_rate, out_path, fps=24)
    try:
        _save_thumb(frames[0])
    except Exception as exc:
        print(f"视频缩略图跳过：{exc}", flush=True)
    size_kb = out_path.stat().st_size // 1024
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    peak = round(max(peak, trace.inference_peak), 2)
    print(f"saved_video {size_kb}KB peak_mem_gb={peak}", flush=True)
    results = None
    frames = None
    audio = None
    _release_transient_vram(pipe, plan)


def _write_job_status(job_id: str, state: str, **extra: Any) -> None:
    if not job_id:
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


def run_job(job_path: str = "/content/job.json") -> None:
    _clear_last_exception()
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    hf_token = os.environ.get("HF_TOKEN") or ""
    job_id = str(job.get("job_id") or "").strip()
    mode = str(job.get("mode") or "image")
    engine = str(job.get("engine") or "diffusers")
    for stale in STALE_OUTPUT_PATHS:
        stale.unlink(missing_ok=True)
    _write_job_status(job_id, "running", mode=mode)

    try:
        if mode == "image" and engine == "comfyui":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("当前 Colab 运行时没有检测到 CUDA GPU")
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) · 引擎=ComfyUI", flush=True)
            _run_comfy_image_job(job, hf_token, vram_gb)
        else:
            _comfy_free_vram()
            ensure_env()
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("当前 Colab 运行时没有检测到 CUDA GPU")
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

            if mode == "video":
                try:
                    _worker_module("h3_runner").run(sys.modules[__name__], job, hf_token)
                except (Exception, KeyboardInterrupt):
                    _clear_cache()
                    raise
            else:
                _run_image_job(job, hf_token)
    except KeyboardInterrupt:
        _write_job_status(job_id, "canceled")
        raise
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        if hf_token:
            err_text = err_text.replace(hf_token, "[REDACTED]")
        _write_job_status(job_id, "error", error=err_text[:500])
        raise

    _write_job_status(
        job_id,
        "done",
        output="generated.mp4" if mode == "video" else "generated.png",
    )


if __name__ == "__main__":
    run_job()
