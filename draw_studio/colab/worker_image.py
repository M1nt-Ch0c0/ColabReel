"""Image pipeline loading and invocation. Memory placement belongs to image_offload."""
from __future__ import annotations

import inspect
import statistics
import time
import traceback
from typing import Any

if __package__:
    from . import worker_events
else:
    import worker_events



def read_pipeline(worker: Any, model_key: str, job: dict, hf_token: str | None) -> Any:
    import torch

    registry = worker._worker_module("model_registry")
    spec = registry.resolve_model_spec(model_key, mode="image")

    if spec is not None:
        import diffusers

        pipeline = getattr(diffusers, spec.pipeline_class)
        if "gguf" not in spec.loader_capabilities:
            print(f"加载 {spec.repo} BF16…", flush=True)
            return pipeline.from_pretrained(spec.repo, torch_dtype=torch.bfloat16, token=hf_token or None)
        from diffusers import GGUFQuantizationConfig
        from huggingface_hub import hf_hub_download, snapshot_download

        gguf_repo = str(job.get("custom_transformer_repo") or "").strip() or spec.gguf_default_repo
        gguf_file = str(job.get("custom_transformer_file") or "").strip() or spec.gguf_default_file
        qdir = worker.MODELS_DIR / "quant"
        bdir = worker.MODELS_DIR / spec.repo.rsplit("/", 1)[-1]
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
        transformer = getattr(diffusers, spec.transformer_class).from_single_file(
            gguf_path,
            quantization_config=quantization,
            config=str(bdir),
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
        )
        return pipeline.from_pretrained(
            str(bdir),
            transformer=transformer,
            torch_dtype=torch.bfloat16,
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


def run(worker: Any, job: dict, hf_token: str | None) -> None:
    import torch
    from PIL import Image

    registry = worker._worker_module("model_registry")
    model_key = str(job.get("model") or registry.DEFAULT_IMAGE_MODEL_ID)
    refs: list[Any] = []
    for rp in worker._load_ref_paths(job):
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

    reporter = worker_events.current()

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
            reporter.emit("progress", payload)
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
    planner = worker._worker_module("image_offload")
    # Conservative character-level upper bound on prompt tokens (avoids 3x-5x UTF-8 byte inflation on CJK).
    text = 64 + len(prompt)
    neg_text = 64 + len(negative) if cfg > 1 else 0
    shape = planner.ImageShape(width, height, tuple(im.size for im in refs), text, steps, cfg > 1, neg_text=neg_text)
    image = planner.run(worker, model_key, job, hf_token, shape, call_once)

    out_path = worker.IMAGE_PATH
    image.save(out_path)
    worker._save_thumb(image)
    peak = round(max(torch.cuda.max_memory_allocated() / 1024**3, worker._CACHE["plan"]["peak_gib"]), 2)
    print(f"saved_image {image.size} peak_mem_gb={peak}", flush=True)
    image = None
    refs = []
    worker._release_transient_vram(worker._CACHE.get("pipe"), worker._CACHE.get("plan"))
