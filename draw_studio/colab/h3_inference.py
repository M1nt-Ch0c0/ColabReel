"""H3 component loading and execution of one placement selected by h3_runner."""
from __future__ import annotations

import gc
import inspect
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

if __package__:
    from . import model_registry
else:
    import model_registry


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


def read_components(
    worker,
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
    repo = model_registry.resolve_video_repo(repo)
    common = dict(token=hf_token or None, components_manager=manager)

    def _note_load(substage: str, msg: str) -> None:
        print(msg, flush=True)
        if trace is not None and hasattr(trace, "report_progress"):
            trace.report_progress(substage=substage)

    tqdm_ctx = worker._worker_module("h3_telemetry").bridge_tqdm(trace) if trace is not None else nullcontext()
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
                worker._worker_module("h3_execution").quantized_components(
                    pipe, workflow, precision, repo, torch.bfloat16, hf_token or None, quant_backend
                )
        for name in early_disk:
            _note_load(f"加载 {name}", f"正在加载组件 {name}（准备落盘卸载）…")
            pipe.load_components(names=[name], dtype=torch.bfloat16)
            module = getattr(pipe, name, None)
            if module is None:
                raise RuntimeError(f"H3 未能加载需落盘的组件 {name}")
            if name == "text_encoder" and trim:
                worker._worker_module("h3_execution").trim_conditioner(pipe)
            _note_load(f"落盘 {name}", f"正在为 {name} 建立磁盘卸载布局…")
            with trace.cost("prepare_backing_" + name) if trace else nullcontext():
                worker._worker_module("h3_execution").install_group(module, name, "disk", spool, repo=repo)
        if trim and "text_encoder" not in early_disk:
            if getattr(pipe, "text_encoder", None) is None:
                _note_load("加载 text_encoder", "正在加载组件 text_encoder…")
                pipe.load_components(names=["text_encoder"], dtype=torch.bfloat16)
            if getattr(pipe, "text_encoder", None) is not None:
                worker._worker_module("h3_execution").trim_conditioner(pipe)
        _note_load("加载剩余权重", "正在加载 MiniMax-H3 剩余权重组件…")
        with trace.cost("remaining_checkpoint") if trace else nullcontext():
            pipe.load_components(dtype=torch.bfloat16, **load_args)

        missing = _missing_minimax_components(pipe, workflow)
        if missing:
            worker._disable_hf_xet()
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
            worker._clear_cache()
            raise RuntimeError(
                f"MiniMax-H3 组件加载失败（缺失：{', '.join(missing)}），"
                "通常是 Hugging Face 对 Colab 共享 IP 限流 (429) 导致，请稍等 1 分钟后重试"
            )

        if trim and "text_encoder" not in early_disk:
            worker._worker_module("h3_execution").trim_conditioner(pipe)
    return pipe, manager


def infer(worker: Any, job: dict, hf_token: str | None, *, attempt) -> None:
    import torch

    if attempt is None:
        raise ValueError("H3 v2 执行需要提供 Attempt 实例")

    workflow = model_registry.H3_VIDEO.workflow(job.get("workflow"))

    ref_paths = worker._load_ref_paths(job)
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
    last_path = worker._load_last_ref_path(job) if job.get("has_last_image") else Path("/content/last_frame.bin")
    has_first = bool(ref_paths)
    has_last = bool(job.get("has_last_image")) and last_path.exists()

    if workflow == "fl2va" and ((not has_first and not has_last) or (job.get("has_last_image") and not has_last)):
        raise RuntimeError("首尾帧任务缺少指定的输入图片")
    if workflow == "ref2va" and not has_first and video_path is None:
        raise RuntimeError("Ref2VA 任务缺少参考图或视频")

    loras = worker._normalize_loras(job.get("loras"))
    denoiser_name = "transformer_ref" if workflow == "ref2va" else "transformer"
    pipe, plan = attempt.prepare(ref_paths, video_path, last_path, hf_token, loras)
    denoiser = getattr(pipe, denoiser_name)

    width = int(job.get("width") or 768)
    height = int(job.get("height") or 1280)
    # Older queued jobs could request 360, which aligns to 362 and exceeds H3's 15-second limit.
    num_frames = model_registry.H3_TIMING.align(job.get("num_frames") or model_registry.H3_TIMING.default)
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
    media_mod = worker._worker_module("worker_media")
    with trace.stage("media"):
        kwargs.update(
            media_mod.load_video_media_inputs(
                worker,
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

    with worker._worker_module("h3_execution").activation_policy(pipe, denoiser, plan, trace):
        with worker._worker_module("h3_telemetry").trace_pipeline(pipe, trace, denoiser, worker._CACHE["h3_layout"]):
            results = invoke()
    layout = worker._CACHE["h3_layout"]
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
        worker._save_video_with_audio(frames, audio, sample_rate, out_path, fps=model_registry.H3_TIMING.fps)
    try:
        worker._save_thumb(frames[0])
    except Exception as exc:
        print(f"视频缩略图跳过：{exc}", flush=True)
    size_kb = out_path.stat().st_size // 1024
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    peak = round(max(peak, trace.inference_peak), 2)
    print(f"saved_video {size_kb}KB peak_mem_gb={peak}", flush=True)
    results = None
    frames = None
    audio = None
    worker._release_transient_vram(pipe, plan)
