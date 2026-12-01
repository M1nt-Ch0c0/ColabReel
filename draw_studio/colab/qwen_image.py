"""Qwen-Image-2.1 workload estimates and Diffusers placement for Auto Offload V2."""
from __future__ import annotations

import inspect
import math
import shutil
import traceback
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .h3_telemetry import host_snapshot, linux_kib
    from .memory_planner import Candidate, GIB, Resources, fastest_feasible
else:  # Uploaded as sibling modules under /content on Colab.
    from h3_telemetry import host_snapshot, linux_kib
    from memory_planner import Candidate, GIB, Resources, fastest_feasible


SPOOL = Path("/content/offload_cache/qwen-encoder")


@dataclass(frozen=True)
class ImageShape:
    width: int
    height: int
    refs: tuple[tuple[int, int], ...]
    text: int
    steps: int
    guidance: bool

    def stages(self, cache: bool) -> dict[str, float]:
        # Upstream resizes each condition to output_resolution², preserving aspect
        # and rounding axes to 32. The DiT consumes one token per 16×16 pixels.
        ref_pixels = []
        for w, h in self.refs:
            scale = max(self.width, self.height) / math.sqrt(w * h)
            ref_pixels.append(max(32, round(w * scale / 32) * 32) * max(32, round(h * scale / 32) * 32))
        pixels = self.width * self.height
        vision = sum(ref_pixels) // (32 * 32)
        prefix = self.text + vision + sum(ref_pixels) // (16 * 16)
        tokens = prefix + math.ceil(pixels / 256)
        # BF16 activations even with a packed GGUF denoiser. Both CFG passes keep
        # a prefix K/V pair per layer (32 layers, 32 heads of width 128).
        kv = (1 + self.guidance) * 32 * 2 * prefix * 4096 * 2 / GIB if cache else 0.
        return {
            "encode": 2. + (self.text + vision) * 4096 * 2 * (37 + 12) / GIB,
            "denoise": 2. + tokens * 4096 * 2 * 16 / GIB + kv,
            "vae_encode": 1.5 + max(ref_pixels, default=0) * 4096 / GIB if self.refs else 0.,
            # Qwen keeps its prefix cache alive until __call__ returns, including decode.
            "decode": 1.5 + pixels * 4096 / GIB + kv,
        }


@dataclass(frozen=True)
class ImagePlacement:
    mode: str
    kv_cache: bool

    @property
    def signature(self) -> str:
        return f"{self.mode}/kv-{int(self.kv_cache)}"


class NoImagePlan(ValueError):
    pass


def choose(shape, resources, sizes, *, can_toggle_cache=True, allow_disk=True, excluded=(), limits=None):
    """Rank supported native operations. Times are comparative transfer/compute priors."""
    enc, den, vae = (sizes[name] for name in ("text_encoder", "transformer", "vae"))
    total = enc + den + vae
    streamed = (vae + max(2., enc * .12), vae + max(1., den * .10), vae, vae)
    reserve = max(2.5, resources.gpu * .08)
    for cache in ((True, False) if can_toggle_cache else (True,)):
        candidates = []
        activation = shape.stages(cache)
        passes = shape.steps * (1 + shape.guidance)
        # Without the KV cache, condition tokens go through every layer on each step.
        repeat = max(0, passes - 1) * (shape.text / 256 + len(shape.refs) * max(shape.width, shape.height)**2 / 2**20)
        compute = passes + (0. if cache else repeat)
        # Component hooks visit the VAE for references before the denoiser. Allow
        # for its weights alongside the encoder or denoiser at that boundary.
        for mode, weights, host, disk, transfers in (
            ("resident", (total, total, total, total), 0., 0., 0.),
            ("component", (enc + vae, den + vae, enc + vae, vae), total, 0., total),
            ("group_cpu", streamed, enc + den, 0., enc + den * passes),
            ("group_disk", streamed, den, enc, enc + den * passes),
        ):
            if mode == "group_disk" and not allow_disk:
                continue
            stages = ("encode", "denoise", "vae_encode", "decode")
            stage = {name: activation[name] + w for name, w in zip(stages, weights) if activation[name]}
            peak = max(stage.values())
            if any(stage.get(name, peak) >= ceiling for name, ceiling in (limits or {}).items()):
                continue
            seconds = compute + transfers / resources.h2d + disk * (2 + shape.guidance) / resources.disk_read
            host_room = 2. + sum(w * h for w, h in shape.refs) * 4 / GIB
            candidates.append(Candidate(ImagePlacement(mode, cache), peak, host + host_room, disk, seconds,
                                        transfers, disk, stage, {}))
        # Upstream documents different BF16 rounding with KV recomputation, so
        # preserve the default cache semantics whenever a fitting placement exists.
        best, _ = fastest_feasible(candidates, resources, reserve=reserve, excluded=excluded)
        if best is not None:
            return best
    raise NoImagePlan(f"Qwen 原画幅 {shape.width}×{shape.height}（{len(shape.refs)} 张参考图）无可行显存方案，"
                      f"可用 GPU {resources.gpu:.1f} GiB、主存 {resources.ram:.1f} GiB、磁盘 {resources.disk:.1f} GiB")


def _anonymous_gib():
    return linux_kib("/proc/self/status", {"RssAnon": "anon"}).get("anon", 0.)


def _resources(worker, plan):
    import torch
    total, free = worker._gpu_vram_gb()
    sizes = plan["sizes"]
    weights = sum(sizes.values())
    # Credit only this cached layout's weights. Live activations and another
    # process's CUDA allocations cannot be reclaimed by changing our placement.
    mode = plan.get("mode")
    gpu_weights = weights if mode == "resident" else sizes["vae"] if mode in ("group_cpu", "group_disk") else 0.
    gpu_credit = min(gpu_weights, torch.cuda.memory_allocated() / GIB)
    disk_weights = sizes["text_encoder"] if mode == "group_disk" else 0.
    owned_host = max(0., _anonymous_gib() - plan["anon_before"])
    ram = host_snapshot()["host_free"] + min(owned_host, weights - gpu_weights - disk_weights)
    disk_root = SPOOL if SPOOL.exists() else Path("/content")
    disk_free = shutil.disk_usage(disk_root).free / GIB
    return Resources(min(total, free + gpu_credit), ram, disk_free + disk_weights)


def _apply(pipe, mode, device="cuda"):
    import torch
    if mode == "resident":
        pipe.to(device)
    elif mode == "component":
        pipe.enable_model_cpu_offload(device=device)
    else:
        from diffusers.hooks import apply_group_offloading
        devices = dict(onload_device=torch.device(device), offload_device=torch.device("cpu"))
        disk = {"offload_to_disk_path": str(SPOOL)} if mode == "group_disk" else {}
        apply_group_offloading(pipe.text_encoder, **devices, offload_type="leaf_level", **disk)
        apply_group_offloading(pipe.transformer, **devices, offload_type="block_level", num_blocks_per_group=1)
        # Qwen calls vae.encode/decode directly. Keep this small component on
        # CUDA and account for it in every streamed stage.
        pipe.vae.to(device)


def _load(worker, key, model, job, token, loras):
    before = _anonymous_gib()
    pipe = worker._read_image_pipeline(model, job, token)
    state = {"adapter": "qwen-2.1", "anon_before": before}
    worker._CACHE.update(key=key, pipe=pipe, plan=state)
    worker._apply_loras(pipe, loras, token)
    state["sizes"] = worker._measure_pipeline_components(pipe)
    if not all(state["sizes"].get(k, 0) > 0 for k in ("text_encoder", "transformer", "vae")):
        raise ValueError("无法测量 Qwen 编码器、去噪器或 VAE 权重")


def _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits):
    cache = worker._CACHE
    key = ("qwen-2.1", model, job.get("custom_transformer_repo"), job.get("custom_transformer_file"))
    loras = worker._normalize_loras(job.get("loras"))
    if cache["key"] != key or cache["loras"] != loras:
        worker._clear_cache()
    while True:
        if cache["pipe"] is None:
            _load(worker, key, model, job, token, loras)
        state = cache["plan"]
        resources = _resources(worker, state)
        bucket = (key, tuple((x["repo_id"], x["weight_name"], x["scale"]) for x in loras), shape, round(resources.gpu))
        history = cache.get("qwen_failed", {}).get(bucket, ())
        candidate = choose(shape, resources, state["sizes"], excluded=excluded.union(history), limits=limits,
                           can_toggle_cache="use_kv_cache" in inspect.signature(cache["pipe"].__call__).parameters,
                           allow_disk=not loras)
        mode = candidate.placement.mode
        if state.get("mode") in (None, mode):
            break
        # Reload on CPU before installing a different hook family.
        worker._clear_cache()
    attempt["candidate"] = candidate
    attempt["bucket"] = bucket
    pipe = cache["pipe"]
    print(f"Auto Offload V2 · Qwen {shape.width}×{shape.height}，{len(shape.refs)} 张参考图，"
          f"计划 {candidate.placement.signature}，预计峰值 {candidate.gpu:.1f} / 可用 {resources.gpu:.1f} GiB", flush=True)
    if state.get("mode") is None:
        _apply(pipe, mode)
        state["mode"] = mode
    handles = []
    try:
        for name, module in (("encode", pipe.text_encoder), ("denoise", pipe.transformer),
                             ("vae_encode", pipe.vae.encoder), ("decode", pipe.vae.decoder)):
            handles.append(module.register_forward_pre_hook(
                lambda _mod, _args, stage=name: attempt.update(stage=stage)))
        return generate(pipe, shape.width, shape.height, candidate.placement.kv_cache)
    finally:
        for handle in handles:
            handle.remove()


def run(worker, model, job, token, shape, generate):
    import torch
    excluded, limits = set(), {}
    last_error = None
    for _ in range(3):
        attempt = {"stage": "placement"}
        try:
            return _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits)
        except torch.OutOfMemoryError as exc:
            last_error = str(exc)
            traceback.clear_frames(exc.__traceback__)
        except NoImagePlan as exc:
            worker._clear_cache()
            if last_error:
                raise torch.OutOfMemoryError(f"{last_error}；{exc}") from None
            raise
        except (Exception, KeyboardInterrupt) as exc:
            traceback.clear_frames(exc.__traceback__)
            worker._clear_cache()
            raise
        # No active OOM traceback may hold the previous attempt's CUDA tensors.
        worker._clear_cache()
        candidate = attempt.get("candidate")
        if candidate is None:
            break
        stage = attempt["stage"]
        excluded.add(candidate.placement.signature)
        history = worker._CACHE.setdefault("qwen_failed", {})
        bucket = attempt["bucket"]
        if bucket not in history and len(history) >= 32:
            del history[next(iter(history))]
        history.setdefault(bucket, set()).add(candidate.placement.signature)
        limits[stage] = candidate.stage_gib.get(stage, candidate.gpu)
        print(f"Qwen {stage} 显存不足，已释放失败管线并排除 {candidate.placement.signature}", flush=True)
    raise torch.OutOfMemoryError(last_error)
