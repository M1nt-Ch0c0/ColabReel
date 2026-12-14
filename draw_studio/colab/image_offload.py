"""Per-job Auto Offload V2 planning and recovery for Diffusers image pipelines."""
from __future__ import annotations

import math
import shutil
import traceback
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Protocol

if __package__:
    from . import h3_telemetry, qwen_image
    from .memory_planner import Candidate, GIB, Resources, Stage, available_memory, fastest_feasible, reject_stage
else:  # Uploaded as sibling modules under /content on Colab.
    import h3_telemetry, qwen_image
    from memory_planner import Candidate, GIB, Resources, Stage, available_memory, fastest_feasible, reject_stage


SPOOL = Path("/content/offload_cache/image")


@dataclass(frozen=True)
class ImageShape:
    width: int
    height: int
    refs: tuple[tuple[int, int], ...]
    text: int
    steps: int
    guidance: bool


@dataclass(frozen=True)
class Component:
    name: str
    size: float
    role: str
    group: str
    working: float  # fixed parameters plus the largest group on the accelerator
    hidden: int = 0
    layers: int = 0
    disk_safe: bool = False
    sequential_safe: bool = True


def _storages(module, *, recurse=True, device=None):
    sizes = {}
    for tensor in chain(module.parameters(recurse=recurse), module.buffers(recurse=recurse)):
        if tensor.is_meta or (device is not None and tensor.device.type != device):
            continue
        try:
            storage = tensor.untyped_storage()
            sizes[(tensor.device, storage.data_ptr())] = storage.nbytes()
        except (RuntimeError, NotImplementedError):
            sizes[id(tensor)] = tensor.numel() * tensor.element_size()
    return sizes


def describe_component(name, module):
    import torch
    import torch.nn as nn
    sizes = _storages(module)
    size = sum(sizes.values()) / GIB
    label = (name + " " + type(module).__name__).lower()
    blocks = [child for child in module.children() if isinstance(child, nn.ModuleList) and len(child)]
    role = ("vae" if "vae" in label or "autoencoder" in label else
            "encode" if "encoder" in label else
            "denoise" if blocks or any(x in label for x in ("transformer", "denoiser", "unet", "ditmodel")) else "other")
    cfg = getattr(module, "config", None)
    cfg = getattr(cfg, "text_config", cfg)
    hidden = getattr(cfg, "hidden_size", 0) or 0
    heads, head_dim = getattr(cfg, "num_attention_heads", 0), getattr(cfg, "attention_head_dim", 0)
    if not hidden and isinstance(heads, int) and isinstance(head_dim, int):
        hidden = heads * head_dim
    layers = getattr(cfg, "num_hidden_layers", 0) or getattr(cfg, "num_layers", 0) or sum(map(len, blocks))
    groups, kind = [], ""
    if role == "denoise":
        groups = [block for child in blocks for block in child]
        kind = "block_level"
    elif role == "encode":
        leaves = (nn.Linear, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.Conv3d)
        groups = [leaf for leaf in module.modules() if isinstance(leaf, leaves)]
        kind = "leaf_level"
    if getattr(module, "_supports_group_offloading", True) is False:
        groups = []
    # Tied weights and views can be reached outside one block. Account for such
    # storages as fixed and only budget a single group's exclusively owned bytes.
    partitions = [_storages(group) for group in groups]
    owners = Counter(key for partition in partitions for key in partition)
    grouped_modules = {m for group in groups for m in group.modules()}
    outside = {key for m in module.modules() if m not in grouped_modules for key in _storages(m, recurse=False)}
    fixed = {key for key in sizes if key in outside or owners[key] != 1}
    largest = max((sum(b for k, b in part.items() if k not in fixed) for part in partitions), default=0)
    working = (sum(sizes[k] for k in fixed) + largest) / GIB
    ordinary = all(type(t) in (torch.Tensor, nn.Parameter) for t in chain(module.parameters(), module.buffers()))
    sequential_safe = ordinary and not (getattr(module, "is_quantized", False) or getattr(module, "quantization_method", None))
    disk_safe = bool(groups and role == "encode" and sequential_safe)
    return Component(name, size, role, kind if groups else "", working,
                     hidden if isinstance(hidden, int) else 0, layers if isinstance(layers, int) else 0,
                     disk_safe, sequential_safe)


class ImageAdapter(Protocol):
    def matches(self, pipe, model, components) -> bool: ...
    def variants(self, pipe) -> tuple[str, ...]: ...
    def stages(self, shape, profile, variant) -> list[Stage]: ...
    def targets(self, component, module): ...
    def inputs(self, params, var_kw, refs, width, height, cfg, negative, variant) -> dict: ...


@dataclass
class Profile:
    components: dict[str, Component]
    sequence: tuple[str, ...]
    resident: frozenset[str]
    scale: int
    adapter: ImageAdapter
    variants: tuple[str, ...]
    sequential: bool
    sequential_resident: frozenset[str] = frozenset()

    @classmethod
    def inspect(cls, worker, pipe, model):
        modules = worker._iter_pipeline_modules(pipe)
        components = {name: describe_component(name, module) for name, module in modules.items()}
        if not components or not any(c.size > 0 for c in components.values()):
            raise ValueError("无法测量 Diffusers 管线的组件权重")
        seq = getattr(pipe, "model_cpu_offload_seq", None)
        sequence = tuple(n for n in (seq or "").split("->") if n in components)
        if not callable(getattr(pipe, "enable_model_cpu_offload", None)):
            sequence = ()
        excluded = frozenset(getattr(pipe, "_exclude_from_cpu_offload", ()) or ())
        resident = set(components).difference(sequence) | excluded
        adapter = next((a for a in IMAGE_ADAPTERS if a.matches(pipe, model, components)), DEFAULT_ADAPTER)
        sequential = (callable(getattr(pipe, "enable_sequential_cpu_offload", None))
                      and all(c.sequential_safe for c in components.values()))
        scale = getattr(pipe, "vae_scale_factor", 8)
        return cls(components, sequence, frozenset(resident), scale if isinstance(scale, int) and scale > 0 else 8,
                   adapter, adapter.variants(pipe), sequential, excluded)


class DefaultImageAdapter:
    def matches(self, pipe, model, components):
        return True

    def variants(self, pipe):
        return ("default",)

    def stages(self, shape, profile, variant):
        # Unprofiled pipelines get a conservative first estimate from their actual
        # components and geometry. Observed stage peaks correct the next decision.
        pixels = shape.width * shape.height
        refs = sum(max(w * h, pixels) for w, h in shape.refs)
        rows = math.ceil((pixels + refs) / profile.scale ** 2)
        stages = []
        for c in profile.components.values():
            hidden = c.hidden or 1024
            if c.role == "vae":
                workspace = 1.5 + max([pixels, *(w * h for w, h in shape.refs)]) * 4096 / GIB
            elif c.role == "encode":
                workspace = 2. + (shape.text + refs / 1024) * hidden * 2 * (12 + c.layers) / GIB
            else:
                workspace = 2. + (shape.text + rows) * hidden * 2 * 16 * (1 + shape.guidance) / GIB
            # Model offload hooks follow the published sequence. On an unknown
            # reference-edit path components can be revisited out of sequence.
            overlap = tuple(x.name for x in profile.components.values() if x.role == "vae" and shape.refs)
            stages.append(Stage(c.name, c.name, workspace, overlap))
        return stages

    def targets(self, component, module):
        yield component.name, module
        if component.role == "vae":
            for attr in ("encoder", "decoder"):
                part = getattr(module, attr, None)
                if callable(getattr(part, "register_forward_pre_hook", None)):
                    yield component.name, part

    def inputs(self, params, var_kw, refs, width, height, cfg, negative, variant):
        kwargs = {}
        if "true_cfg_scale" in params:
            kwargs["true_cfg_scale"] = cfg
        elif "guidance_scale" in params or var_kw:
            kwargs["guidance_scale"] = cfg
        if negative.strip() and "negative_prompt" in params:
            kwargs["negative_prompt"] = negative
        if refs:
            if "image" not in params and not var_kw:
                raise RuntimeError("所选 Diffusers 管线没有 image 输入，请选择支持改图的模型")
            images = [im if im.mode == "RGB" else im.convert("RGB") for im in refs]
            kwargs["image"] = images if len(images) > 1 else images[0]
        return kwargs


DEFAULT_ADAPTER = DefaultImageAdapter()
IMAGE_ADAPTERS: tuple[ImageAdapter, ...] = (qwen_image,)


@dataclass(frozen=True)
class ImagePlacement:
    mode: str
    variant: str

    @property
    def signature(self):
        return self.mode if self.variant == "default" else f"{self.mode}/{self.variant}"


class NoImagePlan(ValueError):
    pass


class UnsupportedPlacement(RuntimeError):
    pass


def choose(shape, hw, profile, *, excluded=(), limits=None, observations=None, allow_disk=True):
    comps = profile.components
    total = sum(c.size for c in comps.values())
    fixed = sum(c.size for c in comps.values() if not c.group)
    disk = sum(c.size for c in comps.values() if c.disk_safe)
    passes = shape.steps * (1 + shape.guidance)
    traffic = sum(c.size * (passes if c.role == "denoise" else 2) for c in comps.values() if c.group)
    modes = [("resident", 0., 0., 0.)]
    if profile.sequence:
        modes.append(("component", total, 0., total))
    if any(c.group for c in comps.values()):
        modes.append(("group_cpu", total - fixed, 0., traffic))
        if disk and allow_disk:
            modes.append(("group_disk", max(0., total - fixed - disk), disk, traffic))
    if profile.sequential:
        modes.append(("sequential", total, 0., max(traffic, total * passes) * 1.5))
    reserve = max(2.5, hw.gpu * .08)
    workloads = {variant: profile.adapter.stages(shape, profile, variant) for variant in profile.variants}
    # Prefer whole-module placements (resident / component) across variants before
    # falling back to per-block / sequential CPU-GPU streaming (which transfers ~10-25x more data).
    for allowed_modes in (frozenset(("resident", "component")), frozenset(("group_cpu", "group_disk", "sequential"))):
        tier_modes = [row for row in modes if row[0] in allowed_modes]
        if not tier_modes:
            continue
        for variant in profile.variants:
            candidates = []
            workload = workloads[variant]
            for mode, host, spool, transfer in tier_modes:
                stages = {}
                for s in workload:
                    component = comps[s.component]
                    if mode == "resident":
                        weights = total
                    elif mode == "component":
                        active = profile.resident.union((s.component,), s.overlap)
                        weights = sum(comps[n].size for n in active if n in comps)
                    elif mode == "sequential":
                        # Charge the full size of opaque components. Only claim savings
                        # for weights that we have actually found a way to subdivide.
                        weights = (sum(comps[n].size for n in profile.sequential_resident if n in comps)
                                   + (0. if s.component in profile.sequential_resident else component.working))
                    else:
                        weights = fixed + (component.working if component.group else 0.)
                    stages[s.name] = s.activation + weights
                peak = max(stages.values())
                if any(stages.get(name, peak) >= ceiling for name, ceiling in (limits or {}).items()):
                    continue
                seconds = transfer / hw.h2d + spool * (2 + shape.guidance) / hw.disk_read
                host_room = 2. + sum(w * h for w, h in shape.refs) * 4 / GIB
                candidates.append(Candidate(ImagePlacement(mode, variant), peak, host + host_room, spool, seconds,
                                            transfer, spool, stages, {}))
            best, _ = fastest_feasible(candidates, hw, reserve=reserve, excluded=excluded, observations=observations)
            if best is not None:
                return best
    raise NoImagePlan(f"原画幅 {shape.width}×{shape.height}（{len(shape.refs)} 张参考图）无可行显存方案，"
                      f"可用 GPU {hw.gpu:.1f} GiB、主存 {hw.ram:.1f} GiB、磁盘 {hw.disk:.1f} GiB")


def _anonymous_gib():
    return h3_telemetry.linux_kib("/proc/self/status", {"RssAnon": "anon"}).get("anon", 0.)


def _resources(state, pipe):
    import torch
    comps = state["profile"].components.values()
    total = sum(c.size for c in comps)
    mode = state.get("mode")
    # Native hooks may leave excluded components on CUDA even in component or
    # sequential mode. Count what this pipeline owns now, including shared views.
    on_gpu = {}
    for c in comps:
        on_gpu.update(_storages(getattr(pipe, c.name), device="cuda"))
    gpu_weights = min(total, sum(on_gpu.values()) / GIB)
    spool = sum(c.size for c in comps if c.disk_safe) if mode == "group_disk" else 0.
    owned = min(max(0., _anonymous_gib() - state["anon_before"]), max(0., total - gpu_weights - spool))
    gpu, ram = available_memory(h3_telemetry.sample(torch), gpu_weights=gpu_weights, host_weights=owned)
    root = SPOOL if SPOOL.exists() else Path("/content")
    return Resources(gpu, ram, shutil.disk_usage(root).free / GIB + spool)


def _apply(pipe, profile, mode, device="cuda"):
    import torch
    if mode == "resident":
        pipe.to(device)
    elif mode == "component":
        pipe.enable_model_cpu_offload(device=device)
    elif mode == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        from diffusers.hooks import apply_group_offloading
        for name, c in profile.components.items():
            mod = getattr(pipe, name)
            if not c.group:
                mod.to(device)
                continue
            kwargs = {"num_blocks_per_group": 1} if c.group == "block_level" else {}
            if mode == "group_disk" and c.disk_safe:
                kwargs["offload_to_disk_path"] = str(SPOOL / name)
            apply_group_offloading(mod, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                                   offload_type=c.group, **kwargs)


class StagePeaks:
    """Track only top-level stage transitions, keeping the whole-job high-water mark."""
    def __init__(self):
        self.stage = "placement"
        self.peaks = {}

    def finish(self):
        import torch
        peak = torch.cuda.max_memory_allocated() / GIB
        self.peaks[self.stage] = max(self.peaks.get(self.stage, 0.), peak)

    def enter(self, name):
        import torch
        if self.stage != name:
            self.finish()
            torch.cuda.reset_peak_memory_stats()
            self.stage = name

    def hooks(self, pipe, profile, handles):
        for name, c in profile.components.items():
            for stage, part in profile.adapter.targets(c, getattr(pipe, name)):
                handles.append(part.register_forward_pre_hook(lambda _m, _x, name=stage: self.enter(name)))


def _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits):
    cache = worker._CACHE
    key = ("image:v2", model, job.get("custom_transformer_repo"), job.get("custom_transformer_file"))
    loras = worker._normalize_loras(job.get("loras"))
    if cache["key"] != key or cache["loras"] != loras:
        worker._clear_cache()
    while True:
        if cache["pipe"] is None:
            state = {"adapter": "image_v2", "anon_before": _anonymous_gib()}
            cache.update(key=key, pipe=worker._read_image_pipeline(model, job, token), plan=state)
            worker._apply_loras(cache["pipe"], loras, token)
            state["profile"] = Profile.inspect(worker, cache["pipe"], model)
        state = cache["plan"]
        profile = state["profile"]
        hw = _resources(state, cache["pipe"])
        bucket = (key, tuple((x["repo_id"], x.get("revision"), x["weight_name"], x["scale"]) for x in loras), shape, round(hw.gpu))
        history = cache.setdefault("image_history", {})
        if bucket not in history and len(history) >= 32:
            del history[next(iter(history))]
        record = history.setdefault(bucket, {"failed": set(), "observations": {}})
        best = choose(shape, hw, profile, excluded=excluded.union(record["failed"]), limits=limits,
                      observations=record["observations"], allow_disk=not loras)
        if state.get("mode") in (None, best.placement.mode):
            break
        worker._clear_cache()  # Never stack two incompatible families of placement hooks.
    attempt.update(candidate=best, record=record, variants=profile.variants)
    pipe = cache["pipe"]
    print(f"Auto Offload V2 · {model} {shape.width}×{shape.height}，{len(shape.refs)} 张参考图，"
          f"计划 {best.placement.signature}，预计峰值 {best.gpu:.1f} / 可用 {hw.gpu:.1f} GiB", flush=True)
    if state.get("mode") is None:
        try:
            _apply(pipe, profile, best.placement.mode)
        except (NotImplementedError, ValueError) as exc:
            # Capabilities differ across checkpoint implementations and library
            # versions. This catch is confined to hook installation.
            reason = str(exc)
            traceback.clear_frames(exc.__traceback__)
        else:
            reason = None
        if reason is not None:
            raise UnsupportedPlacement(reason)
        state["mode"] = best.placement.mode
    trace = attempt["trace"]
    handles = []
    try:
        trace.hooks(pipe, profile, handles)
        image = generate(pipe, shape.width, shape.height, best.placement.variant, profile.adapter)
        trace.finish()
        state["peak_gib"] = max(trace.peaks.values())
        state["signature"] = best.placement.signature
        state["stage_peaks_gib"] = dict(trace.peaks)
        seen = record["observations"].setdefault(best.placement.signature, {"excess_by_stage": {}})["excess_by_stage"]
        for stage, actual in trace.peaks.items():
            if stage in best.stage_gib:
                seen[stage] = max(seen.get(stage, 0.), actual - best.stage_gib[stage])
        return image
    finally:
        for handle in handles:
            handle.remove()


def run(worker, model, job, token, shape, generate):
    import torch
    excluded, limits = set(), {}
    last_error = None
    oom_count = 0
    while oom_count < 3:
        attempt = {"trace": StagePeaks()}
        try:
            return _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits)
        except torch.OutOfMemoryError as exc:
            oom_count += 1
            last_error = str(exc)
            traceback.clear_frames(exc.__traceback__)
        except UnsupportedPlacement as exc:
            mode = attempt["candidate"].placement.mode
            traceback.clear_frames(exc.__traceback__)
            worker._clear_cache()
            failed = {ImagePlacement(mode, variant).signature for variant in attempt["variants"]}
            attempt["record"]["failed"].update(failed)
            excluded.update(failed)
            print(f"{model} 不支持 {mode}：{exc}，重新选择显存方案", flush=True)
            continue
        except NoImagePlan as exc:
            traceback.clear_frames(exc.__traceback__)
            worker._clear_cache()
            if last_error:
                raise torch.OutOfMemoryError(f"{last_error}；{exc}") from None
            raise
        except (Exception, KeyboardInterrupt) as exc:
            traceback.clear_frames(exc.__traceback__)
            worker._clear_cache()
            raise
        worker._clear_cache()  # First leave the OOM handler so its traceback cannot pin activations.
        candidate = attempt.get("candidate")
        if candidate is None:
            break
        stage = attempt["trace"].stage
        stages = {**candidate.stage_gib, "placement": candidate.gpu}
        reject_stage(excluded, limits, candidate.placement.signature, stages, stage)
        attempt["record"]["failed"].add(candidate.placement.signature)
        print(f"{model} {stage} 显存不足，已释放失败管线并排除 {candidate.placement.signature}", flush=True)
    raise torch.OutOfMemoryError(last_error)
