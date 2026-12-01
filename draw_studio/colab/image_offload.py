"""Per-job Auto Offload V2 planning and recovery for Diffusers image pipelines."""
from __future__ import annotations

import inspect
import math
import shutil
import traceback
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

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


def _storages(module, *, recurse=True):
    sizes = {}
    for tensor in chain(module.parameters(recurse=recurse), module.buffers(recurse=recurse)):
        if tensor.is_meta:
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
    disk_safe = bool(groups and role == "encode" and ordinary and not getattr(module, "is_quantized", False))
    return Component(name, size, role, kind if groups else "", working,
                     hidden if isinstance(hidden, int) else 0, layers if isinstance(layers, int) else 0, disk_safe)


@dataclass
class Profile:
    components: dict[str, Component]
    sequence: tuple[str, ...]
    resident: frozenset[str]
    scale: int
    qwen: bool
    can_toggle_kv: bool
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
        qwen = qwen_image.matches(pipe, model) and {"text_encoder", "transformer", "vae"} <= components.keys()
        kv = qwen and "use_kv_cache" in inspect.signature(pipe.__call__).parameters
        quantized = any(getattr(m, "is_quantized", False) for m in modules.values()) or model.lower() == "qwen-2.1-q5"
        sequential = callable(getattr(pipe, "enable_sequential_cpu_offload", None)) and not quantized
        scale = getattr(pipe, "vae_scale_factor", 8)
        return cls(components, sequence, frozenset(resident), scale if isinstance(scale, int) and scale > 0 else 8,
                   qwen, kv, sequential, excluded)

    def stages(self, shape, kv):
        if self.qwen:
            return qwen_image.stages(shape, self.components, kv)
        # Unprofiled pipelines get a conservative first estimate from their actual
        # components and geometry. Observed stage peaks correct the next decision.
        pixels = shape.width * shape.height
        refs = sum(max(w * h, pixels) for w, h in shape.refs)
        rows = math.ceil((pixels + refs) / self.scale ** 2)
        stages = []
        for c in self.components.values():
            hidden = c.hidden or 1024
            if c.role == "vae":
                workspace = 1.5 + max([pixels, *(w * h for w, h in shape.refs)]) * 4096 / GIB
            elif c.role == "encode":
                workspace = 2. + (shape.text + refs / 1024) * hidden * 2 * (12 + c.layers) / GIB
            else:
                workspace = 2. + (shape.text + rows) * hidden * 2 * 16 * (1 + shape.guidance) / GIB
            # Model offload hooks follow the published sequence. On an unknown
            # reference-edit path components can be revisited out of sequence.
            overlap = tuple(x.name for x in self.components.values() if x.role == "vae" and shape.refs)
            stages.append(Stage(c.name, c.name, workspace, overlap))
        return stages


@dataclass(frozen=True)
class ImagePlacement:
    mode: str
    kv_cache: bool

    @property
    def signature(self):
        return f"{self.mode}/kv-{int(self.kv_cache)}"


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
    for kv in ((True, False) if profile.can_toggle_kv else (True,)):
        candidates = []
        for mode, host, spool, transfer in modes:
            stages = {}
            for s in profile.stages(shape, kv):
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
            candidates.append(Candidate(ImagePlacement(mode, kv), peak, host + host_room, spool, seconds,
                                        transfer, spool, stages, {}))
        # Recomputing Qwen's cache can change BF16 rounding. Preserve its default
        # whenever any placement fits, then compare transfer costs within that choice.
        best, _ = fastest_feasible(candidates, hw, reserve=reserve, excluded=excluded, observations=observations)
        if best is not None:
            return best
    raise NoImagePlan(f"原画幅 {shape.width}×{shape.height}（{len(shape.refs)} 张参考图）无可行显存方案，"
                      f"可用 GPU {hw.gpu:.1f} GiB、主存 {hw.ram:.1f} GiB、磁盘 {hw.disk:.1f} GiB")


def _anonymous_gib():
    return h3_telemetry.linux_kib("/proc/self/status", {"RssAnon": "anon"}).get("anon", 0.)


def _resources(state):
    import torch
    comps = state["profile"].components.values()
    total = sum(c.size for c in comps)
    mode = state.get("mode")
    gpu_weights = 0.
    if mode == "resident":
        gpu_weights = total
    elif mode in ("group_cpu", "group_disk"):
        gpu_weights = sum(c.size for c in comps if not c.group)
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
            mod = getattr(pipe, name)
            entries = [(name, mod)]
            if profile.qwen:
                stages = {"text_encoder": "encode", "transformer": "denoise", "vae": "decode"}
                entries = [(stages.get(name, name), mod)]
            if c.role == "vae":
                for attr, stage in (("encoder", "vae_encode"), ("decoder", "decode")):
                    part = getattr(mod, attr, None)
                    if callable(getattr(part, "register_forward_pre_hook", None)):
                        entries.append((stage if profile.qwen else name, part))
            for stage, part in entries:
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
        hw = _resources(state)
        bucket = (key, tuple((x["repo_id"], x["weight_name"], x["scale"]) for x in loras), shape, round(hw.gpu))
        history = cache.setdefault("image_history", {})
        if bucket not in history and len(history) >= 32:
            del history[next(iter(history))]
        record = history.setdefault(bucket, {"failed": set(), "observations": {}})
        best = choose(shape, hw, profile, excluded=excluded.union(record["failed"]), limits=limits,
                      observations=record["observations"], allow_disk=not loras)
        if state.get("mode") in (None, best.placement.mode):
            break
        worker._clear_cache()  # Never stack two incompatible families of placement hooks.
    attempt.update(candidate=best, record=record)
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
        image = generate(pipe, shape.width, shape.height, best.placement.kv_cache, profile.qwen)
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
            failed = {ImagePlacement(mode, kv).signature for kv in (True, False)}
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
