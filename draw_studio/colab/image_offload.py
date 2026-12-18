"""Per-job Auto Offload V2 planning and recovery for Diffusers image pipelines."""
from __future__ import annotations

import gc
import math
import shutil
import traceback
from collections import Counter
from dataclasses import dataclass
from itertools import chain, product
from pathlib import Path
from typing import Protocol

if __package__:
    from . import h3_telemetry, qwen_image
    from .memory_planner import (
        Candidate,
        GIB,
        Resources,
        Stage,
        available_memory,
        collect_storage_bytes,
        fastest_feasible,
        reject_stage,
    )
else:  # Uploaded as sibling modules under /content on Colab.
    import h3_telemetry, qwen_image
    from memory_planner import (
        Candidate,
        GIB,
        Resources,
        Stage,
        available_memory,
        collect_storage_bytes,
        fastest_feasible,
        reject_stage,
    )


SPOOL = Path("/content/offload_cache/image")
_MAX_COMBINATIONS = 64


@dataclass(frozen=True)
class ImageShape:
    width: int
    height: int
    refs: tuple[tuple[int, int], ...]
    text: int
    steps: int
    guidance: bool
    neg_text: int | None = None


def shape_bucket(shape: ImageShape) -> tuple:
    """Coarse resource-equivalence bucket key for ImageShape history lookup."""
    pixels = shape.width * shape.height
    ref_pixels = sum(w * h for w, h in shape.refs)
    return (
        round(pixels / 262_144),
        len(shape.refs),
        round(ref_pixels / 262_144),
        round(shape.text / 256),
        round((shape.neg_text or 0) / 256),
        round(shape.steps / 8),
        bool(shape.guidance),
    )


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
    working_stream: float | None = None  # fixed plus top-2 groups for streamed prefetch
    group_count: int = 0

    @property
    def stream_working(self) -> float:
        return self.working if self.working_stream is None else self.working_stream


def _storages(module, *, recurse=True, device=None):
    return collect_storage_bytes(module, recurse=recurse, device=device)


def describe_component(name, module):
    import torch
    import torch.nn as nn

    sizes = _storages(module)
    size = sum(sizes.values()) / GIB
    label = (name + " " + type(module).__name__).lower()
    blocks = [child for child in module.children() if isinstance(child, nn.ModuleList) and len(child)]
    role = (
        "vae" if "vae" in label or "autoencoder" in label else
        "encode" if "encoder" in label else
        "denoise" if blocks or any(x in label for x in ("transformer", "denoiser", "unet", "ditmodel")) else
        "other"
    )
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
    # storages as fixed and only budget each group's exclusively owned bytes.
    partitions = [_storages(group) for group in groups]
    owners = Counter(key for partition in partitions for key in partition)
    grouped_modules = {m for group in groups for m in group.modules()}
    outside = {key for m in module.modules() if m not in grouped_modules for key in _storages(m, recurse=False)}
    fixed = {key for key in sizes if key in outside or owners[key] != 1}
    fixed_bytes = sum(sizes[k] for k in fixed)
    part_sizes = [sum(b for k, b in part.items() if k not in fixed) for part in partitions]
    largest = max(part_sizes, default=0)
    top2 = sum(sorted(part_sizes, reverse=True)[:2])
    working = (fixed_bytes + largest) / GIB
    working_stream = min(size, (fixed_bytes + top2) / GIB) if groups else working
    ordinary = all(type(t) in (torch.Tensor, nn.Parameter) for t in chain(module.parameters(), module.buffers()))
    sequential_safe = ordinary and not (getattr(module, "is_quantized", False) or getattr(module, "quantization_method", None))
    disk_safe = bool(groups and role == "encode" and sequential_safe)
    return Component(
        name,
        size,
        role,
        kind if groups else "",
        working,
        hidden if isinstance(hidden, int) else 0,
        layers if isinstance(layers, int) else 0,
        disk_safe,
        sequential_safe,
        working_stream,
        len(groups),
    )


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
    nested_components: bool = False

    @classmethod
    def inspect(cls, worker, pipe, model):
        modules = worker._iter_pipeline_modules(pipe)
        components = {name: describe_component(name, module) for name, module in modules.items()}
        if not components or not any(c.size > 0 for c in components.values()):
            raise ValueError("无法测量 Diffusers 管线的组件权重")
        excluded = frozenset(getattr(pipe, "_exclude_from_cpu_offload", ()) or ())
        supports_model_offload = callable(getattr(pipe, "enable_model_cpu_offload", None))
        seq = getattr(pipe, "model_cpu_offload_seq", None)
        sequence = tuple(n for n in (seq or "").split("->") if n in components)
        if not supports_model_offload:
            sequence = ()
        elif not sequence:
            sequence = tuple(n for n in components if n not in excluded)
        resident = set(components).difference(sequence) | excluded
        # Check whether any top-level component module contains another component as a submodule.
        mod_objs = list(modules.values())
        nested_components = False
        if len(mod_objs) > 1:
            for i, parent in enumerate(mod_objs):
                subs = {id(m) for m in parent.modules()}
                if any(id(other) in subs for j, other in enumerate(mod_objs) if i != j):
                    nested_components = True
                    break
        adapter = next((a for a in IMAGE_ADAPTERS if a.matches(pipe, model, components)), DEFAULT_ADAPTER)
        sequential = (
            callable(getattr(pipe, "enable_sequential_cpu_offload", None))
            and all(c.sequential_safe for c in components.values())
        )
        scale = getattr(pipe, "vae_scale_factor", 8)
        return cls(
            components,
            sequence,
            frozenset(resident),
            scale if isinstance(scale, int) and scale > 0 else 8,
            adapter,
            adapter.variants(pipe),
            sequential,
            excluded,
            nested_components,
        )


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
            # Stage-exclusive hooks evict the previous component before activating the next,
            # so unrelated components do not linger across out-of-sequence edit paths.
            stages.append(Stage(c.name, c.name, workspace))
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
    policies: tuple[tuple[str, str], ...] = ()

    @property
    def placement_key(self) -> tuple:
        return (self.mode, self.policies)

    @property
    def signature(self) -> str:
        return self.mode if self.variant == "default" else f"{self.mode}/{self.variant}"

    def policy_map(self) -> dict[str, str]:
        return dict(self.policies)


class NoImagePlan(ValueError):
    pass


class UnsupportedPlacement(RuntimeError):
    def __init__(self, message: str, *, failed_policies: tuple[tuple[str, str], ...] = ()):
        super().__init__(message)
        self.failed_policies = failed_policies


def _stage_offload_enabled(profile: Profile) -> bool:
    return bool(profile.sequence) and not profile.nested_components


def _always_resident(profile: Profile) -> frozenset[str]:
    if _stage_offload_enabled(profile):
        return profile.resident | profile.sequential_resident
    return frozenset(profile.components)


def _canonical_mode(policies: dict[str, str], profile: Profile) -> str:
    comps = profile.components
    if all(p == "resident" for p in policies.values()):
        return "resident"
    stage_offload = _stage_offload_enabled(profile)
    always_res = _always_resident(profile)
    managed = [n for n in comps if n not in always_res]
    if stage_offload and managed and all(policies[n] == "full" for n in managed):
        return "component"
    ungrouped_default = "full" if stage_offload else "resident"
    groupable = [n for n, c in comps.items() if c.group and n not in profile.sequential_resident]
    ungrouped = [n for n, c in comps.items() if not c.group and n not in profile.sequential_resident]
    if (
        groupable
        and all(policies[n] == "group_cpu" for n in groupable)
        and all(policies[n] == ungrouped_default for n in ungrouped)
    ):
        return "group_cpu"
    diskable = [n for n in groupable if comps[n].disk_safe]
    non_disk_groupable = [n for n in groupable if not comps[n].disk_safe]
    if (
        diskable
        and all(policies[n] == "group_disk" for n in diskable)
        and all(policies[n] == "group_cpu" for n in non_disk_groupable)
        and all(policies[n] == ungrouped_default for n in ungrouped)
    ):
        return "group_disk"
    # Canonical 1-to-1 hybrid label listing every component departing from the stage-exclusive default.
    default_policy = "full" if stage_offload else "resident"
    parts = [
        f"{n}={policies[n]}"
        for n in sorted(policies)
        if policies[n] != default_policy and n not in profile.sequential_resident
    ]
    return f"hybrid({','.join(parts)})" if parts else ("component" if stage_offload else "resident")


def _coerce_placement(placement: ImagePlacement | str, profile: Profile) -> ImagePlacement:
    if isinstance(placement, ImagePlacement) and (placement.mode == "sequential" or placement.policies):
        return placement
    mode = placement.mode if isinstance(placement, ImagePlacement) else str(placement)
    variant = placement.variant if isinstance(placement, ImagePlacement) else "default"
    if mode == "sequential":
        return ImagePlacement("sequential", variant, ())
    comps = profile.components
    stage_offload = _stage_offload_enabled(profile)
    always_res = _always_resident(profile)
    policies: dict[str, str] = {}
    for name, c in comps.items():
        if mode == "resident" or name in profile.sequential_resident:
            policies[name] = "resident"
        elif mode == "component":
            policies[name] = "resident" if name in always_res else "full"
        elif mode == "group_cpu":
            if c.group:
                policies[name] = "group_cpu"
            else:
                policies[name] = "full" if (stage_offload and name not in always_res) else "resident"
        elif mode == "group_disk":
            if c.group and c.disk_safe:
                policies[name] = "group_disk"
            elif c.group:
                policies[name] = "group_cpu"
            else:
                policies[name] = "full" if (stage_offload and name not in always_res) else "resident"
        else:
            raise ValueError(f"未知显存放置模式：{mode}")
    return ImagePlacement(mode, variant, tuple(sorted(policies.items())))


def _enumerate_placements(profile: Profile, *, allow_disk: bool, unsupported: set[tuple[str, str]]):
    comps = profile.components
    names = sorted(comps)
    stage_offload = _stage_offload_enabled(profile)
    always_res = _always_resident(profile)
    seen: set[tuple[tuple[str, str], ...]] = set()
    placements: list[tuple[str, tuple[tuple[str, str], ...]]] = []

    # 1. All-resident candidate.
    if not any((n, "resident") in unsupported for n in names):
        all_res = tuple((n, "resident") for n in names)
        seen.add(all_res)
        placements.append(("resident", all_res))

    # 2. Per-component options derived purely from Component metadata.
    opts: dict[str, list[str]] = {}
    for n in names:
        c = comps[n]
        if n in profile.sequential_resident:
            allowed = ["resident"]
        else:
            allowed = []
            can_full = stage_offload and n not in always_res
            if can_full:
                allowed.append("full")
            elif not c.group:
                allowed.append("resident")
            # Offer group offloading whenever a component has discoverable groups and either
            # cannot be placed full, saves meaningful VRAM, or can spool to disk.
            if c.group and (not can_full or c.size > c.stream_working + 0.25 or c.disk_safe):
                allowed.append("group_cpu")
                if c.disk_safe and allow_disk:
                    allowed.append("group_disk")
            if not allowed:
                allowed.append("resident")
        filtered = [p for p in allowed if (n, p) not in unsupported]
        if not filtered:
            opts = {}
            break
        opts[n] = filtered

    if opts:
        # Guard against combinatorial explosion on exotic pipelines with many components
        # by tying non-denoiser components of the same role when product exceeds budget.
        combo_count = math.prod(len(opts[n]) for n in names)
        if combo_count <= _MAX_COMBINATIONS:
            for choice in product(*(opts[n] for n in names)):
                pmap = dict(zip(names, choice))
                key = tuple(sorted(pmap.items()))
                if key not in seen:
                    seen.add(key)
                    placements.append((_canonical_mode(pmap, profile), key))
        else:
            role_groups: dict[str, list[str]] = {}
            for n in names:
                gkey = n if comps[n].role == "denoise" or len(opts[n]) == 1 else f"role:{comps[n].role}"
                role_groups.setdefault(gkey, []).append(n)
            group_keys = sorted(role_groups)
            group_opts: list[list[dict[str, str]]] = []
            for gkey in group_keys:
                members = role_groups[gkey]
                if len(members) == 1:
                    m = members[0]
                    group_opts.append([{m: p} for p in opts[m]])
                else:
                    # Common policy across role peers, falling back to each member's first allowed policy.
                    shared = ["full", "group_cpu", "group_disk", "resident"]
                    variants = []
                    for target in shared:
                        assign = {m: (target if target in opts[m] else opts[m][0]) for m in members}
                        if assign not in variants:
                            variants.append(assign)
                    group_opts.append(variants)
            for parts in product(*group_opts):
                pmap = {}
                for part in parts:
                    pmap.update(part)
                key = tuple(sorted(pmap.items()))
                if key not in seen:
                    seen.add(key)
                    placements.append((_canonical_mode(pmap, profile), key))

    # 3. Pipeline-wide sequential CPU offload fallback.
    if profile.sequential and ("*", "sequential") not in unsupported:
        placements.append(("sequential", ()))

    return placements


def choose(shape, hw, profile, *, excluded=(), limits=None, observations=None, allow_disk=True,
           unsupported=(), previous=None):
    comps = profile.components
    total = sum(c.size for c in comps.values())
    passes = shape.steps * (1 + shape.guidance)
    default_traffic = sum(c.size * (passes if c.role == "denoise" else 2) for c in comps.values() if c.group)
    reserve = max(2.5, hw.gpu * .08)
    unsupported_set = set(unsupported or ())
    placements = _enumerate_placements(profile, allow_disk=allow_disk, unsupported=unsupported_set)
    workloads = {variant: profile.adapter.stages(shape, profile, variant) for variant in profile.variants}

    # Generic performance tiering: keep high-frequency denoiser components whole on GPU
    # (even when low-frequency encoders stream via group_cpu/group_disk) before falling back
    # to per-block / sequential streaming of the denoiser itself.
    core_names = {c.name for c in comps.values() if c.role == "denoise"} or set(comps)

    def _is_whole_core(mode: str, policies: tuple[tuple[str, str], ...]) -> bool:
        if mode == "sequential":
            return False
        pmap = dict(policies)
        return all(pmap.get(n) in ("resident", "full") for n in core_names)

    tier_buckets = (
        [item for item in placements if _is_whole_core(*item)],
        [item for item in placements if not _is_whole_core(*item)],
    )
    host_room = 2. + sum(w * h for w, h in shape.refs) * 4 / GIB

    for tier_items in tier_buckets:
        if not tier_items:
            continue
        for variant in profile.variants:
            candidates = []
            workload = workloads[variant]
            for mode, policies in tier_items:
                pmap = dict(policies)
                stages = {}
                if mode == "sequential":
                    res_seq = sum(comps[n].size for n in profile.sequential_resident if n in comps)
                    for s in workload:
                        comp = comps[s.component]
                        weights = res_seq + (0. if s.component in profile.sequential_resident else comp.working)
                        stages[s.name] = s.activation + weights
                    host = total
                    spool = 0.
                    transfer = max(default_traffic, total * passes) * 1.5
                    disk_read = 0.
                    seconds = transfer / hw.h2d
                else:
                    res_sum = sum(comps[n].size for n, p in pmap.items() if p == "resident")
                    for s in workload:
                        comp = comps[s.component]
                        p = pmap[s.component]
                        if p == "resident":
                            weights = res_sum
                        elif p == "full":
                            weights = res_sum + comp.size
                        else:
                            weights = res_sum + comp.stream_working
                        if profile.nested_components and s.overlap:
                            for ov in s.overlap:
                                if ov in comps and ov != s.component and pmap.get(ov) == "full":
                                    weights += comps[ov].size
                        stages[s.name] = s.activation + weights
                    spool = sum(comps[n].size for n, p in pmap.items() if p == "group_disk")
                    host = sum(comps[n].size for n, p in pmap.items() if p in ("full", "group_cpu"))
                    transfer = 0.
                    disk_read = 0.
                    seconds = 0.
                    for n, p in pmap.items():
                        c = comps[n]
                        if p == "resident":
                            continue
                        if p == "full":
                            visits = 2 if (c.role == "vae" and shape.refs) else 1
                            t_gib = c.size * visits
                            d2h_gib = 0. if c.sequential_safe else t_gib
                            transfer += t_gib
                            seconds += (t_gib + d2h_gib) / hw.pageable_h2d
                        else:
                            visits = (
                                passes if c.role == "denoise" else
                                (1 + shape.guidance) if c.role == "encode" else
                                (2 if c.role == "vae" and shape.refs else 1)
                            )
                            t_gib = c.size * visits
                            transfer += t_gib
                            seconds += t_gib * (1. / hw.h2d + 1. / hw.host_copy) + 0.001 * visits * max(1, c.group_count)
                            if p == "group_disk":
                                disk_read += t_gib
                                seconds += (t_gib + c.size) / hw.disk_read

                peak = max(stages.values())
                if any(stages.get(name, peak) >= ceiling for name, ceiling in (limits or {}).items()):
                    continue
                placement = ImagePlacement(mode, variant, policies)
                candidates.append(
                    Candidate(placement, peak, host + host_room, spool, seconds, transfer, disk_read, stages, {})
                )
            best, _ = fastest_feasible(
                candidates, hw, reserve=reserve, previous=previous, excluded=excluded, observations=observations
            )
            if best is not None:
                return best
    raise NoImagePlan(
        f"原画幅 {shape.width}×{shape.height}（{len(shape.refs)} 张参考图）无可行显存方案，"
        f"可用 GPU {hw.gpu:.1f} GiB、主存 {hw.ram:.1f} GiB、磁盘 {hw.disk:.1f} GiB"
    )


def _anonymous_gib():
    return h3_telemetry.linux_kib("/proc/self/status", {"RssAnon": "anon"}).get("anon", 0.)


def _resources(state, pipe):
    import torch

    comps = state["profile"].components.values()
    total = sum(c.size for c in comps)
    # Count what this pipeline owns on CUDA right now, deduplicating shared views.
    on_gpu = {}
    for c in comps:
        on_gpu.update(_storages(getattr(pipe, c.name), device="cuda"))
    gpu_weights = min(total, sum(on_gpu.values()) / GIB)
    layout = state.get("layout")
    if layout is not None:
        spool = layout.spool_gib
    else:
        spool = sum(c.size for c in comps if c.disk_safe) if state.get("mode") == "group_disk" else 0.
    owned = min(max(0., _anonymous_gib() - state["anon_before"]), max(0., total - gpu_weights - spool))
    gpu, ram = available_memory(h3_telemetry.sample(torch), gpu_weights=gpu_weights, host_weights=owned)
    root = SPOOL if SPOOL.exists() else Path("/content")
    return Resources(gpu, ram, shutil.disk_usage(root).free / GIB + spool)


def _cuda_ready(torch_mod) -> bool:
    return bool(torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized())


def _buffers_to(module, device) -> None:
    moved = {}
    for child in module.modules():
        for key, buf in child._buffers.items():
            if buf is not None:
                if id(buf) not in moved:
                    moved[id(buf)] = buf.to(device)
                child._buffers[key] = moved[id(buf)]


def _has_device_tensors(module, device_type: str) -> bool:
    return any(t.device.type == device_type for t in chain(module.parameters(), module.buffers()))


def _offload_stranded_groups(module, onload_device) -> None:
    """Offload any Diffusers ModuleGroup that remained on onload_device (e.g. skipped prefetch branch)."""
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING

    seen = set()
    for child in module.modules():
        reg = getattr(child, "_diffusers_hook", None)
        hook = reg.get_hook(_GROUP_OFFLOADING) if reg is not None else None
        if hook is None or id(hook.group) in seen:
            continue
        seen.add(id(hook.group))
        group = hook.group
        if group.offload_to_disk_path is not None:
            continue
        on_target = any(
            t.device.type == onload_device.type
            for t in chain(
                *(m.parameters() for m in group.modules),
                *(m.buffers() for m in group.modules),
                group.parameters,
                group.buffers,
            )
        )
        if on_target:
            group.offload_()


def _remove_group_hooks(module, *, discard: bool) -> None:
    """Safely detach Diffusers group offloading hooks, restoring CPU shadows when discard=False."""
    from diffusers.hooks import HookRegistry
    from diffusers.hooks.group_offloading import (
        _GROUP_OFFLOADING,
        _LAYER_EXECUTION_TRACKER,
        _LAZY_PREFETCH_GROUP_OFFLOADING,
    )

    if not discard:
        restored = set()
        for child in module.modules():
            reg = getattr(child, "_diffusers_hook", None)
            hook = reg.get_hook(_GROUP_OFFLOADING) if reg is not None else None
            if hook is not None and id(hook.group) not in restored:
                restored.add(id(hook.group))
                hook.group.offload_()
    registry = HookRegistry.check_if_exists_or_initialize(module)
    for hook_name in (_GROUP_OFFLOADING, _LAZY_PREFETCH_GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER):
        registry.remove_hook(hook_name, recurse=True)


def _verify_clean_module(name: str, module) -> None:
    """Assert zero residual accelerate/diffusers offload hooks and zero CUDA/meta leaks."""
    from diffusers.hooks.group_offloading import (
        _GROUP_OFFLOADING,
        _LAYER_EXECUTION_TRACKER,
        _LAZY_PREFETCH_GROUP_OFFLOADING,
    )

    group_names = (_GROUP_OFFLOADING, _LAZY_PREFETCH_GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER)
    for sub_name, sub in module.named_modules():
        if hasattr(sub, "_hf_hook"):
            raise RuntimeError(f"组件 {name}.{sub_name} 仍残留 Accelerate 钩子")
        reg = getattr(sub, "_diffusers_hook", None)
        if reg is not None:
            for gname in group_names:
                if reg.get_hook(gname) is not None:
                    raise RuntimeError(f"组件 {name}.{sub_name} 仍残留 Diffusers 分组卸载钩子 {gname}")
    for t in chain(module.parameters(), module.buffers()):
        if t.device.type == "meta":
            raise RuntimeError(f"组件 {name} 拆钩后仍存在 meta 张量")
        if t.device.type == "cuda":
            raise RuntimeError(f"组件 {name} 拆钩后仍有张量滞留 CUDA")


class ImageLayout:
    """Generic per-component placement coordinator & in-place lifecycle owner for Diffusers pipelines."""

    def __init__(self, pipe, profile: Profile, placement: ImagePlacement, device: str = "cuda"):
        import torch

        self.torch = torch
        self.pipe = pipe
        self.profile = profile
        self.placement = _coerce_placement(placement, profile)
        self.device = torch.device(device)
        self.policies: dict[str, str] = self.placement.policy_map()
        self.modules = {name: getattr(pipe, name) for name in profile.components}
        self.sequential: bool = self.placement.mode == "sequential"
        self.stage_hooked: list[str] = []
        self.grouped: dict[str, str] = {}
        self.spool_dirs: list[Path] = []
        self.active: str | None = None
        self.full_shadow: dict = {}
        self._trace: StagePeaks | None = None
        self._stages_for: dict[str, set[str]] = {
            name: {stage for stage, _ in profile.adapter.targets(c, self.modules[name])}
            for name, c in profile.components.items()
        }
        self._closed: bool = False
        self._install()

    @property
    def placement_key(self) -> tuple:
        return self.placement.placement_key

    @property
    def spool_gib(self) -> float:
        return sum(
            self.profile.components[n].size
            for n, kind in self.grouped.items()
            if kind == "group_disk"
        )

    def can_reconfigure_in_place(self) -> bool:
        return "group_disk" not in self.grouped.values()

    def bind_trace(self, trace: StagePeaks | None) -> None:
        self._trace = trace

    def _install(self) -> None:
        torch = self.torch
        if self.sequential:
            try:
                self.pipe.enable_sequential_cpu_offload(device=str(self.device))
            except (NotImplementedError, ValueError) as exc:
                reason = str(exc)
                traceback.clear_frames(exc.__traceback__)
                raise UnsupportedPlacement(reason, failed_policies=(("*", "sequential"),)) from None
            return

        # Fast path: all-resident placement needs zero stage hooks.
        if all(p == "resident" for p in self.policies.values()):
            try:
                self.pipe.to(self.device)
            except (NotImplementedError, ValueError) as exc:
                reason = str(exc)
                traceback.clear_frames(exc.__traceback__)
                failed = tuple((n, "resident") for n in self.policies)
                raise UnsupportedPlacement(reason, failed_policies=failed) from None
            return

        use_stream = self.device.type != "cpu"
        install_error: tuple[str, tuple[tuple[str, str], ...]] | None = None
        try:
            # Phase 1: Install inner Diffusers group offloading hooks and resident/CPU placement.
            for name, policy in self.policies.items():
                mod = self.modules[name]
                comp = self.profile.components[name]
                if policy == "resident":
                    mod.to(self.device)
                elif policy == "full":
                    if self.device.type != "cpu" and _has_device_tensors(mod, self.device.type):
                        mod.to("cpu")
                elif policy in ("group_cpu", "group_disk"):
                    from diffusers.hooks import apply_group_offloading

                    kwargs: dict = {}
                    if comp.group == "block_level":
                        kwargs["num_blocks_per_group"] = 1
                    if use_stream:
                        kwargs["use_stream"] = True
                        kwargs["low_cpu_mem_usage"] = True
                        kwargs["record_stream"] = False
                    if policy == "group_disk":
                        disk_dir = SPOOL / name
                        shutil.rmtree(disk_dir, ignore_errors=True)
                        disk_dir.mkdir(parents=True, exist_ok=True)
                        self.spool_dirs.append(disk_dir)
                        kwargs["offload_to_disk_path"] = str(disk_dir)
                    try:
                        apply_group_offloading(
                            mod,
                            onload_device=self.device,
                            offload_device=torch.device("cpu"),
                            offload_type=comp.group,
                            **kwargs,
                        )
                    except (NotImplementedError, ValueError) as exc:
                        install_error = (str(exc), ((name, policy),))
                        traceback.clear_frames(exc.__traceback__)
                        break
                    self.grouped[name] = policy

            # Phase 2: Attach outermost generic stage-exclusive ModelHook (strictly after group hooks).
            if install_error is None and not self.profile.nested_components:
                from accelerate.hooks import ModelHook, add_hook_to_module
                from accelerate.utils import send_to_device

                owner = self
                target_device = self.device
                for name, policy in self.policies.items():
                    if name in self.profile.sequential_resident:
                        continue
                    mod = self.modules[name]
                    skip_keys = getattr(mod, "_skip_keys", None)
                    is_grouped = policy in ("group_cpu", "group_disk")

                    class _StageHook(ModelHook):
                        execution_device = target_device

                        def pre_forward(
                            self,
                            module,
                            *args,
                            _name=name,
                            _skip=skip_keys,
                            _grouped=is_grouped,
                            **kwargs,
                        ):
                            owner.activate(_name)
                            # Grouped modules already route args/kwargs in GroupOffloadingHook.pre_forward;
                            # @apply_forward_hook on VAE encode/decode passes empty args/kwargs.
                            if _grouped or (not args and not kwargs):
                                return args, kwargs
                            return (
                                send_to_device(args, self.execution_device),
                                send_to_device(kwargs, self.execution_device, skip_keys=_skip),
                            )

                    add_hook_to_module(mod, _StageHook())
                    self.stage_hooked.append(name)
        except BaseException:
            self.close(discard=True)
            raise

        if install_error is not None:
            reason, failed = install_error
            self.close(discard=True)
            raise UnsupportedPlacement(reason, failed_policies=failed)

    def activate(self, name: str) -> None:
        if name == self.active:
            return
        if self.active is not None:
            trace = self._trace
            if trace is not None and trace.stage in self._stages_for.get(self.active, ()):
                trace.finish()
            self.release()
            if trace is not None:
                trace.on_component_evicted()
        self.active = name
        if self.policies.get(name) != "full" or self.device.type == "cpu":
            return
        torch = self.torch
        module = self.modules[name]
        params = list(module.parameters())
        try:
            if all(type(t) in (torch.nn.Parameter, torch.Tensor) for t in params):
                self.full_shadow = {t: t.detach() for t in params}
                for t, cpu in self.full_shadow.items():
                    t.data = cpu.to(self.device)
                _buffers_to(module, self.device)
            else:
                module.to(self.device)
        except BaseException:
            self.release()
            raise

    def release(self, *, all_groups: bool = False) -> None:
        torch = self.torch
        evicted = False
        if self.active is not None:
            name = self.active
            policy = self.policies.get(name)
            module = self.modules[name]
            if policy == "full":
                if self.full_shadow:
                    if self.device.type == "cuda" and _cuda_ready(torch):
                        torch.cuda.current_stream().synchronize()
                    for t, cpu in self.full_shadow.items():
                        t.data = cpu
                    self.full_shadow.clear()
                    _buffers_to(module, "cpu")
                    evicted = True
                elif self.device.type != "cpu":
                    module.to("cpu")
                    evicted = True
            elif policy == "group_cpu" and self.device.type != "cpu":
                _offload_stranded_groups(module, self.device)
                evicted = True
            self.active = None

        if all_groups and self.device.type != "cpu":
            for name, kind in self.grouped.items():
                if kind == "group_cpu":
                    _offload_stranded_groups(self.modules[name], self.device)

        if evicted and self.device.type == "cuda" and _cuda_ready(torch):
            torch.cuda.empty_cache()

    def close(self, *, discard: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._trace = None
        torch = self.torch

        if discard:
            self.active = None
            self.full_shadow.clear()
            for name in reversed(self.stage_hooked):
                try:
                    from accelerate.hooks import remove_hook_from_module

                    remove_hook_from_module(self.modules[name], recurse=False)
                except (ImportError, RuntimeError, AttributeError):
                    pass
            for name in list(self.grouped):
                try:
                    _remove_group_hooks(self.modules[name], discard=True)
                except (ImportError, RuntimeError, AttributeError):
                    pass
            self.stage_hooked.clear()
            self.grouped.clear()
            for spool_dir in self.spool_dirs:
                shutil.rmtree(spool_dir, ignore_errors=True)
            self.spool_dirs.clear()
            return

        if not self.can_reconfigure_in_place():
            raise RuntimeError("当前放置包含磁盘分组卸载（group_disk），需重载管线权重")

        # Step 1: Release active full component and any stranded group tensors.
        self.release(all_groups=True)

        # Step 2: Detach sequential CPU offload hooks (restores meta tensors from weights_map to CPU).
        if self.sequential:
            remove_all = getattr(self.pipe, "remove_all_hooks", None)
            if callable(remove_all):
                remove_all()
            else:
                from accelerate.hooks import remove_hook_from_module

                for mod in self.modules.values():
                    remove_hook_from_module(mod, recurse=True)
            if hasattr(self.pipe, "_all_hooks"):
                self.pipe._all_hooks = []
            self.sequential = False

        # Step 3 (STRICT LIFO — outer before inner): Remove StageHooks first so module.forward
        # is restored to the inner Diffusers wrapper before HookRegistry restores original forward.
        if self.stage_hooked:
            from accelerate.hooks import remove_hook_from_module

            for name in reversed(self.stage_hooked):
                remove_hook_from_module(self.modules[name], recurse=False)
            self.stage_hooked.clear()

        # Step 4 (INNER): Synchronize streams, offload all groups to CPU, remove Diffusers hooks.
        if self.grouped:
            if self.device.type == "cuda" and _cuda_ready(torch):
                torch.cuda.synchronize()
            for name in list(self.grouped):
                _remove_group_hooks(self.modules[name], discard=False)
            self.grouped.clear()

        # Step 5: Move any resident components (or stray CUDA buffers) back to CPU.
        for mod in self.modules.values():
            if _has_device_tensors(mod, "cuda"):
                mod.to("cpu")

        # Step 6: Verify zero residual hooks, zero meta tensors, and zero CUDA leaks.
        for name, mod in self.modules.items():
            _verify_clean_module(name, mod)

        for spool_dir in self.spool_dirs:
            shutil.rmtree(spool_dir, ignore_errors=True)
        self.spool_dirs.clear()

        gc.collect()
        if self.device.type == "cuda" and _cuda_ready(torch):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except (RuntimeError, AttributeError):
                pass


def _apply(pipe, profile, placement, device="cuda"):
    return ImageLayout(pipe, profile, placement, device=device)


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

    def on_component_evicted(self):
        import torch

        torch.cuda.reset_peak_memory_stats()

    def hooks(self, pipe, profile, handles):
        for name, c in profile.components.items():
            for stage, part in profile.adapter.targets(c, getattr(pipe, name)):
                handles.append(part.register_forward_pre_hook(lambda _m, _x, name=stage: self.enter(name)))


def _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits, unsupported):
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
        bucket = (
            key,
            tuple((x["repo_id"], x.get("revision"), x["weight_name"], x["scale"]) for x in loras),
            shape_bucket(shape),
            round(hw.gpu),
        )
        history = cache.setdefault("image_history", {})
        if bucket not in history and len(history) >= 32:
            del history[next(iter(history))]
        record = history.setdefault(bucket, {"failed": set(), "observations": {}, "unsupported": set(), "limits": {}})
        record.setdefault("unsupported", set())
        record.setdefault("limits", {})
        effective_limits = dict(record["limits"])
        for sname, ceiling in (limits or {}).items():
            effective_limits[sname] = min(effective_limits.get(sname, math.inf), ceiling)
        best = choose(
            shape,
            hw,
            profile,
            excluded=excluded.union(record["failed"]),
            limits=effective_limits,
            observations=record["observations"],
            allow_disk=not loras,
            unsupported=unsupported.union(record["unsupported"]),
            previous=state.get("signature"),
        )
        current_key = state.get("placement_key")
        if current_key is None and state.get("mode") is not None:
            current_key = _coerce_placement(state["mode"], profile).placement_key
        if current_key is None or current_key == best.placement.placement_key:
            break

        old_layout = state.get("layout")
        old_mode = state.get("mode") or state.get("signature") or "unknown"
        if old_layout is not None and old_layout.can_reconfigure_in_place():
            try:
                old_layout.close(discard=False)
            except Exception as exc:
                reason_exc = str(exc)
                traceback.clear_frames(exc.__traceback__)
                print(f"原地切换显存放置回退重载（{old_mode} → {best.placement.mode}：{reason_exc}）", flush=True)
                cache["_clear_reason"] = f"同模型原地切换显存放置失败（{old_mode} → {best.placement.mode}），释放并重载权重…"
                worker._clear_cache()
            else:
                state["layout"] = None
                state["mode"] = None
                state["placement_key"] = None
                print(f"同模型切换显存放置：{old_mode} → {best.placement.mode}（复用已加载权重）", flush=True)
                continue
        else:
            if old_layout is not None and not old_layout.can_reconfigure_in_place():
                cache["_clear_reason"] = f"原放置含磁盘卸载（{old_mode}），释放并重载权重以切换至 {best.placement.mode}…"
            else:
                cache["_clear_reason"] = f"切换显存放置（{old_mode} → {best.placement.mode}），释放并重载权重…"
            worker._clear_cache()

    attempt.update(candidate=best, record=record, variants=profile.variants)
    pipe = cache["pipe"]
    print(
        f"Auto Offload V2 · {model} {shape.width}×{shape.height}，{len(shape.refs)} 张参考图，"
        f"计划 {best.placement.signature}，预计峰值 {best.gpu:.1f} / 可用 {hw.gpu:.1f} GiB",
        flush=True,
    )
    if state.get("mode") is None:
        try:
            layout = _apply(pipe, profile, best.placement)
        except UnsupportedPlacement:
            raise
        except (NotImplementedError, ValueError) as exc:
            # Capabilities differ across checkpoint implementations and library
            # versions. This catch is confined to hook installation.
            reason = str(exc)
            traceback.clear_frames(exc.__traceback__)
            raise UnsupportedPlacement(reason) from None
        state["layout"] = layout
        state["mode"] = best.placement.mode
        state["placement_key"] = best.placement.placement_key
    trace = attempt["trace"]
    layout = state.get("layout")
    handles = []
    try:
        if layout is not None:
            layout.bind_trace(trace)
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
        if layout is not None:
            layout.bind_trace(None)
            try:
                layout.release(all_groups=True)
            except Exception:
                pass


def run(worker, model, job, token, shape, generate):
    import torch

    excluded, limits, unsupported = set(), {}, set()
    last_error = None
    oom_count = 0
    while oom_count < 3:
        attempt = {"trace": StagePeaks()}
        try:
            return _attempt(worker, shape, model, job, token, generate, attempt, excluded, limits, unsupported)
        except torch.OutOfMemoryError as exc:
            oom_count += 1
            last_error = str(exc)
            traceback.clear_frames(exc.__traceback__)
        except UnsupportedPlacement as exc:
            placement = attempt["candidate"].placement
            failed_policies = exc.failed_policies
            reason = str(exc)
            traceback.clear_frames(exc.__traceback__)
            worker._CACHE["_clear_reason"] = f"{model} 不支持 {placement.mode}，释放并重新选择显存方案…"
            worker._clear_cache()
            if failed_policies:
                attempt["record"]["unsupported"].update(failed_policies)
                unsupported.update(failed_policies)
            else:
                failed = {
                    ImagePlacement(placement.mode, variant, placement.policies).signature
                    for variant in attempt["variants"]
                }
                attempt["record"]["failed"].update(failed)
                excluded.update(failed)
            print(f"{model} 不支持 {placement.mode}：{reason}，重新选择显存方案", flush=True)
            continue
        except NoImagePlan as exc:
            traceback.clear_frames(exc.__traceback__)
            worker._CACHE["_clear_reason"] = f"{model} 无可行显存方案，释放缓存…"
            worker._clear_cache()
            if last_error:
                raise torch.OutOfMemoryError(f"{last_error}；{exc}") from None
            raise
        except (Exception, KeyboardInterrupt) as exc:
            traceback.clear_frames(exc.__traceback__)
            worker._CACHE["_clear_reason"] = f"{model} 生成中止，释放显存…"
            worker._clear_cache()
            raise
        worker._CACHE["_clear_reason"] = f"{model} 显存不足，释放失败管线…"
        worker._clear_cache()  # First leave the OOM handler so its traceback cannot pin activations.
        candidate = attempt.get("candidate")
        if candidate is None:
            break
        stage = attempt["trace"].stage
        stages = {**candidate.stage_gib, "placement": candidate.gpu}
        reject_stage(excluded, limits, candidate.placement.signature, stages, stage)
        rec_limits = attempt["record"].setdefault("limits", {})
        reject_stage(attempt["record"]["failed"], rec_limits, candidate.placement.signature, stages, stage)
        print(f"{model} {stage} 显存不足，已释放失败管线并排除 {candidate.placement.signature}", flush=True)
    raise torch.OutOfMemoryError(last_error)
