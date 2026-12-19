"""Pure single-device planning. Sizes and bandwidths use binary GiB."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import chain, product
import math
from typing import Protocol

if __package__:
    from . import model_registry
else:
    import model_registry


GIB = 1024 ** 3
PRECISIONS = model_registry.H3_VIDEO.precisions
_TIMING = model_registry.H3_TIMING
_H3_SPEC = model_registry.MODEL_SPECS_BY_ID[model_registry.DEFAULT_VIDEO_MODEL_ID]
_H3_QUERY_WIDTH = _H3_SPEC.required_width("query_width")
_H3_ATTN_WIDTH = _H3_SPEC.required_width("attention_width")
_H3_FFN_WIDTH = _H3_SPEC.required_width("ffn_width")


def collect_storage_bytes(module, *, recurse=True, device=None):
    """Return ``{storage_key: unique_nbytes}`` for a module's parameters and buffers.

    Handles torchao tensor subclasses (``__tensor_flatten__``), tied/shared storages,
    overlapping views, meta tensors, and opaque/quantized storage fallbacks.
    """
    spans = {}

    def count(t):
        if t is None or getattr(t, "is_meta", False):
            return
        flatten = getattr(t, "__tensor_flatten__", None)
        if flatten is not None:
            names, _ = flatten()
            for name in names:
                count(getattr(t, name))
            return
        if device is not None and t.device.type != device:
            return
        if not t.numel():
            return
        try:
            storage = t.untyped_storage()
            size = t.element_size()
            start = t.storage_offset() * size
            length = (1 + sum((n - 1) * stride for n, stride in zip(t.shape, t.stride()))) * size
            spans.setdefault((t.device, storage.data_ptr()), []).append((start, start + length))
        except (RuntimeError, NotImplementedError, AttributeError):
            spans.setdefault(id(t), []).append((0, t.numel() * t.element_size()))

    for tensor in chain(module.parameters(recurse=recurse), module.buffers(recurse=recurse)):
        count(tensor)

    result = {}
    for key, segments in spans.items():
        total = 0
        previous = 0
        for start, end in sorted(segments):
            total += max(0, end - max(start, previous))
            previous = max(previous, end)
        result[key] = total
    return result


@dataclass(frozen=True)
class Resources:
    gpu: float
    ram: float
    disk: float
    h2d: float = 16.0
    disk_read: float = 1.2
    overlap: float = 0.0
    gemm_tflops: float = 300.
    attention_tflops: float = 250.
    mapped_origins: tuple[str, ...] = ()
    pageable_h2d: float = 9.
    host_copy: float = 12.


def available_memory(snapshot, *, gpu_weights=0., host_weights=0.):
    """Budget only free memory, reusable allocator blocks and weights owned by this layout."""
    allocated = snapshot["allocated"]
    gpu = snapshot["gpu_free"] + max(0., snapshot["reserved"] - allocated) + min(allocated, gpu_weights)
    host = snapshot["host_free"] + max(0., host_weights)
    return min(snapshot["gpu_total"], gpu), min(snapshot["host_total"], host)


@dataclass(frozen=True)
class Stage:
    """One operation, its transient GiB, and components which can overlap under CPU hooks."""
    name: str
    component: str
    activation: float
    overlap: tuple[str, ...] = ()


def reject_stage(excluded, limits, signature, stage_gib, stage, *, margin=0.):
    excluded.add(signature)
    if stage in stage_gib:
        limits[stage] = min(limits.get(stage, math.inf), stage_gib[stage] - margin)


@dataclass(frozen=True)
class H3Shape:
    width: int
    height: int
    frames: int
    steps: int
    images: tuple[tuple[int, int], ...] = ()
    video: tuple[int, int, int, float] | None = None  # original width, height, frames, fps
    text: int = 128
    workflow: str = "ref2va"

    def __post_init__(self):
        if min(self.width, self.height, self.frames) <= 0 or self.width % 32 or self.height % 32:
            raise ValueError("H3 画幅必须是 32 的正整数倍，帧数必须为正")
        if any(w < 1 or h < 1 for w, h in self.images):
            raise ValueError("参考图的尺寸无效")
        if self.video and (min(self.video) <= 0 or not math.isfinite(self.video[3])):
            raise ValueError("参考视频几何或帧率无效")

    def features(self) -> dict:
        aligned = _TIMING.round_up(self.frames)
        rows = (self.width // 32) * (self.height // 32)
        latent_frames = (aligned - _TIMING.offset) // _TIMING.step * 5 + 2
        visual = reference = 0
        media = 0.0
        for w, h in self.images:
            scale = 2048 / min(w, h) if self.workflow == "ref2va" else min(self.width / w, self.height / h)
            grid = max(1, round(w * scale / 32)) * max(1, round(h * scale / 32))
            visual += grid
            reference += grid if self.workflow == "ref2va" else rows
            media += max(w * h, grid * 1024) * 6 / GIB
        if self.video:
            w, h, count, fps = self.video
            effective = min(aligned, max(1, round(count * _TIMING.fps / fps)))
            # Released H3 caps the conditioning canvas area independently per video.
            scale = min(768 / min(w, h), math.sqrt((768 * 1344) / (w * h)))
            ref_rows = max(1, round(w * scale / 32)) * max(1, round(h * scale / 32))
            visual += math.ceil(effective / _TIMING.fps) * ref_rows
            reference += (max(0, math.ceil((effective - _TIMING.offset) / _TIMING.step)) * 5 + 2) * ref_rows
            media += (count * w * h * 6 + effective * ref_rows * 1024 * 6) / GIB
        enc = max(1, self.text + visual)
        audio_rows = math.ceil(aligned / _TIMING.fps * 80) * (2 if self.video else 1)
        return dict(frames=aligned, evaluations=max(1, self.steps - 1), enc=enc, den=latent_frames * rows + reference + enc + audio_rows,
                    media_gib=round(media, 3))


@dataclass(frozen=True)
class Placement:
    precision: str
    encoder: str
    denoiser: str
    keep: int
    chunk: int

    @property
    def signature(self):
        return f"{self.precision}/{self.encoder}/{self.denoiser}/{self.keep}/{self.chunk}"


class PlanPlacement(Protocol):
    @property
    def signature(self) -> str: ...


@dataclass(frozen=True)
class Candidate:
    placement: PlanPlacement
    gpu: float
    ram: float
    disk: float
    seconds: float
    transfer_gib: float
    disk_read_gib: float
    stage_gib: dict
    time_s: dict


def fastest_feasible(candidates, resources, *, reserve, previous=None, excluded=(), observations=None,
                     measured_time=()):
    """Common decision rule for adapter-produced plans. Stage names and model geometry are opaque."""
    observations = observations or {}
    feasible = []
    for candidate in candidates:
        if excluded and candidate.placement.signature in excluded:
            continue
        history = observations.get(candidate.placement.signature) if observations else None
        corrected = candidate.gpu
        if history and history.get("excess_by_stage"):
            by_stage = history["excess_by_stage"]
            for stage, value in candidate.stage_gib.items():
                corrected = max(corrected, value + by_stage.get(stage, 0.))
        else:
            # Keep checking adapters whose aggregate peak may omit a stage.
            for value in candidate.stage_gib.values():
                if value > corrected:
                    corrected = value
            if history:
                corrected += history.get("excess", 0.)
        if (corrected + reserve <= resources.gpu
                and candidate.ram <= resources.ram and candidate.disk * 1.06 <= resources.disk):
            feasible.append(candidate)
    if not feasible:
        return None, []
    feasible.sort(key=lambda c: (c.seconds, c.gpu))
    best = feasible[0]
    if previous is None:
        return best, feasible
    incumbent = next((c for c in feasible if c.placement.signature == previous), None)
    if incumbent:
        # A memory residual survives unmatched load transitions, but it is not a timing sample.
        known = set(measured_time) | {sig for sig, obs in observations.items() if obs.get("count", 0) > 0}
        optimistic_alternative = (previous in known and best.placement.signature not in known
                                  and best.transfer_gib >= incumbent.transfer_gib
                                  and best.disk_read_gib >= incumbent.disk_read_gib)
        if optimistic_alternative or incumbent.seconds <= 1.015 * best.seconds:
            best = incumbent
    return best, feasible


def h3_activation(enc: int, den: int, chunk: int, capture: bool) -> tuple[float, float]:
    # Full hidden-state recording and a single requested layer have different lifetimes.
    mlp_e = 4 * (min(enc, chunk) if chunk else enc) * 25600 + (enc * 5120 if chunk else 0)
    e = 2.0 + 1.15 * (mlp_e + (8 if capture else 71) * enc * 5120) * 2 / GIB
    ffn = 4 * den * _H3_FFN_WIDTH if not chunk else 4 * min(den, chunk) * _H3_FFN_WIDTH + den * _H3_QUERY_WIDTH
    qkv = 3.5 * den * _H3_ATTN_WIDTH
    d = 2.5 + 1.15 * (max(ffn, qkv) + 6 * den * _H3_QUERY_WIDTH) * 2 / GIB
    return e, d


def placement_options(encoders, denoisers, usable, activation, fixed, block, count, has_lora):
    for encoder, denoiser in product(encoders, denoisers):
        if (encoder == "resident") != (denoiser == "resident") or (denoiser == "disk" and has_lora):
            continue
        if denoiser == "partial":
            maximum = min(count - 1, math.floor((usable - activation - fixed - 2 * block) / block))
            for keep in range(maximum, max(2, count // 7) - 1, -1):
                yield encoder, denoiser, keep
        else:
            yield encoder, denoiser, count if denoiser in ("resident", "full") else 0


def _host_budget(em, dm, ew, dw, vae, block, room, convert_peak, mapped_origins):
    """Within a precision the host footprint is independent of FFN chunk and resident block count."""
    e_disk = ew if em == "disk" else 0.
    d_disk = dw if dm == "disk" else 0.
    disk = ((0. if "encoder" in mapped_origins else e_disk) +
            (0. if "denoiser" in mapped_origins else d_disk))
    cpu_weights = ew + dw + vae - e_disk - d_disk
    pin = 0 if em in ("full", "resident") and dm in ("full", "resident") else max(2 * block, 2.)
    # A disk-bound component must still fit during construction.
    cold_load = max(e_disk, d_disk, cpu_weights)
    ram = max(room + cpu_weights + pin, 3. + cold_load, room + convert_peak)
    return ram, disk, e_disk, d_disk


class InfeasiblePlanError(ValueError):
    """Structured infeasibility error exposing which resource axes blocked all candidates."""

    def __init__(self, message: str, *, bottlenecks: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.bottlenecks = bottlenecks


def _diagnose_infeasible(
    evaluated: list[tuple[float, float, float]],
    hw: Resources,
    usable: float,
    failures: set[str],
) -> InfeasiblePlanError:
    """Build a generic, quantitative infeasibility diagnosis from all evaluated candidates."""
    avail = f"当前可用显存 {hw.gpu:.1f} GiB / 预算 {usable:.1f} GiB / 主存 {hw.ram:.1f} GiB / 磁盘 {hw.disk:.1f} GiB"
    if not evaluated:
        reasons = "、".join(sorted(failures) or ["已用尽允许的候选"])
        return InfeasiblePlanError(f"H3 无可行计划：{reasons}（{avail}）")

    gpu_only = [g for g, r, d in evaluated if g > usable and r <= hw.ram and d <= hw.disk]
    ram_only = [r for g, r, d in evaluated if g <= usable and r > hw.ram and d <= hw.disk]
    disk_only = [d for g, r, d in evaluated if g <= usable and r <= hw.ram and d > hw.disk]

    single_parts: list[str] = []
    bottlenecks: list[str] = []
    if disk_only:
        bottlenecks.append("disk")
        single_parts.append(f"落盘空间不足（最低需 {min(disk_only):.1f} GiB，当前可用 {hw.disk:.1f} GiB）")
    if ram_only:
        bottlenecks.append("ram")
        label = "按当前磁盘余量最低需" if disk_only else "最低需"
        single_parts.append(f"主存不足（{label} {min(ram_only):.1f} GiB，当前可用 {hw.ram:.1f} GiB）")
    if gpu_only:
        bottlenecks.append("gpu")
        single_parts.append(f"显存不足（阶段峰值最低需 {min(gpu_only):.1f} GiB，可用预算 {usable:.1f} GiB）")
    if single_parts:
        return InfeasiblePlanError(
            f"H3 无可行计划：{' 或 '.join(single_parts)}；{avail}",
            bottlenecks=tuple(bottlenecks),
        )

    def _miss_key(item: tuple[float, float, float]) -> tuple[int, float]:
        g, r, d = item
        g_gap, r_gap, d_gap = max(0., g - usable), max(0., r - hw.ram), max(0., d - hw.disk)
        axes = int(g_gap > 0) + int(r_gap > 0) + int(d_gap > 0)
        rel = g_gap / max(1., usable) + r_gap / max(1., hw.ram) + d_gap / max(1., hw.disk)
        return (axes, rel)

    best_g, best_r, best_d = min(evaluated, key=_miss_key)
    parts: list[str] = []
    if best_g > usable:
        bottlenecks.append("gpu")
        parts.append(f"显存不足（阶段峰值最低需 {best_g:.1f} GiB，可用预算 {usable:.1f} GiB）")
    if best_r > hw.ram:
        bottlenecks.append("ram")
        parts.append(f"主存不足（最低需 {best_r:.1f} GiB，当前可用 {hw.ram:.1f} GiB）")
    if best_d > hw.disk:
        bottlenecks.append("disk")
        parts.append(f"落盘空间不足（最低需 {best_d:.1f} GiB，当前可用 {hw.disk:.1f} GiB）")
    if not parts:
        parts = sorted(failures) or ["已用尽允许的候选"]
    return InfeasiblePlanError(
        f"H3 无可行计划：{'、'.join(parts)}；{avail}",
        bottlenecks=tuple(bottlenecks),
    )


def choose_plan(shape: H3Shape, hw: Resources, *, mode="auto", precision="bf16", cached=None,
                measured=None, capture=True, allow_partial=True, has_lora=False, retry=0,
                rejected=(), feedback=None, block_count=50, safety_gib=0.0, resolved=None, step_samples=None,
                stage_limits=None) -> dict:
    """Return the fastest admissible candidate and the inputs needed to audit it."""
    if shape.steps < 2:
        raise ValueError("H3 至少需要两个 sigma 网格点")
    inputs = (hw.gpu, hw.ram, hw.h2d, hw.disk_read, hw.pageable_h2d, hw.host_copy, hw.gemm_tflops, hw.attention_tflops)
    if not all(math.isfinite(v) and v > 0 for v in inputs) or not math.isfinite(hw.disk) or hw.disk < 0:
        raise ValueError("缺少可用 GPU、主存或磁盘预算")
    if precision not in PRECISIONS or mode not in ("auto", "none", "component", "group"):
        raise ValueError("未知的精度或卸载模式")
    features = shape.features()
    for dim in ("enc", "den"):
        if resolved and resolved.get(dim):
            features[dim] = resolved[dim]
    rows, enc, evaluations = features["den"], features["enc"], features["evaluations"]
    reserve = max(3.5, hw.gpu * .08) + max(0, safety_gib)
    usable = hw.gpu - reserve
    room = max(4., hw.ram * .055) + features["media_gib"]
    measured = measured or {}
    feedback = feedback or {}
    step_samples = step_samples or {}
    prior = (cached or {}).get("precision")
    old = (cached or {}).get("signature")
    grouped = "group_files" in ((cached or {}).get("disk_backing") or {}).values()
    # Dense projections, SwiGLU and full attention share the same packed sequence across placements.
    projection_flops = 2 * rows * (4 * _H3_QUERY_WIDTH * _H3_ATTN_WIDTH + 3 * _H3_QUERY_WIDTH * _H3_FFN_WIDTH)
    attention_flops = 4 * rows * rows * _H3_ATTN_WIDTH
    base_step = .45 + block_count * (projection_flops / (hw.gemm_tflops * 1e12)
                                    + attention_flops / (hw.attention_tflops * 1e12))
    encode = 2. + (enc / 1000) ** 1.3
    output = 1. + features["frames"] / _TIMING.fps
    av = 4 + (shape.width * shape.height / (1280 * 768)) * 4.5 + features["media_gib"] * .6
    chunks = []
    for chunk in (0, 16384, 8192, 4096):
        if (chunk and max(rows, enc) <= chunk) or (retry and not chunk and max(rows, enc) > 4096):
            continue
        step_compute = base_step * (1 + (.035 * (16384 / chunk) ** .45 if chunk else 0))
        chunks.append((chunk, *h3_activation(enc, rows, chunk, capture), step_compute))
    hits = []
    failures = set()
    evaluated: list[tuple[float, float, float]] = []
    precisions = PRECISIONS[:-1] if precision == "auto_int8" else (precision,)
    for quality in precisions:
        qe = quality in ("int8_encoder", "int8_both")
        qd = quality in ("int8_denoiser", "int8_both")
        if qd and has_lora:
            failures.add("去噪器 INT8 与当前 LoRA 组合未经验证")
            continue
        sizes = measured.get(quality, {})
        ew = sizes.get("text_encoder", 35.7 if qe else 62.1)
        # The portable INT8 recipe retains H3's BF16 modulation matrices.
        dw = sizes.get("denoiser", 44.0 if qd else 61.7)
        vae = sizes.get("vae", 5.8)
        block = sizes.get("block", dw * .975 / block_count)
        fixed = max(0., dw - block * block_count)
        converting = prior != quality
        base_convert_peak = max(ew + 62.1 if qe else 0.,
                                dw + 61.7 + (ew if qe else 0.) if qd else 0.)
        host_budgets = {}
        encs = ("full", "cpu") if qe else ("full", "cpu", "disk")
        dens = ("full", "cpu") if qd else ("full", "cpu", "disk")
        if allow_partial and not qd and not has_lora:
            dens += ("partial",)
        if mode == "none":
            encs = dens = ("resident",)
        elif mode == "component":
            encs = dens = ("full",)
        elif mode == "group":
            encs = tuple(x for x in encs if x in ("cpu", "disk"))
            dens = tuple(x for x in dens if x in ("cpu", "disk"))
        elif mode == "auto":
            encs += ("resident",)
            dens += ("resident",)
        for chunk, ae, ad, step_compute in chunks:
            ae += .55 if qe else 0.  # workspace for a dequantized matrix on fallback kernels
            ad += .55 if qd else 0.
            for em, dm, keep in placement_options(encs, dens, usable, ad, fixed, block, block_count, has_lora):
                resident = em == "resident"
                gpu_e = ew if em in ("resident", "full") else max(3.6, ew * .09)
                gpu_d = dw if dm in ("resident", "full") else fixed + (keep + 2) * block
                steady = ew + dw + vae if resident else 0.
                stage = dict(encode=ae + (steady if resident else gpu_e),
                             denoise=ad + (steady if resident else gpu_d),
                             vae=av + (steady if resident else vae))
                gpu = max(stage.values())
                if stage_limits and any(stage[name] >= ceiling for name, ceiling in stage_limits.items()):
                    failures.add("未降低已失败阶段的预计峰值")
                    continue
                pl = Placement(quality, em, dm, keep, chunk)
                signature = pl.signature
                cold = converting or (grouped and old != signature)
                pair = (em, dm, cold)
                if pair not in host_budgets:
                    host_budgets[pair] = _host_budget(em, dm, ew, dw, vae, block, room,
                                                      base_convert_peak if cold else 0., hw.mapped_origins)
                ram, disk, e_disk, d_disk = host_budgets[pair]
                disk_req = disk * 1.06
                observation = feedback.get(signature, {})
                if not rejected or signature not in rejected:
                    eff_gpu = gpu
                    if observation and observation.get("excess_by_stage"):
                        by_stage = observation["excess_by_stage"]
                        for sname, sval in stage.items():
                            eff_gpu = max(eff_gpu, sval + by_stage.get(sname, 0.))
                    elif observation:
                        eff_gpu += observation.get("excess", 0.)
                    evaluated.append((eff_gpu, ram, disk_req))
                if gpu > usable:
                    failures.add("GPU 阶段峰值超预算")
                    continue
                if ram > hw.ram or disk_req > hw.disk:
                    if ram > hw.ram:
                        failures.add("主存不足")
                    if disk_req > hw.disk:
                        failures.add("落盘空间不足")
                    continue
                full_hit = resident and old == signature
                first_den = 0. if full_hit else dw
                tail = (block_count - keep) * block if dm == "partial" else (
                    dw if dm in ("disk", "cpu") else 0.)
                h2d = (0. if full_hit else ew + vae) + first_den + (evaluations - 1) * tail
                disk_read = e_disk + evaluations * d_disk
                transfer_step = tail / hw.h2d + tail / hw.host_copy
                hidden_step = min(tail / hw.h2d, step_compute) * max(0., min(observation.get("overlap", hw.overlap), .95))
                cand_cold_setup = (ew + dw + vae) / 2.0 + (base_convert_peak if cold else 0.) * .35
                setup = cand_cold_setup if cold else 0.
                if old != signature:
                    setup += 1. + disk / hw.disk_read
                swapped_first = min(first_den, tail)
                first = (step_compute + (first_den - swapped_first) / hw.pageable_h2d
                         + swapped_first / hw.h2d + swapped_first / hw.host_copy
                         + d_disk / hw.disk_read + (block_count - keep) * .005)
                steady = step_compute + transfer_step - hidden_step + d_disk / hw.disk_read + (block_count - keep) * .005
                timed = step_samples.get(signature, {})
                # CUDA event envelopes include transfers and stream waits. Replace rather than add them.
                first = timed.get("first", first)
                steady = timed.get("steady", steady)
                enc_cost = ew / hw.pageable_h2d if em in ("resident", "full") else ew / hw.h2d + ew / hw.host_copy
                other_copy = (0. if full_hit else enc_cost + vae / hw.pageable_h2d) + e_disk / hw.disk_read
                est = dict(load=timed.get("load", setup), encode=timed.get("encode", encode + other_copy),
                           first_denoise=first, remaining_denoise=(evaluations - 1) * steady,
                           output=timed.get("output", output))
                seconds = sum(est.values())
                if observation:
                    strength = min(.85, observation["count"] / (observation["count"] + 2))
                    seconds += strength * (observation["seconds"] - seconds)
                hits.append(Candidate(pl, gpu, ram, disk, seconds, h2d, disk_read, stage, est))
    best, feasible = fastest_feasible(hits, hw, reserve=reserve, previous=old,
                                      excluded=rejected, observations=feedback,
                                      measured_time=[k for k, terms in step_samples.items() if terms.get("steady") or terms.get("first")])
    if best is None:
        raise _diagnose_infeasible(evaluated, hw, usable, failures)
    result = asdict(best)
    obs = feedback.get(best.placement.signature, {})
    result.update(signature=best.placement.signature, precision=best.placement.precision, features=features,
                  reserve=round(reserve, 3), candidate_count=len(feasible), capture=capture,
                  resources=asdict(hw), mode=mode, estimate="calibrated" if obs.get("count") else "prior",
                  measured_step_terms=sorted(step_samples.get(best.placement.signature, {})))
    by_stage = obs.get("excess_by_stage", {})
    result["stage_upper_gib"] = {k: round(peak + reserve + (by_stage.get(k, 0.) if by_stage else obs.get("excess", 0.)), 3)
                                 for k, peak in best.stage_gib.items()}
    result["observed_time_range_s"] = obs.get("range_s")
    result["alternatives"] = [dict(signature=c.placement.signature, seconds=round(c.seconds, 1),
                                  gpu_gib=round(c.gpu, 2), ram_gib=round(c.ram, 2))
                              for c in feasible[:3]]
    result["rejection_reasons"] = sorted(failures)
    return result
