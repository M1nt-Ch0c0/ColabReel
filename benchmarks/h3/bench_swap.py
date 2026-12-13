"""Paired CUDA microbenchmark of H3 BlockSwap on a scaled, synthetic BF16 transformer.

git show bae774c2:draw_studio/colab/h3_execution.py > /tmp/old.py
python benchmarks/h3/bench_swap.py --baseline /tmp/old.py --output swap.json
python benchmarks/h3/bench_swap.py --baseline /tmp/old.py --model h3 --width 768 --check-release

The h3 option runs Diffusers' actual MiniMaxH3Transformer3DModel with scaled dimensions,
random weights, and synthetic video, audio and text. No checkpoint or pipeline is loaded.

The old, new static, and new adaptive paths share weights and inputs in one process.
Every six paired trials use all six permutations, alternating forward/reverse orders.
Synthetic admission cap = warm-up baseline allocation peak + 1.15 * max_extra * block size.
Wall time covers swap construction, enter, all forwards, output retention, and leave.
Step times are CUDA event envelopes without a per-step synchronization by the harness.
Steady time is the median after two observation forwards and one transition. The reference,
cache flush, checks, and an untimed warm-up for each implementation are outside timing.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.v, self.proj = (nn.Linear(width, width) for _ in range(4))
        self.gate, self.up = (nn.Linear(width, 3 * width) for _ in range(2))
        self.down = nn.Linear(3 * width, width)
        self.register_buffer("scale", torch.full((width,), 0.25))

    def forward(self, x):
        y = self.norm1(x)
        q, k, v = (p(y).reshape(1, x.size(1), -1, 128).transpose(1, 2) for p in (self.q, self.k, self.v))
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape_as(x))
        y = self.norm2(x)
        return x + self.scale * self.down(F.silu(self.gate(y)) * self.up(y))


class Stack(nn.Module):
    def __init__(self, blocks, width):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.out = nn.LayerNorm(width)

    def forward(self, x):
        for layer in self.transformer_blocks:
            x = layer(x)
        return self.out(x)


def h3_case(args, rows, device):
    from diffusers import MiniMaxH3Transformer3DModel

    # Keep the production head width, both refiner blocks, three input modalities,
    # both output heads and the original mixed FP32/BF16 placement.
    width = args.width
    text_dim = 5120 if width == 5376 else width
    # Full-width layers temporarily occupy twice as much storage before BF16 conversion.
    with torch.device("cpu" if width == 5376 else device):
        model = MiniMaxH3Transformer3DModel(
            num_attention_heads=round(width / 96), attention_head_dim=128, hidden_size=width,
            num_layers=args.blocks, ffn_dim=128 * round(width / 48), text_dim=text_dim,
            time_embed_hidden_dim=width, time_embed_dim=width // 2,
        ).eval().requires_grad_(False)
        for name, child in model.named_children():
            if name not in model._keep_in_fp32_modules:
                child.bfloat16()
    model.to(device)
    with torch.device(device):
        text, audio = max(1, rows // 100), max(1, rows // 87)
        video = rows - text - audio
        idx = torch.arange(rows)
        tags = (idx >= video).long() + (idx >= video + text).long()
        common = dict(
            encoder_hidden_states=torch.randn(1, text, text_dim, dtype=torch.bfloat16),
            timestep_indices=tags, token_tags=tags, return_dict=False,
            position_ids=torch.stack((idx // 960, idx // 40 % 24, idx % 40), dim=1),
            video_indices=idx[:video], text_indices=idx[video:video + text], audio_indices=idx[-audio:],
        )
        inputs = [dict(common, hidden_states=torch.randn(1, video, 96),
                       audio_hidden_states=torch.randn(1, audio, 32),
                       timestep=torch.tensor([s / args.passes, 0., .9 * s / args.passes]))
                  for s in range(args.passes, 0, -1)]
    return model, inputs


def forward(model, x):
    if isinstance(x, dict):
        video, audio = model(**x)
        return torch.cat((video.flatten(), audio.flatten()))
    return model(x)


def weights(model):
    # state_dict omits H3's non-persistent rotary buffer, which also travels to CUDA.
    return (*model.parameters(), *model.buffers())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.BlockSwap


def trial(impl, model, inputs, reference, keep, pressure_at=None, **settings):
    original = [t.data_ptr() for t in weights(model)]
    outputs = torch.empty_like(reference)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in inputs]
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fixed = torch.cuda.memory_allocated()
    start = perf_counter()
    swap = impl(model, keep, torch, **settings)
    swap.enter()
    traffic, promoted = [], []
    try:
        for (begin, end), x, out in zip(events, inputs, outputs):
            if len(traffic) == pressure_at:
                # Exercise reclamation without filling device memory or evicting other users.
                swap.reserve_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            begin.record()
            out.copy_(forward(model, x))
            end.record()
            traffic.append(swap.last_transfer)
            promoted.append(getattr(swap, "promoted", 0))
    finally:
        swap.leave()
    torch.cuda.synchronize()
    wall_ms = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not torch.equal(outputs, reference):
        raise AssertionError("Outputs differ from the full-resident reference")
    restored = [t.data_ptr() for t in weights(model) if t.device.type == "cpu"]
    if restored != original:
        raise AssertionError("CPU weight or buffer storage not restored after leave()")
    steps = [round(a.elapsed_time(b), 4) for a, b in events]
    return dict(wall_ms=round(wall_ms, 4), step_ms=steps, steady_ms=median(steps[3:]),
                h2d_bytes=traffic[-1], cumulative_h2d_bytes=traffic, timing=swap.timing,
                promoted_blocks=promoted,
                fixed_cuda_bytes=fixed, peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                exact_forwards=len(steps))


def summarize(pairs, candidate):
    summary = {}
    for key in ("wall_ms", "steady_ms", "h2d_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
        a = [p["baseline"][key] for p in pairs]
        b = [p[candidate][key] for p in pairs]
        summary[key] = dict(baseline_median=median(a), candidate_median=median(b),
                            paired_reduction_pct=round(median(100 * (1 - y / x) for x, y in zip(a, b)), 3),
                            candidate_lower_pairs=sum(y < x for x, y in zip(a, b)))
    return summary


@torch.inference_mode()
def benchmark(args, impls, rows):
    torch.manual_seed(args.seed)
    if args.model == "h3":
        model, inputs = h3_case(args, rows, "cuda")
    else:
        with torch.device("cuda"):
            model = Stack(args.blocks, args.width).eval().requires_grad_(False).bfloat16()
            inputs = torch.randn(args.passes, 1, rows, args.width, dtype=torch.bfloat16)
    reference = torch.stack([forward(model, x) for x in inputs])
    if not torch.isfinite(reference).all().item():
        raise AssertionError("Nonfinite reference")
    model.cpu()
    tensors = weights(model.transformer_blocks[0])
    block_bytes = sum(t.nbytes for t in tensors)
    total_bytes = sum(t.nbytes for t in weights(model))
    expected = total_bytes + (args.passes - 1) * (args.blocks - args.keep) * block_bytes
    pairs = []
    config = dict(reserve_gib=args.reserve_gib, max_extra=args.max_extra)

    def validate(sample):
        if sample["peak_allocated_bytes"] > cap:
            raise AssertionError("Allocation peak exceeded the synthetic admission cap")
        if sample["timing"]["saved_h2d_bytes"] != expected - sample["h2d_bytes"]:
            raise AssertionError("Reported H2D savings disagree with measured transfer counters")

    names = ["baseline", "static", "adaptive"]
    for i in range(-1, args.pairs):
        rotation = (max(i, 0) // 2) % 3
        order = names[rotation:] + names[:rotation]
        if i >= 0 and i % 2:
            order.reverse()
        record = dict(order=order)
        for name in order:
            impl = impls["baseline" if name == "baseline" else "candidate"]
            record[name] = trial(impl, model, inputs, reference, args.keep,
                                 **(config if name == "adaptive" else {}))
            if name == "baseline" and i == -1:
                warmup_bytes = record[name]["peak_allocated_bytes"]
                cap = warmup_bytes + int(1.15 * args.max_extra * block_bytes)
                config["peak_gib"] = cap / 2**30
            if name != "adaptive" and record[name]["h2d_bytes"] != expected:
                raise AssertionError(f"{name} traffic disagrees with model size and pass count")
            if name != "baseline":
                validate(record[name])
        if i >= 0:
            pairs.append(record)
    summary = {name: summarize(pairs, name) for name in ("static", "adaptive")}
    result = dict(rows=rows, block_bytes=block_bytes, tensors_per_block=len(tensors),
                  warmup_baseline_peak_bytes=warmup_bytes, synthetic_admission_cap_bytes=cap,
                  model_bytes=total_bytes, summary=summary, pairs=pairs)
    if args.model == "h3":
        result["h3"] = dict(config=dict(model.config), video_rows=inputs[0]["video_indices"].numel(),
                            audio_rows=inputs[0]["audio_indices"].numel(), text_rows=inputs[0]["text_indices"].numel())
    if args.check_release:
        at = args.passes // 2
        pressure = trial(impls["candidate"], model, inputs, reference, args.keep, pressure_at=at, **config)
        validate(pressure)
        promoted = pressure["promoted_blocks"]
        if not max(promoted[:at]) or promoted[-1] != 0:
            raise AssertionError(f"Expected promotion followed by reclamation, got {promoted}")
        result["simulated_pressure"] = dict(reserve_raised_after=at, promoted_blocks=promoted,
                                            exact_forwards=pressure["exact_forwards"], timing=pressure["timing"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, default=Path("draw_studio/colab/h3_execution.py"))
    p.add_argument("--model", choices=["stack", "h3"], default="stack")
    p.add_argument("--rows", type=int, nargs="+", default=[64, 8192])
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--max-extra", type=int, default=8)
    p.add_argument("--reserve-gib", type=float, default=3.5)
    p.add_argument("--check-release", action="store_true",
                   help="Verify reclamation separately by raising the reserve halfway through")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--passes", type=int, default=12)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("A CUDA device with BF16 support is required")
    if args.pairs < 2 or args.pairs % 2 or args.passes < 4:
        p.error("Use an even number of pairs >= 2 and at least four passes")
    if args.max_extra < 0 or args.reserve_gib < 0:
        p.error("Reserve and max-extra must be nonnegative")
    if args.check_release and (args.passes < 8 or args.max_extra < 1 or args.blocks - args.keep < 3):
        p.error("Release check requires >=8 passes, >=1 extra and >=3 swapped blocks")
    if (not 0 <= args.keep < args.blocks or args.width < 128 or args.width % 128
            or min(args.rows) < (3 if args.model == "h3" else 1)):
        p.error("Invalid block count, number of rows, or width (must be a multiple of 128)")
    sources = dict(baseline=args.baseline, candidate=args.candidate)
    impls = {name: load(name, path) for name, path in sources.items()}
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    report = dict(kind="scaled_bf16_blockswap", gpu=props.name, total_bytes=props.total_memory,
                  capability=[props.major, props.minor], torch=torch.__version__, cuda=torch.version.cuda,
                  python=platform.python_version(), host_threads=torch.get_num_threads(),
                  cpu_threads_interop=torch.get_num_interop_threads(),
                  sha256={k: hashlib.sha256(path.read_bytes()).hexdigest()
                          for k, path in dict(sources, script=Path(__file__)).items()},
                  parameters={k: v for k, v in vars(args).items() if k not in (*sources, "output")},
                  cases=[])
    if args.model == "h3":
        report["diffusers"] = importlib.metadata.version("diffusers")
    for rows in args.rows:
        case = benchmark(args, impls, rows)
        report["cases"].append(case)
        print(rows, case["summary"], file=sys.stderr, flush=True)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
