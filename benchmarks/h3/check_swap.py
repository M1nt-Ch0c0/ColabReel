"""Verify archived pairs without CUDA. Run python -m benchmarks.h3.check_swap <file>.json.gz."""
import argparse
import gzip
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[2]
BASE = "bae774c2e583565acdae1444a836d8bc11d3ba27"
EXECUTOR = "draw_studio/colab/h3_execution.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(report):
    params = report["parameters"]
    passes, keep, limit = params["passes"], params["keep"], params["max_extra"]
    metrics = {"wall_ms", "steady_ms", "h2d_bytes", "peak_allocated_bytes", "peak_reserved_bytes"}
    order = list(permutations(("baseline", "static", "adaptive")))
    require([c["rows"] for c in report["cases"]] == params["rows"], "missing workload")
    for case in report["cases"]:
        size, pairs = case["block_bytes"], case["pairs"]
        if params["model"] == "h3":
            h3 = case["h3"]
            config = h3["config"]
            require(config["hidden_size"] == params["width"] and config["num_layers"] == params["blocks"]
                    and config["attention_head_dim"] == 128 and report["diffusers"], "H3 dimensions")
            require(config["text_dim"] == (5120 if params["width"] == 5376 else params["width"]), "text width")
            require(sum(h3[name + "_rows"] for name in ("audio", "video", "text")) == case["rows"], "packing")
        cap = case["warmup_baseline_peak_bytes"] + int(1.15 * limit * size)
        require(cap == case["synthetic_admission_cap_bytes"], "incorrect budget")
        require(len(pairs) == params["pairs"] and pairs, "missing pairs")
        require(all(tuple(p["order"]) in order for p in pairs), "invalid order")
        for i in range(0, len(pairs) - 5, 6):
            require(sorted(tuple(p["order"]) for p in pairs[i:i + 6]) == sorted(order), "unbalanced pairs")
        for pair in pairs:
            for key in pair["order"]:
                sample = pair[key]
                require(sample["exact_forwards"] == passes == len(sample["step_ms"]), "forward count")
                require(all(math.isfinite(t) and t > 0 for t in [sample["wall_ms"], *sample["step_ms"]]), "timing")
                require(sample["steady_ms"] == median(sample["step_ms"][3:]), "steady median")
                require(len(sample["promoted_blocks"]) == passes and len(sample["cumulative_h2d_bytes"]) == passes,
                        "incomplete counters")
                require(0 < sample["fixed_cuda_bytes"] <= sample["peak_allocated_bytes"]
                        <= sample["peak_reserved_bytes"] <= report["total_bytes"], "CUDA accounting")
                if key != "baseline":
                    require(sample["peak_allocated_bytes"] <= cap, "exceeded allocation budget")
                    require(sample["timing"]["peak_keep"] == keep + max(sample["promoted_blocks"]), "peak keep")
                actual = case["model_bytes"]
                for i, (blocks, copied) in enumerate(zip(sample["promoted_blocks"], sample["cumulative_h2d_bytes"])):
                    allowed = limit if key == "adaptive" and i >= 2 else 0
                    require(0 <= blocks <= min(allowed, max(0, params["blocks"] - keep - 2)), "promotion limit")
                    if i > 2:
                        require(blocks in (0, sample["promoted_blocks"][i - 1]), "unexpected growth")
                    if i:
                        # Promoted weights are consumed once before being retained for the next pass.
                        actual += (params["blocks"] - keep - (blocks if i > 2 else 0)) * size
                    require(copied == actual, "unexpected H2D traffic")
                require(sample["h2d_bytes"] == actual, "H2D total")
                if key != "baseline":
                    saved = pair["baseline"]["h2d_bytes"] - actual
                    require(sample["timing"]["saved_h2d_bytes"] == saved, "incorrect savings")
        if params["check_release"]:
            pressure = case["simulated_pressure"]
            start = pressure["reserve_raised_after"]
            history = pressure["promoted_blocks"]
            require(pressure["exact_forwards"] == passes == len(history) and max(history[:start]) > 0
                    and not any(history[start:]) and pressure["timing"]["extra_released"], "reclamation failed")
        for key in ("static", "adaptive"):
            require(set(case["summary"][key]) == metrics, "missing metrics")
            for metric, summary in case["summary"][key].items():
                before = [p["baseline"][metric] for p in pairs]
                after = [p[key][metric] for p in pairs]
                deltas = [100 * (1 - b / a) for a, b in zip(before, after)]
                require(summary == dict(baseline_median=median(before), candidate_median=median(after),
                                        paired_reduction_pct=round(median(deltas), 3),
                                        candidate_lower_pairs=sum(d > 0 for d in deltas)), "invalid summary")
            print(case["rows"], key, case["summary"][key]["wall_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = subprocess.check_output(["git", "--no-replace-objects", "show", BASE + ":" + EXECUTOR], cwd=ROOT)
    hashes = {k: sha256(data).hexdigest() for k, data in {
        "baseline": baseline, "candidate": (ROOT / EXECUTOR).read_bytes(),
        "script": Path(__file__).with_name("bench_swap.py").read_bytes()}.items()}
    for path in args.reports:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
            report = json.load(f)
        require(report["sha256"] == hashes, f"{path}: run verifier from the measured revision")
        check(report)


if __name__ == "__main__":
    main()
