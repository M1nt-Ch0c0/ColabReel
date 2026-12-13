"""CPU-only H3 search benchmark. Run `python -m benchmarks.h3.bench_search` from a full clone.

Compare complete plans (or the exact rejection) against the pinned pre-change source.
Time alternating batches of calls after warmup. Hardware profiles are inputs to the
planner. No GPU job runs here and these timings are not video generation speedups.
"""
import argparse
import json
import platform
import random
import statistics
import subprocess
import sys
import time
import types

from draw_studio.colab import memory_planner as current


BASE = "bae774c2e583565acdae1444a836d8bc11d3ba27"
PROFILES = {
    "40G": dict(gpu=38.94659423828125, ram=79.2923583984375, disk=204.1406135559082,
                h2d=11.232853274802931, gemm_tflops=175.0361565526198, attention_tflops=92.38555195822681,
                pageable_h2d=4.351527685629081, host_copy=27.511854311935153),
    "95G": dict(gpu=94.3, ram=164., disk=320.),
}


def baseline():
    path = BASE + ":draw_studio/colab/memory_planner.py"
    source = subprocess.check_output(["git", "--no-replace-objects", "show", path])
    module = types.ModuleType("_h3_search_baseline")
    sys.modules[module.__name__] = module
    exec(compile(source, path, "exec"), vars(module))
    return module


def cases():
    shape = dict(width=1280, height=768, frames=345, steps=40, workflow="t2va", text=851)
    for name, hw in PROFILES.items():
        cold = dict(precision="auto_int8")
        yield name + " cold", shape, hw, cold
        sig = "bf16/disk/partial/8/0" if name == "40G" else "bf16/full/full/50/0"
        yield name + " warm", shape, hw, dict(
            **cold, cached=dict(signature=sig, precision="bf16"),
            feedback={sig: dict(count=3, seconds=6000. if name == "40G" else 2800.,
                                excess_by_stage={"encode": .25}, overlap=.45)},
            step_samples={sig: dict(first=140., steady=130., load=4., encode=5.)})
        yield name + " retry", shape, hw, dict(
            **cold, retry=1, rejected={sig}, stage_limits={"denoise": 34. if name == "40G" else 81.})
        yield name + " infeasible", shape, dict(hw, ram=24.), cold


def variations(count):
    rng = random.Random(51)
    pick = rng.choice
    for i in range(count):
        shape = dict(width=pick([768, 1024, 1280]), height=pick([512, 768]), frames=pick([124, 243, 345]),
                     steps=pick([2, 30, 40]), text=rng.randint(64, 12000),
                     images=pick([(), ((2048, 1170),)]), video=pick([None, (1280, 768, 345, 24)]))
        hw = dict(pick(list(PROFILES.values())), ram=rng.uniform(50, 250), disk=rng.uniform(0, 200),
                  mapped_origins=pick([(), ("encoder",)]))
        kwargs = dict(precision=pick(current.PRECISIONS), mode=pick(["auto", "auto", "none", "component", "group"]),
                      retry=pick([0, 1]), capture=pick([False, True]), has_lora=pick([False, True]),
                      measured={"bf16": dict(text_encoder=48.88, denoiser=61.73, vae=5.75, block=1.20247)},
                      safety_gib=rng.random(), resolved=pick([{}, {"den": 99612, "enc": 542}]))
        yield f"variation {i}", shape, hw, kwargs


def runner(module, shape, hw, kwargs):
    workload, resources = module.H3Shape(**shape), module.Resources(**hw)

    def run():
        try:
            return module.choose_plan(workload, resources, **kwargs)
        except ValueError as error:
            return str(error)
    return run


def compare(modules, case, repeats=0, loops=0):
    name, *inputs = case
    runs = [runner(module, *inputs) for module in modules]
    old, new = (fn() for fn in runs)
    if old != new:
        raise AssertionError((case, old, new))
    if not repeats:
        return isinstance(old, dict)
    batches = [[], []]
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            fn = runs[j]
            start = time.perf_counter_ns()
            for _ in range(loops):
                fn()
            batches[j].append((time.perf_counter_ns() - start) / loops / 1000)
    before, after = map(statistics.median, batches)
    return dict(case=name, candidates=old["candidate_count"] if isinstance(old, dict) else 0,
                before_us=round(before, 2), after_us=round(after, 2),
                reduction_pct=round((1 - after / before) * 100, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--loops", type=int, default=30)
    parser.add_argument("--variations", type=int, default=1000)
    args = parser.parse_args()
    if min(args.repeats, args.loops) < 1 or args.variations < 0:
        parser.error("loops and repeats must be positive, variations non-negative")
    modules = baseline(), current
    admitted = sum(compare(modules, case) for case in variations(args.variations))
    rows = [compare(modules, case, args.repeats, args.loops) for case in cases()]
    print(json.dumps(dict(base=BASE, python=platform.python_version(), platform=platform.platform(),
                          **vars(args), admitted=admitted, rejected=args.variations - admitted,
                          median_batch_us_per_call=rows), indent=2))


if __name__ == "__main__":
    main()
