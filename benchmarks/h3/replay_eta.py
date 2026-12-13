"""Replay H3 denoise heartbeats with *only* each completed prefix of the GPU event list.

Run `python -m benchmarks.h3.replay_eta` from the repo root. Targets end at the worker
finish event, excluding the Studio transfer and queue. This measures ETA error, not speed.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from benchmarks.h3.check_evidence import check
from draw_studio.colab.h3_telemetry import remaining_seconds


def predict(prefix_ms, plan, elapsed):
    """Both predictors know the same completed count and see the same output cost."""
    evaluations = plan["workload"]["evaluations"]
    costs = plan["costs"]
    seconds = remaining_seconds(prefix_ms, evaluations, elapsed, costs["output"])
    if seconds is None:
        return None
    steady = costs["remaining_denoise"] / (evaluations - 1)
    completed_s = sum(prefix_ms) / 1000
    partial = max(0., elapsed - completed_s)
    remaining = evaluations - len(prefix_ms)

    def extrapolate(step):
        return remaining * step - min(step, partial) + costs["output"]

    return dict(plan_s=extrapolate(steady), mean_s=extrapolate(completed_s / len(prefix_ms)), live_s=seconds)


def replay(events):
    # Old workers serialized the CUDA timings together at the end. At heartbeat n
    # the new worker queries exactly the first n completed pairs without draining the stream.
    by_event = {e["event"]: e for e in events}
    finish = by_event.get("finish", {})
    if finish.get("status") != "ok":
        return "not_success"
    ms = by_event["steps"]["device_ms"]
    plan = by_event["plan"]
    evaluations = plan["workload"]["evaluations"]
    if len(ms) != evaluations:
        raise ValueError("forward count mismatch")
    if evaluations <= 3:
        return "too_short"
    start = None
    estimates = []
    for event in events:
        if event.get("stage") != "denoise.denoise":
            continue
        if event["event"] == "stage_start":
            start = event["elapsed_s"]
        if event["event"] != "heartbeat" or "forwards_finished" not in event:
            continue
        count = event["forwards_finished"]
        if not 0 <= count <= evaluations or start is None:
            raise ValueError("invalid denoise heartbeat")
        now = event["elapsed_s"]
        forecast = predict(ms[:count], plan, now - start)
        if forecast:
            estimates.append(dict(done=count, at_s=now, actual_s=finish["elapsed_s"] - now, **forecast))
    if not estimates:
        return "no_eligible_heartbeat"
    return estimates


def summarize(samples):
    return {key: round(mean(abs(row[key] - row["actual_s"]) for row in samples), 3)
            for key in ("plan_s", "mean_s", "live_s")}


def run(directory):
    check(directory)
    attempts = defaultdict(list)
    with gzip.open(directory / "worker-events.jsonl.gz", "rt") as handle:
        for event in map(json.loads, handle):
            attempts[event["attempt"]].append(event)
    excluded = Counter()
    rows = {}
    first = []
    all_errors = []
    for name, events in attempts.items():
        result = replay(events)
        if isinstance(result, str):
            excluded[result] += 1
            continue
        first.append(result[0])
        errors = summarize(result)
        all_errors.append(errors)
        rows[name] = dict(heartbeats=len(result), first=result[0], mae_s=errors)
    if not first:
        raise ValueError("no eligible denoise heartbeats")
    return dict(attempts=len(attempts), excluded=excluded, covered=len(rows),
                heartbeats=sum(row["heartbeats"] for row in rows.values()),
                first_mae_s=summarize(first),
                task_weighted_mae_s={key: round(mean(row[key] for row in all_errors), 3) for key in all_errors[0]},
                tasks=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent / "results/g4-2026-12-01")
    print(json.dumps(run(parser.parse_args().directory), indent=2, allow_nan=False))
