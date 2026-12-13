"""Audit H3 admissions from Studio JSONL journals. Run as python -m benchmarks.h3.audit_plans."""
import argparse
from collections import Counter
import json
from pathlib import Path

from draw_studio.colab.h3_telemetry import stage_role, summarize


def outcome(attempt):
    if "promotion_oom" in attempt:
        return "promotion_oom"
    if "oom" in attempt:
        return "reported_oom"
    if attempt.get("host_terminal", {}).get("kernel_restart"):
        return "kernel_restart_cause_unknown"
    if attempt.get("status") in ("ok", "done"):
        return "completed"
    if "replan" in attempt:
        return "shape_replan"
    if "signature" in attempt.get("host_pressure", {}):
        return "host_pressure"
    return attempt.get("status", "unknown")


def audit(paths):
    rows = []
    counts = Counter()
    no_admission = Counter()
    for path in paths:
        for attempt in summarize(path):
            plan = attempt.get("plan") or attempt.get("admission")
            if not plan:
                reason = "infeasible" if "infeasible" in attempt else "no_admission_record"
                no_admission[reason] += 1
                continue
            status = outcome(attempt)
            counts[status] += 1
            stages = attempt["stages"]
            gpu = {}
            for name, stage in stages.items():
                role = stage_role(name)
                if role and stage.get("ok") and "allocated" in stage:
                    gpu[role] = max(gpu.get(role, 0.), stage["allocated"])
            prediction = plan.get("stage_gib", {})
            residual = {k: round(v - prediction[k], 3) for k, v in gpu.items() if k in prediction}
            row = dict(journal=path.name, attempt=attempt["attempt"], outcome=status,
                       revision=attempt.get("device", {}).get("worker_revision"),
                       signature=plan.get("signature"), cache=plan.get("cache"), bucket=plan.get("bucket"),
                       predicted_s=plan.get("predicted_s"), stage_allocated_gib=gpu,
                       allocated_minus_predicted_gib=residual,
                       predicted_upper_gib=plan.get("stage_upper_gib"), observed_host_free_min_gib=attempt.get("host_free"))
            if "admission" in attempt:
                row["admission_predicted_s"] = attempt["admission"].get("predicted_s")
                row["admission_stage_gib"] = attempt["admission"].get("stage_gib")
                before = attempt["admission"].get("component_gib", {})
                after = attempt.get("plan", {}).get("component_gib", {})
                row["admission_weight_source"] = attempt["admission"].get("weight_source")
                row["component_measured_minus_estimated_gib"] = {
                    name: round(after[name] - size, 9) for name, size in before.items() if name in after}
            delivery = attempt.get("host_terminal", {})
            if "duration_s" in delivery:
                row["start_to_delivery_s"] = delivery["duration_s"]
                row["queue_wait_s"] = delivery.get("queue_wait_s")
            if status == "completed" and "gpu_peak" in attempt and "elapsed_s" in attempt and "probe" in stages:
                row["worker_wall_excluding_probe_s"] = round(attempt["elapsed_s"] - stages["probe"]["seconds"], 3)
            rows.append(row)
    return dict(admitted_attempts=len(rows), outcomes=dict(counts), excluded=dict(no_admission), attempts=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path, help="event files, or a Studio telemetry/h3 directory")
    args = parser.parse_args()
    paths = set()
    for item in args.journals:
        if item.is_dir():
            paths.update(p.resolve() for p in item.glob("*.jsonl"))
        else:
            paths.add(item.resolve())
    print(json.dumps(audit(sorted(paths)), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
