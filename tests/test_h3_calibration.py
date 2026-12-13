from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.h3.replay_eta import replay, run
from benchmarks.h3.audit_plans import audit
from draw_studio.colab import h3_telemetry as telemetry
from draw_studio.colab.memory_planner import Candidate, H3Shape, Resources, choose_plan, fastest_feasible


def test_eta_uses_finished_prefix_and_keeps_attempts_separate(monkeypatch):
    trace = telemetry.Trace(None, "first")
    trace.emit("plan", workload={"evaluations": 10}, costs={"output": 7.})
    trace.name = "denoise.denoise"
    trace.forwards_submitted = 5
    # Step 4 is still running on the device. A later pair must not be sampled.
    pairs = [(Mock(elapsed_time=Mock(return_value=ms)), Mock(query=Mock(return_value=i < 3)))
             for i, ms in enumerate([200000, 2000, 4000, 1, 1])]
    trace.completed_events = pairs
    elapsed = trace.stage_start + 207
    monkeypatch.setattr(telemetry.time, "monotonic", lambda: elapsed)
    progress = trace._progress()
    assert progress == dict(forwards_submitted=5, forwards_finished=3, eta_remaining_s=27.)
    assert telemetry.eta_rate(progress) == "推理约剩 27秒"
    assert telemetry.eta_rate({"eta_remaining_s": 131.4}) == "推理约剩 2分11秒"
    assert trace._progress() == progress
    for start, end in pairs[:3]:
        start.elapsed_time.assert_called_once_with(end)
        end.synchronize.assert_not_called()
    pairs[3][0].elapsed_time.assert_not_called()
    pairs[4][1].query.assert_not_called()
    trace.name = "decode.video"
    assert "eta_remaining_s" not in trace._progress()
    retry = telemetry.Trace(None, "retry")
    retry.name = "denoise.denoise"
    assert retry._progress() == dict(forwards_submitted=0, forwards_finished=0)


def test_eta_ignores_unusable_samples_and_caps_partial_step():
    for prefix in ([], [100], [100, 200], [100, 0, 200], [100, 200, float("nan")], [100] * 5):
        assert telemetry.remaining_seconds(prefix, 5, 600, 5) is None
    assert telemetry.remaining_seconds([200000, 1000, 1000], 5, 600, 5) == 6.
    for value in (None, -1, True, float("inf"), float("nan"), "5"):
        assert not telemetry.eta_rate(dict(eta_remaining_s=value))


def test_checkpoint_transfer_does_not_leak_into_whole_worker_median_or_clear_gpu_guard():
    sig = "bf16/cpu/full/50/0"
    row = dict(bucket="b-3", step_bucket="b", signature=sig, cache="checkpoint", previous_signature=None,
               checkpoint="ready", attempt="a", seconds=20., excess=1., stage_seconds={"load": 3.})
    partial = dict(row, attempt="b", checkpoint="partial", seconds=700., excess=8.)
    transition = dict(row, attempt="c", previous_signature="int8_encoder/cpu/full/50/0", seconds=500.)
    records = [row, row, partial, transition]
    stats, _ = telemetry.calibration_for(records, "b-3", {}, "ready")
    assert stats[sig]["count"] == 1 and stats[sig]["seconds"] == 20.
    assert stats[sig]["excess"] == 8. and stats[sig]["range_s"] is None
    stats, _ = telemetry.calibration_for(records, "b-3", {}, "missing")
    assert stats[sig]["count"] == 0 and stats[sig]["excess"] == 8.
    assert "load" not in telemetry.step_calibration(records, "b", {}, "missing")[sig]


def test_memory_only_history_cannot_lock_a_slow_incumbent():
    hw = Resources(94., 164., 320.)
    fast, slow = [Candidate(SimpleNamespace(signature=k), 8., 8., 0., cost, 1., 0., {}, {})
                  for k, cost in (("fast", 1.), ("slow", 2.))]
    guard = dict(count=0, seconds=0., excess=0.25)
    inputs = dict(reserve=3., previous="slow", observations={"slow": guard})
    assert fastest_feasible([slow, fast], hw, **inputs)[0] is fast
    assert fastest_feasible([slow, fast], hw, **inputs, measured_time={"slow"})[0] is slow
    shape = H3Shape(768, 512, 124, 2)
    cold = choose_plan(shape, hw)
    guarded = choose_plan(shape, hw, feedback={cold["signature"]: guard})
    assert guarded["estimate"] == "prior"
    assert guarded["seconds"] == cold["seconds"]
    assert guarded["stage_upper_gib"]["denoise"] == pytest.approx(cold["stage_upper_gib"]["denoise"] + .25)


def test_promotion_oom_is_audited_without_rejecting_static_retry(tmp_path):
    path = tmp_path / "job.jsonl"
    sig = "bf16/disk/partial/8/0"
    plan = dict(event="plan", signature=sig, bucket="b", cache="checkpoint", stage_gib={"denoise": 31.})
    for attempt, events in [
        ("early", [plan, dict(event="promotion_oom", stage="denoise.denoise"), dict(event="finish", status="error")]),
        ("retry", [plan, dict(event="stage_end", stage="denoise.denoise", seconds=22., ok=True),
                   dict(event="finish", status="ok")]),
    ]:
        for seq, event in enumerate(events):
            telemetry.append_event(path, dict(v=2, attempt=attempt, seq=seq, **event))
    assert audit([path])["outcomes"] == {"promotion_oom": 1, "completed": 1}
    stats, excluded = telemetry.calibration_for(telemetry.calibration(tmp_path), "b", {})
    assert not excluded and stats[sig]["count"] == 1


def test_replay_excludes_future_gpu_times_worker_finish_and_delivery():
    events = [
        dict(event="plan", workload=dict(evaluations=5), costs=dict(output=4, remaining_denoise=12)),
        dict(event="stage_start", stage="denoise.denoise", elapsed_s=100),
        dict(event="heartbeat", stage="denoise.denoise", elapsed_s=114, forwards_finished=3),
        dict(event="steps", device_ms=[10000, 2000, 2000, 2000, 2000]),
        dict(event="finish", status="ok", elapsed_s=122),
        dict(event="host_terminal", elapsed_s=190),
    ]
    first, = replay(events)
    assert first["live_s"] == first["actual_s"] == 8.
    events[3]["device_ms"][3:] = [100000, 100000]
    events[4]["elapsed_s"] = 318
    events[5]["elapsed_s"] = 800
    later, = replay(events)
    assert later["actual_s"] == 204
    for key in ("plan_s", "mean_s", "live_s"):
        assert first[key] == later[key]
    events[4]["status"] = "error"
    assert replay(events) == "not_success"
    events[4]["status"] = "ok"
    events[2]["forwards_finished"] = 6
    with pytest.raises(ValueError, match="heartbeat"):
        replay(events)


def test_g4_forward_replay_includes_short_jobs_and_negative_results():
    report = run(Path(__file__).parents[1] / "benchmarks/h3/results/g4-2026-12-01")
    assert report["excluded"] == {"not_success": 1, "too_short": 8, "no_eligible_heartbeat": 2}
    assert (report["covered"], report["heartbeats"]) == (5, 411)
    assert report["first_mae_s"]["live_s"] < report["first_mae_s"]["mean_s"]
    assert report["task_weighted_mae_s"]["live_s"] < report["task_weighted_mae_s"]["mean_s"]
    assert any(row["mae_s"]["live_s"] > row["mae_s"]["mean_s"] for row in report["tasks"].values())
