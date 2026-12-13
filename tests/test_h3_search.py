"""Regression cases for the H3 search cost hoists, using the pre-change CPU replay."""
from dataclasses import replace

import pytest

from draw_studio.colab import memory_planner as planner


SHAPE = planner.H3Shape(1280, 768, 345, 40, workflow="t2va", text=851)
SMALL = planner.Resources(38.94659423828125, 79.2923583984375, 204., h2d=11.232853274802931,
                          gemm_tflops=175.0361565526198, attention_tflops=92.38555195822681,
                          pageable_h2d=4.351527685629081, host_copy=27.511854311935153)
LARGE = planner.Resources(94.3, 164., 320.)


def test_partial_budget_is_local_to_precision_and_request():
    cold = planner.choose_plan(SHAPE, SMALL, precision="auto_int8")
    assert cold["candidate_count"] == 35
    assert cold["signature"] == "bf16/disk/partial/8/0"
    assert cold["seconds"] == pytest.approx(7372.215112060477)
    assert cold["stage_upper_gib"] == dict(encode=11.35, denoise=38.752, vae=17.8)
    assert cold["ram"] == pytest.approx(74.26737971191409)
    assert cold["disk"] == 62.1

    # A verified mapping avoids reserving the file a second time. Revoking it must apply immediately.
    mapped = replace(SMALL, disk=0., mapped_origins=("encoder",))
    plan = planner.choose_plan(SHAPE, mapped, precision="auto_int8", cached=cold)
    assert plan["disk"] == 0. and plan["disk_read_gib"] == cold["disk_read_gib"]
    with pytest.raises(ValueError, match="主存或落盘空间不足"):
        planner.choose_plan(SHAPE, replace(mapped, mapped_origins=()), precision="auto_int8", cached=plan)


def test_large_search_preserves_feedback_exclusions_and_retry():
    cold = planner.choose_plan(SHAPE, LARGE, precision="auto_int8")
    assert cold["candidate_count"] == 960
    assert [alt["signature"] for alt in cold["alternatives"]] == [
        "bf16/full/full/50/0", "bf16/cpu/full/50/0", "bf16/full/partial/49/0"]
    sig = cold["signature"]
    warm = planner.choose_plan(SHAPE, LARGE, precision="auto_int8", cached=cold,
                               feedback={sig: dict(count=3, seconds=2500., excess_by_stage={"encode": .25})},
                               step_samples={sig: dict(first=75., steady=60., load=4., encode=5.)})
    assert warm["signature"] == sig
    assert warm["seconds"] == pytest.approx(.4 * (4 + 5 + 75 + 38 * 60 + 15.375) + .6 * 2500)
    assert warm["stage_upper_gib"]["encode"] == 72.155
    excluded = planner.choose_plan(SHAPE, LARGE, precision="auto_int8", cached=cold, rejected={sig})
    assert excluded["signature"] != sig and excluded["candidate_count"] == 959
    retry = planner.choose_plan(SHAPE, LARGE, precision="auto_int8", retry=1, rejected={sig},
                                stage_limits={"denoise": 81.})
    assert retry["signature"] == "bf16/full/full/50/16384"
    assert retry["candidate_count"] == 720


def test_generic_adapter_peak_checks_apply_even_without_stage_history():
    placement = planner.Placement("bf16", "cpu", "cpu", 0, 0)
    candidate = planner.Candidate(placement, 10., 5., 0., 1., 1., 0., {"decode": 16.}, {})
    for observations in (None, {placement.signature: {"excess": 1.}}):
        hw = planner.Resources(17.5 if not observations else 18.5, 32., 0.)
        assert planner.fastest_feasible([candidate], hw, reserve=2., observations=observations) == (None, [])
