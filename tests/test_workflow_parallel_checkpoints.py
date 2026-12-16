"""Parallel workflow checkpoints must all survive to the review state."""

import json
import threading
import time
from unittest.mock import patch

import pytest

from tests.harness_fixture import local_runtime


def _finished(engine, run_id):
    deadline = time.monotonic() + 5
    while (run := engine.get_run(run_id))["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert run["status"] != "running"
    return run


@pytest.mark.parametrize("action", ["resume", "cancel"])
def test_parallel_checkpoints_wait_for_and_preserve_both_steps(tmp_path, action):
    fast_recorded = threading.Event()
    executed = []

    def run_step(_run, step):
        executed.append(step["id"])
        if step["id"] == "slow":
            assert fast_recorded.wait(3)
        if step["id"] == "fast":
            return {"scenes": [{"index": 1, "keyframe_prompt": "frame"}], "count": 1}
        return {"count": 0}

    with local_runtime(tmp_path) as runtime:
        engine = runtime.workflows
        run_id = engine.create_run({
            "topic": "Synthetic parallel checkpoints",
            "workflow": {
                "name": "Parallel checkpoints",
                "steps": [
                    {"id": "slow", "name": "慢审", "type": "asset_input", "pause_after": True},
                    {"id": "fast", "name": "快审", "type": "llm_script", "pause_after": True},
                    {"id": "downstream", "type": "image_gen", "config": {"scenes_from": "fast"}},
                ],
            },
        })["id"]
        original = engine._record_step_result

        def record(run, step, task):
            original(run, step, task)
            if step["id"] == "fast":
                fast_recorded.set()

        with patch.object(engine, "_run_step", side_effect=run_step), patch.object(
            engine, "_record_step_result", side_effect=record,
        ):
            engine.start_run(run_id)
            paused = _finished(engine, run_id)
            assert paused["status"] == "paused"
            assert paused["step_states"]["slow"]["status"] == "done"
            assert paused["step_states"]["fast"]["status"] == "done"
            assert paused["step_states"]["downstream"]["status"] == "pending"
            assert "快审" in paused["pause_reason"]
            assert "慢审" in paused["pause_reason"]
            assert paused["paused_step_ids"] == ["fast", "slow"]
            assert paused["paused_step_id"] == "fast"

            if action == "resume":
                engine.start_run(run_id)
                done = _finished(engine, run_id)
                assert done["status"] == "done"
                assert executed.count("downstream") == 1
            else:
                engine.cancel_run(run_id)
                done = engine.get_run(run_id)
                assert done["status"] == "canceled"
                assert "downstream" not in executed
            assert done["paused_step_id"] == ""
            assert done["paused_step_ids"] == []
            assert executed.count("fast") == executed.count("slow") == 1


def test_a_stored_legacy_checkpoint_still_has_a_review_target(tmp_path):
    with local_runtime(tmp_path) as runtime:
        engine = runtime.workflows
        run_id = engine.create_run({
            "topic": "Legacy",
            "workflow": {
                "name": "Legacy",
                "steps": [{"id": "old", "type": "asset_input", "pause_after": True}],
            },
        })["id"]
        path = engine._repo.run_file(run_id)
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored["status"] = "paused"
        stored["paused_step_id"] = "old"
        stored["step_states"]["old"]["status"] = "done"
        del stored["paused_step_ids"]
        path.write_text(json.dumps(stored), encoding="utf-8")

        resumed_client = engine.get_run(run_id)
        assert resumed_client["paused_step_id"] == "old"
        assert resumed_client["paused_step_ids"] == ["old"]
