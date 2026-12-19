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
    fast_persisted = threading.Event()
    release_slow = threading.Event()
    executed = []

    def run_step(task):
        step = task.step
        executed.append(step["id"])
        if step["id"] == "slow":
            assert release_slow.wait(3)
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
        original_write = engine._write_run_locked

        def write_spy(run, *args, **kwargs):
            res = original_write(run, *args, **kwargs)
            if run.get("step_states", {}).get("fast", {}).get("status") == "done" and run.get("status") == "running":
                fast_persisted.set()
            return res

        with patch.object(engine, "_run_step", side_effect=run_step), patch.object(
            engine, "_write_run_locked", side_effect=write_spy,
        ):
            engine.start_run(run_id)
            assert fast_persisted.wait(3)
            # While slow is still running, run.json must not leak half-baked pause state.
            mid_run = engine.get_run(run_id)
            assert mid_run["status"] == "running"
            assert mid_run["pause_reason"] == ""
            assert mid_run["paused_step_id"] == ""
            assert mid_run["paused_step_ids"] == []

            release_slow.set()
            paused = _finished(engine, run_id)
            assert paused["status"] == "paused"
            assert paused["step_states"]["slow"]["status"] == "done"
            assert paused["step_states"]["fast"]["status"] == "done"
            assert paused["step_states"]["downstream"]["status"] == "pending"
            # Ordered by workflow step order ("slow" before "fast"), not completion race order.
            assert paused["pause_reason"] == "已在「慢审」、「快审」后暂停，请检查或编辑结果后继续"
            assert paused["paused_step_ids"] == ["slow", "fast"]
            assert paused["paused_step_id"] == "slow"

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


def test_editing_paused_run_prunes_stale_checkpoints(tmp_path):
    with local_runtime(tmp_path) as runtime:
        engine = runtime.workflows
        run = engine.create_run({
            "topic": "Prune stale checkpoints",
            "workflow": {
                "name": "Prune checkpoints",
                "steps": [
                    {"id": "slow", "name": "慢审", "type": "asset_input", "pause_after": True},
                    {"id": "fast", "name": "快审", "type": "llm_script", "pause_after": True},
                    {"id": "downstream", "type": "image_gen", "config": {"scenes_from": "fast"}},
                ],
            },
        })
        run_id = run["id"]

        def run_step(task):
            step = task.step
            if step["id"] == "fast":
                return {"scenes": [{"index": 1, "keyframe_prompt": "frame"}], "count": 1}
            return {"count": 0}

        with patch.object(engine, "_run_step", side_effect=run_step):
            engine.start_run(run_id)
            paused = _finished(engine, run_id)
        assert paused["paused_step_ids"] == ["slow", "fast"]

        # Remove "slow": paused_step_ids, paused_step_id, and pause_reason must drop "slow".
        wf_without_slow = {
            **paused["workflow"],
            "steps": [st for st in paused["workflow"]["steps"] if st["id"] != "slow"],
        }
        updated = engine.update_run_config(run_id, {"workflow": wf_without_slow})
        assert updated["status"] == "paused"
        assert updated["paused_step_ids"] == ["fast"]
        assert updated["paused_step_id"] == "fast"
        assert updated["pause_reason"] == "已在「快审」后暂停，请检查或编辑结果后继续"

        # Reset "fast" by toggling enabled=False -> pending/skipped: all checkpoint targets cleared.
        wf_disable_fast = {
            **updated["workflow"],
            "steps": [
                {**st, "enabled": False} if st["id"] == "fast" else st
                for st in updated["workflow"]["steps"]
            ],
        }
        cleared = engine.update_run_config(run_id, {"workflow": wf_disable_fast})
        assert cleared["status"] == "paused"
        assert cleared["paused_step_ids"] == []
        assert cleared["paused_step_id"] == ""
        assert cleared["pause_reason"] == "工作流连接已更新，继续可执行受影响的步骤"


def test_parallel_checkpoint_cleared_when_sibling_errors(tmp_path):
    fast_done = threading.Event()

    def run_step(task):
        step = task.step
        if step["id"] == "slow":
            assert fast_done.wait(3)
            raise RuntimeError("sibling failure")
        return {"scenes": [{"index": 1, "keyframe_prompt": "frame"}], "count": 1}

    with local_runtime(tmp_path) as runtime:
        engine = runtime.workflows
        run_id = engine.create_run({
            "topic": "Sibling error",
            "workflow": {
                "name": "Sibling error",
                "steps": [
                    {"id": "slow", "name": "慢步骤", "type": "asset_input", "pause_after": True},
                    {"id": "fast", "name": "快审", "type": "llm_script", "pause_after": True},
                    {"id": "downstream", "type": "image_gen", "config": {"scenes_from": "fast"}},
                ],
            },
        })["id"]
        original = engine._record_step_result

        def record(run, step, task):
            original(run, step, task)
            if step["id"] == "fast":
                fast_done.set()

        with patch.object(engine, "_run_step", side_effect=run_step), patch.object(
            engine, "_record_step_result", side_effect=record,
        ):
            engine.start_run(run_id)
            failed = _finished(engine, run_id)
        assert failed["status"] == "error"
        assert failed["pause_reason"] == ""
        assert failed["paused_step_id"] == ""
        assert failed["paused_step_ids"] == []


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

        stored["paused_step_ids"] = None
        path.write_text(json.dumps(stored), encoding="utf-8")
        resumed_null = engine.get_run(run_id)
        assert resumed_null["paused_step_ids"] == ["old"]


def test_issue_151_editing_script_instruction_marks_stale_and_updates_pause_banner(tmp_path):
    """#151: Editing script.instruction on a paused run clears stale checkpoints, updates pause_reason,
    marks invalidated completed outputs as stale, and clears stale after re-run."""
    with local_runtime(tmp_path) as runtime:
        engine = runtime.workflows
        run = engine.create_run({
            "topic": "海边灯塔",
            "workflow": {
                "name": "Paused Invalidation",
                "steps": [
                    {"id": "character_assets", "name": "1. 人设资产", "type": "asset_input"},
                    {"id": "script", "name": "2. AI 导演分镜脚本", "type": "llm_script", "config": {"instruction": "初版指令"}},
                    {"id": "web_refs", "name": "3. 轻量网页找图", "type": "web_asset_fetch", "pause_after": True, "config": {"scenes_from": "script"}},
                    {"id": "keyframes", "name": "4. 生成关键帧", "type": "image_gen", "config": {"scenes_from": "script", "ref_sources": ["web_refs"]}},
                ],
            },
        })
        run_id = run["id"]

        def run_step(task):
            step = task.step
            if step["id"] == "script":
                return {"scenes": [{"index": 1, "title": "S1", "keyframe_prompt": "p1"}], "count": 1}
            if step["id"] == "web_refs":
                return {"images": [{"filename": "a.png", "title": "ref"}], "count": 1}
            return {"count": 0}

        with patch.object(engine, "_run_step", side_effect=run_step):
            engine.start_run(run_id)
            paused = _finished(engine, run_id)
        assert paused["status"] == "paused"
        assert paused["paused_step_ids"] == ["web_refs"]
        assert paused["paused_step_id"] == "web_refs"

        edited_wf = {
            **paused["workflow"],
            "steps": [
                {**st, "config": {**st["config"], "instruction": "修改后的指令"}} if st["id"] == "script" else st
                for st in paused["workflow"]["steps"]
            ],
        }
        updated = engine.update_run_config(run_id, {"workflow": edited_wf})
        assert updated["status"] == "paused"
        assert updated["paused_step_ids"] == []
        assert updated["paused_step_id"] == ""
        assert "2. AI 导演分镜脚本" in updated["pause_reason"]
        assert "3. 轻量网页找图" in updated["pause_reason"]
        assert "旧产出将被覆盖" in updated["pause_reason"]
        assert "已在「3. 轻量网页找图」后暂停" not in updated["pause_reason"]
        for sid in ("script", "web_refs"):
            assert updated["step_states"][sid]["status"] == "pending"
            assert updated["step_states"][sid].get("stale") is True
            assert updated["step_states"][sid]["output"] == paused["step_states"][sid]["output"]
        assert updated["step_states"]["character_assets"]["status"] == "done"
        assert not updated["step_states"]["character_assets"].get("stale")
        assert not updated["step_states"]["keyframes"].get("stale")

        # Removing a previously stale step refreshes pause_reason so deleted steps disappear from the banner
        wf_drop_web = {
            **updated["workflow"],
            "steps": [
                {**st, "config": {**st["config"], "ref_sources": []}} if st["id"] == "keyframes" else st
                for st in updated["workflow"]["steps"]
                if st["id"] != "web_refs"
            ],
        }
        pruned_banner = engine.update_run_config(run_id, {"workflow": wf_drop_web})
        assert "3. 轻量网页找图" not in pruned_banner["pause_reason"]
        assert "2. AI 导演分镜脚本" in pruned_banner["pause_reason"]

        # Restore workflow for resume test & verify max_scenes sync invalidates completed image_gen
        with patch.object(engine, "_run_step", side_effect=run_step):
            engine.start_run(run_id)
            done = _finished(engine, run_id)
        assert done["status"] == "done"
        assert not done["step_states"]["script"].get("stale")

        wf_sync_max = {
            **done["workflow"],
            "steps": [
                {**st, "config": {**st["config"], "max_scenes": 6}} if st["id"] == "keyframes" else st
                for st in done["workflow"]["steps"]
            ],
        }
        synced = engine.update_run_config(run_id, {"workflow": wf_sync_max})
        assert synced["status"] == "paused"
        assert synced["step_states"]["keyframes"]["status"] == "pending"
        assert synced["step_states"]["keyframes"].get("stale") is True
