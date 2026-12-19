"""Resume uses committed execution inputs, including template bindings."""

import copy
import json
from types import SimpleNamespace

import pytest

from draw_studio.workflows.engine import WorkflowEngine
from draw_studio.workflows.run_repository import apply_run_config_patch, build_new_run
from tests.test_workflow_graph import end, node


@pytest.mark.parametrize("change", ["count", "topic", "variable"])
def test_edited_inputs_survive_restart_before_resume(tmp_path, change):
    calls = []

    def call_llm(messages, **kwargs):
        request = messages[-1]["content"]
        calls.append(request)
        if request.startswith("read "):
            return "read", "local"
        n = int(request.split()[0])
        return json.dumps({"scenes": [{"title": str(i)} for i in range(n)]}), "local"

    studio = SimpleNamespace(call_llm=call_llm)
    engine = WorkflowEngine(tmp_path, studio, None, lambda line: None)
    script = node("script", "llm_script", instruction="{{scene_count}} {{topic}} {{vars.style}}")
    run = engine.create_run({
        "topic": "rain",
        "workflow": {"name": "Resume", "variables": {"style": "blue"}, "steps": [
            {**script, "pause_after": True},
            node("use", "llm_script", instruction="read {{script.scenes}}", output_format="text"),
        ]},
    })
    rid = run["id"]
    engine.start_run(rid)
    before = end(engine, rid)
    assert before["paused_step_ids"] == ["script"]
    assert calls == ["3 rain blue"]
    wf = before["workflow"]
    if change == "count":
        wf["steps"][0]["config"]["scene_count"] = 5
        patch, expected = {"workflow": wf}, "5 rain blue"
    elif change == "topic":
        patch, expected = {"topic": "snow"}, "3 snow blue"
    else:
        wf["variables"]["style"] = "grey"
        patch, expected = {"workflow": wf}, "3 rain grey"

    engine.update_run_config(rid, patch)
    restored = WorkflowEngine(tmp_path, studio, None, lambda line: None)
    saved = restored.get_run(rid)
    state = saved["step_states"]["script"]
    assert saved["paused_step_ids"] == []
    assert state["status"] == "pending" and state["stale"]
    assert state["output"] == before["step_states"]["script"]["output"]
    restored.start_run(rid)
    reviewed = end(restored, rid)
    assert reviewed["paused_step_ids"] == ["script"]
    assert calls == ["3 rain blue", expected]
    assert not reviewed["step_states"]["script"].get("stale")
    restored.start_run(rid)
    assert end(restored, rid)["status"] == "done"
    assert len(json.loads(calls[-1].removeprefix("read "))) == int(expected[0])


def completed(*steps, variables=None):
    run = build_new_run({"name": "Changes", "steps": list(steps), "variables": variables or {}}, {"topic": "old"})
    run["status"] = "done"
    for sid, state in run["step_states"].items():
        state.update(status="done", output={"text": sid})
    return run


def affected(run):
    return {sid for sid, state in run["step_states"].items() if state.get("stale")}


def test_only_referenced_values_and_reachable_nodes_change():
    run = completed(
        node("a", "llm_script", instruction="{{vars.value}}", output_format="text"),
        node("b", "llm_script", instruction="{{a.text}}", output_format="text"),
        node("c", "llm_script", instruction="{{vars.other}}", output_format="text"),
        node("d", "llm_script", instruction="{{vars}}", output_format="text"),
        variables={"value": True, "other": "blue"},
    )
    wf = copy.deepcopy(run["workflow"])
    wf["variables"]["value"] = 1  # Python considers True == 1, the rendered strings differ.
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == {"a", "b", "d"}
    assert run["step_states"]["c"]["status"] == "done"
    assert run["status"] == "paused"


@pytest.mark.parametrize("field,value", [
    ("position", {"x": 1, "y": 5}), ("name", "New name"), ("pause_after", True),
    ("gpu_pool", ["H100"]), ("runtime_endpoint", "new-device"), ("offload_mode", "component"),
    ("extra_ref_sources", ["unused"]),
])
def test_layout_scheduling_and_inactive_ports_do_not_invalidate(field, value):
    run = completed(node("unused"), node("video", "video_gen", workflow="t2va"))
    wf = copy.deepcopy(run["workflow"])
    step = wf["steps"][1]
    target = step if field in {"position", "name", "pause_after"} else step["config"]
    target[field] = value
    apply_run_config_patch(run, {"workflow": wf})
    assert run["status"] == "done" and not affected(run)


@pytest.mark.parametrize("kind,field,value", [
    ("llm_script", "scene_count", 7), ("llm_script", "output_format", "text"),
    ("image_gen", "seed", 21), ("image_gen", "width", 1024),
    ("video_gen", "num_frames", 175), ("video_stitch", "fps", 30),
    ("asset_input", "round_ids", ["101"]), ("web_asset_fetch", "max_images", 4),
])
def test_content_setting_invalidates_downstream_only(kind, field, value):
    run = completed(node("producer", kind), node("consumer", "llm_script", instruction="{{producer}}"), node("spare"))
    wf = copy.deepcopy(run["workflow"])
    wf["steps"][0]["config"][field] = value
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == {"producer", "consumer"}
    assert run["step_states"]["spare"]["status"] == "done"


def test_topic_fallback_is_scoped_and_inactive_options_are_ignored():
    run = completed(
        node("implicit", "llm_script", instruction=""),
        node("image", "image_gen"),
        node("fixed", "image_gen", prompt_template="ink"),
        node("text", "llm_script", instruction="unchanged", output_format="text"),
        node("clip", "video_gen", workflow="t2va"),
        node("asset"),
    )
    wf = copy.deepcopy(run["workflow"])
    wf["steps"][4]["config"].update(last_frame_round_id="001", video_task="extend", video_round_id="003")
    wf["steps"][5]["config"]["note"] = "editor-only"
    apply_run_config_patch(run, {"workflow": wf})
    assert not affected(run)
    apply_run_config_patch(run, {"topic": "new"})
    assert affected(run) == {"implicit", "image", "clip"}


def test_topic_name_can_be_shadowed_by_a_step_and_unknown_variables_can_become_bound():
    run = completed(
        node("topic"), node("use", "llm_script", instruction="{{topic}}", output_format="text"),
        node("future", "llm_script", instruction="{{vars.future}}", output_format="text"),
    )
    apply_run_config_patch(run, {"topic": "new"})
    assert not affected(run)
    wf = copy.deepcopy(run["workflow"])
    wf["variables"] = {"future": "ready"}
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == {"future"}


def test_changing_a_source_to_a_literal_global_rebinds_the_template():
    run = completed(node("topic"), node("use", "llm_script", instruction="{{topic}}"))
    wf = copy.deepcopy(run["workflow"])
    del wf["steps"][0]
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == {"use"}


def test_manual_result_edit_reopens_the_consumers_only_and_records_the_adoption():
    from draw_studio.workflows.run_repository import apply_step_output_patch
    run = completed(
        node("script", "llm_script"),
        node("read", "llm_script", instruction="{{script.text}}"),
        node("next", "llm_script", instruction="{{read.text}}"), node("spare"),
    )
    apply_step_output_patch(run, "script", {"text": "script"})
    assert not affected(run)
    apply_step_output_patch(run, "script", {"text": "new"})
    assert run["step_states"]["script"]["output_source"] == "edited"
    assert run["step_states"]["script"]["status"] == "done"
    assert affected(run) == {"read", "next"}
    assert run["status"] == "paused"


def test_a_new_scalar_option_in_the_step_definition_participates_without_an_invalidation_rule(monkeypatch):
    from draw_studio.workflows.definitions import STEP_CATALOG
    script = next(s for s in STEP_CATALOG if s["type"] == "llm_script")
    monkeypatch.setitem(script["default_config"], "new_style", "ink")
    run = completed(node("a", "llm_script"))
    wf = copy.deepcopy(run["workflow"])
    wf["steps"][0]["config"]["new_style"] = "pastel"
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == {"a"}


def test_assistant_field_edit_and_undo_do_not_leave_a_completed_consumer(tmp_path):
    from draw_studio.workflows.shot_service import apply_shot_edits, read_shots, undo_change
    from tests.harness_fixture import local_runtime

    with local_runtime(tmp_path) as rt:
        engine = rt.workflows
        rid = engine.create_run({"workflow": {"name": "Undo", "steps": [
            node("script", "llm_script"), node("frames", "image_gen", scenes_from="script"),
        ]}})["id"]
        engine.update_step_output(rid, "script", {"scenes": [{"index": 1, "title": "山", "keyframe_prompt": "old"}]})
        before = engine.update_step_output(rid, "frames", {"items": [{"scene_index": 1, "round_id": "102"}]})
        shot, = read_shots(rt, rid, "script")
        change = apply_shot_edits(rt, run_id=rid, step_id="script", patches=[{
            "shot_id": shot["shot_id"], "field": "keyframe_prompt", "value": "new",
            "generation": shot["generation"], "expected_version": shot["field_versions"]["keyframe_prompt"],
        }])
        updated = engine.get_run(rid)
        assert affected(updated) == {"frames"}
        assert updated["step_states"]["frames"]["invalidated_by"] == ["script"]
        assert updated["step_states"]["script"]["output_version"] != before["step_states"]["script"]["output_version"]
        engine.update_step_output(rid, "frames", {"items": [{"scene_index": 1, "round_id": "103"}]})
        undo_change(rt, change["undo_id"])
        after = engine.get_run(rid)
        assert affected(after) == {"frames"}
        assert after["step_states"]["script"]["output_version"] == before["step_states"]["script"]["output_version"]


def test_versions_survive_rollback_writer_without_invalidating_legacy_unversioned_results(tmp_path):
    from draw_studio.workflows.run_repository import apply_step_output_patch, plan_run_start

    run = completed(node("script", "llm_script"), node("old"), node("read", "llm_script", instruction="{{script}}"))
    apply_step_output_patch(run, "script", {"text": "manual"})
    apply_step_output_patch(run, "read", {"text": "read"})
    run["topic"] = "edited by older app"
    plan_run_start(run)
    assert run["step_states"]["script"]["status"] == "pending"
    assert run["step_states"]["old"]["status"] == "done"
    assert run["step_states"]["read"]["status"] == "pending"


@pytest.mark.parametrize("source", ["asset_input", "web_asset_fetch"])
def test_upload_and_removal_invalidate_active_consumers(source):
    from draw_studio.workflows.run_repository import attach_asset_to_step, detach_asset_from_run
    run = completed(node("a", source), node("b", "image_gen", ref_sources=["a"]), node("c"))
    attach_asset_to_step(run, "a", "ref.png", 104, 32, 32)
    assert affected(run) == ({"a", "b"} if source == "asset_input" else {"b"})
    for state in run["step_states"].values():
        state.update(status="done", stale=False)
    detach_asset_from_run(run, "ref.png")
    assert affected(run) == ({"a", "b"} if source == "asset_input" else {"b"})


@pytest.mark.parametrize("engine", ["diffusers", "comfyui"])
def test_only_active_engine_configuration_affects_the_image(engine):
    run = completed(node("a", "image_gen", engine=engine))
    wf = copy.deepcopy(run["workflow"])
    wf["steps"][0]["config"]["comfy"] = {"steps": 37}
    apply_run_config_patch(run, {"workflow": wf})
    assert affected(run) == ({"a"} if engine == "comfyui" else set())


def test_new_node_declares_one_executor_and_records_actual_topic_reads(tmp_path, monkeypatch):
    from draw_studio.workflows import definitions
    from draw_studio.workflows.steps.registry import EXECUTORS

    assert set(EXECUTORS) == {s["type"] for s in definitions.STEP_CATALOG}

    def caption(engine, task):
        return {"text": task.step["config"]["title"] or task.topic}

    kind = "test_caption"
    monkeypatch.setitem(definitions._STEP_BY_TYPE, kind, {
        "type": kind, "label": "Caption", "default_config": {"title": ""},
    })
    monkeypatch.setitem(EXECUTORS, kind, caption)
    engine = WorkflowEngine(tmp_path, None, None, lambda line: None)
    rid = engine.create_run({"topic": "sea", "workflow": {"name": "Titles", "steps": [
        node("fixed", kind, title="rain"), node("derived", kind),
    ]}})["id"]
    engine.start_run(rid)
    run = end(engine, rid)
    assert run["status"] == "done"
    assert run["step_states"]["derived"]["output"] == {"text": "sea"}
    assert run["step_states"]["fixed"]["output"] == {"text": "rain"}
    changed = engine.update_run_config(rid, {"topic": "sky"})
    assert affected(changed) == {"derived"}
    engine = WorkflowEngine(tmp_path, None, None, lambda line: None)
    engine.start_run(rid)
    resumed = end(engine, rid)
    assert resumed["step_states"]["fixed"] == run["step_states"]["fixed"]
    assert resumed["step_states"]["derived"]["output"] == {"text": "sky"}


def test_disconnected_edits_report_only_the_causes_reaching_each_step():
    run = completed(
        node("a", "llm_script", instruction="one"),
        node("b", "llm_script", instruction="{{a.text}}"),
        node("c", "llm_script", instruction="two"),
        node("d", "llm_script", instruction="{{c.text}}"),
        node("both", "llm_script", instruction="{{b.text}} {{d.text}}"),
    )
    wf = copy.deepcopy(run["workflow"])
    for step in wf["steps"][::2][:2]:
        step["config"]["instruction"] += " changed"
    apply_run_config_patch(run, {"workflow": wf})
    states = run["step_states"]
    assert states["b"]["invalidated_by"] == ["a"]
    assert states["d"]["invalidated_by"] == ["c"]
    assert states["both"]["invalidated_by"] == ["a", "c"]


def test_incomplete_shot_list_never_becomes_an_adoptable_review():
    from draw_studio.workflows.run_repository import refresh_reviews

    run = completed(node("script", "llm_script"))
    state = run["step_states"]["script"]
    state.update(status="error", output={"partial": True, "completed": 1, "total": 3, "scenes": [{"title": "one"}]})
    apply_run_config_patch(run, {"topic": "new topic"})
    refresh_reviews(run)
    assert run["step_states"]["script"]["stale"]
    assert not run["step_states"]["script"].get("review_version")


@pytest.mark.parametrize("change", ["topic", "output", "unchanged"])
def test_startup_reconciles_older_writer_before_first_review_or_execution(tmp_path, change):
    from draw_studio.workflows.execution_inputs import content_version

    engine = WorkflowEngine(tmp_path, None, None, lambda _: None)
    rid = engine.create_run({"topic": "old", "workflow": {"name": "Rollback", "steps": [
        node("script", "llm_script"), node("read", "llm_script", instruction="{{script}}"), node("other"),
    ]}})["id"]
    engine.update_step_output(rid, "script", {"scenes": [{"title": "arrive", "keyframe_prompt": "dawn"}]})
    engine.update_step_output(rid, "read", {"text": "old downstream"})
    engine.update_step_output(rid, "other", {"asset_files": []})
    disk = engine._repo.read_run(rid)
    disk["status"] = "done"
    if change == "topic":
        disk["topic"] = "a new idea"
    if change == "output":
        disk["step_states"]["script"]["output"]["scenes"][0]["keyframe_prompt"] = "night"
    engine._repo.write_run(disk)

    reopened = WorkflowEngine(tmp_path, None, None, lambda _: None)
    run = reopened.get_run(rid)
    assert affected(run) == {"topic": {"script", "read"}, "output": {"read"}, "unchanged": set()}[change]
    assert run["status"] == ("done" if change == "unchanged" else "paused")
    state = run["step_states"]["script"]
    assert state["output_version"] == content_version(state["output"])
    assert bool(state.get("review_version")) == (change == "topic")
    if change != "unchanged":
        assert run["step_states"]["read"]["invalidated_by"] == ["script"]
    assert run["step_states"]["other"] == disk["step_states"]["other"]
    again = WorkflowEngine(tmp_path, None, None, lambda _: None)
    assert again.get_run(rid) == run
