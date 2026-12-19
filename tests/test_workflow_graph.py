"""Workflow graph contracts and synchronized scheduler integration tests."""
import json
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from draw_studio.errors import StateConflict
from draw_studio.workflows.copilot import recent_exchanges
from draw_studio.workflows.definitions import normalize_workflow_def
from draw_studio.workflows.engine import WorkflowEngine
from draw_studio.workflows.graph import WorkflowGraph
from tests.harness_fixture import local_runtime
from tests.http_fixture import png


@pytest.fixture
def engine(tmp_path):
    return WorkflowEngine(tmp_path, None, None, lambda line: None)


def node(sid, kind="asset_input", **config):
    return {"id": sid, "type": kind, "config": config}


def consumer(sid, *sources):
    return node(sid, "llm_script", instruction=" ".join("{{" + s + ".value}}" for s in sources))


def create(engine, *steps):
    return engine.create_run({"workflow": {"name": "Graph", "steps": list(steps)}, "topic": "test"})["id"]


def wait_state(engine, rid, check):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        run = engine.get_run(rid)
        if check(run):
            return run
        time.sleep(.01)
    pytest.fail(f"Timed out waiting for run {rid}: {run}")


def end(engine, rid):
    return wait_state(engine, rid, lambda r: r["status"] != "running")


def test_ports_templates_and_independent_additions(engine):
    steps = [
        node("use", "image_gen", scenes_from="script", ref_sources=["b", "a"],
             prompt_template="{{ script.text }} {{vars.tone}} {{scene.title}} {{a}} {{topic}}",
             prompt_prefix="{{literal.prefix}}"),
        node("script", "llm_script", instruction="{{b.role}} {{scene_count}}"),
        node("b", note="{{literal.note}}"), node("a"), node("character_assets"), node("web_refs"), node("keyframes", "image_gen"),
    ]
    wf = normalize_workflow_def({"name": "Fields", "steps": steps, "variables": {"tone": "blue"}})
    graph = WorkflowGraph(wf["steps"])
    assert graph.parents["use"] == {"a", "b", "script"}
    assert graph.parents["script"] == {"b"}
    assert not graph.parents["keyframes"]
    assert wf["steps"][0]["config"]["ref_sources"] == ["b", "a"]
    catalog = {c["type"]: c for c in engine.list_workflows()["step_catalog"]}
    assert catalog["image_gen"]["input_ports"]["ref_sources"] == {
        "multiple": True, "source_types": ["asset_input", "web_asset_fetch", "image_gen"], "active_when": None,
    }
    for kind in ("video_gen", "h3_prompt"):
        ports = catalog[kind]["input_ports"]
        assert ports["video_from"]["active_when"] == ports["extra_ref_sources"]["active_when"] == {
            "field": "workflow", "equals": "ref2va",
        }
        assert ports["keyframe_from"]["active_when"] is None
    assert catalog["video_stitch"]["input_ports"]["clips_from"]["active_when"] == {
        "field": "clip_round_ids", "empty": True,
    }
    assert catalog["web_asset_fetch"]["template_fields"] == ["url", "search_query", "instruction"]
    for wf in engine.list_workflows()["builtin"]:
        WorkflowGraph(wf["steps"]).validate()


@pytest.mark.parametrize("steps,message", [
    ([node("image", "image_gen", ref_sources="x"), node("x")], "列表"),
    ([node("im", "image_gen", scenes_from=["script"]), node("script", "llm_script")], "步骤 ID"),
    ([node("im", "image_gen", ref_sources=[{}])], "步骤 ID"),
    ([node("im", "image_gen", ref_sources=["im"])], "循环依赖"),
    ([consumer("p", "missing")], "missing"),
    ([node("p", "image_gen", scenes_from="absent")], "absent"),
    ([node("a"), node("p", "video_gen", prompts_from="a")], "类型不符"),
    ([consumer("a", "b"), node("b", "image_gen", scenes_from="a")], "循环依赖"),
    ([node("ref"), node("asset", ref_sources=["ref"])], "没有输入端口"),
    ([node("duplicate"), node("duplicate")], "ID 重复"),
])
def test_invalid_graph_writes_are_atomic(engine, steps, message):
    rid = create(engine, node("original"))
    before = engine.get_run(rid)
    with pytest.raises(ValueError, match=message):
        engine.update_run_config(rid, {"topic": "discard this change", "workflow": {"steps": steps}})
    assert engine.get_run(rid) == before


def test_overlapping_branches_join_only_after_committed_outputs(engine, monkeypatch):
    rid = create(engine, consumer("join", "fast_child", "slow"), consumer("fast_child", "fast"),
                 node("slow"), node("fast"))
    roots = threading.Barrier(3, timeout=5)
    releases = {sid: threading.Event() for sid in ("fast", "slow")}
    child = threading.Event()

    def execute(task):
        run = task.run
        step = task.step
        sid = step["id"]
        if sid in releases:
            roots.wait()
            assert releases[sid].wait(5)
        elif sid == "fast_child":
            assert run["step_states"]["fast"]["output"] == {"value": "fast"}
            child.set()
        else:
            for parent in ("slow", "fast_child"):
                assert run["step_states"][parent]["output"] == {"value": parent}
        return {"value": sid}

    monkeypatch.setattr(engine, "_run_step", execute)
    engine.start_run(rid)
    try:
        roots.wait()
        running = engine.get_run(rid)
        assert {sid for sid, st in running["step_states"].items() if st["status"] == "running"} == releases.keys()
        assert running["current_step_id"] in releases
        releases["fast"].set()
        assert child.wait(5), "A ready consumer was held behind a slower, unrelated root"
        assert engine.get_run(rid)["step_states"]["join"]["status"] == "pending"
    finally:
        for event in releases.values():
            event.set()
    assert end(engine, rid)["status"] == "done"


def test_failed_branch_blocks_its_consumers_and_resume_preserves_siblings(engine, monkeypatch):
    rid = create(engine, consumer("blocked", "bad"), consumer("healthy", "ok"), node("bad"), node("ok"))
    roots = threading.Barrier(3, timeout=5)
    release = threading.Event()
    calls = Counter()

    def execute(task):
        step = task.step
        sid = step["id"]
        calls[sid] += 1
        if sid in {"bad", "ok"} and calls[sid] == 1:
            roots.wait()
            if sid == "bad":
                raise ValueError("branch failed")
            assert release.wait(5)
        return {"value": sid}

    monkeypatch.setattr(engine, "_run_step", execute)
    engine.start_run(rid)
    try:
        roots.wait()
        run = wait_state(engine, rid, lambda r: r["step_states"]["bad"]["status"] == "error")
        assert run["status"] == "running"
        assert run["step_states"]["blocked"]["status"] == "pending"
        assert run["current_step_id"] == "ok"
    finally:
        release.set()
    run = end(engine, rid)
    assert run["status"] == "error" and "branch failed" in run["error"]
    assert run["step_states"]["healthy"]["status"] == "done"
    assert not calls["blocked"]
    engine.start_run(rid)
    assert end(engine, rid)["status"] == "done"
    assert calls == {"bad": 2, "blocked": 1, "ok": 1, "healthy": 1}


def test_checkpoint_drains_workers_and_partial_resume_stays_on_branch(engine, monkeypatch):
    gate = {**node("gate"), "pause_after": True}
    rid = create(engine, consumer("reviewed", "gate"), consumer("other_child", "other"), gate, node("other"))
    roots = threading.Barrier(3, timeout=5)
    release = threading.Event()
    calls = Counter()

    def execute(task):
        run = task.run
        step = task.step
        sid = step["id"]
        calls[sid] += 1
        if calls[sid] == 1 and sid in {"gate", "other"}:
            roots.wait()
            if sid == "other":
                assert release.wait(5)
        if sid == "reviewed":
            return {"value": run["step_states"]["gate"]["output"]["value"]}
        return {"value": calls[sid]}

    monkeypatch.setattr(engine, "_run_step", execute)
    engine.start_run(rid)
    try:
        roots.wait()
        run = wait_state(engine, rid, lambda r: r["step_states"]["gate"]["status"] == "done")
        assert run["status"] == "running" and not calls["reviewed"]
        with pytest.raises(StateConflict):
            engine.update_step_output(rid, "gate", {"value": 17})
    finally:
        release.set()
    assert end(engine, rid)["status"] == "paused"
    engine.update_step_output(rid, "gate", {"value": 17})
    # Leave an unrelated ready consumer pending while rerunning just the gate's branch.
    engine.start_run(rid, from_step_id="gate")
    assert end(engine, rid)["status"] == "paused"
    engine = WorkflowEngine(engine.root, None, None, lambda line: None)
    monkeypatch.setattr(engine, "_run_step", execute)
    engine.update_step_output(rid, "gate", {"value": 23})
    engine.start_run(rid)
    run = end(engine, rid)
    assert run["status"] == "paused" and run["step_states"]["reviewed"]["output"] == {"value": 23}
    assert run["step_states"]["other_child"]["status"] == "pending"
    engine.start_run(rid)
    assert end(engine, rid)["status"] == "done"
    engine.start_run(rid, from_step_id="gate", single_step=True)
    single = end(engine, rid)
    # Replacing the reviewed source must flag only its former consumer.
    assert single["status"] == "paused"
    assert single["step_states"]["reviewed"]["stale"]
    assert single["step_states"]["other_child"]["status"] == "done"
    assert calls == {"gate": 3, "other": 1, "reviewed": 1, "other_child": 1}


def test_cancel_and_retry_have_no_stale_workers(engine, monkeypatch):
    rid = create(engine, consumer("join", "x", "y"), node("x"), node("y"), node("saved"))
    engine.update_step_output(rid, "saved", {"value": "kept"})
    before = engine.get_run(rid)
    with pytest.raises(StateConflict, match="上游步骤"):
        engine.start_run(rid, from_step_id="join", single_step=True)
    assert engine.get_run(rid) == before
    roots = threading.Barrier(3, timeout=5)
    release = threading.Event()

    def execute(task):
        roots.wait()
        assert release.wait(5)
        return {"value": "discard canceled output"}

    monkeypatch.setattr(engine, "_run_step", execute)
    engine.start_run(rid)
    try:
        roots.wait()
        engine.cancel_run(rid)
        with pytest.raises(StateConflict):
            engine.start_run(rid)
    finally:
        release.set()
    run = end(engine, rid)
    assert run["status"] == "canceled" and run["current_step_id"] is None
    for sid in ("x", "y"):
        assert run["step_states"][sid]["status"] == "canceled"
        assert not run["step_states"][sid]["output"]
    assert run["step_states"]["join"]["status"] == "pending"
    monkeypatch.setattr(engine, "_run_step", lambda task: {"value": task.step["id"]})
    engine.start_run(rid)
    run = end(engine, rid)
    assert run["status"] == "done" and run["step_states"]["saved"]["output"] == {"value": "kept"}


def test_legacy_defaults_and_interrupted_runs(engine, tmp_path, monkeypatch):
    rid = create(engine, node("image", "image_gen"), node("script", "llm_script"), node("character_assets"))
    path = engine.runs_dir / rid / "run.json"
    raw = json.loads(path.read_text())
    del raw["workflow"]["graph_version"]
    image = raw["workflow"]["steps"][0]["config"]
    image.update(scenes_from="script", ref_sources=["web_refs", "character_assets"])
    del image["runtime_endpoint"]
    raw.update(status="running", current_step_id="character_assets")
    raw["step_states"]["script"].update(status="done", output={"text": "old"}, shot_generation=7)
    for sid in ("image", "character_assets"):
        raw["step_states"][sid].update(status="running", progress="old progress")
    path.write_text(json.dumps(raw))
    engine.defs_path.write_text(json.dumps([raw["workflow"]]))
    recovered = WorkflowEngine(tmp_path, None, None, lambda line: None)
    on_disk = recovered.get_run(rid)
    assert on_disk["status"] == "paused" and on_disk["current_step_id"] is None
    assert on_disk["step_states"]["script"] == raw["step_states"]["script"]
    for sid in ("image", "character_assets"):
        assert on_disk["step_states"][sid]["status"] == "pending"
        assert not on_disk["step_states"][sid]["progress"]
    for wf in (on_disk["workflow"], recovered.get_workflow(raw["workflow"]["id"])):
        assert wf["steps"][0]["config"]["ref_sources"] == ["character_assets"]
        assert wf["steps"][0]["config"]["scenes_from"] == "script"
        assert wf["steps"][0]["config"]["runtime_endpoint"] == ""
    calls = []
    def execute(task):
        step = task.step
        calls.append(step["id"])
        return {"ok": True}
    monkeypatch.setattr(recovered, "_run_step", execute)
    recovered.start_run(rid)
    assert end(recovered, rid)["status"] == "done"
    assert calls == ["character_assets", "image"]


def test_templates_keep_gallery_bindings_and_detach_run_uploads(engine, tmp_path):
    source_id = create(engine, node("assets", round_ids=["007"]),
                       node("image", "image_gen", ref_sources=["assets"], runtime_endpoint="held-card"))
    blob = png((32, 24))
    uploaded = engine.upload_asset(source_id, blob, step_id="assets")["filename"]
    source = engine.get_run(source_id)["workflow"]
    assert source["steps"][0]["config"]["asset_files"] == [uploaded]

    def check_template(workflow):
        assets, image = [step["config"] for step in workflow["steps"]]
        assert assets["asset_files"] == []
        assert assets["round_ids"] == ["007"]
        assert image["runtime_endpoint"] == "held-card"
        assert image["ref_sources"] == ["assets"]

    saved, templates = engine.save_workflow(source)
    check_template(saved)
    check_template(templates[0])
    check_template(json.loads(engine.defs_path.read_text())[0])
    assert source["steps"][0]["config"]["asset_files"] == [uploaded]

    # Simulate a template written by the old HTTP or legacy UI path.
    saved["steps"][0]["config"]["asset_files"] = [uploaded]
    engine.defs_path.write_text(json.dumps([saved]))
    reloaded = WorkflowEngine(tmp_path, None, None, lambda line: None)
    check_template(reloaded.list_workflows()["custom"][0])
    cloned = reloaded.create_run({"workflow_id": saved["id"]})
    check_template(cloned["workflow"])
    assert cloned["assets"] == []
    original = reloaded.get_run(source_id)
    assert original["workflow"]["steps"][0]["config"]["asset_files"] == [uploaded]
    assert reloaded.asset_path(source_id, uploaded).read_bytes() == blob


def test_generation_steps_enqueue_held_only_with_independent_endpoints(engine):
    submitted = {}
    both_enqueued = threading.Barrier(2, timeout=5)
    step_ids = {}
    def enqueue(payload, *, reservation, **refs):
        submitted[payload["workflow_step_id"]] = payload
        both_enqueued.wait()
        step_ids[reservation.job_id] = payload["workflow_step_id"]
        return [{"id": reservation.job_id}]

    engine.studio = SimpleNamespace(
        colab=SimpleNamespace(has_credentials=lambda: True), enqueue_with_refs=enqueue,
        wait_for_job=lambda job_id, **kw: {"status": "done", "round_id": "001" if step_ids[job_id] == "still" else "002"},
    )
    rid = create(engine, node("still", "image_gen", runtime_endpoint="held-A"),
                 node("motion", "video_gen", workflow="t2va"))
    engine.start_run(rid)
    run = end(engine, rid)
    assert run["status"] == "done", run["error"]
    assert submitted["still"]["runtime_endpoint"] == "held-A"
    assert submitted["motion"]["runtime_endpoint"] == ""
    for sid, payload in submitted.items():
        assert payload["held_only"] is True and payload["workflow_run_id"] == rid
        assert payload["workflow_step_id"] == sid


def test_concurrent_prompt_steps_write_distinct_chat_histories(tmp_path, monkeypatch):
    # Exercise the real workflow, pure-DSH turn routing, turn registration and persisted histories.
    with local_runtime(tmp_path) as runtime:
        writing = threading.Barrier(3, timeout=5)
        release = threading.Event()

        def fake_run_turn(editor, session_id, turn_id, prompt, prior, emit, cancel, **kwargs):
            writing.wait()
            assert release.wait(5)
            # Extract the user step prompt (between title line and 写作要求).
            body = prompt.split("\n\n写作要求\n", 1)[0].split("\n\n", 1)[-1]
            return body

        monkeypatch.setattr(runtime.dsh, "enabled", True)
        monkeypatch.setattr(type(runtime.dsh), "connected", property(lambda self: True))
        monkeypatch.setattr(
            runtime.dsh,
            "status",
            lambda wait=False: {"routable": True, "default_model": {"provider": "openai", "model": "test"}},
        )
        monkeypatch.setattr(runtime.dsh, "run_turn", fake_run_turn)
        engine = runtime.workflows
        rid = create(engine, *(node(sid, "llm_script", instruction=sid, output_format="text") for sid in ("a", "b")))
        engine.start_run(rid)
        try:
            writing.wait()
            with runtime.harness_sessions.lock:
                turn_keys = set(runtime.harness_sessions.active_turns)
            assert len(turn_keys) == 2 and rid not in turn_keys
            interactive_key = runtime.harness_store.prompt_session("workflow_run", rid)
            assert interactive_key.startswith("as_") and interactive_key not in turn_keys
        finally:
            release.set()
        run = end(engine, rid)
        assert run["status"] == "done", run["error"]
        for sid in ("a", "b"):
            assert run["step_states"][sid]["output"]["text"] == sid
        assert {recent_exchanges(tmp_path, k)[0]["answer"] for k in turn_keys} == {"a", "b"}
        assert recent_exchanges(tmp_path, rid) == []


def test_enabled_ports_and_rewiring_invalidate_only_the_consumers(engine, monkeypatch):
    rid = create(engine, node("edit", "video_gen", workflow="t2va", video_from="clip", extra_ref_sources=["ref"]),
                 node("clip", "video_gen"), node("ref"),
                 node("cut", "video_stitch", clips_from="edit", clip_round_ids=["001"]),
                 consumer("title", "edit"), node("spare"))
    run = engine.get_run(rid)
    assert not WorkflowGraph(run["workflow"]["steps"]).parents["edit"]
    assert not WorkflowGraph(run["workflow"]["steps"]).parents["cut"]
    calls = Counter()
    def execute(task):
        step = task.step
        calls[step["id"]] += 1
        return {"value": calls[step["id"]]}
    monkeypatch.setattr(engine, "_run_step", execute)
    engine.start_run(rid)
    old = end(engine, rid)
    steps = list(reversed(old["workflow"]["steps"]))
    assert engine.update_run_config(rid, {"workflow": {"steps": steps}})["step_states"] == old["step_states"]
    edit = next(st for st in steps if st["id"] == "edit")
    edit["config"]["workflow"] = "ref2va"
    new = engine.update_run_config(rid, {"workflow": {"steps": steps}})
    assert WorkflowGraph(new["workflow"]["steps"]).parents["edit"] == {"clip", "ref"}
    assert new["status"] == "paused"
    for sid in ("edit", "title"):
        assert new["step_states"][sid]["status"] == "pending"
        assert new["step_states"][sid]["output"] == old["step_states"][sid]["output"]
    for sid in ("clip", "cut", "spare", "ref"):
        assert new["step_states"][sid] == old["step_states"][sid]
    engine.start_run(rid)
    assert end(engine, rid)["status"] == "done"
    assert calls == {"edit": 2, "title": 2, "clip": 1, "cut": 1, "ref": 1, "spare": 1}


def test_disabled_producer_does_not_feed_a_consumer(engine, monkeypatch):
    rid = create(engine, node("unrelated"), consumer("consumer", "source"), {**node("source"), "enabled": False})
    monkeypatch.setattr(engine, "_run_step", lambda task: {"value": task.step["id"]})
    engine.start_run(rid)
    run = end(engine, rid)
    assert run["status"] == "error" and "source" in run["error"]
    assert run["step_states"]["source"]["status"] == "skipped"
    assert run["step_states"]["unrelated"]["status"] == "done"
    assert run["step_states"]["consumer"]["status"] == "pending"
    run["workflow"]["steps"][-1]["enabled"] = True
    engine.update_run_config(rid, {"workflow": run["workflow"]})
    engine.start_run(rid)
    assert end(engine, rid)["status"] == "done"


def test_final_cut_summary_uses_published_round_after_reordering(engine):
    rid = create(engine, node("published", "video_stitch"), node("earlier", "video_stitch"))
    engine.update_step_output(rid, "published", {"final_round_id": "101"})
    engine.update_step_output(rid, "earlier", {"final_round_id": "099"})
    assert engine.list_runs()[0]["final_round_id"] == "101"


def test_inactive_reference_video_cannot_close_a_cycle(engine):
    rid = create(engine, node("video", "video_gen", workflow="t2va", video_from="stitch", extra_ref_sources=["missing"]),
                 node("stitch", "video_stitch", clips_from="video"))
    wf = engine.get_run(rid)["workflow"]
    assert WorkflowGraph(wf["steps"]).parents == {"video": set(), "stitch": {"video"}}
    wf["steps"][0]["config"]["workflow"] = "ref2va"
    with pytest.raises(ValueError, match="循环依赖"):
        engine.update_run_config(rid, {"workflow": wf})


@pytest.mark.parametrize("missing", ["missing", "clips"])
def test_manual_gallery_clips_ignore_dangling_clips_from(engine, missing):
    rid = create(engine, node("cut", "video_stitch", clip_round_ids=["001"], clips_from=missing))
    wf = engine.get_run(rid)["workflow"]
    assert not WorkflowGraph(wf["steps"]).parents["cut"]
    assert wf["steps"][0]["config"]["clips_from"] == missing
    wf["steps"][0]["config"]["clip_round_ids"] = []
    with pytest.raises(ValueError, match=missing):
        engine.update_run_config(rid, {"workflow": wf})
