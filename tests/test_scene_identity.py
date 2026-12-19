"""Shot identity across edits, order changes, publication and local recomputation."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.shot_service import read_shots
from tests.harness_fixture import local_runtime
from tests.http_fixture import png
from tests.test_workflow_graph import end, node


def story(rt):
    engine = rt.workflows
    run = engine.create_run({"topic": "sea", "workflow": {"name": "Storyboard", "steps": [
        node("script", "llm_script"),
        node("frames", "image_gen", scenes_from="script"),
        node("independent"),
    ]}})
    return engine.update_step_output(run["id"], "script", {"scenes": [
        {"index": i, "title": f"scene {i}", "keyframe_prompt": title}
        for i, title in enumerate(["sea", "train", "home"], 1)
    ]})


def save_frame(rt, title, **meta):
    f = rt.root / "test-frame.png"
    f.write_bytes(png((128, 128)))
    return rt.store.save(f, "image", {"prompt": title, **meta})


@contextmanager
def generation(rt):
    submissions = {}

    def submit(payload, *, reservation, **kwargs):
        jid = reservation.job_id
        assert jid not in submissions
        submissions[jid] = payload["prompt"]
        return [{"id": jid}]

    def wait(jid, **kwargs):
        return {"status": "done", "seed": 17, "round_id": save_frame(rt, submissions[jid], job_id=jid)}

    with patch.object(rt.studio.colab, "has_credentials", return_value=True), \
         patch.object(rt.studio, "enqueue_with_refs", side_effect=submit), \
         patch.object(rt.studio, "wait_for_job", side_effect=wait):
        yield submissions


def execute(rt, rid, **options):
    rt.workflows.start_run(rid, **options)
    run = end(rt.workflows, rid)
    assert run["status"] == "done", run["error"]
    return run


def rows(run, step="frames"):
    out = run["step_states"][step]["output"]
    return out["scenes" if step == "script" else "items"]


def reindex(items):
    return [{**item, "index": i} for i, item in enumerate(items, 1)]


def test_inserting_a_row_never_steals_the_id_of_the_row_it_displaces(tmp_path):
    with local_runtime(tmp_path) as rt:
        run = story(rt)
        before = rows(run, "script")
        fresh = {"title": "new", "keyframe_prompt": "sunrise"}
        edited = rt.workflows.update_step_output(run["id"], "script", {"scenes": reindex([fresh, *before])})
        after = rows(edited, "script")
        assert [r["shot_id"] for r in after[1:]] == [r["shot_id"] for r in before]
        assert after[0]["shot_id"] not in {r["shot_id"] for r in before}


def test_only_changed_shots_are_submitted_and_their_siblings_follow_reordering(tmp_path):
    with local_runtime(tmp_path) as rt, generation(rt) as sent:
        rid = story(rt)["id"]
        original = execute(rt, rid)
        a, b, c = rows(original, "script")
        frames = rows(original)
        assert [r["source_shot_id"] for r in frames] == [r["shot_id"] for r in (a, b, c)]
        b = dict(b, keyframe_prompt="night train")
        rt.workflows.update_step_output(rid, "script", {"scenes": reindex([c, b, a])})
        # Even while stale, the viewer must not attach another shot's image.
        assert [s["keyframe_round_id"] for s in read_shots(rt, rid, "script")] == [
            frames[2]["round_id"], frames[1]["round_id"], frames[0]["round_id"]]
    with local_runtime(tmp_path) as rt, generation(rt) as replayed:
        updated = execute(rt, rid)
        assert list(sent.values()) == ["sea", "train", "home"]
        assert list(replayed.values()) == ["night train"]
        products = rows(updated)
        assert [r["scene_index"] for r in products] == [1, 2, 3]
        assert products[0]["round_id"] == frames[2]["round_id"]
        assert products[2]["round_id"] == frames[0]["round_id"]
        assert updated["step_states"]["independent"] == original["step_states"]["independent"]
        # Regenerating a completed step deliberately is a different action.
        execute(rt, rid, from_step_id="frames", single_step=True, clear_checkpoint=True)
        assert len(replayed) == 4


def test_adoption_is_versioned_and_moves_with_the_shot_not_the_slot(tmp_path):
    with local_runtime(tmp_path) as rt, generation(rt) as submitted:
        rid = story(rt)["id"]
        original = execute(rt, rid)
        a, b, c = copy.deepcopy(rows(original, "script"))
        picked = save_frame(rt, "artist selection")
        version = original["step_states"]["frames"]["output_version"]
        applied = rt.workflows.adopt_scene(rid, "frames", b["shot_id"], picked, if_output_version=version)
        assert rows(applied)[1]["round_id"] == picked and rows(applied)[1]["adopted"]
        with pytest.raises(HarnessError) as conflict:
            rt.workflows.adopt_scene(rid, "frames", b["shot_id"], None, if_output_version=version)
        assert conflict.value.code == "revision_conflict"
        b["keyframe_prompt"] = "do not replace artist selection"
        rt.workflows.update_step_output(rid, "script", {"scenes": reindex([b, a, c])})
        moved = execute(rt, rid)
        assert len(submitted) == 3
        assert rows(moved)[0]["round_id"] == picked and rows(moved)[0]["adopted"]
        rt.workflows.adopt_scene(rid, "frames", b["shot_id"], None,
                                if_output_version=moved["step_states"]["frames"]["output_version"])
        replacement = execute(rt, rid)
        assert len(submitted) == 4
        assert rows(replacement)[0]["round_id"] != picked
        assert not rows(replacement)[0].get("adopted")


def test_agent_and_http_cannot_overwrite_each_others_shot_choice(tmp_path):
    import requests
    from draw_studio.application import create_app
    from draw_studio.workflows.agent_tools import EditorTools, editor_revision
    from tests.http_fixture import serving

    with local_runtime(tmp_path) as rt, generation(rt):
        run = execute(rt, story(rt)["id"])
        rid = run["id"]
        tool = "studio_manage_run_assets"
        editor = EditorTools(rt, run, run_id=rid, selected="frames", revision=editor_revision(run))
        binding, = editor.call(tool, {"op": "list", "step_id": "frames"})["bindings"]
        shot_id = binding["shots"][1]["shot_id"]
        new_round = save_frame(rt, "selected")
        change = {"shot_id": shot_id, "round_id": new_round, "if_output_version": binding["output_version"]}
        adopted = editor.call(tool, {"op": "adopt", "step_id": "frames", **change})
        assert adopted["round_id"] == new_round and adopted["output_version"] != binding["output_version"]
        with serving(create_app(services=rt)) as base:
            path = f"{base}/api/workflows/runs/{rid}/steps/frames/adoption"
            headers = {"Authorization": "Bearer fixture-token"}
            stale = requests.post(path, headers=headers, json=change, timeout=5)
            assert stale.status_code == 409 and stale.json()["code"] == "revision_conflict"
            clear = dict(change, if_output_version=adopted["output_version"], round_id=None)
            result = requests.post(path, headers=headers, json=clear, timeout=5)
            assert result.status_code == 200, result.text
            assert result.json()["run"]["step_states"]["frames"]["stale"]
            with pytest.raises(HarnessError) as err:
                editor.call(tool, {"op": "adopt", "step_id": "frames", **change})
            assert err.value.code == "revision_conflict"


def test_generated_prompts_reuse_unaffected_human_edits_and_original_shot_anchors(tmp_path):
    from draw_studio.workflows.shot_service import apply_shot_edits

    calls = []

    def write(brief, **kwargs):
        calls.append(brief)
        return {"prompt": "generated " + str(len(calls))}

    with local_runtime(tmp_path) as rt, generation(rt), patch.object(rt.studio, "write_prompt_rich", side_effect=write):
        initial = story(rt)
        rid = initial["id"]
        workflow = initial["workflow"]
        workflow["steps"].append(node("prompts", "h3_prompt", scenes_from="script", keyframe_from="frames"))
        rt.workflows.update_run_config(rid, {"workflow": workflow})
        first = execute(rt, rid)
        prompt = read_shots(rt, rid, "prompts")[0]
        apply_shot_edits(rt, run_id=rid, step_id="prompts", patches=[{
            "shot_id": prompt["shot_id"], "field": "video_prompt", "generation": prompt["generation"],
            "expected_version": prompt["field_versions"]["video_prompt"], "value": "human revision",
        }])
        b = rows(first, "script")[1]
        picked = save_frame(rt, "artist's replacement")
        rt.workflows.adopt_scene(rid, "frames", b["shot_id"], picked,
                                 if_output_version=first["step_states"]["frames"]["output_version"])
        second = execute(rt, rid)
        updated = rows(second, "prompts")
        assert len(calls) == 4
        assert updated[0]["video_prompt"] == "human revision"
        assert updated[0]["shot_id"] == prompt["shot_id"]
        assert updated[1]["keyframe_round_id"] == picked
        assert updated[1]["shot_id"] != rows(first, "prompts")[1]["shot_id"]
        assert updated[1]["source_shot_id"] == b["shot_id"]


def test_single_step_replacement_marks_existing_dependants_without_running_them(tmp_path):
    from draw_studio.workflows.engine import WorkflowEngine

    engine = WorkflowEngine(tmp_path, None, None, lambda _: None)
    rid = engine.create_run({"workflow": {"name": "Single", "steps": [
        node("source"), node("child", "llm_script", instruction="{{source}}"),
    ]}})["id"]
    with patch.object(engine, "_run_step", side_effect=lambda task: {"text": task.step["id"]}):
        engine.start_run(rid)
        assert end(engine, rid)["status"] == "done"
        engine.start_run(rid, from_step_id="source", single_step=True)
        assert end(engine, rid)["status"] == "done"
    with patch.object(engine, "_run_step", return_value={"text": "different"}) as called:
        engine.start_run(rid, from_step_id="source", single_step=True)
        run = end(engine, rid)
        assert called.call_count == 1
        assert run["status"] == "paused"
        assert run["step_states"]["child"]["stale"]


def test_replacing_a_clip_recomputes_only_the_successor_using_its_last_frame(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Fixture needs FFmpeg and ffprobe")
    with local_runtime(tmp_path) as rt:
        def clip(color, jid=""):
            file = tmp_path / (color + ".mp4")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x128:r=24",
                            "-t", "1.5", "-pix_fmt", "yuv420p", "-y", str(file)], check=True)
            return rt.store.save(file, "video", {"prompt": color, "job_id": jid})
        manual = clip("gold")
        run = rt.workflows.create_run({"workflow": {"name": "Chain", "steps": [
            node("script", "llm_script"), node("base", "video_gen", scenes_from="script", workflow="t2va"),
            node("chain", "video_gen", scenes_from="script", workflow="fl2va",
                 video_from="base", auto_chain={"enabled": True}),
        ]}})
        rid = run["id"]
        rt.workflows.update_step_output(rid, "script", {"scenes": [
            {"index": i, "title": name, "video_prompt": name} for i, name in enumerate(["rain", "sea", "dawn"], 1)
        ]})
        jobs = {}
        colors = iter(["red", "blue", "lime", "orange", "purple", "cyan", "pink"])

        def send(payload, *, reservation, **kwargs):
            jobs[reservation.job_id] = (payload["workflow_step_id"], payload["prompt"])
            return [{"id": reservation.job_id}]

        def finish(jid, **kwargs):
            return {"status": "done", "seed": 1, "round_id": clip(next(colors), jid)}

        with patch.object(rt.studio.colab, "has_credentials", return_value=True), \
             patch.object(rt.studio, "enqueue_with_refs", side_effect=send), \
             patch.object(rt.studio, "wait_for_job", side_effect=finish):
            generated = execute(rt, rid)
            assert len(jobs) == 6
            target = rows(generated, "script")[1]["shot_id"]
            rt.workflows.adopt_scene(rid, "base", target, manual,
                                     if_output_version=generated["step_states"]["base"]["output_version"])
            resumed = execute(rt, rid)
            assert list(jobs.values())[6:] == [("chain", "dawn")]
            before, after = rows(generated, "chain"), rows(resumed, "chain")
            assert before[:2] == after[:2]
            assert before[2]["keyframe_round_id"] != after[2]["keyframe_round_id"]


def test_reuse_of_a_review_is_explicit_and_bound_to_both_content_and_new_inputs(tmp_path):
    from draw_studio.workflows.shot_service import apply_shot_edits
    from draw_studio.workflows.agent_tools import EditorTools, editor_revision

    with local_runtime(tmp_path) as rt, generation(rt) as submitted:
        run = execute(rt, story(rt)["id"])
        rid = run["id"]
        engine = rt.workflows
        old = engine.update_run_config(rid, {"topic": "sunrise"})["step_states"]["script"]
        assert old["stale"] and old["review_version"]
        changed = engine.update_run_config(rid, {"topic": "midday"})["step_states"]["script"]
        assert changed["review_version"] != old["review_version"]
        with pytest.raises(HarnessError) as conflict:
            engine.accept_review(rid, "script", if_review_version=old["review_version"])
        assert conflict.value.code == "revision_conflict"

        first = changed["output"]["scenes"][0]
        apply_shot_edits(rt, run_id=rid, step_id="script", patches=[{
            "shot_id": first["shot_id"], "generation": first["generation"], "field": "keyframe_prompt",
            "expected_version": first["field_versions"]["keyframe_prompt"], "value": "a new sea",
        }], record_undo=True)
        with pytest.raises(HarnessError) as conflict:
            engine.accept_review(rid, "script", if_review_version=changed["review_version"])
        assert conflict.value.code == "revision_conflict"

        reviewed = engine.get_run(rid)
        assert reviewed["step_states"]["script"]["stale"]
        editor = EditorTools(rt, reviewed, run_id=rid, selected="script", revision=editor_revision(reviewed))
        binding, = editor.call("studio_manage_run_assets", {"op": "list", "step_id": "script"})["bindings"]
        result = editor.call("studio_manage_run_assets", {
            "op": "accept_review", "step_id": "script", "if_review_version": binding["review_version"],
        })
        assert result["status"] == "done"
        final = execute(rt, rid)
        assert final["step_states"]["script"]["output_source"] == "adopted"
        assert not final["step_states"]["script"].get("review_version")
        assert len(submitted) == 4 and list(submitted.values())[-1] == "a new sea"


def test_interrupted_recompute_keeps_choices_and_single_step_invalidation(tmp_path):
    from draw_studio.workflows.run_repository import plan_run_start

    with local_runtime(tmp_path) as rt, generation(rt):
        run = execute(rt, story(rt)["id"])
        rid = run["id"]
        shot_id = rows(run, "script")[1]["shot_id"]
        pick = save_frame(rt, "retained on restart")
        before = rt.workflows.adopt_scene(rid, "frames", shot_id, pick,
                                           if_output_version=run["step_states"]["frames"]["output_version"])
        plan_run_start(before, from_step_id="frames", single_step=True)
        state = before["step_states"]["frames"]
        state.update(status="running")
        # Persist the actual admission state without finishing the computation.
        rt.workflows._repo.write_run(before)
    with local_runtime(tmp_path) as rt, generation(rt) as new_jobs:
        restored = rt.workflows.get_run(rid)["step_states"]["frames"]
        assert restored["adoptions"][shot_id]["round_id"] == pick
        assert restored["replaces_output_version"] == state["replaces_output_version"]
        assert rows(execute(rt, rid))[1]["round_id"] == pick
        assert len(new_jobs) == 2


def test_lost_adoption_can_be_cleared_after_partial_output_replaces_the_old_list(tmp_path):
    from draw_studio.workflows.agent_tools import EditorTools, editor_revision

    with local_runtime(tmp_path) as rt, generation(rt) as submitted:
        run = execute(rt, story(rt)["id"])
        rid = run["id"]
        a, b, c = rows(run, "script")
        pick = save_frame(rt, "later deleted")
        before = rt.workflows.adopt_scene(rid, "frames", b["shot_id"], pick,
                                           if_output_version=run["step_states"]["frames"]["output_version"])
        old_version = before["step_states"]["frames"]["output_version"]
        rt.store.delete([pick])
        a["keyframe_prompt"] = "first scene changed"
        rt.workflows.update_step_output(rid, "script", {"scenes": [a, b, c]})
        rt.workflows.start_run(rid)
        failed = end(rt.workflows, rid)
        assert failed["status"] == "error"
        state = failed["step_states"]["frames"]
        assert state["output"]["partial"] and len(rows(failed)) == 1
        assert state["pending_adoptions"] == [{"shot_id": b["shot_id"], "round_id": pick}]
        assert state["output_version"] != old_version
        tool = "studio_manage_run_assets"
        editor = EditorTools(rt, failed, run_id=rid, selected="frames", revision=editor_revision(failed))
        binding, = editor.call(tool, {"op": "list", "step_id": "frames"})["bindings"]
        missing, = [s for s in binding["shots"] if s.get("pending")]
        assert missing["round_id"] == pick and missing["adopted"]
        clear = {"op": "clear_adoption", "step_id": "frames", "shot_id": missing["shot_id"]}
        with pytest.raises(HarnessError) as err:
            editor.call(tool, {**clear, "if_output_version": old_version})
        assert err.value.code == "revision_conflict"
        editor.call(tool, {**clear, "if_output_version": binding["output_version"]})
        finished = execute(rt, rid)
        assert "pending_adoptions" not in finished["step_states"]["frames"]
        assert rows(finished)[1]["round_id"] == rows(run)[1]["round_id"]
        assert len(submitted) == 4


@pytest.mark.parametrize("mode,legacy", [
    ("image", "958f60adce68958dbc76fe6c31acc6b1d1121343d86d37ebfe5067aa9afd54ba"),
    ("video", "fdb23860e61f7dc044fb70d213657342434a4c22665ae4e26738dd6eebb2e055"),
])
def test_checkpoint_matches_published_0141_without_coupling_to_gpu_policy(mode, legacy):
    # Digests from git 6041f22, calculated with its normalize_job and scene_job_fingerprint.
    from draw_studio.generation.parameters import normalize_job
    from draw_studio.workflows.steps import scene_job_fingerprint

    payload = normalize_job({"mode": mode, "prompt": "station", "seed": 12})
    payload.update(held_only=True, workflow_run_id="wr_" + "a" * 32, workflow_step_id="frames")
    assert scene_job_fingerprint(payload, [b"input"], b"tail") == legacy
    payload.update(auto_fallback=True, gpu_pool=["other"], runtime_endpoint="another")
    assert scene_job_fingerprint(payload, [b"input"], b"tail") == legacy
    assert scene_job_fingerprint(payload, [b"changed"], b"tail") != legacy
    assert scene_job_fingerprint(dict(payload, seed=13), [b"input"], b"tail") != legacy


def test_whole_output_writer_can_compare_against_both_shot_edits_and_input_changes(tmp_path):
    import requests
    from draw_studio.application import create_app
    from draw_studio.workflows.shot_service import apply_shot_edits
    from tests.http_fixture import serving

    with local_runtime(tmp_path) as rt, serving(create_app(services=rt)) as origin, requests.Session() as http:
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture-token"
        rid = story(rt)["id"]
        url = origin + "/api/workflows/runs/" + rid
        save = url + "/steps/script/output"
        before = http.get(url, timeout=5).json()["run"]
        version = before["step_states"]["script"]["output_version"]
        first = rows(before, "script")[0]
        apply_shot_edits(rt, run_id=rid, step_id="script", patches=[{
            "shot_id": first["shot_id"], "field": "keyframe_prompt", "generation": first["generation"],
            "expected_version": first["field_versions"]["keyframe_prompt"], "value": "keep artist changes",
        }])
        stale = http.patch(save, json={"output": {"scenes": rows(before, "script")},
                                       "if_output_version": version}, timeout=5)
        assert stale.status_code == 409 and stale.json()["code"] == "revision_conflict"
        actual = http.get(url, timeout=5).json()["run"]
        current = actual["step_states"]["script"]["output_version"]
        assert stale.json()["details"]["current_output_version"] == current
        assert rows(actual, "script")[0]["keyframe_prompt"] == "keep artist changes"

        body = {"output": {"style_bible": "sunset"}, "if_output_version": current,
                "if_revision": actual["editor_revision"]}
        accepted = http.post(save, json=body, timeout=5)
        assert accepted.status_code == 200, accepted.text
        updated = accepted.json()["run"]
        body["if_output_version"] = updated["step_states"]["script"]["output_version"]
        rt.workflows.update_run_config(rid, {"topic": "another scene"})
        assert http.post(save, json=body, timeout=5).status_code == 409
        assert rt.workflows.get_run(rid)["step_states"]["script"]["stale"]


def test_complete_single_linked_image_is_shared_but_partial_result_never_is(tmp_path):
    from draw_studio.workflows.steps import collect_ref_blobs_from_sources

    with local_runtime(tmp_path) as rt, generation(rt):
        run = story(rt)
        wf = run["workflow"]
        wf["steps"][1]["config"].update(max_scenes=1, scene_index=2)
        wf["steps"].append(node("prompts", "h3_prompt", scenes_from="script", keyframe_from="frames"))
        rt.workflows.update_run_config(run["id"], {"workflow": wf})
        with patch.object(rt.studio, "write_prompt_rich", return_value={"prompt": "daylight"}):
            run = execute(rt, run["id"])
        kf, = rows(run)
        shot = rows(run, "script")[0]["shot_id"]
        assert kf["source_shot_id"] != shot
        assert all(row["keyframe_round_id"] == kf["round_id"] for row in rows(run, "prompts"))
        assert all(row["keyframe_round_id"] == kf["round_id"] for row in read_shots(rt, run["id"], "script"))
        assert len(collect_ref_blobs_from_sources(rt.workflows, run, ["frames"], scene_index=1, shot_id=shot)) == 1
        run["step_states"]["frames"]["output"]["partial"] = True
        assert not collect_ref_blobs_from_sources(rt.workflows, run, ["frames"], scene_index=1, shot_id=shot)


def test_reference_video_selection_uses_the_shot_identity_before_the_display_index():
    from draw_studio.workflows.steps import previous_clip, video_reference
    first, second, missing = ("sh_" + ch * 12 for ch in "abc")
    clips = {1: {"round_id": "011", "source_shot_id": first},
             2: {"round_id": "022", "source_shot_id": second}}
    cfg = {"workflow": "ref2va"}
    assert video_reference(cfg, clips, 1, shot_id=second)["video_round_id"] == "022"
    with pytest.raises(ValueError):
        video_reference(cfg, clips, 2, shot_id=missing)
    assert video_reference(cfg, {1: clips[1]}, 2, shot_id=missing)["video_round_id"] == "011"
    assert previous_clip(clips, 2, first, second)["round_id"] == "022"
    assert previous_clip(clips, 1, second, None)["round_id"] == "011"
    assert previous_clip(clips, 2, second, missing) is None
    assert video_reference(cfg, clips, 2, shot_id=missing, previous_id=first,
                           allow_previous_fallback=True)["video_round_id"] == "011"
