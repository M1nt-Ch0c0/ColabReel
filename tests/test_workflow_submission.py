"""Exactly one queue identity from the durable reservation through recovery."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from draw_studio.errors import StateConflict
from draw_studio.generation.job_identity import JobAttempt
from draw_studio.generation.parameters import normalize_job
from draw_studio.workflows.execution_inputs import StepExecution
from tests.harness_fixture import local_runtime
from tests.test_workflow_graph import node


@pytest.mark.parametrize("kind", ["image_gen", "video_gen"])
def test_wrapped_public_enqueue_honors_the_persisted_identity(tmp_path, kind):
    with local_runtime(tmp_path) as rt:
        engine, studio = rt.workflows, rt.studio
        step = node("gen", kind, **({"workflow": "t2va"} if kind == "video_gen" else {}))
        run = engine.create_run({"topic": "ocean", "workflow": {"name": "Public", "steps": [step]}})
        actual = studio.enqueue_with_refs
        seen = []

        def observe(payload, **kwargs):
            stored, = engine._get_step_scene_jobs(run["id"], "gen").values()
            seen.append(stored["job_id"])
            jobs = actual(payload, **kwargs)
            assert jobs[0]["id"] == stored["job_id"]
            return jobs

        with patch.object(studio.colab, "has_credentials", return_value=True), \
             patch.object(studio, "_start_runner_locked"), \
             patch.object(studio, "enqueue_with_refs", side_effect=observe), \
             patch.object(studio, "wait_for_job", return_value={"status": "done", "round_id": "101"}):
            engine._run_step(StepExecution(run, run["workflow"]["steps"][0]))
        assert len(seen) == 1
        assert [j["id"] for j in studio.snapshot()["queue"]] == seen


def test_concurrent_delivery_cannot_duplicate_a_job_or_replace_its_input(tmp_path):
    reservation = "j" + "4" * 24
    payload = normalize_job({"mode": "image", "prompt": "before", "seed": -1})
    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "_start_runner_locked"):
        gate = threading.Barrier(4)

        def call(_):
            gate.wait(5)
            return rt.studio.enqueue_with_refs(payload, reservation=JobAttempt.first(reservation))[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(call, range(4)))
        assert {row["id"] for row in replies} == {reservation}
        assert len({row["seed"] for row in replies}) == 1
        assert len(rt.studio.snapshot()["queue"]) == 1
        with pytest.raises(StateConflict):
            rt.studio.enqueue_with_refs(dict(payload, prompt="after"), reservation=JobAttempt.first(reservation))
        assert len(rt.studio.snapshot()["queue"]) == 1
        assert rt.studio.find_job(reservation)["prompt"] == "before"
        stored = json.loads(rt.studio.queue_state_path.read_text())
        assert [row["id"] for row in stored["queue"]] == [reservation]


@pytest.mark.parametrize("kind", ["missing", "interrupted", "connection_lost", "unreadable"])
def test_uncertain_outcome_never_silently_enqueues_a_replacement(tmp_path, kind):
    from draw_studio.workflows.steps import reconcile_scene_job
    previous = {"job_id": "j" + "e" * 24, "fingerprint": "same"}
    found = {
        "interrupted": {"status": "error", "interrupted_restart": True},
        "connection_lost": {"status": "error", "outcome_unknown": True},
    }.get(kind)
    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "find_job", return_value=found), \
         patch.object(rt.store, "job_round_map_checked", return_value=({}, kind == "unreadable")):
        with pytest.raises(StateConflict) as conflict:
            reconcile_scene_job(rt.workflows, previous, expected_kind="image", fingerprint="same")
        assert conflict.value.code == "job_outcome_unknown"
        assert conflict.value.details["job_id"] == previous["job_id"]


def test_reserved_job_delivery_after_service_restart_reuses_the_original_seed(tmp_path):
    jid = "j" + "2" * 24
    request = normalize_job({"mode": "image", "prompt": "random", "seed": -1})
    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "_start_runner_locked"):
        saved, = rt.studio.enqueue_with_refs(request, reservation=JobAttempt.first(jid))
    with local_runtime(tmp_path) as reopened, patch.object(reopened.studio, "_start_runner_locked"):
        reopened.recover()
        same, = reopened.studio.enqueue_with_refs(request, reservation=JobAttempt.first(jid))
        assert same["id"] == jid and same["seed"] == saved["seed"]
        assert len(reopened.studio.snapshot()["queue"]) == 1


def test_retry_history_retains_the_first_task_but_explicit_regeneration_gets_a_new_one():
    from draw_studio.generation.queue_state import job_public, serialize_job

    first = JobAttempt.first()
    second = first.retry()
    saved = serialize_job({"id": second.job_id, "status": "error", "created_at": 1,
                           "payload": {"mode": "image"}, **second.fields()})
    restored = JobAttempt.restore(saved)
    assert restored == second
    assert job_public(saved)["retry_of"] == first.job_id
    third = restored.retry()
    assert third.task_id == first.task_id and third.number == 3
    assert third.retry_of == second.job_id and len({first.job_id, second.job_id, third.job_id}) == 3
    assert JobAttempt.first().task_id != third.task_id
    assert JobAttempt.restore({"id": "jold"}) == JobAttempt.first("jold")
