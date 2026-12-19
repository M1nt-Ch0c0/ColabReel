"""Kernel stream and REST recovery must agree about scope and retry authority."""
from __future__ import annotations

import json

import pytest

from draw_studio.colab import jupyter_transport as jt


def reconcile(read, state, **kwargs):
    return jt.reconcile_lost_execution(
        job_id="j-active", read_status=read, kernel_state=state,
        refresh_session=lambda force: None, interrupt_kernel=lambda: None, sleep=lambda delay: None,
        cancel_check=lambda: False, log=lambda text: None, **kwargs,
    )


@pytest.mark.parametrize("state", ["unknown", "", "dead", "restarting"])
def test_unconfirmed_kernel_state_never_grants_a_second_execution(state):
    with pytest.raises(jt.KernelConnectionLostError):
        reconcile(lambda: None, lambda: state)


def test_a_running_marker_then_an_empty_marker_is_not_proof_of_non_execution():
    statuses = iter([{"job_id": "j-active", "state": "running"}, None])
    states = iter(["busy", "idle"])
    with pytest.raises(jt.KernelConnectionLostError):
        reconcile(lambda: next(statuses), lambda: next(states))


def test_stream_progress_remains_proof_of_execution_when_the_marker_is_lost():
    with pytest.raises(jt.KernelConnectionLostError):
        reconcile(lambda: {"state": "done", "job_id": "other"}, lambda: "idle", observed_start=True)


def test_text_cannot_grant_a_retry_and_marker_errors_use_the_code():
    from draw_studio.colab.worker_events import WorkerFailure, REF_MISMATCH

    def failure(payload):
        with pytest.raises(WorkerFailure) as err:
            reconcile(lambda: {"state": "error", "job_id": "j-active", **payload}, lambda: "idle")
        return err.value

    assert failure({"code": REF_MISMATCH, "error": "different wording"}).code == REF_MISMATCH
    assert failure({"code": "inference_error", "error": "REF_HASH_MISMATCH: text"}).code != REF_MISMATCH
    assert failure({"error": "RuntimeError: REF_HASH_MISMATCH: legacy worker"}).code == REF_MISMATCH
    assert failure({"error": "warning contains REF_HASH_MISMATCH in prompt"}).code != REF_MISMATCH


def test_fragmented_out_of_order_and_cross_job_events_are_isolated(capsys):
    from draw_studio.colab.kernel_output import KernelOutput
    from draw_studio.colab.worker_events import Reporter, PREFIX

    reporter = Reporter("j-active")
    reporter.emit("progress", {"stage": "image_denoise", "label": "label", "pct": 20})
    reporter.emit("progress", {"stage": "image_denoise", "pct": 60})
    reporter.emit("progress", {"stage": "comfy_sample", "pct": 85})
    one, two, three = capsys.readouterr().out.splitlines(keepends=True)
    events, logs = [], []
    parser = KernelOutput("j-active", logs.append, events.append)
    for fragment in (one[:10], one[10:] + one, three.replace("j-active", "other"),
                     three[:19], three[19:], two, PREFIX + "not json\n", "x" * 100000, "\n"):
        parser.feed(fragment)
    reporter.emit("progress", {"stage": "next", "pct": 100})
    final = capsys.readouterr().out
    parser.feed(final.rstrip())
    parser.finish([])
    assert [(e["stage"], e["pct"]) for e in events] == [("image_denoise", 20), ("comfy_sample", 85), ("next", 100)]
    assert parser.observed_start
    assert all(len(line) < 512 for line in logs)
    assert all(json.loads(row[len(PREFIX):])["job_id"] == "j-active" for row in (one, two, three))


def test_remote_failure_survives_a_jupyter_exception_without_string_matching(capsys):
    from draw_studio.colab.kernel_output import KernelOutput
    from draw_studio.colab.worker_events import REF_MISMATCH, Reporter, WorkerFailure

    reporter = Reporter("j-active")
    reporter.emit("status", {"state": "error", "code": REF_MISMATCH, "error": "changed wording"})
    parser = KernelOutput("j-active", lambda msg: None, None)
    parser.feed(capsys.readouterr().out)
    with pytest.raises(WorkerFailure) as caught:
        parser.finish([{"output_type": "error", "ename": "RuntimeError", "evalue": "opaque"}])
    assert caught.value.code == REF_MISMATCH


def test_unknown_result_suppresses_retry_once_and_a_late_publication_still_wins(tmp_path):
    from unittest.mock import patch

    from draw_studio.generation.parameters import normalize_job
    from tests.harness_fixture import local_runtime
    from tests.http_fixture import png

    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "_start_runner_locked"), \
         patch.object(rt.studio.colab, "has_credentials", return_value=True):
        ops = rt.operations
        op = ops.create("cr_" + "7" * 32, "lost", normalize_job({"prompt": "pending"}), retry_once=True)
        oid = op["operation_id"]
        approved = ops.approve(oid)
        jid = approved["items"][0]["job_id"]
        uncertain = {"id": jid, "status": "error", "outcome_unknown": True}
        with patch.object(rt.studio, "find_job", return_value=uncertain), patch.object(ops, "_schedule_auto_retry") as retry:
            ops.record_terminal(uncertain)
            assert ops.get(oid)["state"] == "unknown"
            retry.assert_not_called()
            image = tmp_path / "late.png"
            image.write_bytes(png())
            rid = rt.store.save(image, "image", {"job_id": jid})
            assert ops.get(oid)["items"][0]["round_id"] == rid
            assert ops.get(oid)["state"] == "done"
            retry.assert_not_called()


def test_flat_kernel_job_and_background_telemetry_share_one_sequence(tmp_path):
    """Real isolated Python process and wire decoder. No GPU, model or network."""
    import shutil
    import subprocess
    import sys

    from draw_studio.colab import WORKER_SCRIPT, worker_modules_for
    from draw_studio.colab.kernel_output import KernelOutput
    from draw_studio.colab.worker_events import PREFIX

    shutil.copyfile(WORKER_SCRIPT, tmp_path / "colab_worker.py")
    for path in worker_modules_for("video"):
        shutil.copyfile(path, tmp_path / path.name)
    (tmp_path / "job.json").write_text(json.dumps({"job_id": "j-test", "mode": "video"}))
    child = """
import sys, threading
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path.cwd()))
import colab_worker as worker, worker_events, h3_telemetry, h3_runner
worker.ensure_env = lambda: None
worker._comfy_free_vram = lambda: None
worker.STALE_OUTPUT_PATHS = ()
worker.JOB_STATUS_PATH = Path('receipt.json')
sys.modules['torch'] = SimpleNamespace(cuda=SimpleNamespace(
    is_available=lambda: True, get_device_name=lambda i: 'cpu-test',
    get_device_properties=lambda i: SimpleNamespace(total_memory=0)))
def run(worker, job, token):
    trace = h3_telemetry.Trace(None, 'a1')
    t = threading.Thread(target=trace.emit, args=('heartbeat',))
    t.start()
    t.join(3)
    worker_events.current().emit('progress', {'stage': 'unit', 'pct': 45})
h3_runner.run = run
worker.run_job('job.json')
assert not worker_events.current().job_id
"""
    result = subprocess.run([sys.executable, "-I", "-c", child], cwd=tmp_path, text=True,
                            capture_output=True, check=True, timeout=15)
    lines = [json.loads(s.removeprefix(PREFIX)) for s in result.stdout.splitlines() if s.startswith(PREFIX)]
    assert [(r["kind"], r["seq"]) for r in lines] == [
        ("status", 1), ("telemetry", 2), ("progress", 3), ("status", 4),
    ]
    assert {r["job_id"] for r in lines} == {"j-test"}
    marker = json.loads((tmp_path / "receipt.json").read_text())
    assert marker["job_id"] == "j-test" and marker["state"] == "done"
    events = []
    parser = KernelOutput("j-test", lambda msg: None, events.append)
    for i in range(0, len(result.stdout), 7):
        parser.feed(result.stdout[i:i + 7])
    parser.finish([])
    assert not parser.missing_completion
    assert events[0]["h3_event"]["attempt"] == "a1" and events[1]["pct"] == 45


@pytest.mark.parametrize("arrival", ["live", "during_retry", "before_retry", "after_restart", "unrelated_error"])
def test_late_product_finishes_an_uncertain_queue_attempt_without_repeating_it(tmp_path, arrival):
    from unittest.mock import patch
    from draw_studio.errors import StateConflict
    from draw_studio.generation.parameters import normalize_job
    from tests.harness_fixture import local_runtime
    from tests.http_fixture import png

    def check(studio):
        item = studio.find_job(jid)
        assert item["status"] == "done" and item["round_id"] == saved[0]
        assert not item.get("outcome_unknown") and not item["retryable"] and not item.get("retried_as")
        assert not studio.snapshot()["queue"]
        with pytest.raises(StateConflict):
            studio.retry_job(jid)

    with local_runtime(tmp_path) as rt, patch.object(rt.colab, "has_credentials", return_value=True), \
         patch.object(rt.studio, "_acquire_session", side_effect=jt.KernelOutcomeUnknown("offline")):
        job, = rt.studio.enqueue(normalize_job({"prompt": "recover once"}))
        jid = job["id"]
        assert rt.studio.wait_for_job(jid, timeout=5)["outcome_unknown"]
        saved = []

        def publish(*_):
            image = tmp_path / "late.png"
            image.write_bytes(png())
            saved.append(rt.store.save(image, "image", {"job_id": jid}))
            return []

        assert rt.studio.snapshot()["error_id"]
        if arrival in {"after_restart", "before_retry"}:
            with patch.object(rt.store, "on_change", None):
                publish()
            if arrival == "before_retry":
                with pytest.raises(StateConflict):
                    rt.studio.retry_job(jid)
        elif arrival == "during_retry":
            with patch.object(rt.studio, "prefetch_lora_checks", side_effect=publish), \
                 patch.object(rt.studio, "_start_runner_locked"), pytest.raises(StateConflict):
                rt.studio.retry_job(jid)
        else:
            if arrival == "unrelated_error":
                rt.studio.set_phase("error", "another job")
            publish()
        if arrival != "after_restart":
            check(rt.studio)
            if arrival == "unrelated_error":
                assert rt.studio.snapshot()["error"] == "another job"
            else:
                assert not rt.studio.snapshot()["error_id"] and rt.studio.snapshot()["phase"] != "error"
    with local_runtime(tmp_path) as fresh:
        fresh.recover()
        check(fresh.studio)
