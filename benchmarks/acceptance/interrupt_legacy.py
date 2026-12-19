"""Crash a disposable, offline v0.14.1 process after publication but before the receipt.

Run only through verify_upgrade.py in a network-disabled container. Queue
serialization, run.json, SQLite, task admission, checkpoint writes and gallery
publication are real. Synthetic pixels replace GPU work at the wait boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch


def main():
    root = Path("/data")
    label, run_id, source_id = sys.argv[1:]
    if not label.startswith("cr-check-") or (root / ".fixture").read_text() != label:
        raise RuntimeError("Disposable fixture marker missing")
    from draw_studio.generation.parameters import normalize_job
    from draw_studio.generation.queue_state import ref_snapshot_path
    from draw_studio.runtime import Runtime

    rt = Runtime.open(root)
    rt.recover()
    studio = rt.studio
    assert not studio.colab.has_credentials()
    assert not studio.snapshot()["queue"] and not studio.snapshot()["running"]
    source = rt.store.media_path(source_id)[1]
    records = []

    def begin(jid):
        with studio._work:
            job = next(job for job in studio._queue if job["id"] == jid)
            studio._queue.remove(job)
            job.update(status="running", started_at=int(time.time()), stage="generating")
            studio._running[jid] = job
            studio._save_state_locked(strict=True)
            return job

    def publish(jid, **_options):
        job = begin(jid)
        assert job["payload"]["workflow_run_id"] == run_id
        assert job["payload"]["workflow_step_id"] == "frames"
        image = Path("/tmp/fixture-frame.png")
        shutil.copyfile(source, image)
        rid = rt.store.save(image, "image", {"job_id": jid, "prompt": job["payload"]["prompt"], "seed": 17})
        records.append({"job": jid, "round": rid})
        if len(records) == 3:
            assert job.get("round_id") is None
            checkpoint = rt.workflows.get_run(run_id)["step_states"]["frames"]
            assert len(checkpoint["scene_jobs"]) == 3 and checkpoint["status"] == "running"
            assert len(checkpoint["output"]["items"]) == 2
            print(json.dumps({"frames": records, "queued": queued, "unknown": unknown,
                              "ref_sha256": ref_digest}), flush=True)
            # Only this scratch interpreter exits. A normal shutdown would
            # cancel in-flight jobs and change the very files under test.
            os._exit(0)
        with studio._work:
            studio._running.pop(jid)
            job.update(status="done", stage="done", finished_at=int(time.time()), round_id=rid)
            studio._history.appendleft(job)
            studio._save_state_locked(strict=True)
        return {"status": "done", "round_id": rid, "seed": 17}

    with patch.object(studio, "_start_runner_locked", return_value=False), \
         patch.object(studio.colab, "has_credentials", return_value=True), \
         patch.object(studio, "wait_for_job", side_effect=publish):
        def request(prompt):
            payload = normalize_job({"prompt": prompt, "mode": "image", "seed": 72})
            job, = studio.enqueue_with_refs(payload, ref_blobs=[source.read_bytes()])
            return job["id"]

        queued = request("waiting for approval")
        ref_digest = hashlib.sha256(ref_snapshot_path(studio, queued, "first").read_bytes()).hexdigest()
        unknown = request("interrupted before publication")
        begin(unknown)
        rt.workflows.start_run(run_id, from_step_id="frames", single_step=True)
        for _ in range(200):
            snapshot = rt.workflows.get_run(run_id)
            if snapshot["status"] != "running":
                raise RuntimeError(f"Fixture did not reach the crash point: {snapshot['error']}")
            time.sleep(.05)
        raise TimeoutError("Did not reach the crash point")


if __name__ == "__main__":
    main()
