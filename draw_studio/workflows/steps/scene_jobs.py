"""One reservation, admission and reconciliation path for every generated scene."""
from __future__ import annotations

from typing import Any

from ...errors import JobCanceled, StateConflict, StepCanceled
from ...generation.job_identity import JobAttempt
from ..execution_inputs import StepExecution
from . import legacy_video_scene_fingerprints, reconcile_scene_job, scene_job_fingerprint


class SceneBatch:
    def __init__(self, engine, execution: StepExecution, total: int):
        self.engine = engine
        self.run = execution.run
        self.run_id = self.run["id"]
        self.step_id = execution.step["id"]
        self.total = total
        self.items: list[dict] = []
        self.saved = engine._get_step_scene_jobs(self.run_id, self.step_id)

    def output(self) -> dict:
        count = len(self.items)
        result = {"items": self.items, "round_ids": [row["round_id"] for row in self.items], "count": count}
        if count < self.total:
            result.update(partial=True, completed=count, total=self.total)
        return result

    def _save(self, key: str, entry: dict, **kwargs) -> None:
        if not self.engine._record_step_scene_job(self.run_id, self.step_id, key, entry, **kwargs):
            raise StepCanceled()
        self.saved[key] = dict(entry)

    def generate(
        self, key: str, payload: dict, ref_blobs: list[bytes], *,
        row: dict[str, Any], tail: bytes | None = None, references: dict | None = None,
    ) -> None:
        """Record the exact queue id before admission. Resume by id or reuse a verified product."""
        kind = payload["mode"]
        label = "视频片段" if kind == "video" else "关键帧"
        part = len(self.items) + 1
        previous = self.saved.get(key)
        fingerprint = scene_job_fingerprint(payload, ref_blobs, tail)
        legacy = ()
        if kind == "video" and previous and previous.get("fingerprint") != fingerprint:
            legacy = legacy_video_scene_fingerprints(payload, ref_blobs, tail)
        rid, seed, active = reconcile_scene_job(
            self.engine, previous, expected_kind=kind, fingerprint=fingerprint, legacy_fingerprints=legacy,
        )
        entry = {
            "scene_index": row["scene_index"], **(references or {}), "fingerprint": fingerprint,
            "job_id": active or (previous.get("job_id") if previous else None), "round_id": rid,
        }
        if rid:
            if entry["job_id"]:
                entry.update(JobAttempt.restore(previous).fields())
            self.engine._append_run_log(self.run, f"复用已完成{label} {part}/{self.total}（#{rid}），跳过重算")
        else:
            if active:
                attempt = JobAttempt.restore(previous)
            elif previous and previous.get("job_id") and previous.get("fingerprint") in (fingerprint, *legacy):
                attempt = JobAttempt.restore(previous).retry()
            else:
                attempt = JobAttempt.first()
            job_id = attempt.job_id
            entry.update(job_id=job_id, **attempt.fields())
            self.engine._set_step_progress(
                self.run_id, self.step_id, f"正在生成{label} {part}/{self.total}：{row['title']}", active_job_id=job_id,
            )
            if not active:
                self._save(key, entry)
                if self.engine._cancel_event.is_set():
                    self._save(key, dict(entry, rejected=True))
                    raise StepCanceled()
                try:
                    created = self.engine.studio.enqueue_with_refs(
                        payload, ref_blobs=ref_blobs, last_ref=tail, reservation=attempt,
                    )
                except (ValueError, StateConflict):
                    self._save(key, dict(entry, rejected=True))
                    raise
                if len(created) != 1 or created[0]["id"] != job_id:
                    raise StateConflict("队列未确认预留任务，请先核对任务记录")
            done = self.engine.studio.wait_for_job(job_id, cancel_check=self.engine._cancel_event.is_set)
            if done.get("status") == "canceled":
                raise JobCanceled()
            if done.get("status") != "done" or not done.get("round_id"):
                raise RuntimeError(f"第 {part} 镜{label}生成失败：{done.get('error') or done.get('status')}")
            rid, seed = str(done["round_id"]), done.get("seed")
        entry.update(round_id=rid, seed=seed)
        self.items.append({**row, "round_id": rid, "seed": seed})
        if part < self.total:
            self._save(key, entry, partial_output=self.output())
        elif entry != previous:
            self._save(key, entry)
