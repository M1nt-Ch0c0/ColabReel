"""Persistent workflow runs, review checkpoints and step dispatch."""
from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from ..errors import JobCanceled, StateConflict, StepCanceled
from ..gallery import Store
from ..logs import redact_secrets
from . import video
from .definitions import BUILTIN_WORKFLOWS, STEP_CATALOG, normalize_workflow_def, without_run_assets
from .execution_inputs import StepExecution, stamp_result
from .graph import WorkflowGraph
from .harness_errors import HarnessError
from .harness_store import HarnessStore
from .scene_identity import SHOT_LISTS, stamp_shots
from .run_repository import (
    RUN_ID_RE as RUN_ID_RE,
    WORKFLOWS_MAX,
    RunRepository,
    apply_bind_rounds,
    apply_run_config_patch,
    apply_review_choice,
    apply_scene_choice,
    apply_step_output_patch,
    build_new_run,
    commit_manual_output,
    detach_asset_from_run,
    finish_execution_state,
    invalidate,
    list_run_summaries,
    pending_step,
    plan_run_start,
    publish_uploaded_asset,
    recover_interrupted_runs,
    refresh_reviews,
    run_summary,
    stage_uploaded_asset,
)
from .steps import extract_json_object
from .steps.registry import EXECUTORS

_extract_json_object = extract_json_object
_pending_step = pending_step


class RunNotFound(ValueError):
    """Raised when a workflow run ID does not exist."""


class WorkflowEngine:
    """Thin façade coordinating workflow definitions, persistent runs, and DAG execution."""

    def __init__(self, root: Path, studio: Any, store: Store, log: Callable[[str], None]) -> None:
        self.root = root
        self.studio = studio
        self.store = store
        self.log = log
        self._repo = RunRepository(root)
        self.dir = self._repo.dir
        self.defs_path = self._repo.defs_path
        self.runs_dir = self._repo.runs_dir
        self._lock = threading.RLock()
        self._definitions: list[dict[str, Any]] = self._repo.load_definitions()
        self._active_run_id: str | None = None
        self._active_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._pending_checkpoints: list[str] = []
        self._closing = False
        self._paused: dict[str, tuple[int, dict[str, Any]]] = {}
        self.harness_store: HarnessStore | None = None
        self.on_run_change: Callable[[str, dict[str, Any]], None] | None = None
        self._recover_interrupted_runs()

    def _notify_run(self, run_id: str, payload: dict[str, Any] | None, *, deleted: bool = False) -> None:
        cb = self.on_run_change
        if not callable(cb):
            return
        try:
            if deleted:
                cb(run_id, {"deleted": True, "run_id": run_id})
            elif payload is not None:
                cb(run_id, payload)
        except Exception:
            pass

    def publish_run(self, run_id: str) -> None:
        if not callable(self.on_run_change):
            return
        try:
            run = self.get_run(run_id)
        except Exception:
            return
        if run is not None:
            self._notify_run(run_id, run)

    # ── definitions ───────────────────────────────────────────────────

    def list_workflows(self) -> dict[str, Any]:
        with self._lock:
            custom = copy.deepcopy(self._definitions)
        return {
            "builtin": copy.deepcopy(BUILTIN_WORKFLOWS),
            "custom": custom,
            "step_catalog": copy.deepcopy(STEP_CATALOG),
            "ffmpeg_available": video.ffmpeg_available(),
            "runs": self.list_runs(),
        }

    def get_workflow(self, wf_id: str) -> dict[str, Any] | None:
        for b in BUILTIN_WORKFLOWS:
            if b["id"] == wf_id:
                return copy.deepcopy(b)
        with self._lock:
            for d in self._definitions:
                if d["id"] == wf_id:
                    return copy.deepcopy(d)
        return None

    def save_workflow(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        entry = without_run_assets(normalize_workflow_def(body))
        with self._lock:
            self._definitions = [
                d for d in self._definitions if d.get("id") != entry["id"] and d.get("name") != entry["name"]
            ]
            self._definitions.insert(0, entry)
            del self._definitions[WORKFLOWS_MAX:]
            self._repo.save_definitions(self._definitions)
            return copy.deepcopy(entry), copy.deepcopy(self._definitions)

    def delete_workflow(self, wf_id: str) -> tuple[bool, list[dict[str, Any]]]:
        wid = str(wf_id or "").strip()
        if wid.startswith("builtin:"):
            raise ValueError("内置工作流模板不可删除")
        with self._lock:
            before = len(self._definitions)
            self._definitions = [d for d in self._definitions if d.get("id") != wid]
            removed = len(self._definitions) != before
            if removed:
                self._repo.save_definitions(self._definitions)
            return removed, copy.deepcopy(self._definitions)

    # ── persistence & lifecycle delegates ─────────────────────────────

    def _run_dir(self, run_id: str) -> Path:
        return self._repo.run_dir(run_id)

    def _run_file(self, run_id: str) -> Path:
        return self._repo.run_file(run_id)

    def _assets_dir(self, run_id: str) -> Path:
        return self._repo.assets_dir(run_id)

    def _read_run_locked(self, run_id: str, *, sync_shots: bool = True) -> dict[str, Any] | None:
        data = self._repo.read_run(run_id)
        if data is not None and sync_shots and isinstance(data.get("workflow"), dict):
            self._sync_shots_locked(data)
            refresh_reviews(data)
        return data

    def _write_run_locked(self, run: dict[str, Any], *, touch: bool = True, create: bool = False) -> None:
        refresh_reviews(run)
        p = self._repo.write_run(run, touch=touch, create=create)
        if run["status"] == "paused":
            self._paused[run["id"]] = (p.stat().st_mtime_ns, self._run_summary(run))
        else:
            self._paused.pop(run["id"], None)

    def _sync_shots_locked(self, run: dict[str, Any]) -> None:
        if self.harness_store is None:
            return
        changed = False
        for step in run["workflow"]["steps"]:
            state = run.get("step_states", {}).get(step["id"])
            if step["type"] in SHOT_LISTS and state is not None:
                if self.harness_store.sync_shots(run["id"], step["id"], state, step["type"]):
                    changed = True
                    # A shot transaction can outlive a failed run.json mirror.
                    # Reconcile the same dependency changes after a restart.
                    if state.get("output_version"):
                        commit_manual_output(run, step, state["output_version"])
        if changed:
            self._write_run_locked(run, touch=False)

    @contextmanager
    def shot_run(self, run_id: str, *, write: bool = False):
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found")
            if write and (self._active_run_id == run_id or run["status"] == "running"):
                raise HarnessError("running_locked")
            yield run

    def mirror_shot_write(self, run: dict[str, Any], step_id: str) -> None:
        step = next(s for s in run["workflow"]["steps"] if s["id"] == step_id)
        commit_manual_output(run, step, run["step_states"][step_id].get("output_version", ""))
        try:
            self._write_run_locked(run)
        except OSError as exc:
            self.log(f"分镜输出同步失败 ({type(exc).__name__})")

    def begin_close(self) -> None:
        with self._lock:
            self._closing = True
            self._cancel_event.set()

    def drain(self, *, timeout: float) -> bool:
        with self._lock:
            thread = self._active_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))
        with self._lock:
            return not any(t is not None and t.is_alive() for t in (thread, self._active_thread))

    def detach_harness(self, *, timeout: float = 15.0) -> bool:
        """The engine owns SQLite detachment. Never detach while a workflow may write."""
        self.begin_close()
        if not self.drain(timeout=timeout):
            return False
        with self._lock:
            store, self.harness_store = self.harness_store, None
        if store is not None:
            store.close()
        return True

    def _recover_interrupted_runs(self) -> None:
        with self._lock:
            self._paused.update(recover_interrupted_runs(self._repo, self._write_run_locked))

    @staticmethod
    def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
        return run_summary(run)

    def _check_revision_locked(self, run_id: str, run: dict[str, Any] | None, if_revision: str) -> None:
        from .editor_mutations import editor_revision

        if not run:
            raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": run_id})
        current_revision = editor_revision(run)
        if if_revision != current_revision:
            raise HarnessError("revision_conflict", details={"current_revision": current_revision})

    # ── run queries & mutations ───────────────────────────────────────

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list_run_summaries(self._repo)

    def active_summary(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_run_id:
                run = self._read_run_locked(self._active_run_id, sync_shots=False)
                if run and run["status"] == "running":
                    return self._run_summary(run)
            recent = max(self._paused.values(), key=lambda item: (item[0], item[1]["id"]), default=None)
            return dict(recent[1]) if recent else None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                return None
            run = copy.deepcopy(run)
            run["assets"] = self._repo.list_assets(run_id)
            return run

    def create_run(self, body: dict[str, Any]) -> dict[str, Any]:
        if isinstance(body.get("workflow"), dict) and "steps" in body["workflow"]:
            raw_wf = dict(body["workflow"])
            raw_wf.setdefault("name", "自定义工作流")
        else:
            wf_id = str(body.get("workflow_id") or "builtin:agent-long-video").strip()
            raw_wf = self.get_workflow(wf_id)
            if not raw_wf:
                raise ValueError(f"未找到工作流：{wf_id}")
        run = build_new_run(raw_wf, body)
        run_id = run["id"]
        with self._lock:
            if body.get("request_id") and self._run_file(run_id).exists():
                existing = self.get_run(run_id)
                if existing is None:
                    raise OSError("无法读取已创建的草稿")
                return existing
            self._repo.create_run_dir(run_id)
            self._write_run_locked(run, create=True)
            run["assets"] = []
            snap = copy.deepcopy(run)
        self._notify_run(run_id, snap)
        return snap

    def update_run_config(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id == run_id:
                if "if_revision" in body:
                    raise HarnessError("running_locked")
                raise StateConflict("工作流正在运行，请先暂停或停止后再修改步骤配置")
            run = self._read_run_locked(run_id)
            if "if_revision" in body:
                self._check_revision_locked(run_id, run, body["if_revision"])
            if not run:
                raise RunNotFound("运行记录不存在")
            removed = apply_run_config_patch(run, body)
            self._write_run_locked(run)
            if removed and self.harness_store:
                self.harness_store.clear_shots(run_id, removed)
            run["assets"] = self._repo.list_assets(run_id)
            snap = copy.deepcopy(run)
        self._notify_run(run_id, snap)
        return snap

    def bind_step_rounds(self, run_id: str, step_id: str, round_ids: list[str]) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id == run_id:
                raise HarnessError("running_locked")
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": run_id})
            apply_bind_rounds(run, step_id, round_ids, self.store)
            self._write_run_locked(run)
            run["assets"] = self._repo.list_assets(run_id)
            snap = copy.deepcopy(run)
        self._notify_run(run_id, snap)
        return snap

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("该工作流正在运行，请先终止后再删除")
            if not self._run_dir(run_id).exists():
                return False
            if self.harness_store:
                self.harness_store.clear_shots(run_id)
            self._repo.delete_run_dir(run_id)
            self._paused.pop(run_id, None)
        self._notify_run(run_id, None, deleted=True)
        return True

    # ── run assets ────────────────────────────────────────────────────

    def _list_assets_locked(self, run_id: str) -> list[dict[str, Any]]:
        return self._repo.list_assets(run_id)

    def asset_path(self, run_id: str, filename: str) -> Path | None:
        return self._repo.asset_path(run_id, filename)

    def asset_thumbnail(self, run_id: str, filename: str) -> Path | None:
        return self._repo.build_asset_thumbnail(run_id, filename)

    def upload_asset(self, run_id: str, data: bytes, *, step_id: str = "", label: str = "upload") -> dict[str, Any]:
        fname, _ext, width, height = self._repo.probe_upload_image(data, step_id=step_id, label=label)
        # Phase 1: short lock snapshot to verify run existence, idle state, and target step.
        with self._lock:
            run = self._read_run_locked(run_id, sync_shots=False)
            if not run:
                raise RunNotFound("运行记录不存在")
            if self._active_run_id == run_id:
                raise StateConflict("请等待工作流暂停后再上传素材")
            if step_id and not any(
                s["id"] == step_id and s["type"] in {"asset_input", "web_asset_fetch"}
                for s in run["workflow"]["steps"]
            ):
                raise ValueError("请选择可接收素材的步骤")
        # Phase 2 (UNLOCKED): write & fsync asset bytes outside WorkflowEngine._lock.
        staged_tmp: Path | None = None
        snap: dict[str, Any] | None = None
        try:
            try:
                staged_tmp = stage_uploaded_asset(self._repo, run_id, data, fname)
            except FileNotFoundError as exc:
                raise RunNotFound("运行记录不存在") from exc
            # Phase 3: reacquire _lock, revalidate, atomically replace staged file, and commit run.json if attached.
            with self._lock:
                run = self._read_run_locked(run_id)
                if not run:
                    raise RunNotFound("运行记录不存在")
                if self._active_run_id == run_id:
                    raise StateConflict("请等待工作流暂停后再上传素材")
                entry, dirty = publish_uploaded_asset(
                    self._repo, run, run_id, staged_tmp, fname, len(data), width, height, step_id,
                )
                staged_tmp = None
                if dirty:
                    self._write_run_locked(run)
                assets = self._repo.list_assets(run_id)
                run["assets"] = assets
                snap = copy.deepcopy(run)
        finally:
            if staged_tmp is not None:
                staged_tmp.unlink(missing_ok=True)
        if snap is not None:
            self._notify_run(run_id, snap)
        return {"asset": entry, "filename": fname, "assets": assets}

    def delete_asset(self, run_id: str, filename: str) -> list[dict[str, Any]]:
        p = self.asset_path(run_id, filename)
        if not p:
            raise ValueError("未找到该资产文件")
        snap: dict[str, Any] | None = None
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("请等待工作流暂停后再删除素材")
            run = self._read_run_locked(run_id)
            if run:
                detach_asset_from_run(run, filename)
                self._write_run_locked(run)
            p.unlink(missing_ok=True)
            (self._run_dir(run_id) / "thumbs" / (filename + ".jpg")).unlink(missing_ok=True)
            assets = self._repo.list_assets(run_id)
            if run:
                run["assets"] = assets
                snap = copy.deepcopy(run)
        if snap is not None:
            self._notify_run(run_id, snap)
        return assets

    # ── step control & execution loop ─────────────────────────────────

    def accept_review(self, run_id: str, step_id: str, *, if_review_version: str) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id == run_id:
                raise HarnessError("running_locked")
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found")
            apply_review_choice(run, step_id, if_review_version=if_review_version)
            self._append_log_locked(run, f"已采用步骤「{step_id}」的现有分镜")
            self._write_run_locked(run)
            snap = copy.deepcopy(run)
        snap["assets"] = self._repo.list_assets(run_id)
        self._notify_run(run_id, snap)
        return snap

    def adopt_scene(
        self, run_id: str, step_id: str, shot_id: str, round_id: str | None, *,
        if_output_version: str, if_revision: str | None = None,
    ) -> dict[str, Any]:
        asset = self.store.get(round_id) if round_id is not None else None
        if round_id is not None and not asset:
            raise HarnessError("media_invalid", details={"round_id": round_id})
        with self._lock:
            if self._active_run_id == run_id:
                raise HarnessError("running_locked")
            run = self._read_run_locked(run_id)
            if not run:
                raise HarnessError("not_found")
            if if_revision is not None:
                self._check_revision_locked(run_id, run, if_revision)
            apply_scene_choice(run, step_id, shot_id, asset, if_output_version=if_output_version)
            self._append_log_locked(run, f"步骤「{step_id}」镜头 {shot_id} " + (
                f"采用作品 #{round_id}" if asset else "取消采用，继续时按输入恢复或重新生成"
            ))
            self._write_run_locked(run)
            snap = copy.deepcopy(run)
        snap["assets"] = self._repo.list_assets(run_id)
        self._notify_run(run_id, snap)
        return snap

    def update_step_output(
        self, run_id: str, step_id: str, output_patch: dict[str, Any], *,
        if_revision: str | None = None, if_output_version: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(output_patch, dict) or not output_patch:
            raise ValueError("output 必须是非空对象")
        with self._lock:
            if self._active_run_id == run_id:
                raise StateConflict("工作流正在运行，请先暂停再修改步骤输出")
            run = self._read_run_locked(run_id)
            if not run:
                raise RunNotFound("运行记录不存在")
            if if_revision is not None:
                self._check_revision_locked(run_id, run, if_revision)
            stamped = apply_step_output_patch(run, step_id, output_patch, if_output_version=if_output_version)
            self._append_log_locked(run, f"人工已编辑步骤「{step_id}」的输出")
            self._write_run_locked(run)
            if stamped:
                self._sync_shots_locked(run)
            run["assets"] = self._repo.list_assets(run_id)
            snap = copy.deepcopy(run)
        self._notify_run(run_id, snap)
        return snap

    def start_run(
        self,
        run_id: str,
        *,
        from_step_id: str | None = None,
        single_step: bool = False,
        draft_only: bool = False,
        if_revision: str | None = None,
        clear_checkpoint: bool = False,
    ) -> dict[str, Any]:
        started_gate = threading.Event()
        started_thread = False
        try:
            with self._lock:
                if self._closing:
                    raise StateConflict("服务正在关闭，无法启动工作流")
                if self._active_run_id and self._active_thread and self._active_thread.is_alive():
                    if if_revision is not None and self._active_run_id == run_id:
                        raise HarnessError("running_locked")
                    raise StateConflict(f"已有工作流正在执行（{self._active_run_id}），请等待或先终止")
                run = self._read_run_locked(run_id)
                if if_revision is not None:
                    self._check_revision_locked(run_id, run, if_revision)
                if not run:
                    raise RunNotFound("运行记录不存在")
                previous_run = copy.deepcopy(run)
                graph, scope, action = plan_run_start(
                    run,
                    from_step_id=from_step_id,
                    single_step=single_step,
                    draft_only=draft_only,
                    clear_checkpoint=clear_checkpoint,
                )
                if clear_checkpoint:
                    find_job = getattr(self.studio, "find_job", None)
                    if callable(find_job):
                        for sid in scope:
                            prev_jobs = (previous_run.get("step_states", {}).get(sid) or {}).get("scene_jobs")
                            if not isinstance(prev_jobs, dict):
                                continue
                            for entry in prev_jobs.values():
                                jid = str((entry or {}).get("job_id") or "").strip() if isinstance(entry, dict) else ""
                                if not jid:
                                    continue
                                job = find_job(jid)
                                if isinstance(job, dict) and job.get("status") in {"queued", "running"}:
                                    raise StateConflict("该步骤仍有排队或运行中的 GPU 任务，请先等待或取消后再重新生成全部")
                self._append_log_locked(run, action)
                self._write_run_locked(run)
                try:
                    run["assets"] = self._repo.list_assets(run_id)
                    snap = copy.deepcopy(run)
                    self._active_run_id = run_id
                    self._cancel_event.clear()
                    self._pending_checkpoints = []
                    t = threading.Thread(target=self._execute_run_loop, args=(run_id, graph, scope, started_gate), daemon=True)
                    self._active_thread = t
                    t.start()
                    started_thread = True
                except BaseException:
                    self._active_run_id = None
                    self._active_thread = None
                    try:
                        self._write_run_locked(previous_run)
                    except OSError:
                        pass
                    raise
            self._notify_run(run_id, snap)
        finally:
            if started_thread:
                started_gate.set()
        return snap

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self._read_run_locked(run_id)
            if not run:
                raise RunNotFound("运行记录不存在")
            if self._active_run_id == run_id:
                self._cancel_event.set()
                self._append_log_locked(run, "已收到终止信号，正在停止当前步骤…")
                self._write_run_locked(run)
            elif run.get("status") in {"paused", "running"}:
                run["status"] = "canceled"
                run["paused_step_id"] = ""
                run["paused_step_ids"] = []
                self._append_log_locked(run, "工作流已终止")
                self._write_run_locked(run)
            run["assets"] = self._repo.list_assets(run_id)
            snap = copy.deepcopy(run)
        self._notify_run(run_id, snap)
        return snap

    def _append_log_locked(self, run: dict[str, Any], msg: str) -> None:
        clean_msg = redact_secrets(str(msg))
        logs = run.setdefault("logs", [])
        run["log_count"] = run.get("log_count", len(logs)) + 1
        logs.append(f"{time.strftime('%H:%M:%S')}  {clean_msg}")
        if len(logs) > 200:
            del logs[:-200]
        self.log(f"[WF {run['id']}] {clean_msg}")

    def _append_run_log(self, run: dict[str, Any], msg: str) -> None:
        with self._lock:
            live = self._read_run_locked(run["id"], sync_shots=False)
            if live is not None:
                self._append_log_locked(live, msg)
                try:
                    self._write_run_locked(live, touch=False)
                except FileNotFoundError:
                    pass
            else:
                self._append_log_locked(run, msg)

    def _set_step_progress(
        self,
        run_id: str,
        step_id: str,
        text: str,
        *,
        active_job_id: str | None = None,
    ) -> None:
        snap: dict[str, Any] | None = None
        with self._lock:
            run = self._read_run_locked(run_id, sync_shots=False)
            if not run:
                return
            state = run["step_states"].setdefault(step_id, {})
            state["progress"] = redact_secrets(str(text))
            state.pop("progress_preparing", None)
            if active_job_id is not None:
                if active_job_id:
                    state["active_job_id"] = str(active_job_id)
                else:
                    state.pop("active_job_id", None)
            try:
                self._write_run_locked(run)
                if callable(self.on_run_change):
                    run["assets"] = self._repo.list_assets(run_id)
                    snap = copy.deepcopy(run)
            except FileNotFoundError:
                pass
        if snap is not None:
            self._notify_run(run_id, snap)

    def _get_step_scene_jobs(self, run_id: str, step_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            run = self._read_run_locked(run_id, sync_shots=False)
            if not run:
                return {}
            jobs = (run.get("step_states", {}).get(step_id) or {}).get("scene_jobs")
            return copy.deepcopy(jobs) if isinstance(jobs, dict) else {}

    def _record_step_scene_job(
        self,
        run_id: str,
        step_id: str,
        scene_key: str,
        entry: dict[str, Any],
        *,
        partial_output: dict[str, Any] | None = None,
    ) -> bool:
        snap: dict[str, Any] | None = None
        with self._lock:
            run = self._read_run_locked(run_id, sync_shots=False)
            if not run:
                return False
            state = run["step_states"].setdefault(step_id, {})
            scene_jobs = state.setdefault("scene_jobs", {})
            if not isinstance(scene_jobs, dict):
                scene_jobs = {}
                state["scene_jobs"] = scene_jobs
            # A reordered scene may displace a sibling still awaiting resume.
            # Keep that reservation until its own position is committed.
            displaced = scene_jobs.get(scene_key) or {}
            source = entry.get("source_shot_id")
            if displaced.get("source_shot_id") and displaced["source_shot_id"] != source:
                scene_jobs[displaced["source_shot_id"]] = displaced
            if source:
                scene_jobs.pop(source, None)
                for previous_key in list(scene_jobs):
                    if scene_jobs[previous_key].get("source_shot_id") == source:
                        del scene_jobs[previous_key]
            scene_jobs[scene_key] = dict(entry)
            if partial_output is not None:
                state["output"] = copy.deepcopy(partial_output)
                for key in ("stale", "invalidated_by", "input_version", "output_version", "output_source"):
                    state.pop(key, None)
            try:
                self._write_run_locked(run)
                if callable(self.on_run_change):
                    run["assets"] = self._repo.list_assets(run_id)
                    snap = copy.deepcopy(run)
            except FileNotFoundError:
                return False
        if snap is not None:
            self._notify_run(run_id, snap)
        return True

    def _record_step_result(self, run: dict[str, Any], execution: StepExecution, task: Future, graph: WorkflowGraph) -> None:
        step = execution.step
        state = run["step_states"][step["id"]]
        state["finished_at"] = int(time.time())
        state.pop("active_job_id", None)
        state.pop("progress_preparing", None)
        try:
            output = task.result()
        except Exception as exc:
            if self._cancel_event.is_set() or isinstance(exc, (JobCanceled, StepCanceled)):
                self._cancel_event.set()
            else:
                err_text = redact_secrets(str(exc))[:500]
                state.update(status="error", error=err_text, progress="执行失败")
                if isinstance(exc, StateConflict) and exc.code == "job_outcome_unknown":
                    state.update(error_code=exc.code, unconfirmed_job_id=exc.details["job_id"])
                self._append_log_locked(run, f"步骤「{step['name']}」失败：{err_text}")
                return
        if self._cancel_event.is_set():
            state.update(status="canceled", progress="已终止", error="")
            return
        previous = state.get("output") or {}
        state.update(status="done", output=output, progress="已完成", error="")
        state.pop("scene_jobs", None)
        state.pop("stale", None)
        if execution.scene_products:
            state["scene_products"] = execution.scene_products
        if state.get("adoptions"):
            adopted = {row.get("source_shot_id") for row in output.get("items", []) if row.get("adopted")}
            state["adoptions"] = {k: v for k, v in state["adoptions"].items() if k in adopted}
        if step["type"] in SHOT_LISTS:
            field = SHOT_LISTS[step["type"]]
            reused = [row for row in previous.get(field) or ()
                      if isinstance(row, dict) and row.get("shot_id") in execution.reused_shots]
            stamp_shots(state, step["type"], previous=reused, replace=not reused)
        state["input_reads"] = sorted(execution.reads)
        stamp_result(run, step, "generated", graph)
        replaced = state.pop("replaces_output_version", None)
        if replaced and replaced != state["output_version"]:
            invalidate(run, graph, {step["id"]}, consumers_only=True)
        self._append_log_locked(run, f"完成步骤：{step['name']}")
        if step.get("pause_after") and step["id"] not in self._pending_checkpoints:
            self._pending_checkpoints.append(step["id"])

    def _finish_execution(self, run: dict[str, Any], scope: set[str], graph: WorkflowGraph) -> None:
        message = finish_execution_state(
            run,
            scope,
            graph,
            canceled=self._cancel_event.is_set(),
            paused_step_ids=self._pending_checkpoints,
        )
        # Step errors were already logged individually when they failed; keep scheduler-level errors (blocked/pending).
        if run["status"] == "error" and any(
            st.get("status") == "error" for st in run["step_states"].values()
        ):
            return
        self._append_log_locked(run, message)

    def _execute_run_loop(
        self,
        run_id: str,
        graph: WorkflowGraph,
        scope: set[str],
        started_gate: threading.Event | None = None,
    ) -> None:
        in_flight: dict[Future, StepExecution] = {}
        try:
            if started_gate is not None:
                started_gate.wait()
            with ThreadPoolExecutor(max_workers=max(1, len(scope)), thread_name_prefix="workflow") as pool:
                while True:
                    snap: dict[str, Any] | None = None
                    finished_now = False
                    with self._lock:
                        run = self._read_run_locked(run_id, sync_shots=False)
                        if not run:
                            return
                        states = run["step_states"]
                        for task in [f for f in in_flight if f.done()]:
                            self._record_step_result(run, in_flight.pop(task), task, graph)
                        ready = []
                        done = {sid for sid, state in states.items() if state["status"] == "done"}
                        for step in run["workflow"]["steps"]:
                            sid = step["id"]
                            if sid not in scope or states[sid]["status"] != "pending":
                                continue
                            if not step.get("enabled", True):
                                states[sid].update(status="skipped", progress="已禁用跳过")
                                continue
                            waiting = graph.parents[sid] - done
                            if waiting:
                                states[sid]["progress"] = "等待上游：" + "、".join(sorted(waiting))
                            elif not self._pending_checkpoints and not self._cancel_event.is_set():
                                ready.append(step)
                                states[sid].pop("active_job_id", None)
                                states[sid].update(
                                    status="running",
                                    started_at=int(time.time()),
                                    progress="准备中…",
                                    progress_preparing=True,
                                )
                                self._append_log_locked(run, f"执行步骤：{step['name']} ({step['type']})")
                        run["current_step_id"] = next((sid for sid, s in states.items() if s["status"] == "running"), None)
                        if not ready and not in_flight:
                            self._finish_execution(run, scope, graph)
                        try:
                            self._write_run_locked(run)
                            self._sync_shots_locked(run)
                        except FileNotFoundError:
                            return
                        if callable(self.on_run_change):
                            run["assets"] = self._repo.list_assets(run_id)
                            snap = copy.deepcopy(run)
                        if not ready and not in_flight:
                            self._active_run_id = self._active_thread = None
                            self._pending_checkpoints = []
                            finished_now = True
                        else:
                            for step in ready:
                                execution = StepExecution(copy.deepcopy(run), copy.deepcopy(step))
                                in_flight[pool.submit(self._run_step, execution)] = execution
                    if snap is not None:
                        self._notify_run(run_id, snap)
                    if finished_now:
                        return
                    wait(in_flight, return_when=FIRST_COMPLETED)
        except Exception as exc:
            err_snap: dict[str, Any] | None = None
            with self._lock:
                run = self._read_run_locked(run_id, sync_shots=False)
                if run:
                    message = redact_secrets(f"工作流调度失败：{exc}")
                    run.update(status="error", error=message, current_step_id=None, paused_step_id="", paused_step_ids=[])
                    for state in run["step_states"].values():
                        if state["status"] == "running":
                            state.update(status="error", error=message, finished_at=int(time.time()))
                    self._append_log_locked(run, message)
                    try:
                        self._write_run_locked(run)
                        if callable(self.on_run_change):
                            run["assets"] = self._repo.list_assets(run_id)
                            err_snap = copy.deepcopy(run)
                    except FileNotFoundError:
                        pass
            if err_snap is not None:
                self._notify_run(run_id, err_snap)
        finally:
            with self._lock:
                if self._active_thread is threading.current_thread():
                    self._active_run_id = self._active_thread = None
                    self._pending_checkpoints = []

    def _run_step(self, execution: StepExecution) -> dict[str, Any]:
        kind = execution.step["type"]
        handler = EXECUTORS.get(kind)
        if handler is None:
            raise ValueError(f"未知步骤类型：{kind}")
        return handler(self, execution)
