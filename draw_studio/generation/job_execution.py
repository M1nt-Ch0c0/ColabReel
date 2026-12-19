"""Queue scheduler loop and remote Colab job execution pipeline."""
from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

from ..colab.h3_telemetry import append_event as _default_append_event, calibration, eta_rate, summarize
from ..colab.model_registry import resolve_video_repo
from ..errors import JobCanceled
from ..logs import redact_secrets
from ..media import image_thumbnail
from . import allocation, queue_state, worker_bundle
from .job_identity import JOB_ID_RE, JobAttempt
from .masked_edit import MaskedEdit, source_image
from .video_reference import reference_prompt

if TYPE_CHECKING:
    from colab_cli.state import SessionState



def h3_progress(event: dict, total, denoise_start_s=None):
    """Show real worker boundaries. Percentages apply only to completed denoiser calls or measured transfers."""
    if event["event"] not in ("stage_start", "heartbeat", "progress"):
        return None
    stage = event.get("stage") or ""
    if stage == "denoise.stage_weights":
        pct = event.get("pct")
        return dict(
            label="H3 载入显存",
            pct=pct if isinstance(pct, int) else None,
            detail=str(event.get("detail") or ""),
            rate=str(event.get("rate") or ""),
        )
    if stage == "denoise.denoise":
        if not total:  # unavailable or lost plan event
            done = event.get("forwards_finished", 0)
            step_s = event.get("step_s")
            rate = ""
            if type(step_s) in (int, float) and 0 < step_s < float("inf"):
                rate = f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}step/s"
            return dict(label="H3 去噪", pct=None, detail=f"已完成 {done} 轮" if done else "", rate=rate)
        done = min(total, event.get("forwards_finished", 0))
        step_s = event.get("step_s")
        if (type(step_s) not in (int, float) or step_s <= 0) and done >= 2 and denoise_start_s is not None:
            elapsed_s = event.get("elapsed_s")
            if type(elapsed_s) in (int, float) and elapsed_s > denoise_start_s:
                step_s = (elapsed_s - denoise_start_s) / done
        step_rate = ""
        if type(step_s) in (int, float) and 0 < step_s < float("inf"):
            step_rate = f"{step_s:.1f}s/step" if step_s >= 1.0 else f"{1.0 / max(0.001, step_s):.2f}step/s"
        eta = eta_rate(event)
        rate = f"{step_rate} · {eta}" if (step_rate and eta) else (step_rate or eta)
        return dict(label="H3 去噪", pct=round(100 * done / total), detail=f"{done}/{total}", rate=rate)
    label = {
        "probe": "评估资源",
        "load": "加载模型",
        "media": "读取素材",
        "before_encode": "准备编码",
        "text_encoder": "编码提示词",
        "vae_encoder": "编码素材",
        "denoise": "准备去噪",
        "decode": "解码音视频",
        "export": "封装视频",
    }.get(stage.split(".")[0])
    if label:
        substage = str(event.get("substage") or "").strip()
        full_label = f"H3 {label} · {substage}" if substage else f"H3 {label}"
        pct = event.get("pct")
        return dict(
            label=full_label,
            pct=pct if isinstance(pct, int) else None,
            detail=str(event.get("detail") or ""),
            rate=str(event.get("rate") or ""),
        )
    return None


def memory_attempts(studio, job_id: str):
    if not JOB_ID_RE.fullmatch(str(job_id or "")):
        return None
    path = studio.root / "out" / "telemetry" / "h3" / (str(job_id) + ".jsonl")
    return summarize(path) if path.is_file() else None


def record_memory(studio, job: dict, event: dict) -> None:
    jid = str(job["id"])
    if not JOB_ID_RE.fullmatch(jid):
        return
    # Late-bound lookup preserves test monkeypatches on draw_studio.generation.studio.append_event.
    studio_mod = sys.modules.get("draw_studio.generation.studio")
    sink = getattr(studio_mod, "append_event", _default_append_event) if studio_mod is not None else _default_append_event
    try:
        sink(studio.root / "out" / "telemetry" / "h3" / (jid + ".jsonl"), event)
    except Exception as exc:
        if not job.get("h3_recording_error"):
            job["h3_recording_error"] = type(exc).__name__
            studio.log(f"H3 遥测写入失败（{type(exc).__name__}），继续生成")


def update_running_phase_locked(studio) -> None:
    if studio._running and not studio._releasing_all and not all(
        j.get("release_all") for j in studio._running.values()
    ):
        generating = any(j["stage"] in {"generating", "downloading", "done"} for j in studio._running.values())
        studio.set_phase("generating" if generating else "starting")


def set_stage(studio, job: dict, stage: str) -> None:
    with studio._lock:
        job["stage"] = stage
        job["progress"] = None
        update_running_phase_locked(studio)
    if hasattr(studio, "notify_state_changed"):
        studio.notify_state_changed()


def start_job_locked(studio, job: dict, session: SessionState | None = None, error: str = "") -> None:
    if job.get("cancel_pending"):
        raise RuntimeError(f"任务 {job.get('id')} 已请求取消，等待持久化清理")
    prev_state = {
        "status": job.get("status"),
        "stage": job.get("stage"),
        "started_at": job.get("started_at"),
        "runtime_endpoint": job.get("runtime_endpoint"),
        "runtime_gpu": job.get("runtime_gpu"),
        "runtime_ownership": job.get("runtime_ownership"),
        "allocation_id": job.get("allocation_id"),
    }
    prev_phase = studio.phase
    prev_error = studio.error
    prev_index = None
    for idx, qj in enumerate(studio._queue):
        if qj is job:
            prev_index = idx
            break
    if prev_index is None:
        raise RuntimeError(f"任务 {job.get('id')} 不在队列中")
    del studio._queue[prev_index]
    if session:
        job.update(studio.gpu_leases.binding(session))
    job.update(status="running", stage="provisioning", started_at=int(time.time()))
    studio._running[job["id"]] = job
    studio.cancel_idle()
    update_running_phase_locked(studio)
    try:
        studio._save_state_locked(strict=True)
    except Exception as exc:
        studio._running.pop(job["id"], None)
        for key, value in prev_state.items():
            if value is None:
                job.pop(key, None)
            else:
                job[key] = value
        studio._queue.insert(prev_index, job)
        if studio._running:
            update_running_phase_locked(studio)
        else:
            studio.set_phase(prev_phase, prev_error)
        studio._wake_runner_locked()
        studio.log(f"持久化任务运行状态失败（已回滚到队列）：{redact_secrets(str(exc))}")
        raise
    thread = threading.Thread(
        target=_run_job_thread,
        args=(studio, job, session, error),
        daemon=True,
        name=job["id"],
    )
    studio._job_threads.add(thread)
    try:
        thread.start()
    except Exception as exc:
        studio._job_threads.discard(thread)
        studio._running.pop(job["id"], None)
        for key, value in prev_state.items():
            if value is None:
                job.pop(key, None)
            else:
                job[key] = value
        studio._queue.insert(prev_index, job)
        if studio._running:
            update_running_phase_locked(studio)
        else:
            studio.set_phase(prev_phase, prev_error)
        studio._save_state_locked()
        studio._wake_runner_locked()
        studio.log(f"启动任务线程失败（已回滚到队列）：{redact_secrets(str(exc))}")
        raise


def _run_job_thread(studio, job: dict, session: SessionState | None, error: str) -> None:
    try:
        studio._job_worker(job, session, error)
    finally:
        with studio._work:
            studio._job_threads.discard(threading.current_thread())
            studio._work.notify_all()


def job_worker(studio, job: dict, session: SessionState | None, error: str) -> None:
    evicted_id = None
    pending_cb = None
    try:
        studio._run_job(job, session, error)
    finally:
        with studio._work:
            # Keep the endpoint reserved until a concurrent /cancel has finished interrupting it.
            studio._work.wait_for(lambda: not job.get("interrupting"))
            studio._running.pop(job["id"], None)
            evicted_id, pending_cb = queue_state.remember_job_locked(studio, job)
            if not studio._releasing_all and not job.get("release_all"):
                if studio._running:
                    update_running_phase_locked(studio)
                elif job["status"] == "error":
                    studio.set_phase("error", redact_secrets(job["error"]))
                else:
                    studio.set_phase("ready" if studio.active_gpu else "idle")
            studio._save_state_locked()
            studio._wake_runner_locked()
        if evicted_id:
            queue_state.cleanup_job_refs_best_effort(studio, [evicted_id])
        if pending_cb is not None:
            queue_state.dispatch_job_finished(studio, [pending_cb])
        if hasattr(studio, "notify_state_changed"):
            studio.notify_state_changed()


def _query_held_gpu_sessions(studio) -> dict:
    held_fn = studio.colab.held_gpu_sessions
    try:
        params = inspect.signature(held_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "cancel_check" in params:
        try:
            return held_fn(cancel_check=lambda: studio._closing)
        except TypeError:
            pass
    return held_fn()


def _check_operation_jobs_unlocked(studio, pairs: list[tuple[str, str]]) -> tuple[bool, bool]:
    """Reconcile operation-owned queued jobs against SQLite strictly outside Studio locks.

    Returns ``(changed_or_blocked, had_cancel_error)``.
    """
    is_op_active = getattr(studio, "is_operation_job_active", None)
    if not callable(is_op_active) or not pairs:
        return False, False
    stale: list[str] = []
    check_err = False
    for op_id, jid in pairs:
        if studio._closing:
            return True, False
        try:
            if is_op_active(op_id, jid) is False:
                stale.append(jid)
        except Exception as exc:
            check_err = True
            studio.log(f"调度前核对操作任务 {jid} 状态失败（暂缓派发）：{redact_secrets(str(exc))}")
    if not stale:
        return check_err, check_err
    had_err = check_err
    for jid in stale:
        try:
            queue_state.remove_queued(studio, jid)
        except (RuntimeError, OSError) as exc:
            had_err = True
            studio.log(f"移除已失效的操作排队任务 {jid} 失败：{redact_secrets(str(exc))}")
    return True, had_err


def run_loop(studio) -> None:
    verified_ordinary_job_id: str | None = None
    last_cancel_cleanup_fail = 0.0
    try:
        while True:
            check_ordinary: tuple[str, str] | None = None
            pending_cancel_ids: list[str] = []
            with studio._work:
                if not studio._running and (not studio._queue or studio._closing):
                    studio._runner = None
                    if (
                        studio.active_gpu
                        and not studio._closing
                        and not studio._grabbing
                        and studio.phase not in {"stopping", "idle"}
                    ):
                        studio.arm_idle()
                    return
                if (
                    not studio._queue
                    or studio._closing
                    or studio._releasing_all
                    or studio._grabbing
                    or any(not j.get("runtime_endpoint") for j in studio._running.values())
                ):
                    studio._work.wait()
                    continue
                pending_cancel_ids = [str(j["id"]) for j in studio._queue if j.get("cancel_pending")]
                runnable_queue = [j for j in studio._queue if not j.get("cancel_pending")]
                if pending_cancel_ids and (time.monotonic() - last_cancel_cleanup_fail >= 5.0 or not runnable_queue):
                    pass
                else:
                    pending_cancel_ids = []
                if not pending_cancel_ids:
                    if not runnable_queue:
                        studio._work.wait(timeout=5)
                        continue
                    first = runnable_queue[0]
                    if not queue_state.held_only(first["payload"]) and not studio._running and not studio._releasing:
                        op_id = queue_state.opt_str_id(first["payload"].get("operation_id"))
                        if (
                            op_id
                            and callable(getattr(studio, "is_operation_job_active", None))
                            and verified_ordinary_job_id != first["id"]
                        ):
                            check_ordinary = (op_id, str(first["id"]))
                        else:
                            verified_ordinary_job_id = None
                            try:
                                studio._start_job_locked(first)
                            except (RuntimeError, OSError):
                                studio._work.wait(timeout=5)
                            continue
                    if check_ordinary is None:
                        occupied = studio._releasing | {j["runtime_endpoint"] for j in studio._running.values()}
                        jobs = [
                            j
                            for j in runnable_queue
                            if queue_state.held_only(j["payload"]) and j["payload"].get("runtime_endpoint") not in occupied
                        ]
                        if not jobs:
                            studio._work.wait()
                            continue
                        op_pairs = [
                            (op_id, str(j["id"]))
                            for j in jobs
                            if (op_id := queue_state.opt_str_id(j["payload"].get("operation_id")))
                        ]
                        revision = studio._schedule_revision
            if pending_cancel_ids:
                had_err = False
                for jid in pending_cancel_ids:
                    try:
                        queue_state.remove_queued(studio, jid)
                    except (RuntimeError, OSError) as exc:
                        had_err = True
                        studio.log(f"重试移除待取消排队任务 {jid} 失败：{redact_secrets(str(exc))}")
                if had_err:
                    last_cancel_cleanup_fail = time.monotonic()
                    with studio._work:
                        if not studio._closing and all(j.get("cancel_pending") for j in studio._queue):
                            studio._work.wait(timeout=5)
                continue
            if check_ordinary is not None:
                changed, had_err = _check_operation_jobs_unlocked(studio, [check_ordinary])
                if had_err:
                    with studio._work:
                        if not studio._closing:
                            studio._work.wait(timeout=5)
                elif not changed:
                    verified_ordinary_job_id = check_ordinary[1]
                continue
            if op_pairs:
                changed, had_err = _check_operation_jobs_unlocked(studio, op_pairs)
                if changed:
                    if had_err:
                        with studio._work:
                            if not studio._closing:
                                studio._work.wait(timeout=5)
                    continue
            # Never hold the queue lock across an assignment-list request.
            try:
                sessions = _query_held_gpu_sessions(studio)
                error = ""
            except Exception as exc:
                sessions = {}
                error = f"查询已持有 GPU 失败：{redact_secrets(str(exc))}"
            # Revalidate operation job ownership unlocked immediately after held-GPU lookup
            # so any cancel() during the HTTP call is caught without running callbacks under studio._work.
            if op_pairs:
                changed, had_err = _check_operation_jobs_unlocked(studio, op_pairs)
                if changed:
                    if had_err:
                        with studio._work:
                            if not studio._closing:
                                studio._work.wait(timeout=5)
                    continue
            grab_started = False
            with studio._work:
                if studio._closing:
                    continue
                if revision != studio._schedule_revision:
                    continue
                if studio._grab_plan is not None:
                    if sessions:
                        studio._grab_plan = None
                        studio._save_state_locked()
                    elif not studio._running and not studio._releasing and studio.colab.has_credentials():
                        try:
                            allocation.start_grab_locked(studio, **studio._grab_plan)
                            grab_started = True
                        except (RuntimeError, OSError) as exc:
                            studio.log(f"启动抢卡线程失败（将在稍后重试）：{redact_secrets(str(exc))}")
                            studio._work.wait(timeout=5)
                        if not grab_started:
                            continue
                if not grab_started:
                    available = {ep: session for ep, session in sessions.items() if ep not in occupied}
                    pinned = {j["payload"].get("runtime_endpoint") for j in jobs}
                    started = False
                    for job in jobs:
                        endpoint = job["payload"].get("runtime_endpoint")
                        if not endpoint:
                            endpoint = next((ep for ep in available if ep not in pinned), next(iter(available), None))
                        session = available.pop(endpoint, None)
                        if not session and sessions and (not endpoint or endpoint in sessions):
                            continue  # A matching card exists and is reserved by another job.
                        if not session and job["payload"].get("wait_for_gpu"):
                            continue
                        reason = error or (f"指定端点 {endpoint} 不是已持有的 GPU" if endpoint else "当前没有已持有的 GPU")
                        try:
                            studio._start_job_locked(job, session, "" if session else reason)
                            started = True
                        except (RuntimeError, OSError):
                            break
                    if not started:
                        # A paused prestart must not block the next ordinary job from acquiring compute.
                        next_job = next(
                            (j for j in studio._queue if not j.get("cancel_pending") and not j["payload"].get("wait_for_gpu")),
                            None,
                        )
                        if (
                            next_job
                            and not queue_state.held_only(next_job["payload"])
                            and not studio._running
                            and not studio._releasing
                        ):
                            next_op_id = queue_state.opt_str_id(next_job["payload"].get("operation_id"))
                            if (
                                next_op_id
                                and callable(getattr(studio, "is_operation_job_active", None))
                                and verified_ordinary_job_id != next_job["id"]
                            ):
                                check_ordinary = (next_op_id, str(next_job["id"]))
                            else:
                                verified_ordinary_job_id = None
                                try:
                                    studio._start_job_locked(next_job)
                                except (RuntimeError, OSError):
                                    studio._work.wait(timeout=5)
                                continue
                        if check_ordinary is None:
                            # Woken immediately on enqueue/completion. Also notice new external assignments.
                            studio._work.wait(timeout=15)
            if grab_started:
                if hasattr(studio, "notify_state_changed"):
                    studio.notify_state_changed()
                continue
            if check_ordinary is not None:
                changed, had_err = _check_operation_jobs_unlocked(studio, [check_ordinary])
                if had_err:
                    with studio._work:
                        if not studio._closing:
                            studio._work.wait(timeout=5)
                elif not changed:
                    verified_ordinary_job_id = check_ordinary[1]
    finally:
        with studio._work:
            if studio._runner is threading.current_thread():
                studio._runner = None


def run_job(studio, job: dict, session: SessionState | None = None, routing_error: str = "") -> None:
    p = job["payload"]

    def canceled() -> bool:
        return bool(job.get("cancel_requested"))

    with studio._lock:
        job["status"] = "running"
        job["started_at"] = int(time.time())
    t0 = time.time()
    tmpdir = None
    try:
        if canceled():
            raise JobCanceled("任务已取消")
        op_id = queue_state.opt_str_id(p.get("operation_id"))
        is_op_active = getattr(studio, "is_operation_job_active", None)
        if op_id and callable(is_op_active) and is_op_active(op_id, str(job["id"])) is False:
            raise JobCanceled("操作任务已取消")
        tmpdir = Path(tempfile.mkdtemp(prefix="qp-job-"))
        studio.cancel_idle()
        if job.get("recovered") and p.get("loras"):
            p["loras"] = studio.resolve_loras(p)
        if p.get("chain") and not p.get("chain_resolved"):
            latest = studio.store.latest("image")
            refs = [source_image(studio.store, latest["id"])] if latest else []
            # Write snapshot files outside studio._lock (no write/fsync under state lock).
            if refs:
                queue_state.write_job_refs(studio, {**job, "ref_blobs": refs})
            with studio._lock:
                job["ref_blobs"] = refs
                p.update(
                    chain_resolved=True,
                    chain_from=latest["id"] if latest else None,
                    has_image=bool(refs),
                    ref_count=len(refs),
                )
                studio._save_state_locked()
            studio.log(
                f"接着改：以第 {int(latest['id'])} 号作品为参考图" if latest else "接着改：暂无历史图片，改为文生图"
            )

        # Guard missing mask source blob BEFORE allocating any GPU runtime.
        refs_to_upload: list[bytes] = list(job.get("ref_blobs") or [])
        if not refs_to_upload and job.get("first_ref"):
            refs_to_upload = [job["first_ref"]]
        if p.get("edit_mask") and not refs_to_upload:
            raise ValueError("局部改图缺少原图素材，请重新选择图片")

        if "idle_minutes" in p and not queue_state.held_only(p):
            with studio._lock:
                studio.idle_seconds = max(0, int(p["idle_minutes"])) * 60
                studio._save_state_locked()

        set_stage(studio, job, "provisioning")
        acquired = None
        if queue_state.held_only(p):
            if not session:
                raise RuntimeError(routing_error or "当前没有已持有的 GPU")
        else:
            acquired = allocation.legacy_job_session(studio, p, canceled)
            session = acquired.session
        with studio._work:
            if acquired and acquired.epoch != studio.gpu_leases.epoch:
                raise JobCanceled("算力账号已变更")
            if acquired and not job.get("release_all"):
                studio.gpu_leases.record(acquired)
            if not job.get("runtime_endpoint"):
                job.update(studio.gpu_leases.binding(session))
                studio._save_state_locked()
                studio._wake_runner_locked()
            if not job.get("release_all"):
                studio.active_gpu = f"{session.accelerator} ({session.machine_shape})"
        if canceled():
            if job.get("release_all") and acquired:
                allocation.release_late_session(studio, acquired)
            raise JobCanceled("任务已取消")

        set_stage(studio, job, "uploading")

        def upload(local: Path, remote_path: str) -> None:
            if canceled():
                raise JobCanceled("任务已取消")
            studio.colab.upload_file(session, local, remote_path)

        studio.log(f"上传执行脚本与任务 {job['id']} 到 {session.endpoint}…")
        upload(studio.worker_path, "content/colab_worker.py")
        engine = p.get("engine", "diffusers")
        for module_path in studio._worker_modules(p["mode"], engine):
            upload(module_path, "content/" + module_path.name)

        remote = dict(p, job_id=job["id"], gpu=session.accelerator, runtime_endpoint=session.endpoint)
        if p["mode"] == "video":
            try:
                remote["_h3_history"] = calibration(studio.root / "out" / "telemetry" / "h3")
            except (OSError, ValueError, TypeError, KeyError):
                remote["_h3_history"] = []

        edit = None
        if p.get("edit_mask"):
            if not refs_to_upload:
                raise ValueError("局部改图缺少原图素材，请重新选择图片")
            edit = MaskedEdit(refs_to_upload[0], p["edit_mask"])
            sw, sh = edit.prepare_sampling(p["width"], p["height"])
            refs_to_upload[0] = edit.reference()
            remote.update(width=sw, height=sh)
            remote.pop("edit_mask", None)

        runtime_key = (str(getattr(session, "endpoint", "") or ""), str(getattr(session, "url", "") or ""))
        remote_cached = studio.colab.remote_cached_refs(session) if hasattr(studio.colab, "remote_cached_refs") else None
        if isinstance(remote_cached, set):
            with studio._lock:
                studio._remote_ref_cache[runtime_key] = set(remote_cached)
            known_hashes = remote_cached
        else:
            with studio._lock:
                known_hashes = set(studio._remote_ref_cache.get(runtime_key, ()))
        last = job.get("last_ref")

        def _upload_refs(*, force_all: bool = False) -> set[str]:
            active_known = set() if force_all else known_hashes
            sent_hashes: set[str] = set()
            if remote.get("has_image") and refs_to_upload:
                ref_hashes = [hashlib.sha256(b).hexdigest() for b in refs_to_upload]
                remote["ref_hashes"] = ref_hashes
                remote["ref_count"] = len(refs_to_upload)
                to_upload: list[tuple[int, bytes, str]] = []
                for idx, (blob, h) in enumerate(zip(refs_to_upload, ref_hashes)):
                    if not force_all and (h in active_known or h in sent_hashes):
                        continue
                    sent_hashes.add(h)
                    to_upload.append((idx, blob, h))
                if to_upload:
                    upload_kb = sum(len(b) for _, b, _ in to_upload) // 1024
                    if force_all:
                        studio.log(f"重新上传 {len(to_upload)} 张参考图（合计 {upload_kb} KB）…")
                    elif len(to_upload) < len(refs_to_upload):
                        cached_n = len(refs_to_upload) - len(to_upload)
                        studio.log(f"命中远程参考图缓存 {cached_n} 张，仅上传 {len(to_upload)} 张新参考图（{upload_kb} KB）…")
                    elif len(refs_to_upload) == 1:
                        studio.log(f"上传参考图 / 首帧（{upload_kb} KB）…")
                    else:
                        studio.log(f"上传 {len(refs_to_upload)} 张参考图（合计 {upload_kb} KB）…")
                    for idx, blob, _h in to_upload:
                        if idx == 0:
                            f0 = tmpdir / "reference.bin"
                            f0.write_bytes(blob)
                            upload(f0, "content/reference.bin")
                        fi = tmpdir / f"reference_{idx}.bin"
                        fi.write_bytes(blob)
                        upload(fi, f"content/reference_{idx}.bin")
                else:
                    studio.log(f"命中远程参考图缓存，复用 {len(refs_to_upload)} 张已上传参考图（跳过上传）")
            else:
                remote["has_image"] = False
                remote["ref_count"] = 0

            if remote.get("has_last_image") and last:
                last_h = hashlib.sha256(last).hexdigest()
                remote["last_ref_hash"] = last_h
                if not force_all and (last_h in active_known or last_h in sent_hashes):
                    studio.log("命中远程参考图缓存，复用已上传尾帧图（跳过上传）")
                else:
                    sent_hashes.add(last_h)
                    f = tmpdir / "last_frame.bin"
                    f.write_bytes(last)
                    studio.log(f"{'重新' if force_all else ''}上传尾帧图（{len(last) // 1024} KB）…")
                    upload(f, "content/last_frame.bin")
            else:
                remote["has_last_image"] = False
            return sent_hashes

        uploaded_hashes = _upload_refs(force_all=False)

        if p.get("video_task"):
            clip = queue_state.ref_snapshot_path(studio, job["id"], "video")
            studio.log(f"上传参考视频（{clip.stat().st_size // 1024} KB）…")
            upload(clip, "content/reference_video.mp4")
            remote["has_video"] = True
            remote["prompt"] = reference_prompt(remote["prompt"], p["video_task"], remote["ref_count"])

        job_file = tmpdir / "job.json"
        job_file.write_text(json.dumps(remote, ensure_ascii=False), encoding="utf-8")
        upload(job_file, "content/job.json")

        set_stage(studio, job, "generating")
        t_infer_start = time.time()
        with studio._lock:
            job["boot_s"] = round(t_infer_start - t0, 1)
        hf_tok = studio.colab.get_hf_token(studio.secret.get("hf_token") or "")
        rev = studio._worker_rev()
        all_mod_names = tuple(path.stem for path in worker_bundle.all_worker_modules(studio.worker_path))
        runner_code = worker_bundle.build_runner_code(hf_tok, rev, all_mod_names)
        studio.log(f"开始在 Colab GPU 上执行任务 {job['id']}（seed={p['seed']}）…")

        progress_seq: dict[str, int] = {}
        denoise_state: dict[str, float | None] = {"start_s": None}
        last_tqdm_notify = [0.0]

        def on_progress(info: dict) -> None:
            if "h3_event" in info:
                if p["mode"] != "video":
                    return
                event = info["h3_event"]
                if event.get("event") != "progress":
                    record_memory(studio, job, event)
                attempt = event["attempt"]
                should_notify = False
                with studio._lock:
                    # The kernel stream may replay output after reconnecting. Keep its
                    # journal, but never replace a new attempt's progress with old events.
                    if attempt in progress_seq:
                        if job.get("h3_attempt") != attempt or event["seq"] <= progress_seq[attempt]:
                            return
                    else:
                        job["h3_attempt"] = attempt
                        job["h3_evaluations"] = 0
                        job.pop("h3_plan", None)
                        job.pop("h3_peak_gib", None)
                        if job.get("progress") is not None:
                            job["progress"] = None
                            should_notify = True
                        denoise_state["start_s"] = None
                    progress_seq[attempt] = event["seq"]
                    if event["event"] == "plan":
                        job["h3_plan"] = event["signature"]
                        job["h3_evaluations"] = event.get("workload", {}).get("evaluations", 0)
                    if event["event"] == "stage_start" and event.get("stage") == "denoise.denoise":
                        denoise_state["start_s"] = event.get("elapsed_s")
                    progress = h3_progress(event, job.get("h3_evaluations"), denoise_state["start_s"])
                    if progress and progress != job.get("progress"):
                        job["progress"] = progress
                        should_notify = True
                    if event["event"] == "finish":
                        job["h3_peak_gib"] = event.get("gpu_peak")
                    if event["event"] in ("finish", "oom", "promotion_oom", "replan", "host_pressure"):
                        if job.get("progress") is not None:
                            job["progress"] = None
                            should_notify = True
                if should_notify and hasattr(studio, "notify_state_changed"):
                    studio.notify_state_changed()
                return
            should_notify = False
            immediate = False
            with studio._lock:
                if not job.get("h3_attempt"):
                    cur = job.get("progress")
                    if (
                        isinstance(cur, dict)
                        and cur.get("stage") == "image_denoise"
                        and not info.get("stage")
                        and not info.get("label")
                    ):
                        return
                    if info != cur:
                        prev_label = cur.get("label") if isinstance(cur, dict) else None
                        prev_stage = cur.get("stage") if isinstance(cur, dict) else None
                        job["progress"] = info
                        should_notify = True
                        immediate = (
                            info.get("label") != prev_label
                            or info.get("stage") != prev_stage
                            or info.get("pct") in (None, 0, 100)
                        )
            if should_notify and hasattr(studio, "notify_state_changed"):
                now_mono = time.monotonic()
                if immediate or (now_mono - last_tqdm_notify[0]) >= 0.15:
                    last_tqdm_notify[0] = now_mono
                    studio.notify_state_changed()

        has_ref_inputs = bool((remote.get("has_image") and refs_to_upload) or (remote.get("has_last_image") and last))
        exec_fn = studio.colab.execute_code
        sig_target = getattr(exec_fn, "side_effect", None)
        sig_fn = sig_target if callable(sig_target) else exec_fn
        try:
            exec_params = inspect.signature(sig_fn).parameters
            accepts_job_id = "job_id" in exec_params or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in exec_params.values()
            )
        except (TypeError, ValueError):
            accepts_job_id = False
        exec_kwargs: dict = {"cancel_check": canceled, "idle_timeout": 0.0, "progress_cb": on_progress}
        if accepts_job_id:
            exec_kwargs["job_id"] = job["id"]
        for ref_attempt in range(2):
            try:
                exec_fn(session, runner_code, **exec_kwargs)
                break
            except Exception as exc:
                if (
                    ref_attempt == 0
                    and has_ref_inputs
                    and not canceled()
                    and not studio._closing
                    and "REF_HASH_MISMATCH" in str(exc)
                ):
                    with studio._lock:
                        studio._remote_ref_cache.pop(runtime_key, None)
                    studio.log("远程参考图校验不一致，正在失效缓存并重新上传全部参考素材…")
                    set_stage(studio, job, "uploading")
                    uploaded_hashes = _upload_refs(force_all=True)
                    set_stage(studio, job, "generating")
                    continue
                raise
        if uploaded_hashes:
            with studio._lock:
                studio._remote_ref_cache.setdefault(runtime_key, set()).update(uploaded_hashes)
        if canceled():
            raise JobCanceled("任务已取消")
        t_infer_end = time.time()
        with studio._lock:
            job["infer_s"] = round(t_infer_end - t_infer_start, 1)

        set_stage(studio, job, "downloading")
        video = p["mode"] == "video"
        out = tmpdir / ("generated.mp4" if video else "generated.png")
        studio.log("正在从 Colab 拉回生成的" + ("视频（含音轨）…" if video else "图片…"))
        studio.colab.download_file(session, "content/" + out.name, out)
        if not out.exists() or out.stat().st_size < 1024:
            raise RuntimeError("拉回的文件无效或为空")
        if not video and not out.read_bytes()[:8].startswith(b"\x89PNG"):
            raise RuntimeError("拉回的文件不是有效的 PNG 图片")
        thumb = tmpdir / "thumb.jpg"
        try:
            studio.colab.download_file(session, "content/generated_thumb.jpg", thumb)
        except Exception:
            thumb = None  # older worker / thumbnail failed: gallery falls back to full media

        meta = {
            k: p.get(k)
            for k in (
                "prompt", "prompt_template", "negative", "idea", "engine", "model", "comfy", "workflow", "gpu",
                "width", "height", "steps", "cfg", "seed", "num_frames", "loras", "has_image", "has_last_image",
                "chain", "custom_transformer_repo", "custom_transformer_file", "auto_offload", "offload_mode",
                "h3_precision", "workflow_run_id", "workflow_step_id", "video_task", "video_reference_source",
            )
        }
        if video:
            meta["model"] = resolve_video_repo(p.get("model"))
        source = p.get("video_reference_source", "")
        if source.startswith("round:"):
            meta["chain_from"] = source.removeprefix("round:")
        elif p.get("chain") and remote.get("chain_from"):
            meta["chain_from"] = remote.get("chain_from")
        sources = [*p.get("reference_round_ids", []), p.get("last_frame_round_id"), meta.get("chain_from")]
        if any(sources):
            meta["source_rounds"] = list(dict.fromkeys(rid for rid in sources if rid))
        meta["ref_count"] = remote.get("ref_count", 1 if remote.get("has_image") else 0)
        meta.update(job_id=job["id"], gpu=session.accelerator, runtime_endpoint=session.endpoint,
                    **JobAttempt.restore(job).fields())
        meta["boot_s"] = job.get("boot_s")
        meta["infer_s"] = job.get("infer_s")
        if job.get("h3_attempt"):
            meta.update(
                h3_attempt=job["h3_attempt"],
                h3_plan=job.get("h3_plan"),
                h3_peak_gib=job.get("h3_peak_gib"),
                h3_precision=p.get("h3_precision", "bf16"),
            )
        meta["duration_s"] = round(time.time() - t0, 1)
        if edit:
            from PIL import Image

            with Image.open(out) as generated:
                result = edit.composite(generated)
            result.save(out)
            thumb = tmpdir / "thumb.jpg"
            image_thumbnail(result, thumb)
            source_id = p["edit_mask"]["source_id"]
            meta.update(
                width=result.width,
                height=result.height,
                edit_source_id=source_id,
                source_rounds=[source_id],
                media_operation="masked_edit",
                edit_mask=p["edit_mask"],
                sampling_width=remote["width"],
                sampling_height=remote["height"],
            )
        with studio._work:
            if canceled() or studio._closing:
                raise JobCanceled("任务已取消")
            job["committing"] = True
        try:
            # Save to Gallery strictly OUTSIDE studio._lock (ffprobe + multi-MB staging/fsync).
            rid = studio.store.save(out, "video" if video else "image", meta, thumb)
        except Exception:
            with studio._work:
                job["committing"] = False
            raise
        with studio._work:
            job.update(round_id=rid, status="done")
            studio._save_state_locked()
        if job.get("h3_attempt"):
            record_memory(
                studio,
                job,
                dict(
                    v=2,
                    attempt=job["h3_attempt"],
                    seq=-1,
                    event="host_terminal",
                    status="ok",
                    round_id=rid,
                    duration_s=meta["duration_s"],
                    boot_s=meta["boot_s"],
                    infer_s=meta["infer_s"],
                    queue_wait_s=max(0, job["started_at"] - job.get("created_at", job["started_at"])),
                ),
            )
        set_stage(studio, job, "done")
        studio.colab.invalidate_status()
        hold = (
            "已设为保持持有，不会自动释放。"
            if studio.idle_seconds <= 0
            else f"空闲 {studio.idle_seconds // 60} 分钟后自动释放算力。"
        )
        studio.log(
            f"第 {int(rid)} 号作品已保存（{out.stat().st_size // 1024} KB，用时 {meta['duration_s']:.0f}s）。"
            f"模型常驻 Kernel，{hold}"
        )
    except Exception as exc:
        was_canceled = canceled() or isinstance(exc, JobCanceled)
        if studio._closing:
            exc = RuntimeError("服务重启，任务已中断")
            job["interrupted_restart"] = True
            was_canceled = False
        if p.get("mode") == "video":
            record_memory(
                studio,
                job,
                {
                    "v": 2,
                    "attempt": job.get("h3_attempt", "host"),
                    "seq": -1,
                    "event": "host_terminal",
                    "status": "canceled" if was_canceled else "error",
                    "kernel_restart": "kernel restarting" in str(exc).lower(),
                },
            )
        safe_err = redact_secrets(str(exc))
        with studio._lock:
            job["status"] = "canceled" if was_canceled else "error"
            job["error"] = safe_err[:800]
        studio.log(f"任务 {job['id']} " + ("已取消：" if was_canceled else "失败：") + safe_err)
        if not was_canceled:
            tb_lines = [line for line in traceback.format_exc().splitlines() if line.strip()]
            for line in tb_lines[-6:]:
                studio.log(redact_secrets(line))
        studio.colab.invalidate_status()
    finally:
        with studio._lock:
            job["finished_at"] = int(time.time())
            job["retryable"] = (
                job["status"] == "error"
                and not p.get("workflow_run_id")
                and not p.get("operation_id")
                and (not p.get("chain") or p.get("chain_resolved", False))
            )
            job.pop("first_ref", None)
            job.pop("ref_blobs", None)
            job.pop("last_ref", None)
            retryable = job["retryable"]
        if not retryable:
            queue_state.cleanup_job_refs_best_effort(studio, [job["id"]])
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
