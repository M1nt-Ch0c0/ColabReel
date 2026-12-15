"""Queue persistence, recovery, enqueue commit protocol, cancellation, and snapshots."""
from __future__ import annotations

import copy
import errno
import json
import os
import random
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..errors import StateConflict
from . import preferences, references
from .catalog import COMFY_PRESETS_MAX, LIMITS, QUEUE_MAX, RECENT_MODELS_MAX, STUDIO_PRESETS_MAX
from .masked_edit import source_image
from .parameters import (
    clamp,
    expand_prompt_wildcards,
    normalize_grab,
    normalize_loras,
    validate_image_model,
)
from .references import atomic_write_bytes, atomic_write_json, stage_bytes, stage_file
from .video_reference import probe_reference_video


def can_retry(job: dict) -> bool:
    return job.get("status") == "error" and bool(job.get("retryable")) and not job.get("retried_as")


def held_only(payload: dict) -> bool:
    return bool(payload.get("held_only") or payload.get("workflow_run_id") or payload.get("runtime_endpoint"))


def opt_str_id(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def ref_snapshot_path(studio, job_id: str, slot: str) -> Path:
    return studio.queue_refs_dir / f"{job_id}_{slot}.bin"


def _publish_staged_file(staged: Path, dest: Path, *, move: bool) -> None:
    """Place a pre-staged file at ``dest`` via instant rename or hardlink without blocking writes."""
    if move:
        os.replace(staged, dest)
        return
    tmp_link = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:12]}.lnk"
    try:
        os.link(staged, tmp_link)
        os.replace(tmp_link, dest)
        return
    except OSError:
        tmp_link.unlink(missing_ok=True)
    atomic_write_bytes(dest, staged.read_bytes())


def write_job_refs(studio, job: dict, video_path: Path | None = None) -> None:
    studio.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    if video_path:
        snapshot = ref_snapshot_path(studio, job["id"], "video")
        try:
            os.link(video_path, snapshot)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                raise
            staged_vid = stage_file(video_path, studio.queue_refs_dir, prefix=f".{job['id']}_video.")
            try:
                os.replace(staged_vid, snapshot)
            finally:
                staged_vid.unlink(missing_ok=True)
    refs = job.get("ref_blobs") or ([job["first_ref"]] if job.get("first_ref") else [])
    if refs:
        atomic_write_bytes(ref_snapshot_path(studio, job["id"], "first"), refs[0])
        for idx, blob in enumerate(refs[1:], start=1):
            atomic_write_bytes(ref_snapshot_path(studio, job["id"], f"ref_{idx}"), blob)
    last_blob = job.get("last_ref")
    if last_blob:
        atomic_write_bytes(ref_snapshot_path(studio, job["id"], "last"), last_blob)


def cleanup_job_refs(studio, job_id: str) -> None:
    for slot in ("first", "last", "video"):
        ref_snapshot_path(studio, job_id, slot).unlink(missing_ok=True)
    if studio.queue_refs_dir.exists():
        for p in studio.queue_refs_dir.glob(f"{job_id}_ref_*.bin"):
            p.unlink(missing_ok=True)


def serialize_job(job: dict) -> dict:
    refs = job.get("ref_blobs") or ([job["first_ref"]] if job.get("first_ref") else [])
    out = {
        "id": job["id"],
        "payload": job["payload"],
        "runtime_endpoint": job.get("runtime_endpoint", ""),
        "runtime_gpu": job.get("runtime_gpu", ""),
        "status": job["status"],
        "stage": job.get("stage"),
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "round_id": job.get("round_id"),
        "error": job.get("error", ""),
        "has_first_blob": bool(refs),
        "ref_blob_count": len(refs),
        "has_last_blob": bool(job.get("last_ref")),
        "retryable": bool(job.get("retryable")),
        "retried_as": job.get("retried_as"),
    }
    if job.get("interrupted_restart"):
        out["interrupted_restart"] = True
    return out


def _job_callback_snapshot(job: dict) -> dict:
    snap = dict(job)
    if isinstance(job.get("payload"), dict):
        snap["payload"] = dict(job["payload"])
    return snap


def remember_job_locked(studio, job: dict) -> tuple[str | None, tuple[Callable[[dict], None] | None, dict]]:
    """Record ``job`` into history under ``studio._lock`` WITHOUT invoking callbacks or disk cleanup."""
    evicted_id: str | None = None
    if len(studio._history) == studio._history.maxlen:
        evicted_id = studio._history[-1]["id"]
    studio._history.appendleft(job)
    return evicted_id, (studio.on_job_finished, _job_callback_snapshot(job))


def _invoke_job_callbacks(studio, items: list[tuple[Callable[[dict], None], dict]]) -> None:
    for callback, snapshot in items:
        try:
            callback(snapshot)
        except Exception as exc:
            studio.log(f"任务结束回调失败：{exc}")


def dispatch_job_finished(studio, notifications: list[tuple[Callable[[dict], None] | None, dict]]) -> None:
    """Invoke ``on_job_finished`` callbacks strictly outside Studio locks."""
    active = [(cb, snap) for cb, snap in notifications if cb is not None]
    if not active:
        return
    work_cond = getattr(studio, "_work", None)
    is_owned = getattr(work_cond, "_is_owned", None)
    if callable(is_owned) and is_owned():
        # Reentrant outer caller (e.g. allocation.begin_release_all_locked) still holds studio._work.
        # Defer to a tracked thread that waits for lock release before firing callbacks unlocked.
        def _deferred() -> None:
            try:
                with studio._lock:
                    pass
                _invoke_job_callbacks(studio, active)
            finally:
                with studio._work:
                    studio._callback_threads.discard(threading.current_thread())
                    studio._work.notify_all()

        t = threading.Thread(target=_deferred, daemon=True, name="studio-job-callback")
        studio._callback_threads.add(t)
        try:
            t.start()
        except Exception as exc:
            studio._callback_threads.discard(t)
            studio.log(f"调度任务结束回调线程失败：{exc}")
        return
    _invoke_job_callbacks(studio, active)


def remember_job(studio, job: dict) -> None:
    with studio._lock:
        evicted_id, pending = remember_job_locked(studio, job)
    if evicted_id:
        cleanup_job_refs(studio, evicted_id)
    dispatch_job_finished(studio, [pending])


def _quarantine_corrupt_queue_file(studio) -> Path | None:
    """Preserve a backup copy of a corrupt queue.json without mutating or deleting the original."""
    existing = getattr(studio, "_queue_quarantine_path", None)
    if existing is not None and existing.exists():
        return existing
    src = studio.queue_state_path
    if not src.exists():
        return None
    stamp = int(time.time())
    dest = src.with_name(f"{src.name}.corrupt.{stamp}")
    if dest.exists():
        dest = src.with_name(f"{src.name}.corrupt.{stamp}.{uuid.uuid4().hex[:6]}")
    try:
        shutil.copyfile(src, dest)
    except OSError:
        return None
    studio._queue_quarantine_path = dest
    return dest


def save_state_locked(studio, *, strict: bool = False) -> None:
    if getattr(studio, "_queue_state_corrupt", False):
        if not strict:
            return
        _quarantine_corrupt_queue_file(studio)
    try:
        studio.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
        running = [serialize_job(j) for j in studio._running.values()]
        data = {
            "version": 2,
            "idle_minutes": 0 if studio.idle_seconds <= 0 else int(
                clamp(studio.idle_seconds // 60, LIMITS["idle_minutes_min"], LIMITS["idle_minutes_max"])
            ),
            "job_seq": studio._job_seq,
            "recent_models": list(studio._recent_models),
            "recent_loras": studio._recent_loras,
            "comfy_presets": list(studio._comfy_presets),
            "studio_presets": list(studio._studio_presets),
            "current": running[0] if running else None,
            "running": running,
            "queue": [serialize_job(j) for j in studio._queue],
            "history": [serialize_job(j) for j in studio._history],
            "grab_plan": studio._grab_plan,
        }
        atomic_write_json(studio.queue_state_path, data, ensure_ascii=False, indent=2)
        studio._queue_state_corrupt = False
    except Exception as exc:
        if strict:
            raise
        studio.log(f"保存队列状态失败：{exc}")


def job_public(job: dict | None) -> dict | None:
    if not job:
        return None
    p = job["payload"]
    out = {
        "id": job["id"],
        "status": job["status"],
        "mode": p["mode"],
        "engine": p.get("engine", "diffusers"),
        "model": p.get("model") or "MiniMaxAI/MiniMax-H3",
        "comfy": p.get("comfy"),
        "workflow": p.get("workflow"),
        "gpu": job.get("runtime_gpu") or p["gpu"],
        "runtime_endpoint": job.get("runtime_endpoint") or p.get("runtime_endpoint") or "",
        "held_only": held_only(p),
        "width": p["width"],
        "height": p["height"],
        "steps": p["steps"],
        "seed": p["seed"],
        "prompt": p["prompt"][:160],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "stage": job.get("stage"),
        "progress": job.get("progress"),
        "round_id": job.get("round_id"),
        "boot_s": job.get("boot_s"),
        "infer_s": job.get("infer_s"),
        "error": job.get("error", ""),
        "retryable": can_retry(job),
        "retried_as": job.get("retried_as"),
        "workflow_run_id": opt_str_id(
            job.get("workflow_run_id") if job.get("workflow_run_id") is not None else p.get("workflow_run_id")
        ),
        "workflow_step_id": opt_str_id(
            job.get("workflow_step_id") if job.get("workflow_step_id") is not None else p.get("workflow_step_id")
        ),
    }
    if job.get("interrupted_restart"):
        out["interrupted_restart"] = True
    return out


def recover(studio) -> dict:
    """Restore persisted idle_minutes, job history, and queued jobs on startup."""
    recovered_queued = 0
    interrupted_id = None
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]] = []
    evicted_ids: list[str] = []
    with studio._lock:
        if not studio.queue_state_path.exists():
            studio._queue_state_corrupt = False
            return {"queued": 0, "interrupted": None}
        try:
            data = json.loads(studio.queue_state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                studio._queue_state_corrupt = True
                quarantined = _quarantine_corrupt_queue_file(studio)
                suffix = f"（已备份至 {quarantined.name}，自动保存已暂停）" if quarantined else "（自动保存已暂停）"
                studio.log(f"历史队列状态格式异常，已隔离保护{suffix}")
                return {"queued": 0, "interrupted": None}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            studio._queue_state_corrupt = True
            quarantined = _quarantine_corrupt_queue_file(studio)
            suffix = f"（已备份至 {quarantined.name}，自动保存已暂停）" if quarantined else "（自动保存已暂停）"
            studio.log(f"读取历史队列状态失败，已隔离保护{suffix}：{exc}")
            return {"queued": 0, "interrupted": None}
        studio._queue_state_corrupt = False
        studio._queue_quarantine_path = None

        saved_idle = data.get("idle_minutes")
        if saved_idle == 0:
            studio.idle_seconds = 0
        elif isinstance(saved_idle, int) and not isinstance(saved_idle, bool):
            studio.idle_seconds = int(clamp(saved_idle, LIMITS["idle_minutes_min"], LIMITS["idle_minutes_max"])) * 60
        saved_seq = data.get("job_seq")
        if isinstance(saved_seq, int) and saved_seq > studio._job_seq:
            studio._job_seq = saved_seq

        saved_loras = data.get("recent_loras")
        if isinstance(saved_loras, list):
            restored = []
            for row in saved_loras[:RECENT_MODELS_MAX]:
                try:
                    restored.extend(normalize_loras([row]))
                except ValueError:
                    continue
            preferences.remember_loras_locked(studio, restored)

        saved_recent = data.get("recent_models")
        if isinstance(saved_recent, list):
            cleaned: list[str] = []
            for item in saved_recent:
                try:
                    m = validate_image_model(item)
                    if m not in cleaned:
                        cleaned.append(m)
                except ValueError:
                    continue
            studio._recent_models = cleaned[:RECENT_MODELS_MAX]

        saved_cp = data.get("comfy_presets")
        if isinstance(saved_cp, list):
            cleaned_cp: list[dict] = []
            for item in saved_cp:
                if isinstance(item, dict) and item.get("id") and item.get("name") and item.get("diffusion"):
                    cleaned_cp.append(dict(item))
            studio._comfy_presets = cleaned_cp[:COMFY_PRESETS_MAX]

        saved_sp = data.get("studio_presets")
        if isinstance(saved_sp, list):
            cleaned_sp: list[dict] = []
            for item in saved_sp:
                if isinstance(item, dict) and item.get("id") and item.get("name"):
                    cleaned_sp.append(dict(item))
            studio._studio_presets = cleaned_sp[:STUDIO_PRESETS_MAX]

        # Restore history oldest-to-newest so appendleft ends with newest first
        studio._history.clear()
        for item in reversed((data.get("history") or [])[: studio._history.maxlen]):
            if isinstance(item, dict) and isinstance(item.get("payload"), dict) and item.get("id"):
                item.setdefault("progress", None)
                studio._history.appendleft(item)

        # Mark any previously running job as interrupted with structured interrupted_restart=True
        running = data.get("running")
        if not isinstance(running, list):
            running = [data.get("current")]
        for prev_cur in running:
            if not (isinstance(prev_cur, dict) and isinstance(prev_cur.get("payload"), dict) and prev_cur.get("id")):
                continue
            prev_cur["status"] = "error"
            prev_cur["error"] = "服务重启，任务已中断"
            prev_cur["interrupted_restart"] = True
            prev_cur["finished_at"] = int(time.time())
            prev_cur["progress"] = None
            payload = prev_cur["payload"]
            if payload.get("mode") == "video":
                attempts = studio.memory_attempts(str(prev_cur["id"])) or []
                if attempts and attempts[-1]["status"] == "running":
                    studio._record_memory(
                        prev_cur,
                        dict(
                            v=2,
                            attempt=attempts[-1]["attempt"],
                            seq=-1,
                            event="host_terminal",
                            status="interrupted",
                            kernel_restart=None,
                        ),
                    )
            prev_cur["retryable"] = (
                not payload.get("workflow_run_id")
                and not payload.get("operation_id")
                and (not payload.get("chain") or payload.get("chain_resolved", False))
            )
            evicted, cb_item = remember_job_locked(studio, prev_cur)
            if evicted:
                evicted_ids.append(evicted)
            pending_callbacks.append(cb_item)
            interrupted_id = interrupted_id or prev_cur["id"]
            studio.log(f"上次服务重启中断了任务 {prev_cur['id']}，已记入历史")

        # Restore queued jobs and their reference snapshots
        studio._queue.clear()
        active_ids: set[str] = set()
        for item in (data.get("queue") or [])[:QUEUE_MAX]:
            if not (isinstance(item, dict) and isinstance(item.get("payload"), dict) and item.get("id")):
                continue
            jid = str(item["id"])
            job: dict[str, Any] = {
                "id": jid,
                "payload": item["payload"],
                "workflow_run_id": opt_str_id(
                    item.get("workflow_run_id")
                    if item.get("workflow_run_id") is not None
                    else item["payload"].get("workflow_run_id")
                ),
                "workflow_step_id": opt_str_id(
                    item.get("workflow_step_id")
                    if item.get("workflow_step_id") is not None
                    else item["payload"].get("workflow_step_id")
                ),
                "status": "queued",
                "stage": "waiting_for_gpu" if item["payload"].get("wait_for_gpu") else "queued",
                "created_at": int(item.get("created_at") or time.time()),
                "progress": None,
                "first_ref": None,
                "ref_blobs": [],
                "last_ref": None,
            }
            missing_ref = False
            missing_video = bool(job["payload"].get("video_task")) and not ref_snapshot_path(studio, jid, "video").is_file()
            ref_blob_count = int(item.get("ref_blob_count") or (1 if item.get("has_first_blob") else 0))
            if item.get("has_first_blob") or ref_blob_count > 0:
                fp = ref_snapshot_path(studio, jid, "first")
                if fp.exists():
                    first_bytes = fp.read_bytes()
                    job["first_ref"] = first_bytes
                    blobs = [first_bytes]
                    for ridx in range(1, ref_blob_count):
                        ep = ref_snapshot_path(studio, jid, f"ref_{ridx}")
                        if ep.exists():
                            blobs.append(ep.read_bytes())
                        else:
                            missing_ref = True
                    job["ref_blobs"] = blobs
                else:
                    missing_ref = True
            if item.get("has_last_blob"):
                lp = ref_snapshot_path(studio, jid, "last")
                if lp.exists():
                    job["last_ref"] = lp.read_bytes()
                else:
                    missing_ref = True
            if job["payload"].get("edit_mask") and not job["ref_blobs"]:
                missing_ref = True
            if missing_ref or missing_video:
                job["status"] = "error"
                job["error"] = "服务重启后参考视频快照丢失" if missing_video else "服务重启后参考图快照丢失"
                job["finished_at"] = int(time.time())
                cleanup_job_refs(studio, jid)
                evicted, cb_item = remember_job_locked(studio, job)
                if evicted:
                    evicted_ids.append(evicted)
                pending_callbacks.append(cb_item)
                continue
            job["recovered"] = True
            studio._queue.append(job)
            active_ids.add(jid)
            recovered_queued += 1

        if isinstance(data.get("grab_plan"), dict) and any(j["payload"].get("wait_for_gpu") for j in studio._queue):
            try:
                studio._grab_plan = normalize_grab(data["grab_plan"])
            except ValueError as exc:
                studio.log(f"未恢复抢卡计划：{exc}")

        # Prune orphan ref blobs
        active_ids.update(h["id"] for h in studio._history if can_retry(h))
        if studio.queue_refs_dir.exists():
            for p in studio.queue_refs_dir.iterdir():
                if not p.is_file():
                    continue
                jid = p.name.split("_", 1)[0]
                if jid not in active_ids:
                    p.unlink(missing_ok=True)

        save_state_locked(studio)

    for evicted in evicted_ids:
        cleanup_job_refs(studio, evicted)
    dispatch_job_finished(studio, pending_callbacks)

    if studio.idle_seconds <= 0:
        studio.cancel_idle()
    elif studio.active_gpu and not recovered_queued:
        studio.arm_idle()
    if recovered_queued:
        if studio.colab.has_credentials():
            studio.log(f"已从磁盘恢复 {recovered_queued} 个排队任务，自动继续执行")
            studio.resume_queue()
        else:
            studio.log(f"已从磁盘恢复 {recovered_queued} 个排队任务，完成 Colab 授权后自动继续执行")
    return {"queued": recovered_queued, "interrupted": interrupted_id}


def enqueue(studio, payload: dict, *, grab: dict | None = None, wait_for_gpu: bool = False) -> list[dict]:
    if (grab is not None or wait_for_gpu) and (payload.get("runtime_endpoint") or payload.get("workflow_run_id")):
        raise ValueError("指定算力或工作流任务不能同时发起抢卡")
    last_ref = None
    ref_blobs: list[bytes] = []
    if payload["has_image"] and not payload.get("chain"):
        mask = payload.get("edit_mask")
        if mask:
            refs = [source_image(studio.store, mask["source_id"])]
        elif ids := payload.get("reference_round_ids"):
            refs = [source_image(studio.store, rid) for rid in ids]
        else:
            refs = studio.ref_blobs()
        if not refs:
            if payload.get("video_task") == "motion":
                raise ValueError("白模动作参考需要一张人设图，请先上传或从作品库选择")
            raise ValueError("当前没有参考图 / 首帧，请先上传或从作品中选择")
        if payload["mode"] == "video" and payload.get("workflow") == "fl2va":
            refs = refs[:1]
        ref_blobs = refs
        payload["ref_count"] = len(refs)
    elif payload.get("edit_mask"):
        # Defensive guard: masked edits always require a source image blob before allocation.
        mask = payload["edit_mask"]
        ref_blobs = [source_image(studio.store, mask["source_id"])]
        payload["has_image"] = True
        payload["ref_count"] = 1
    if payload.get("has_last_image"):
        if rid := payload.get("last_frame_round_id"):
            last_ref = source_image(studio.store, rid)
        else:
            # TOCTOU-safe locked read of last_frame.bin (never fails with raw FileNotFoundError 500).
            last_ref = references.read_last_ref_bytes(studio)
        if last_ref is None:
            raise ValueError("已选择的尾帧不存在，请重新设置尾帧")
    return studio._enqueue_internal(
        payload, ref_blobs=ref_blobs, last_ref=last_ref, grab=grab, wait_for_gpu=wait_for_gpu
    )


def enqueue_with_refs(
    studio,
    payload: dict,
    ref_blobs: list[bytes] | None = None,
    last_ref: bytes | None = None,
) -> list[dict]:
    """Enqueue a normalized job with explicit image blobs without touching Tab 1/2 user refs."""
    p = dict(payload)
    blobs = [b for b in (ref_blobs or []) if b][: LIMITS["refs_max"]]
    if p.get("edit_mask") and not blobs:
        raise ValueError("局部改图缺少原图素材，请重新选择图片")
    if p["mode"] == "video" and p.get("workflow") == "fl2va":
        blobs = blobs[:1]
    if blobs:
        p["has_image"] = True
        p["ref_count"] = len(blobs)
    else:
        p["has_image"] = False
        p["ref_count"] = 0
    if p.get("has_last_image") and last_ref:
        p["has_last_image"] = True
    else:
        p["has_last_image"] = False
        last_ref = None
    return studio._enqueue_internal(p, ref_blobs=blobs, last_ref=last_ref)


def enqueue_internal(
    studio,
    payload: dict,
    *,
    ref_blobs: list[bytes],
    last_ref: bytes | None,
    video_snapshot: Path | None = None,
    retrying: dict | None = None,
    frozen_jobs: list[tuple[str, dict]] | None = None,
    lora_checks=None,
    grab: dict | None = None,
    wait_for_gpu: bool = False,
) -> list[dict]:
    """Three-phase enqueue: prepare (unlocked) -> commit (durable queue.json) -> notify."""
    # Phase 1: Prepare & validate inputs outside state locks.
    originals = [p for _, p in frozen_jobs] if frozen_jobs is not None else [payload]
    checked = []
    recent = []
    for original in originals:
        prepared = dict(original)
        if original.get("loras"):
            mounted = studio.resolve_loras(original, lora_checks)
            prepared["loras"] = mounted
            # Keep the selected file and user's branch in history. Execution uses the inspected commit.
            for row, resolved in zip(normalize_loras(original["loras"]), mounted, strict=True):
                recent.append(dict(row, weight_name=resolved["weight_name"]))
        checked.append(prepared)
    payload = checked[0]
    if frozen_jobs is not None:
        frozen_jobs = [(jid, p) for (jid, _), p in zip(frozen_jobs, checked, strict=True)]
    count = len(frozen_jobs) if frozen_jobs is not None else payload.pop("count", 1)
    base_seed = payload["seed"]
    if base_seed is None or base_seed < 0:
        base_seed = random.randint(0, 2**31 - 2)
    first_ref = ref_blobs[0] if ref_blobs else None
    if any(p.get("edit_mask") for p in checked) and not first_ref:
        raise ValueError("局部改图缺少原图素材，请重新选择图片")
    if not first_ref and payload.get("video_task") == "motion":
        raise ValueError("白模动作参考需要一张人设图")
    if (
        len(ref_blobs) > 1
        and payload.get("engine") == "comfyui"
        and payload["comfy"]["template"] != "qwen-image-2.1"
    ):
        raise ValueError("这个 ComfyUI 模板只接收一张改图底图，多图参考可选择 Qwen-Image 2.1")

    # Resolve & probe video round reference outside studio._lock (no ffprobe under lock!).
    probed_video_path = video_snapshot
    if not probed_video_path and (video_round := payload.get("video_round_id")):
        found = studio.store.media_path(video_round)
        if not found or found[0] != "video":
            raise ValueError(f"视频作品 #{video_round} 不存在或已移除")
        probed_video_path = found[1]
        if probed_video_path.stat().st_size > LIMITS["video_upload_max_mb"] * 1048576:
            raise ValueError("参考视频超过上传上限，请先裁段")
        probe_reference_video(probed_video_path)
        payload["video_reference_source"] = f"round:{video_round}"

    # Stage reference snapshots on disk OUTSIDE studio._lock (no write/fsync/copyfile under lock).
    staged_refs: list[tuple[str, Path | None]] = []
    staged_last: Path | None = None
    staged_video: Path | None = None
    pre_resolved_video_id = payload.get("video_reference_id") if not probed_video_path else None
    pre_resolved_video_path: Path | None = None
    if pre_resolved_video_id:
        pre_resolved_video_path = studio.video_ref_file(pre_resolved_video_id)
        if not pre_resolved_video_path or not pre_resolved_video_path.is_file():
            raise StateConflict("参考视频已移除或更换，请重新选择")
    try:
        if ref_blobs or last_ref or probed_video_path or pre_resolved_video_path:
            studio.queue_refs_dir.mkdir(parents=True, exist_ok=True)
        if ref_blobs:
            staged_refs.append(("first", stage_bytes(studio.queue_refs_dir, ref_blobs[0], prefix=".qref-first-")))
            for idx, blob in enumerate(ref_blobs[1:], start=1):
                staged_refs.append((f"ref_{idx}", stage_bytes(studio.queue_refs_dir, blob, prefix=f".qref-{idx}-")))
        if last_ref:
            staged_last = stage_bytes(studio.queue_refs_dir, last_ref, prefix=".qref-last-")
        stage_src_video = probed_video_path or pre_resolved_video_path
        if stage_src_video is not None:
            # Prefer zero-copy hardlink when same filesystem; fall back to unlocked stage_file otherwise.
            try:
                probe_link = studio.queue_refs_dir / f".qref-vprobe-{uuid.uuid4().hex[:12]}.tmp"
                os.link(stage_src_video, probe_link)
                staged_video = probe_link
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                    raise
                staged_video = stage_file(stage_src_video, studio.queue_refs_dir, prefix=".qref-video-")

        # Phase 2: Commit under studio._lock (instant os.replace/os.link staging + strict durable queue.json write).
        pending: list[dict[str, Any]] = []
        with studio._lock:
            if studio._releasing_all or studio._closing:
                raise StateConflict("算力正在释放或服务正在关闭，请稍后再提交")
            wait_for_gpu = (
                wait_for_gpu
                or grab is not None
                or (studio._grabbing and (frozen_jobs is not None or held_only(payload)))
            )
            if studio._grabbing and not wait_for_gpu:
                raise StateConflict("正在抢卡，请等算力就绪后再提交任务")
            if len(studio._queue) + count > QUEUE_MAX:
                raise StateConflict(f"队列已满（最多 {QUEUE_MAX} 个任务），请稍后再提交")
            if retrying is not None:
                if retrying not in studio._history or retrying.get("retried_as"):
                    raise StateConflict("这条历史记录状态已变化，无法重试")
            if pre_resolved_video_id:
                current_vid = studio.video_ref_file(pre_resolved_video_id)
                if current_vid != pre_resolved_video_path or not current_vid or not current_vid.is_file():
                    raise StateConflict("参考视频已移除或更换，请重新选择")
                payload["video_reference_source"] = references.refs_meta(studio)["video"]["source"]
            previous_seq = studio._job_seq
            for i in range(count):
                if frozen_jobs is None:
                    studio._job_seq += 1
                    # Monotonic sequence prefix + 48-bit cryptographic suffix (no underscores, matches j[a-z0-9]+).
                    jid = f"j{studio._job_seq:04d}{secrets.token_hex(6)}"
                    p = dict(payload, seed=(base_seed + i) % (2**31 - 1))
                else:
                    jid, original = frozen_jobs[i]
                    p = dict(original)
                if p.get("runtime_endpoint") in studio._releasing:
                    studio._job_seq = previous_seq
                    raise StateConflict("指定的算力正在释放，请重新选择")
                if wait_for_gpu and not (p.get("runtime_endpoint") or p.get("workflow_run_id")):
                    p.update(held_only=True, wait_for_gpu=True)
                orig_prompt = str(p.get("prompt") or "")
                expanded_prompt = orig_prompt if retrying else expand_prompt_wildcards(orig_prompt, p["seed"])
                if expanded_prompt != orig_prompt:
                    p["prompt_template"] = orig_prompt
                    p["prompt"] = expanded_prompt[: LIMITS["prompt_max"]]
                wf_run_id = opt_str_id(p.get("workflow_run_id"))
                wf_step_id = opt_str_id(p.get("workflow_step_id"))
                if wf_run_id is not None:
                    p["workflow_run_id"] = wf_run_id
                else:
                    p.pop("workflow_run_id", None)
                if wf_step_id is not None:
                    p["workflow_step_id"] = wf_step_id
                else:
                    p.pop("workflow_step_id", None)
                job = {
                    "id": jid,
                    "payload": p,
                    "workflow_run_id": wf_run_id,
                    "workflow_step_id": wf_step_id,
                    "first_ref": first_ref,
                    "ref_blobs": list(ref_blobs),
                    "last_ref": last_ref,
                    "status": "queued",
                    "stage": "waiting_for_gpu" if p.get("wait_for_gpu") else "queued",
                    "created_at": int(time.time()),
                    "progress": None,
                }
                pending.append(job)
            try:
                last_index = len(pending) - 1
                for idx_job, job in enumerate(pending):
                    move = idx_job == last_index
                    if staged_video is not None:
                        _publish_staged_file(staged_video, ref_snapshot_path(studio, job["id"], "video"), move=move)
                        if move:
                            staged_video = None
                    for slot_idx, (slot, spath) in enumerate(list(staged_refs)):
                        if spath is not None:
                            _publish_staged_file(spath, ref_snapshot_path(studio, job["id"], slot), move=move)
                            if move:
                                staged_refs[slot_idx] = (slot, None)
                    if staged_last is not None:
                        _publish_staged_file(staged_last, ref_snapshot_path(studio, job["id"], "last"), move=move)
                        if move:
                            staged_last = None
                if last_index >= 0:
                    staged_refs.clear()
            except Exception:
                studio._job_seq = previous_seq
                for job in pending:
                    cleanup_job_refs(studio, job["id"])
                raise
            studio._queue.extend(pending)
            previous_plan = studio._grab_plan
            waiting = any(j["payload"].get("wait_for_gpu") for j in pending)
            if waiting and grab is not None and not studio._grabbing and studio._grab_plan is None:
                studio._grab_plan = grab
            previous_loras = studio._recent_loras
            previous_models = studio._recent_models
            if recent:
                preferences.remember_loras_locked(studio, recent)
            if (
                payload.get("mode") == "image"
                and payload.get("engine", "diffusers") == "diffusers"
                and payload.get("model")
            ):
                m = str(payload["model"])
                studio._recent_models = [m, *(x for x in studio._recent_models if x != m)][:RECENT_MODELS_MAX]
            if retrying is not None:
                retrying["retried_as"] = pending[0]["id"]
            try:
                studio._save_state_locked(strict=True)
            except Exception:
                studio._job_seq = previous_seq
                studio._recent_loras = previous_loras
                studio._recent_models = previous_models
                studio._grab_plan = previous_plan
                if retrying is not None:
                    retrying.pop("retried_as", None)
                for job in pending:
                    studio._queue.pop()
                    cleanup_job_refs(studio, job["id"])
                raise
            created = [job_public(job) for job in pending]
    finally:
        for _, spath in staged_refs:
            if spath is not None:
                spath.unlink(missing_ok=True)
        if staged_last is not None:
            staged_last.unlink(missing_ok=True)
        if staged_video is not None:
            staged_video.unlink(missing_ok=True)

    # Phase 3: Post-commit notification (durable queue.json is already published — never roll back on notify error).
    try:
        with studio._lock:
            studio._start_runner_locked()
    except Exception as exc:
        studio.log(f"启动队列执行线程失败（任务已持久化）：{exc}")

    if held_only(payload):
        target = payload.get("runtime_endpoint") or "空闲的已持有 GPU"
    else:
        target = "/".join(payload.get("gpu_pool") or [payload["gpu"]])
    studio.log(
        f"已加入队列：{'视频 (MiniMax-H3)' if payload['mode'] == 'video' else '生图 ' + payload.get('model', '')}"
        f" × {count}，算力={target}，{payload['width']}x{payload['height']}，steps={payload['steps']}"
    )
    return created


def retry_job(studio, job_id: str) -> str:
    # Phase 1: Snapshot retry target & file paths under short studio._lock (no disk/HTTP/ffprobe I/O).
    # Concurrent retries of the same job_id wait unlocked on a per-job Event for idempotent convergence.
    while True:
        with studio._lock:
            job = next((j for j in studio._history if j["id"] == job_id), None)
            if not job:
                raise ValueError("找不到这次失败的任务")
            if job.get("retried_as"):
                return job["retried_as"]
            inflight = studio._retry_inflight.get(job_id)
            if inflight is None:
                if not can_retry(job):
                    raise StateConflict("这条历史记录没有可重试的素材快照")
                done_event = threading.Event()
                studio._retry_inflight[job_id] = done_event
                snapshot_payload = copy.deepcopy(job["payload"])
                p = dict(snapshot_payload, retry_of=job_id, count=1)
                slots = ["first", *(f"ref_{i}" for i in range(1, p.get("ref_count", 1)))] if p.get("has_image") else []
                ref_paths = [ref_snapshot_path(studio, job_id, slot) for slot in slots]
                last_path = ref_snapshot_path(studio, job_id, "last") if p.get("has_last_image") else None
                clip_path = ref_snapshot_path(studio, job_id, "video") if p.get("video_task") else None
                break
        inflight.wait()

    # Phase 2: Read snapshot blobs, resolve LoRAs, and commit replacement job strictly OUTSIDE studio._lock.
    try:
        checks = studio.prefetch_lora_checks([snapshot_payload])
        try:
            refs = [path.read_bytes() for path in ref_paths]
            last = last_path.read_bytes() if last_path is not None else None
            if clip_path is not None and not clip_path.is_file():
                raise FileNotFoundError(clip_path)
        except FileNotFoundError as exc:
            raise StateConflict("这次任务的素材快照已丢失，请重新选择素材") from exc
        created = studio._enqueue_internal(
            p, ref_blobs=refs, last_ref=last, video_snapshot=clip_path, retrying=job, lora_checks=checks
        )
        # Phase 3: Delete old retry snapshots ONLY AFTER replacement queue entry & retried_as are durably saved.
        try:
            cleanup_job_refs(studio, job_id)
        except OSError as exc:
            studio.log(f"清理已重试任务 {job_id} 的旧素材快照失败：{exc}")
        return created[0]["id"]
    finally:
        with studio._lock:
            ev = studio._retry_inflight.pop(job_id, None)
        if ev is not None:
            ev.set()


def delete_failed_job(studio, job_id: str) -> bool:
    with studio._lock:
        if job_id in studio._retry_inflight:
            raise StateConflict("该任务正在重试提交中，请稍候")
        for index, job in enumerate(studio._history):
            if job["id"] != job_id:
                continue
            if not can_retry(job):
                raise StateConflict("只能删除仍可重试的失败任务")
            del studio._history[index]
            try:
                studio._save_state_locked(strict=True)
            except Exception:
                studio._history.insert(index, job)
                raise
            try:
                cleanup_job_refs(studio, job_id)
            except OSError as exc:
                # Recovery prunes leftover snapshots once the history change is durable.
                studio.log(f"清理已删除任务 {job_id} 的素材快照失败：{exc}")
            return True
        return False


def find_job(studio, job_id: str) -> dict | None:
    with studio._lock:
        if job_id in studio._running:
            return job_public(studio._running[job_id])
        for j in studio._queue:
            if j["id"] == job_id:
                return job_public(j)
        for j in studio._history:
            if j["id"] == job_id:
                return job_public(j)
    return None


def wait_for_job(
    studio,
    job_id: str,
    cancel_check: Callable[[], bool] | None = None,
    timeout: float = 7200.0,
) -> dict:
    """Wait until job_id finishes; cancels the job on cancel_check or deadline expiry."""
    deadline = time.monotonic() + max(0.05, float(timeout))
    while True:
        with studio._work:
            info = find_job(studio, job_id)
            if info is None:
                return {"id": job_id, "status": "error", "error": "任务已不存在"}
            if job_id not in studio._running and info["status"] in {"done", "error", "canceled"}:
                return info
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if not (cancel_check and cancel_check()):
                studio._work.wait(timeout=min(0.25, remaining))
                continue
        studio.cancel_job(job_id)
        with studio._work:
            remaining = deadline - time.monotonic()
            if remaining > 0 and job_id in studio._running:
                studio._work.wait(timeout=min(0.25, remaining))

    # Deadline expired: cancel the GPU job and drain briefly so compute is not orphaned.
    studio.cancel_job(job_id)
    drain_deadline = time.monotonic() + 5.0
    with studio._work:
        while job_id in studio._running:
            rem = drain_deadline - time.monotonic()
            if rem <= 0:
                break
            studio._work.wait(timeout=min(0.25, rem))
        final_info = find_job(studio, job_id)
        if final_info is not None and job_id not in studio._running and final_info["status"] == "done":
            return final_info
    return {"id": job_id, "status": "error", "error": "等待任务超时"}


def cancel_unused_grab_locked(studio) -> None:
    if studio._grab_plan is not None and not any(j["payload"].get("wait_for_gpu") for j in studio._queue):
        studio._grab_plan = None
        studio._grab_canceled = True


def _remove_queued_locked(
    studio, job_id: str
) -> tuple[bool, list[str], tuple[Callable[[dict], None] | None, dict] | None]:
    for job in list(studio._queue):
        if job["id"] == job_id:
            studio._queue.remove(job)
            job["status"] = "canceled"
            job["finished_at"] = int(time.time())
            job.pop("first_ref", None)
            job.pop("ref_blobs", None)
            job.pop("last_ref", None)
            evicted_id, pending = remember_job_locked(studio, job)
            cancel_unused_grab_locked(studio)
            studio._save_state_locked()
            studio._wake_runner_locked()
            to_clean = [job_id]
            if evicted_id:
                to_clean.append(evicted_id)
            return True, to_clean, pending
    return False, [], None


def remove_queued(studio, job_id: str) -> bool:
    with studio._lock:
        removed, to_clean, pending = _remove_queued_locked(studio, job_id)
    if not removed:
        return False
    for jid in to_clean:
        cleanup_job_refs(studio, jid)
    studio.log(f"已从队列移除任务 {job_id}")
    if pending is not None:
        dispatch_job_finished(studio, [pending])
    return True


def cancel_job(studio, job_id: str) -> bool:
    removed_queued = False
    to_clean: list[str] = []
    pending: tuple[Callable[[dict], None] | None, dict] | None = None
    endpoint = None
    job = None
    with studio._work:
        removed_queued, to_clean, pending = _remove_queued_locked(studio, job_id)
        if not removed_queued:
            job = studio._running.get(job_id)
            if not job or job["status"] not in {"queued", "running"}:
                return False
            if job.get("cancel_requested"):
                return True
            job["cancel_requested"] = True
            endpoint = job.get("runtime_endpoint")
            job["interrupting"] = bool(endpoint)
    if removed_queued:
        for jid in to_clean:
            cleanup_job_refs(studio, jid)
        studio.log(f"已从队列移除任务 {job_id}")
        if pending is not None:
            dispatch_job_finished(studio, [pending])
        return True
    if endpoint and job is not None:
        try:
            studio.colab.interrupt_active(endpoint)
        finally:
            with studio._work:
                job["interrupting"] = False
                studio._work.notify_all()
    studio.log(f"已发送取消信号给任务 {job_id}")
    return True


def _clear_queue_locked(
    studio,
) -> tuple[int, list[str], list[tuple[Callable[[dict], None] | None, dict]]]:
    n = len(studio._queue)
    to_clean: list[str] = []
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]] = []
    while studio._queue:
        job = studio._queue.popleft()
        job["status"] = "canceled"
        job["finished_at"] = int(time.time())
        job.pop("first_ref", None)
        job.pop("ref_blobs", None)
        job.pop("last_ref", None)
        to_clean.append(job["id"])
        evicted_id, cb_item = remember_job_locked(studio, job)
        if evicted_id:
            to_clean.append(evicted_id)
        pending_callbacks.append(cb_item)
    if n:
        cancel_unused_grab_locked(studio)
        studio._save_state_locked()
        studio._wake_runner_locked()
    return n, to_clean, pending_callbacks


def clear_queue(studio) -> int:
    with studio._lock:
        n, to_clean, pending_callbacks = _clear_queue_locked(studio)
    for jid in to_clean:
        cleanup_job_refs(studio, jid)
    if n:
        studio.log(f"已清空队列（{n} 个任务）")
    dispatch_job_finished(studio, pending_callbacks)
    return n


def cancel_current(studio, clear_queue_flag: bool = False) -> None:
    n_cleared = 0
    to_clean: list[str] = []
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]] = []
    with studio._lock:
        if clear_queue_flag:
            n_cleared, to_clean, pending_callbacks = _clear_queue_locked(studio)
        current = next(iter(studio._running), None)
        cancel_grab(studio)
    for jid in to_clean:
        cleanup_job_refs(studio, jid)
    if n_cleared:
        studio.log(f"已清空队列（{n_cleared} 个任务）")
    dispatch_job_finished(studio, pending_callbacks)
    if current:
        cancel_job(studio, current)


def cancel_grab(studio) -> None:
    with studio._work:
        if studio._grabbing:
            studio._grab_canceled = True
        if studio._grab_plan is not None:
            studio._grab_plan = None
            studio._save_state_locked()
            studio._wake_runner_locked()


def snapshot(studio) -> dict:
    with studio._lock:
        running = [job_public(j) for j in studio._running.values()]
        return {
            "phase": studio.phase,
            "error": studio.error,
            "error_id": studio._error_id if studio.phase == "error" else None,
            "active_gpu": studio.active_gpu,
            "grab": dict(studio._grab_progress) if studio._grab_progress is not None else None,
            "idle_minutes": 0 if studio.idle_seconds <= 0 else studio.idle_seconds // 60,
            "idle_deadline": int(studio.idle_deadline) if studio.idle_deadline else None,
            "current": running[0] if running else None,
            "running": running,
            "releasing_endpoints": sorted(studio._releasing),
            "queue": [job_public(j) for j in studio._queue],
            "history": [job_public(j) for j in list(studio._history)[:10]],
        }


def list_history(studio, *, limit: int = 10, offset: int = 0, status: str | None = None) -> tuple[list[dict], int]:
    with studio._lock:
        rows = [job_public(j) for j in studio._history]
    if status:
        mapped = "error" if status == "failed" else status
        rows = [r for r in rows if r["status"] == mapped]
    total = len(rows)
    return rows[offset : offset + limit], total


def job_stage_on(studio, endpoint: str) -> str | None:
    snap = studio.snapshot()
    for job in snap.get("running", [snap.get("current")]):
        if job and job.get("runtime_endpoint") == endpoint and job["status"] == "running":
            return job["stage"]
    return None
