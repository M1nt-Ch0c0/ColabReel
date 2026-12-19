"""Queue persistence, recovery, enqueue commit protocol, cancellation, and snapshots."""
from __future__ import annotations

import copy
import errno
import json
import math
import os
import random
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable

from ..colab.model_registry import DEFAULT_IMAGE_MODEL_ID, DEFAULT_VIDEO_REPO
from ..errors import StateConflict
from ..logs import redact_secrets
from . import preferences, references
from .catalog import COMFY_PRESETS_MAX, LIMITS, QUEUE_MAX, RECENT_MODELS_MAX, STUDIO_PRESETS_MAX
from .job_identity import JOB_ID_RE, JobAttempt, input_digest, outcome_unknown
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
    try:
        if os.path.samefile(staged, dest):
            return
    except OSError:
        pass
    tmp_link = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:12]}.lnk"
    try:
        os.link(staged, tmp_link)
        os.replace(tmp_link, dest)
        return
    except OSError:
        pass
    finally:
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


def cleanup_job_refs_best_effort(studio, job_ids: Iterable[str]) -> None:
    for jid in job_ids:
        try:
            cleanup_job_refs(studio, jid)
        except OSError as exc:
            studio.log(f"清理任务 {jid} 的素材快照失败：{exc}")


def serialize_job(job: dict) -> dict:
    refs = job.get("ref_blobs") or ([job["first_ref"]] if job.get("first_ref") else [])
    out = {
        "id": job["id"],
        **JobAttempt.restore(job).fields(),
        **{k: job[k] for k in ("runtime_ownership", "allocation_id") if job.get(k)},
        "payload": job["payload"],
        "runtime_endpoint": job.get("runtime_endpoint", ""),
        "runtime_gpu": job.get("runtime_gpu", ""),
        "status": job["status"],
        "stage": job.get("stage"),
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "round_id": job.get("round_id"),
        "error": redact_secrets(str(job.get("error") or "")),
        "has_first_blob": bool(refs),
        "ref_blob_count": len(refs),
        "has_last_blob": bool(job.get("last_ref")),
        "retryable": bool(job.get("retryable")),
        "retried_as": job.get("retried_as"),
    }
    if job.get("submission_digest"):
        out["submission_digest"] = job["submission_digest"]
    if job.get("interrupted_restart"):
        out["interrupted_restart"] = True
    if outcome_unknown(job):
        out["outcome_unknown"] = True
    return out


def _published(job: dict, round_id: str) -> None:
    """A durable gallery receipt is stronger than a missing terminal reply."""
    job.update(status="done", stage="done", round_id=round_id, error="", retryable=False,
               progress=None, finished_at=int(job.get("finished_at") or time.time()))
    job.pop("interrupted_restart", None)
    job.pop("outcome_unknown", None)


def confirm_publication(studio, job_id: str, round_id: str) -> bool:
    """Resolve a late receipt without taking ownership of a running writer's commit."""
    with studio._work:
        job = next((j for j in studio._history if j["id"] == job_id), None)
        if not outcome_unknown(job):
            return False
        _published(job, round_id)
        error_id = job.pop("phase_error_id", None)
        if error_id and studio.phase == "error" and studio._error_id == error_id:
            studio.set_phase("ready" if studio.active_gpu else "idle")
        saved = save_state_locked(studio)
        cleanup = saved and job_id not in studio._retry_inflight
        notification = (studio.on_job_finished, _job_callback_snapshot(job))
        studio._work.notify_all()
    if cleanup:
        cleanup_job_refs_best_effort(studio, [job_id])
    dispatch_job_finished(studio, [notification])
    return True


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
        # Reentrant outer caller still holds studio._work.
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
        cleanup_job_refs_best_effort(studio, [evicted_id])
    dispatch_job_finished(studio, [pending])


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_VALID_JOB_STATUSES = frozenset({"queued", "running", "done", "error", "canceled"})
_VALID_HISTORY_STATUSES = frozenset({"done", "error", "canceled"})


def _validate_job_entry(item: Any, *, section: str) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"{section} entry must be an object")
    jid = item.get("id")
    if not isinstance(jid, str) or not jid.strip():
        raise ValueError(f"{section} entry missing valid id")
    if not isinstance(item.get("payload"), dict):
        raise ValueError(f"{section} entry missing dict payload")
    if section == "history":
        status = item.get("status")
        if not isinstance(status, str) or status not in _VALID_HISTORY_STATUSES:
            raise ValueError(f"{section} entry missing or invalid status")
        if "created_at" not in item or not _is_finite_number(item["created_at"]) or item["created_at"] < 0:
            raise ValueError(f"{section} entry missing or invalid created_at")
    else:
        if "status" in item:
            status = item["status"]
            if not isinstance(status, str) or status not in _VALID_JOB_STATUSES:
                raise ValueError(f"{section} entry has invalid status")
        if "created_at" in item:
            created = item["created_at"]
            if not _is_finite_number(created) or created < 0:
                raise ValueError(f"{section} entry has invalid created_at")
    for ts_field in ("started_at", "finished_at"):
        val = item.get(ts_field)
        if val is not None and (not _is_finite_number(val) or val < 0):
            raise ValueError(f"{section} entry has invalid {ts_field}")
    if "ref_blob_count" in item:
        ref_count = item["ref_blob_count"]
        if not _is_int(ref_count) or ref_count < 0:
            raise ValueError(f"{section} entry has invalid ref_blob_count")
    for bool_field in ("has_first_blob", "has_last_blob", "retryable", "interrupted_restart", "outcome_unknown"):
        if bool_field in item and not isinstance(item[bool_field], bool):
            raise ValueError(f"{section} entry has invalid {bool_field}")
    for str_field in ("error", "stage", "round_id", "retried_as", "runtime_endpoint", "runtime_gpu"):
        val = item.get(str_field)
        if val is not None and not isinstance(val, str):
            raise ValueError(f"{section} entry has invalid {str_field}")


def _validate_queue_state_payload(data: Any, *, history_max: int | None = None) -> None:
    if not isinstance(data, dict):
        raise ValueError("queue state root must be an object")
    if "version" in data:
        version = data["version"]
        if not _is_int(version) or version not in (1, 2):
            raise ValueError("invalid version")
    if "idle_minutes" in data:
        idle = data["idle_minutes"]
        if not _is_int(idle) or idle < 0:
            raise ValueError("invalid idle_minutes")
    if "job_seq" in data:
        job_seq = data["job_seq"]
        if not _is_int(job_seq) or job_seq < 0:
            raise ValueError("invalid job_seq")
    for list_field in (
        "history",
        "queue",
        "running",
        "recent_models",
        "recent_loras",
        "comfy_presets",
        "studio_presets",
    ):
        if list_field in data and not isinstance(data[list_field], list):
            raise ValueError(f"invalid {list_field}")
    if "queue" in data and len(data["queue"]) > QUEUE_MAX:
        raise ValueError(f"queue exceeds capacity ({len(data['queue'])} > {QUEUE_MAX})")
    if history_max is not None and "history" in data and len(data["history"]) > history_max:
        raise ValueError(f"history exceeds capacity ({len(data['history'])} > {history_max})")
    for dict_field in ("current", "grab_plan"):
        val = data.get(dict_field)
        if val is not None and not isinstance(val, dict):
            raise ValueError(f"invalid {dict_field}")
    for section in ("history", "queue", "running"):
        for item in data.get(section) or []:
            _validate_job_entry(item, section=section)
    if data.get("current") is not None:
        _validate_job_entry(data["current"], section="current")


def _has_quarantined_queue_files(studio) -> bool:
    parent = studio.queue_state_path.parent
    if not parent.exists():
        return False
    prefix = f"{studio.queue_state_path.name}.corrupt."
    try:
        return any(p.name.startswith(prefix) and p.is_file() for p in parent.iterdir())
    except OSError:
        return True


def _quarantine_corrupt_queue_file(studio) -> Path | None:
    """Preserve a durable backup copy of a corrupt queue.json without mutating or deleting the original."""
    existing = getattr(studio, "_queue_quarantine_path", None)
    if existing is not None and existing.is_file():
        return existing
    src = studio.queue_state_path
    if not src.exists():
        return None
    stamp = int(time.time())
    dest = src.with_name(f"{src.name}.corrupt.{stamp}")
    if dest.exists():
        dest = src.with_name(f"{src.name}.corrupt.{stamp}.{uuid.uuid4().hex[:6]}")
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=src.parent, prefix=f".{dest.name}.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        shutil.copyfile(src, tmp_path)
        with tmp_path.open("r+b") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return None
    studio._queue_quarantine_path = dest
    return dest


def save_state_locked(studio, *, strict: bool = False) -> bool:
    if getattr(studio, "_queue_state_corrupt", False):
        if not strict:
            return False
        if studio.queue_state_path.exists():
            quarantined = _quarantine_corrupt_queue_file(studio)
            if quarantined is None or not quarantined.is_file():
                raise OSError("无法备份损坏的队列状态文件，已拒绝覆盖原 queue.json")
    elif not getattr(studio, "_recovered", False):
        if getattr(studio, "_recovery_incomplete", False):
            if not strict:
                return False
            raise OSError("队列恢复未完成，已拒绝覆盖原 queue.json")
        if not getattr(studio, "_state_committed", False) and studio.queue_state_path.exists():
            if not strict:
                return False
            raise OSError("尚未完成队列恢复，已拒绝覆盖已存在的 queue.json")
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
        studio._recovery_incomplete = False
        studio._state_committed = True
        return True
    except Exception as exc:
        if strict:
            raise
        studio.log(f"保存队列状态失败：{exc}")
        return False


def job_public(job: dict | None) -> dict | None:
    if not job:
        return None
    p = job.get("payload") if isinstance(job.get("payload"), dict) else {}
    out = {
        "id": job["id"],
        **JobAttempt.restore(job).fields(),
        **{k: job[k] for k in ("runtime_ownership", "allocation_id") if job.get(k)},
        "status": job.get("status", "error"),
        "mode": p.get("mode", "image"),
        "engine": p.get("engine", "diffusers"),
        "model": p.get("model") or (DEFAULT_VIDEO_REPO if p.get("mode") == "video" else DEFAULT_IMAGE_MODEL_ID),
        "comfy": p.get("comfy"),
        "workflow": p.get("workflow"),
        "gpu": job.get("runtime_gpu") or p.get("gpu", ""),
        "runtime_endpoint": job.get("runtime_endpoint") or p.get("runtime_endpoint") or "",
        "held_only": held_only(p),
        "width": p.get("width", 0),
        "height": p.get("height", 0),
        "steps": p.get("steps", 0),
        "seed": p.get("seed", 0),
        "prompt": str(p.get("prompt") or "")[:160],
        "created_at": job.get("created_at", 0),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "stage": job.get("stage"),
        "progress": job.get("progress"),
        "round_id": job.get("round_id"),
        "boot_s": job.get("boot_s"),
        "infer_s": job.get("infer_s"),
        "error": redact_secrets(str(job.get("error") or "")),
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
    if outcome_unknown(job):
        out["outcome_unknown"] = True
    return out


def _load_recovered_job_refs(studio, item: dict) -> tuple[bytes | None, list[bytes], bytes | None, bool, bool]:
    jid = str(item["id"])
    payload = item["payload"]
    first_ref: bytes | None = None
    ref_blobs: list[bytes] = []
    last_ref: bytes | None = None
    missing_ref = False
    missing_video = bool(payload.get("video_task")) and not ref_snapshot_path(studio, jid, "video").is_file()
    raw_count = item.get("ref_blob_count")
    ref_blob_count = int(raw_count) if raw_count is not None else (1 if item.get("has_first_blob") else 0)
    if item.get("has_first_blob") or ref_blob_count > 0:
        fp = ref_snapshot_path(studio, jid, "first")
        if fp.exists():
            try:
                first_bytes = fp.read_bytes()
            except OSError:
                missing_ref = True
            else:
                first_ref = first_bytes
                blobs = [first_bytes]
                for ridx in range(1, ref_blob_count):
                    ep = ref_snapshot_path(studio, jid, f"ref_{ridx}")
                    if ep.exists():
                        try:
                            blobs.append(ep.read_bytes())
                        except OSError:
                            missing_ref = True
                    else:
                        missing_ref = True
                ref_blobs = blobs
        else:
            missing_ref = True
    if item.get("has_last_blob"):
        lp = ref_snapshot_path(studio, jid, "last")
        if lp.exists():
            try:
                last_ref = lp.read_bytes()
            except OSError:
                missing_ref = True
        else:
            missing_ref = True
    if payload.get("edit_mask") and not ref_blobs:
        missing_ref = True
    return first_ref, ref_blobs, last_ref, missing_ref, missing_video


def recover(studio) -> dict:
    """Restore persisted idle_minutes, job history, and queued jobs on startup."""
    recovered_queued = 0
    interrupted_id = None
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]] = []
    to_clean: list[str] = []

    with studio._lock:
        studio._recovered = False
        studio._recovery_incomplete = True

    if not studio.queue_state_path.exists():
        with studio._lock:
            studio._queue_state_corrupt = False
            studio._queue_quarantine_path = None
            studio._recovered = True
            studio._recovery_incomplete = False
        return {"queued": 0, "interrupted": None}

    try:
        data = json.loads(studio.queue_state_path.read_text(encoding="utf-8"))
        _validate_queue_state_payload(data, history_max=studio._history.maxlen)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        with studio._lock:
            studio._queue_state_corrupt = True
            studio._recovered = False
            studio._recovery_incomplete = True
            quarantined = _quarantine_corrupt_queue_file(studio)
            suffix = f"（已备份至 {quarantined.name}，自动保存已暂停）" if quarantined else "（备份失败，自动保存已暂停）"
            studio.log(f"历史队列状态损坏或格式异常，已隔离保护{suffix}：{exc}")
        return {"queued": 0, "interrupted": None}

    raw_running = data.get("running")
    if raw_running is None:
        raw_running = [data["current"]] if data.get("current") is not None else []
    raw_queue = data.get("queue") or []

    gallery_by_job: dict[str, str] = {}
    gallery_meta_incomplete = False
    if raw_running or raw_queue or any(outcome_unknown(row) for row in data.get("history") or []):
        if hasattr(studio.store, "job_round_map_checked"):
            gallery_by_job, gallery_meta_incomplete = studio.store.job_round_map_checked()
        elif hasattr(studio.store, "job_round_map"):
            gallery_by_job = studio.store.job_round_map()

    loaded_queue_refs: dict[str, tuple[bytes | None, list[bytes], bytes | None, bool, bool]] = {}
    superseded_op_jobs: set[str] = set()
    is_op_active = getattr(studio, "is_operation_job_active", None)
    for item in raw_queue:
        jid = str(item["id"])
        loaded_queue_refs[jid] = _load_recovered_job_refs(studio, item)
        if callable(is_op_active) and jid not in gallery_by_job:
            op_id = opt_str_id(item["payload"].get("operation_id"))
            if op_id:
                try:
                    if is_op_active(op_id, jid) is False:
                        superseded_op_jobs.add(jid)
                except Exception as exc:
                    studio.log(f"恢复时核对操作任务 {jid} 状态失败（保守保留）：{exc}")

    saved_ok = False
    with studio._lock:
        studio._queue_state_corrupt = False
        studio._queue_quarantine_path = None

        saved_idle = data.get("idle_minutes")
        if saved_idle == 0:
            studio.idle_seconds = 0
        elif saved_idle is not None:
            studio.idle_seconds = int(clamp(saved_idle, LIMITS["idle_minutes_min"], LIMITS["idle_minutes_max"])) * 60
        saved_seq = data.get("job_seq")
        if saved_seq is not None and saved_seq > studio._job_seq:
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

        # Restore history oldest-to-newest so appendleft ends with newest first; redact legacy errors.
        studio._history.clear()
        history_ids: set[str] = set()
        for item in reversed(data.get("history") or []):
            entry = copy.deepcopy(item)
            entry.setdefault("progress", None)
            if outcome_unknown(entry) and (published := gallery_by_job.get(entry["id"])):
                _published(entry, published)
                to_clean.append(entry["id"])
                pending_callbacks.append((studio.on_job_finished, _job_callback_snapshot(entry)))
            if entry.get("error"):
                entry["error"] = redact_secrets(str(entry["error"]))
            studio._history.appendleft(entry)
            history_ids.add(str(entry["id"]))

        # Reconcile previously running entries against terminal status & gallery job_id before marking interrupted.
        for prev_cur in raw_running:
            entry = copy.deepcopy(prev_cur)
            jid = str(entry["id"])
            if jid in history_ids:
                continue
            entry["created_at"] = int(entry.get("created_at") or time.time())
            prev_status = entry.get("status")
            existing_rid = opt_str_id(entry.get("round_id"))
            matched_rid = existing_rid if (prev_status == "done" and existing_rid) else gallery_by_job.get(jid)
            payload = entry["payload"]
            if matched_rid:
                _published(entry, matched_rid)
                evicted, cb_item = remember_job_locked(studio, entry)
                if evicted:
                    to_clean.append(evicted)
                to_clean.append(jid)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
                studio.log(f"恢复已完成任务 {jid}（作品 #{matched_rid}），已记入历史")
                continue
            if prev_status == "canceled":
                entry["error"] = redact_secrets(str(entry.get("error") or ""))
                entry.pop("interrupted_restart", None)
                entry["retryable"] = False
                entry["finished_at"] = int(entry.get("finished_at") or time.time())
                entry["progress"] = None
                evicted, cb_item = remember_job_locked(studio, entry)
                if evicted:
                    to_clean.append(evicted)
                to_clean.append(jid)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
                continue
            if prev_status == "error":
                entry["error"] = redact_secrets(str(entry.get("error") or "任务执行失败"))
                entry["finished_at"] = int(entry.get("finished_at") or time.time())
                entry["progress"] = None
                entry["retryable"] = (
                    bool(entry.get("retryable"))
                    and not payload.get("workflow_run_id")
                    and not payload.get("operation_id")
                    and (not payload.get("chain") or payload.get("chain_resolved", False))
                )
                evicted, cb_item = remember_job_locked(studio, entry)
                if evicted:
                    to_clean.append(evicted)
                if not entry["retryable"]:
                    to_clean.append(jid)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
                continue

            entry["status"] = "error"
            entry["error"] = "服务重启，任务已中断"
            entry["interrupted_restart"] = True
            entry["finished_at"] = int(time.time())
            entry["progress"] = None
            if payload.get("mode") == "video":
                attempts = studio.memory_attempts(jid) or []
                if attempts and attempts[-1]["status"] == "running":
                    studio._record_memory(
                        entry,
                        dict(
                            v=2,
                            attempt=attempts[-1]["attempt"],
                            seq=-1,
                            event="host_terminal",
                            status="error",
                            kernel_restart=False,
                        ),
                    )
            entry["retryable"] = (
                not payload.get("workflow_run_id")
                and not payload.get("operation_id")
                and (not payload.get("chain") or payload.get("chain_resolved", False))
            )
            evicted, cb_item = remember_job_locked(studio, entry)
            if evicted:
                to_clean.append(evicted)
            pending_callbacks.append(cb_item)
            history_ids.add(jid)
            interrupted_id = interrupted_id or jid
            studio.log(f"上次服务重启中断了任务 {jid}，已记入历史")

        # Restore queued jobs after reconciling committed gallery rounds & superseded operation jobs.
        studio._queue.clear()
        active_ids: set[str] = set()
        for item in raw_queue:
            jid = str(item["id"])
            if jid in history_ids:
                if not any(h["id"] == jid and can_retry(h) for h in studio._history):
                    to_clean.append(jid)
                continue
            prev_status = item.get("status")
            existing_rid = opt_str_id(item.get("round_id"))
            matched_rid = existing_rid if (prev_status == "done" and existing_rid) else gallery_by_job.get(jid)
            if matched_rid:
                done_entry = copy.deepcopy(item)
                done_entry["id"] = jid
                done_entry["created_at"] = int(done_entry.get("created_at") or time.time())
                _published(done_entry, matched_rid)
                evicted, cb_item = remember_job_locked(studio, done_entry)
                if evicted:
                    to_clean.append(evicted)
                to_clean.append(jid)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
                studio.log(f"恢复已完成排队任务 {jid}（作品 #{matched_rid}），已记入历史并跳过重复执行")
                continue
            if prev_status == "canceled" or jid in superseded_op_jobs:
                canceled_entry = copy.deepcopy(item)
                canceled_entry["id"] = jid
                canceled_entry["status"] = "canceled"
                canceled_entry["error"] = redact_secrets(str(canceled_entry.get("error") or ""))
                canceled_entry.pop("interrupted_restart", None)
                canceled_entry["retryable"] = False
                canceled_entry["created_at"] = int(canceled_entry.get("created_at") or time.time())
                canceled_entry["finished_at"] = int(canceled_entry.get("finished_at") or time.time())
                canceled_entry["progress"] = None
                evicted, cb_item = remember_job_locked(studio, canceled_entry)
                if evicted:
                    to_clean.append(evicted)
                to_clean.append(jid)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
                if jid in superseded_op_jobs:
                    studio.log(f"恢复时移除已失效的操作排队任务 {jid}")
                continue
            first_ref, ref_blobs, last_ref, missing_ref, missing_video = loaded_queue_refs[jid]
            job: dict[str, Any] = {
                "id": jid,
                "payload": copy.deepcopy(item["payload"]),
                "submission_digest": item.get("submission_digest"),
                **JobAttempt.restore(item).fields(),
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
                "first_ref": first_ref,
                "ref_blobs": ref_blobs,
                "last_ref": last_ref,
            }
            if missing_ref or missing_video:
                job["status"] = "error"
                job["error"] = "服务重启后参考视频快照丢失" if missing_video else "服务重启后参考图快照丢失"
                job["finished_at"] = int(time.time())
                to_clean.append(jid)
                evicted, cb_item = remember_job_locked(studio, job)
                if evicted:
                    to_clean.append(evicted)
                pending_callbacks.append(cb_item)
                history_ids.add(jid)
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

        studio._recovered = True
        studio._recovery_incomplete = False
        saved_ok = save_state_locked(studio)

        # Suppress orphan ref GC whenever recovery save failed, gallery metadata was unreadable,
        # or quarantined corrupt queue files exist.
        suppress_orphan_gc = (
            not saved_ok
            or not studio._recovered
            or studio._recovery_incomplete
            or studio._queue_state_corrupt
            or gallery_meta_incomplete
            or _has_quarantined_queue_files(studio)
        )
        if not suppress_orphan_gc and studio.queue_refs_dir.exists():
            active_ids.update(h["id"] for h in studio._history if can_retry(h))
            for p in studio.queue_refs_dir.iterdir():
                if not p.is_file():
                    continue
                jid = p.name.split("_", 1)[0]
                if jid not in active_ids:
                    p.unlink(missing_ok=True)

    if saved_ok and to_clean:
        cleanup_job_refs_best_effort(studio, to_clean)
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
    *,
    reservation: JobAttempt | None = None,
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
    return studio._enqueue_internal(p, ref_blobs=blobs, last_ref=last_ref, reservation=reservation)


def _existing_reservation(studio, job_id: str, digest: str) -> dict | None:
    """Under the queue lock, reuse the committed reply or reject a conflicting retry."""
    for group in (studio._running.values(), studio._queue, studio._history):
        for job in group:
            if job["id"] == job_id:
                if job.get("submission_digest") != digest:
                    raise StateConflict("任务编号已用于其他输入")
                return job_public(job)
    return None


def enqueue_internal(
    studio,
    payload: dict,
    *,
    ref_blobs: list[bytes],
    last_ref: bytes | None,
    video_snapshot: Path | None = None,
    retrying: dict | None = None,
    frozen_jobs: list[tuple[str, dict]] | None = None,
    reservation: JobAttempt | None = None,
    lora_checks=None,
    grab: dict | None = None,
    wait_for_gpu: bool = False,
    before_commit: Callable[[], bool] | None = None,
) -> list[dict]:
    """Three-phase enqueue: prepare (unlocked) -> commit (durable queue.json) -> notify."""
    # Phase 1: Prepare & validate inputs outside state locks.
    digest = None
    reserved_job_id = reservation.job_id if reservation else None
    if reservation is not None:
        if frozen_jobs is not None or not JOB_ID_RE.fullmatch(reserved_job_id) or payload.get("count", 1) != 1:
            raise ValueError("预留任务编号只能用于一个任务")
        digest = input_digest({"request": payload, **reservation.fields()}, ref_blobs, last_ref)
        with studio._lock:
            receipt = _existing_reservation(studio, reserved_job_id, digest)
        if receipt is not None:
            return [receipt]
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

        # Run optional pre-commit ownership callback strictly outside studio._lock (zero callbacks/SQLite under state locks).
        if before_commit is not None and not bool(before_commit()):
            return []

        # Phase 2: Commit under studio._lock (nonblocking in-memory invalidation check + instant staging + strict queue.json write).
        pending: list[dict[str, Any]] = []
        with studio._lock:
            # Another submitter can finish during LoRA preflight or staging.
            # Compare before publishing a single file under the reserved id.
            if reserved_job_id:
                receipt = _existing_reservation(studio, reserved_job_id, digest)
                if receipt is not None:
                    return [receipt]
            if frozen_jobs:
                ids = {jid for jid, _ in frozen_jobs}
                if len(ids) != len(frozen_jobs) or any(find_job(studio, jid) for jid in ids):
                    raise StateConflict("预留的任务编号已使用")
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
                if retrying not in studio._history or not can_retry(retrying):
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
                    jid = reserved_job_id or f"j{studio._job_seq:04d}{secrets.token_hex(6)}"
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
                attempt = reservation or (
                    JobAttempt.restore(retrying).retry(jid) if retrying else JobAttempt.first(jid)
                )
                job = {
                    "id": jid,
                    **attempt.fields(),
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
                if digest:
                    job["submission_digest"] = digest
                pending.append(job)
            invalidated = getattr(studio, "_invalidated_job_ids", None)
            if invalidated and any(job["id"] in invalidated for job in pending):
                studio._job_seq = previous_seq
                return []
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
                cleanup_job_refs_best_effort(studio, [job["id"] for job in pending])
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
                for _ in pending:
                    studio._queue.pop()
                cleanup_job_refs_best_effort(studio, [job["id"] for job in pending])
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
        f"已加入队列：{'视频' if payload['mode'] == 'video' else '生图'} {payload.get('model', '')}"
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
                uncertain = outcome_unknown(job)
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
        if uncertain:
            gallery, _ = studio.store.job_round_map_checked()
            if published := gallery.get(job_id):
                confirm_publication(studio, job_id, published)
                raise StateConflict("原任务已生成作品，无需重试")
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
            # A receipt can arrive while a retry is reading the same files.
            # Only the reader can now safely finish their deferred cleanup.
            cleanup = job.get("status") == "done" and save_state_locked(studio)
        if ev is not None:
            ev.set()
        if cleanup:
            cleanup_job_refs_best_effort(studio, [job_id])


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


def _snapshot_job_cancel_fields(job: dict) -> dict:
    return {
        "status": job.get("status"),
        "had_finished_at": "finished_at" in job,
        "finished_at": job.get("finished_at"),
        "had_first_ref": "first_ref" in job,
        "first_ref": job.get("first_ref"),
        "had_ref_blobs": "ref_blobs" in job,
        "ref_blobs": job.get("ref_blobs"),
        "had_last_ref": "last_ref" in job,
        "last_ref": job.get("last_ref"),
    }


def _restore_job_cancel_fields(job: dict, saved: dict) -> None:
    job["status"] = saved["status"]
    if saved["had_finished_at"]:
        job["finished_at"] = saved["finished_at"]
    else:
        job.pop("finished_at", None)
    if saved["had_first_ref"]:
        job["first_ref"] = saved["first_ref"]
    if saved["had_ref_blobs"]:
        job["ref_blobs"] = saved["ref_blobs"]
    if saved["had_last_ref"]:
        job["last_ref"] = saved["last_ref"]


def _remove_queued_locked(
    studio, job_id: str
) -> tuple[bool, list[str], tuple[Callable[[dict], None] | None, dict] | None]:
    for idx, job in enumerate(studio._queue):
        if job["id"] == job_id:
            saved_fields = _snapshot_job_cancel_fields(job)
            prev_history = list(studio._history)
            prev_grab_plan = studio._grab_plan
            prev_grab_canceled = studio._grab_canceled
            del studio._queue[idx]
            job["status"] = "canceled"
            job["finished_at"] = int(time.time())
            job.pop("first_ref", None)
            job.pop("ref_blobs", None)
            job.pop("last_ref", None)
            evicted_id, pending = remember_job_locked(studio, job)
            cancel_unused_grab_locked(studio)
            try:
                studio._save_state_locked(strict=True)
            except Exception:
                studio._history.clear()
                studio._history.extend(prev_history)
                studio._grab_plan = prev_grab_plan
                studio._grab_canceled = prev_grab_canceled
                _restore_job_cancel_fields(job, saved_fields)
                job["cancel_pending"] = True
                studio._queue.insert(idx, job)
                studio._wake_runner_locked()
                raise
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
    cleanup_job_refs_best_effort(studio, to_clean)
    studio.log(f"已从队列移除任务 {job_id}")
    if pending is not None:
        dispatch_job_finished(studio, [pending])
    return True


def reconcile_operation_queue(
    studio,
    is_active: Callable[[str, str], bool] | None = None,
) -> list[str]:
    """Cancel queued operation-owned jobs whose reservation is no longer active."""
    check = is_active if is_active is not None else getattr(studio, "is_operation_job_active", None)
    if not callable(check):
        return []
    with studio._lock:
        candidates = [
            (op_id, str(j["id"]), bool(j.get("cancel_pending")))
            for j in studio._queue
            if (op_id := opt_str_id(j["payload"].get("operation_id")))
        ]
    stale_ids: list[str] = []
    for op_id, jid, cancel_pending in candidates:
        if cancel_pending:
            stale_ids.append(jid)
            continue
        try:
            if check(op_id, jid) is False:
                stale_ids.append(jid)
        except Exception as exc:
            studio.log(f"核对排队操作任务 {jid} 状态失败：{exc}")
    canceled: list[str] = []
    for jid in stale_ids:
        if remove_queued(studio, jid):
            canceled.append(jid)
    return canceled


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
            if not job or job["status"] not in {"queued", "running"} or job.get("committing"):
                invalidated = getattr(studio, "_invalidated_job_ids", None)
                if invalidated is not None and (not job or not job.get("committing")):
                    invalidated[job_id] = None
                    invalidated.move_to_end(job_id)
                    while len(invalidated) > 2048:
                        invalidated.popitem(last=False)
                return False
            if job.get("cancel_requested"):
                return True
            job["cancel_requested"] = True
            endpoint = job.get("runtime_endpoint")
            job["interrupting"] = bool(endpoint)
    if removed_queued:
        cleanup_job_refs_best_effort(studio, to_clean)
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


def clear_queue_locked(
    studio,
) -> tuple[int, list[str], list[tuple[Callable[[dict], None] | None, dict]]]:
    n = len(studio._queue)
    if not n:
        return 0, [], []
    prev_queue = list(studio._queue)
    prev_fields = [_snapshot_job_cancel_fields(job) for job in prev_queue]
    prev_history = list(studio._history)
    prev_grab_plan = studio._grab_plan
    prev_grab_canceled = studio._grab_canceled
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
    cancel_unused_grab_locked(studio)
    try:
        studio._save_state_locked(strict=True)
    except Exception:
        studio._history.clear()
        studio._history.extend(prev_history)
        studio._grab_plan = prev_grab_plan
        studio._grab_canceled = prev_grab_canceled
        studio._queue.clear()
        for job, saved_fields in zip(prev_queue, prev_fields, strict=True):
            _restore_job_cancel_fields(job, saved_fields)
            studio._queue.append(job)
        raise
    studio._wake_runner_locked()
    return n, to_clean, pending_callbacks


_clear_queue_locked = clear_queue_locked


def clear_queue(studio) -> int:
    with studio._lock:
        n, to_clean, pending_callbacks = clear_queue_locked(studio)
    cleanup_job_refs_best_effort(studio, to_clean)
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
            n_cleared, to_clean, pending_callbacks = clear_queue_locked(studio)
        current = next(iter(studio._running), None)
        cancel_grab(studio)
    cleanup_job_refs_best_effort(studio, to_clean)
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
            "error": redact_secrets(str(studio.error or "")),
            "error_id": studio._error_id if studio.phase == "error" else None,
            "active_gpu": studio.active_gpu,
            "managed_endpoints": sorted(a.endpoint for a in studio.gpu_leases.managed()),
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
