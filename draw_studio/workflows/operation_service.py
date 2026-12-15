"""Approval, frozen job inputs and reconciliation with the Studio queue."""
from __future__ import annotations

import hashlib
import json
import random
import re
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ..errors import StateConflict
from ..generation.lora_compat import LoraMismatch
from ..generation.catalog import GPUS, IMAGE_MODELS, LIMITS, VIDEO_MODELS
from ..generation.parameters import normalize_grab
from ..generation.video_reference import probe_reference_video
from ..media import image_thumbnail
from .harness_paths import private_dir
from .harness_errors import HarnessError, HarnessErrorCode
from .harness_store import dump
from .shot_service import ReferenceUsed, RoundId

OPERATION_ID = r"op_[a-f0-9]{24}"
SCOPE_KEY = r"(?:wr_[A-Za-z0-9_-]{4,48}|cr_[a-f0-9]{32}|as_[a-f0-9]{32}|once-[a-f0-9]{32})"
OperationState = Literal["awaiting_approval", "queued", "running", "partial", "done", "failed", "canceled", "unknown"]
ItemState = Literal["awaiting_approval", "queued", "running", "done", "failed", "canceled", "unknown"]
JOB_STATES = {"queued": "queued", "running": "running", "done": "done", "error": "failed", "canceled": "canceled"}
TERMINAL = {"done", "failed", "canceled"}
ACTIVE = {"queued", "running", "unknown"}
OPERATION_TOOLS = {"image": "submit_image", "video": "submit_video"}


class OperationItem(BaseModel):
    item_key: str
    seq: int
    job_id: str | None
    state: ItemState
    round_id: str | None
    error_code: HarnessErrorCode | None = None
    error_detail: str | None = None
    retry_count: int = 0


class Operation(BaseModel):
    operation_id: str
    scope_key: str
    kind: Literal["image", "video"]
    state: OperationState
    total: int
    done: int
    model: str
    width: int
    height: int
    num_frames: int | None = None
    references: list[ReferenceUsed]
    results: list[ReferenceUsed]
    items: list[OperationItem]
    needs_compute: bool
    error_code: HarnessErrorCode | None = None
    error_detail: str | None = None
    cancel_reason: str | None = None
    created_at: int
    updated_at: int


class OperationList(BaseModel):
    operations: list[Operation]
    revision: str | None = None


class OperationApproval(BaseModel):
    grab: dict | None = None
    wait_for_gpu: bool = False
    held_only: bool = False


class RetryItems(OperationApproval):
    model_config = ConfigDict(extra="forbid")
    item_keys: list[str] | None = Field(default=None, min_length=1, max_length=4)


MaskId = Annotated[str, Field(pattern=r"^mk_[a-f0-9]{24}$")]
Unit = Annotated[float, Field(ge=0, le=1, strict=True, allow_inf_nan=False)]


class MaskStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")
    size: Annotated[float, Field(gt=0, le=1, strict=True, allow_inf_nan=False)]
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=12000)


class MaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: RoundId
    strokes: list[MaskStroke] = Field(min_length=1, max_length=256)


class MaskRecord(MaskInput):
    mask_id: MaskId
    created_at: int
    expires_at: int


def _now():
    return int(time.time())


def _clean_error_detail(text) -> str | None:
    cleaned = str(text or "").strip()
    return cleaned[:800] if cleaned else None


def round_media(store, rid, kind):
    found = store.media_path(rid)
    if not found or found[0] != kind:
        if store.valid_id(rid) and hasattr(store, "is_trashed") and store.is_trashed(rid):
            raise HarnessError("not_found", details={"reason": "round_trashed", "round_id": rid})
        raise HarnessError("media_invalid", details={"reason": "round_media_invalid", "round_id": rid, "expected_kind": kind})
    return found[1]


def _image(path: Path):
    try:
        if not 0 < path.stat().st_size <= LIMITS["upload_max_mb"] * 1048576:
            raise ValueError("size")
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as img:
            img.verify()
        return path.read_bytes()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HarnessError("media_invalid") from exc


def _state(items):
    states = {item["state"] for item in items}
    for state in ("awaiting_approval", "running", "queued"):
        if state in states:
            return state
    if states == {"done"}:
        return "done"
    if "done" in states:
        return "partial"
    if "unknown" in states:
        return "unknown"
    return "failed" if "failed" in states else "canceled"


class Operations:
    def __init__(self, store, studio):
        self.store = store
        self.studio = studio
        self.gallery = studio.store
        self.inputs = store.path.parent / "operation-inputs"
        self._auto_retry_lock = threading.Lock()
        self._auto_retried: set[tuple[str, str, str]] = set()

    def create_mask(self, body: MaskInput):
        data = body.model_dump()
        if sum(len(stroke["points"]) for stroke in data["strokes"]) > 12000:
            raise HarnessError("invalid_argument")
        with self.gallery._lock:
            _image(round_media(self.gallery, data["source_id"], "image"))
        now = _now()
        record = dict(data, mask_id="mk_" + secrets.token_hex(12), created_at=now, expires_at=now + 7 * 86400)
        with self.store.transaction() as db:
            db.execute("INSERT INTO masks VALUES (?, ?, ?, ?, ?)", (
                record["mask_id"], body.source_id, dump(data["strokes"]), now, record["expires_at"],
            ))
        return record

    def get_mask(self, mask_id):
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM masks WHERE mask_id=?", (mask_id,)).fetchone()
        if not row:
            raise HarnessError("not_found", details={"reason": "mask_not_found", "mask_id": mask_id})
        if row["expires_at"] <= _now():
            raise HarnessError("not_found", details={"reason": "mask_expired", "mask_id": mask_id})
        return {k: row[k] for k in ("mask_id", "source_id", "created_at", "expires_at")} | {
            "strokes": json.loads(row["strokes_json"]),
        }

    def prepare(self, payload, mask_id=None):
        with self.studio._lock, self.gallery._lock:
            p, refs, last, video = self._sources(payload, mask_id)
            return p, refs, last, video

    def _sources(self, payload, mask_id):
        studio, gallery = self.studio, self.gallery
        p = dict(payload)
        mode = p["mode"]
        if mask_id:
            if mode != "image" or p.get("chain") or p.get("reference_round_ids"):
                raise HarnessError("invalid_argument")
            mask = self.get_mask(mask_id)
            p.update(edit_mask={k: mask[k] for k in ("source_id", "strokes")}, has_image=True)
        refs = []
        last = video = None
        current = studio.refs_report()
        if p.get("edit_mask"):
            rid = p["edit_mask"]["source_id"]
            refs = [(rid, round_media(gallery, rid, "image"))]
            p["reference_round_ids"] = [rid]
        elif p.get("chain"):
            latest = gallery.latest("image")
            rid = latest["id"] if latest else None
            refs = [(rid, round_media(gallery, rid, "image"))] if rid else []
            p.update(chain_resolved=True, chain_from=rid)
        elif p["has_image"]:
            if ids := p.get("reference_round_ids"):
                refs = [(rid, round_media(gallery, rid, "image")) for rid in ids]
            else:
                refs = [(item.get("source", "").removeprefix("round:"), studio.ref_item_file(item["id"]))
                        for item in current["items"]]
                ids = [rid for rid, _ in refs if gallery.valid_id(rid)]
                if ids:
                    p["reference_round_ids"] = ids
            if not refs:
                raise HarnessError("media_invalid")
        if p.get("workflow") == "fl2va":
            refs = refs[:1]
            if "reference_round_ids" in p:
                p["reference_round_ids"] = p["reference_round_ids"][:1]
        if p.get("has_last_image"):
            rid = p.get("last_frame_round_id")
            last = (rid or current["last"]["source"].removeprefix("round:"),
                    round_media(gallery, rid, "image") if rid else studio.ref_file("last"))
        if task := p.get("video_task"):
            rid, slot = p.pop("video_round_id", None), p.pop("video_reference_id", None)
            if rid:
                path, source = round_media(gallery, rid, "video"), f"round:{rid}"
            else:
                report = current.get("video")
                slot = slot or (report and report["id"])
                path = studio.video_ref_file(slot)
                source = report["source"] if report and report["id"] == slot else ""
            try:
                if not path or not 0 < path.stat().st_size <= LIMITS["video_upload_max_mb"] * 1048576:
                    raise ValueError("size")
                probe_reference_video(path)
            except (OSError, ValueError) as exc:
                raise HarnessError("media_invalid") from exc
            if task == "motion" and not refs:
                raise HarnessError("media_invalid")
            p["video_reference_source"] = source
            p["has_video"] = True
            video = path
        if len(refs) > 1 and p.get("engine") == "comfyui" and p["comfy"]["template"] != "qwen-image-2.1":
            raise HarnessError("media_invalid")
        if any(not path for _, path in refs):
            raise HarnessError("media_invalid")
        p.update(has_image=bool(refs), ref_count=len(refs))
        return p, [(rid, _image(path)) for rid, path in refs], (last[0], _image(last[1])) if last else None, video

    def _freeze(self, operation_id, refs, last, video):
        if not (refs or last or video):
            return {"count": 0, "last": False, "video": False, "references": []}
        base = private_dir(self.inputs)
        folder = private_dir(base / operation_id)
        pictures = []
        for slot, (rid, blob) in [*((f"image{n}", value) for n, value in enumerate(refs)), *([("last", last)] if last else [])]:
            file = folder / f"{slot}.bin"
            file.write_bytes(blob)
            file.chmod(0o600)
            thumb = folder / f"{slot}.jpg"
            with Image.open(file) as img:
                image_thumbnail(img, thumb)
            thumb.chmod(0o600)
            record = self.gallery.get(rid) if self.gallery.valid_id(rid) else None
            pictures.append({"id": slot, "label": str((record or {}).get("prompt") or "")[:80],
                             "thumb": f"api/workflows/agent/operations/{operation_id}/refs/{slot}"})
        if video:
            path = folder / "video.mp4"
            shutil.copyfile(video, path)
            path.chmod(0o600)
        return {"count": len(refs), "last": bool(last), "video": bool(video), "references": pictures}

    def ref_thumb(self, operation_id, slot):
        path = self.inputs / operation_id / (slot + ".jpg")
        if re.fullmatch(OPERATION_ID, operation_id) and re.fullmatch(r"image[0-5]|last", slot) and path.is_file():
            with self.store.transaction() as db:
                if db.execute("SELECT 1 FROM operations WHERE operation_id=?", (operation_id,)).fetchone():
                    return path
        raise HarnessError("not_found", details={"reason": "ref_thumb_not_found", "operation_id": operation_id, "slot": slot})

    def create(self, scope, key, payload, mask_id=None, *, retry_once: bool = False):
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", key):
            raise HarnessError("invalid_argument", details={"fields": ["idempotency_key"], "reason": "提交生成需要有效的幂等键（1–96 字符）"})
        if not re.fullmatch(SCOPE_KEY, scope):
            raise HarnessError("invalid_argument")
        mode = payload["mode"]
        tool = OPERATION_TOOLS[mode]
        spec = dict(payload, mask_id=mask_id)
        fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()

        def existing_operation(*, retire_canceled: bool = False):
            with self.store.transaction() as db:
                existing = db.execute(
                    "SELECT operation_id,spec_hash,state FROM operations WHERE scope_key=? AND tool=? AND idempotency_key=?",
                    (scope, tool, key),
                ).fetchone()
                if not existing:
                    return None
                if existing["state"] == "canceled":
                    if retire_canceled:
                        tombstone = f"{key}#canceled#{existing['operation_id']}"
                        db.execute("UPDATE operations SET idempotency_key=? WHERE operation_id=?", (tombstone, existing["operation_id"]))
                    return None
                if existing["spec_hash"] != fingerprint:
                    raise HarnessError("invalid_argument", details={
                        "fields": ["idempotency_key"],
                        "reason": "同一幂等键已被其他参数占用，请更换 idempotency_key",
                        "operation_id": existing["operation_id"],
                    })
                oid = existing["operation_id"]
            return self.get(oid)

        resolved_loras = None
        if payload.get("loras"):
            if existing := existing_operation(retire_canceled=False):
                return existing
            try:
                resolved_loras = self.studio.resolve_loras(payload)
            except LoraMismatch as exc:
                raise HarnessError("invalid_argument", message=str(exc), details={"fields": ["loras"]}) from exc
        with self.studio._lock, self.gallery._lock:
            if existing := existing_operation(retire_canceled=True):
                return existing
            operation_id = "op_" + secrets.token_hex(12)
            p, refs, last, video = self._sources(payload, mask_id)
            if resolved_loras is not None:
                p["loras"] = resolved_loras
            try:
                frozen = self._freeze(operation_id, refs, last, video)
                count = p.pop("count")
                seed = p["seed"] if p["seed"] >= 0 else random.randint(0, 2**31 - 2)
                now = _now()
                with self.store.transaction() as db:
                    db.execute(
                        "INSERT INTO operations (operation_id, scope_key, tool, idempotency_key, spec_hash, state, "
                        "spec_json, frozen_refs_json, executor_ids_json, result_json, error_code, error_detail, "
                        "created_at, updated_at, cancel_reason, retry_once) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            operation_id, scope, tool, key, fingerprint, "awaiting_approval", dump(spec), dump(frozen),
                            "[]", "[]", None, None, now, now, None, int(bool(retry_once)),
                        ),
                    )
                    db.executemany(
                        "INSERT INTO operation_items (operation_id, item_key, seq, frozen_input_json, job_id, state, "
                        "round_id, error, updated_at, error_detail, retry_count) "
                        "VALUES (?, ?, ?, ?, NULL, ?, NULL, NULL, ?, NULL, 0)",
                        (
                            (operation_id, str(i + 1), i + 1, dump(dict(p, seed=(seed + i) % (2**31 - 1))), "awaiting_approval", now)
                            for i in range(count)
                        ),
                    )
            except Exception:
                shutil.rmtree(self.inputs / operation_id, ignore_errors=True)
                raise
            return self.get(operation_id)

    def _rows(self, db, operation_id):
        op = db.execute("SELECT * FROM operations WHERE operation_id=?", (operation_id,)).fetchone()
        if not op:
            raise HarnessError("not_found", details={"reason": "expired_operation", "operation_id": operation_id})
        items = [dict(row) for row in db.execute("SELECT * FROM operation_items WHERE operation_id=? ORDER BY seq", (operation_id,))]
        return dict(op), items

    def _item_update(self, db, job_id, state, round_id=None, error_detail=None):
        detail = _clean_error_detail(error_detail) if state == "failed" else None
        return db.execute(
            """UPDATE operation_items SET state=?, round_id=?, error=?, error_detail=?, updated_at=?
               WHERE job_id=? AND state NOT IN ('done','failed','canceled') RETURNING operation_id, item_key, retry_count""",
            (state, round_id, "internal_error" if state == "failed" else None, detail, _now(), job_id),
        ).fetchone()

    def _aggregate(self, db, op, items):
        state = _state(items)
        jobs = [r["job_id"] for r in items if r["job_id"]]
        output = [r["round_id"] for r in items if r["round_id"]]
        failed_items = [r for r in items if r["state"] == "failed"]
        error = "internal_error" if failed_items else None
        error_detail = next((r.get("error_detail") for r in failed_items if r.get("error_detail")), None) if failed_items else None
        cancel_reason = op.get("cancel_reason") if state in {"canceled", "partial"} else None
        updated = max(r["updated_at"] for r in items)
        db.execute(
            """UPDATE operations SET state=?,executor_ids_json=?,result_json=?,error_code=?,error_detail=?,cancel_reason=?,updated_at=?
               WHERE operation_id=?""",
            (state, dump(jobs), dump(output), error, error_detail, cancel_reason, updated, op["operation_id"]),
        )
        if state == "done":
            self._cleanup_frozen_binaries(op["operation_id"])
        return dict(op, state=state, error_code=error, error_detail=error_detail, cancel_reason=cancel_reason, updated_at=updated)

    def _cleanup_frozen_binaries(self, operation_id):
        folder = self.inputs / operation_id
        try:
            if not folder.is_dir():
                return
            for path in folder.iterdir():
                if path.suffix in (".bin", ".mp4"):
                    path.unlink(missing_ok=True)
        except OSError as exc:
            self.studio.log(f"冻结素材清理失败 ({type(exc).__name__})")

    def _held_gpus(self):
        valid = {gpu["id"] for gpu in GPUS}
        held = []
        report = self.studio.colab.status_report(blocking=False) if hasattr(self.studio.colab, "status_report") else {}
        for session in (report.get("sessions") if isinstance(report, dict) else None) or ():
            gpu = str(session.get("gpu") or "").split()[0].upper()
            if gpu in valid and gpu not in held:
                held.append(gpu)
        if not held and (active := str(getattr(self.studio, "active_gpu", "") or "")):
            for part in active.split(","):
                gpu = part.strip().split()[0].upper() if part.strip() else ""
                if gpu in valid and gpu not in held:
                    held.append(gpu)
        return held

    def _schedule_auto_retry(self, operation_id: str, item_key: str, job_id: str, *, held_only: bool = False):
        if not job_id:
            return
        claim = (operation_id, item_key, job_id)
        with self._auto_retry_lock:
            if claim in self._auto_retried:
                return
            self._auto_retried.add(claim)

        def _run():
            try:
                with self.store.transaction() as db:
                    row = db.execute(
                        "SELECT state, job_id, retry_count FROM operation_items WHERE operation_id=? AND item_key=?",
                        (operation_id, item_key),
                    ).fetchone()
                if not row or row["state"] != "failed" or row["job_id"] != job_id or int(row["retry_count"] or 0) >= 1:
                    return
                self.studio.log(f"操作 {operation_id} 项 #{item_key} 触发自动重试（retry_once）")
                self.retry(operation_id, [item_key], held_only=held_only)
            except Exception as exc:
                self.studio.log(f"操作 {operation_id} 自动重试失败：{exc}")

        threading.Thread(target=_run, name=f"op-retry-{operation_id[-6:]}", daemon=True).start()

    def _schedule_auto_retries(self, candidates: list[tuple[str, str, str, bool]]):
        for op_id, item_key, job_id, held_only in candidates:
            self._schedule_auto_retry(op_id, item_key, job_id, held_only=held_only)

    def record_terminal(self, job):
        state = JOB_STATES.get(job.get("status"))
        jid = job["id"]
        if state not in TERMINAL or not re.fullmatch(r"j[a-f0-9]{24}", jid):
            return
        pending_retries: list[tuple[str, str, str, bool]] = []
        held_only = bool((job.get("payload") or {}).get("held_only"))
        try:
            with self.store.transaction() as db:
                rid = job.get("round_id")
                err_text = job.get("error") or ""
                if state == "failed" and not rid and "服务重启" in err_text:
                    if asset := self._gallery_result(jid):
                        state, rid = "done", asset["id"]
                if row := self._item_update(db, jid, state, rid, error_detail=err_text):
                    op, items = self._rows(db, row["operation_id"])
                    self._aggregate(db, op, items)
                    if state == "failed" and op.get("retry_once") and int(row["retry_count"] or 0) < 1:
                        pending_retries.append((row["operation_id"], row["item_key"], jid, held_only))
                elif state == "failed":
                    # _reconcile may have persisted the failed status before record_terminal ran.
                    existing = db.execute(
                        "SELECT operation_id, item_key, retry_count FROM operation_items WHERE job_id=? AND state='failed'",
                        (jid,),
                    ).fetchone()
                    if existing and int(existing["retry_count"] or 0) < 1:
                        op_row = db.execute(
                            "SELECT retry_once FROM operations WHERE operation_id=?",
                            (existing["operation_id"],),
                        ).fetchone()
                        if op_row and op_row["retry_once"]:
                            pending_retries.append((existing["operation_id"], existing["item_key"], jid, held_only))
        except (sqlite3.Error, OSError) as exc:
            self.studio.log(f"操作状态写入失败 ({type(exc).__name__})")
        self._schedule_auto_retries(pending_retries)

    def _gallery_result(self, job_id):
        return next((asset for asset in self.gallery.list()["rounds"] if asset.get("job_id") == job_id), None)

    def _reconcile(self, db, operation_id, *, retry_queue: list[tuple[str, str, str, bool]] | None = None):
        op, items = self._rows(db, operation_id)
        for item in items:
            if item["state"] not in ACTIVE or not item["job_id"]:
                continue
            job = self.studio.find_job(item["job_id"])
            state = JOB_STATES.get(job["status"], "unknown") if job else "unknown"
            err_text = (job.get("error") or "") if job else ""
            if not job or (state == "failed" and not job.get("round_id") and "服务重启" in err_text):
                recovered = self._gallery_result(item["job_id"])
                if recovered:
                    job, state, err_text = {"round_id": recovered["id"]}, "done", ""
            rid = job.get("round_id") if job else None
            detail = _clean_error_detail(err_text) if state == "failed" else None
            if state != item["state"] or rid != item["round_id"] or detail != item.get("error_detail"):
                self._item_update(db, item["job_id"], state, rid, error_detail=err_text)
                item.update(
                    state=state,
                    round_id=rid,
                    error="internal_error" if state == "failed" else None,
                    error_detail=detail,
                    updated_at=_now(),
                )
            if (retry_queue is not None and state == "failed" and op.get("retry_once")
                    and int(item.get("retry_count") or 0) < 1 and item.get("job_id")):
                retry_queue.append((
                    operation_id,
                    item["item_key"],
                    item["job_id"],
                    bool((job or {}).get("held_only")),
                ))
        if any(item["updated_at"] > op["updated_at"] for item in items) or _state(items) != op["state"]:
            op = self._aggregate(db, op, items)
        return op, items

    def _public(self, op, items):
        p = json.loads(items[0]["frozen_input_json"])
        model = p.get("model")
        if p["mode"] == "video":
            model = next((item["label"] for item in VIDEO_MODELS if item["id"] == model), model or "MiniMax-H3")
        elif p.get("comfy"):
            model = p["comfy"]["diffusion"]["basename"]
        else:
            model = next((item["label"] for item in IMAGE_MODELS if item["id"] == model), model)
        results = []
        for item in items:
            if rid := item["round_id"]:
                asset = self.gallery.get(rid)
                if asset:
                    suffix = "/thumb" if asset.get("has_thumb") else ""
                    results.append({"id": rid, "thumb": f"api/rounds/{rid}{suffix}", "label": str(asset.get("prompt") or "")[:80]})
        return {
            **{k: op[k] for k in ("operation_id", "scope_key", "state", "created_at", "updated_at")},
            "kind": p["mode"], "total": len(items), "done": sum(item["state"] == "done" for item in items),
            "model": model, "width": p["width"], "height": p["height"], "num_frames": p.get("num_frames"),
            "references": json.loads(op["frozen_refs_json"])["references"], "results": results,
            "items": [
                {k: item[k] for k in ("item_key", "seq", "job_id", "state", "round_id")}
                | {
                    "error_code": item["error"],
                    "error_detail": item.get("error_detail"),
                    "retry_count": int(item.get("retry_count") or 0),
                }
                for item in items
            ],
            "needs_compute": not self.studio.colab.has_credentials(),
            "error_code": op.get("error_code"),
            "error_detail": op.get("error_detail"),
            "cancel_reason": op.get("cancel_reason"),
        }

    def get(self, operation_id, *, scope=None):
        pending_retries: list[tuple[str, str, str, bool]] = []
        with self.studio._lock, self.store.transaction() as db:
            op, items = self._reconcile(db, operation_id, retry_queue=pending_retries)
            if scope is not None and scope != op["scope_key"]:
                raise HarnessError("not_found", details={"reason": "scope_mismatch", "operation_id": operation_id})
            result = self._public(op, items)
        self._schedule_auto_retries(pending_retries)
        return result

    def list(self, scope=None, limit=24, *, offset=0, status=None):
        pending_retries: list[tuple[str, str, str, bool]] = []
        with self.studio._lock, self.store.transaction() as db:
            if status:
                # Refresh non-terminal operations so live transitions (e.g. queued -> running)
                # are persisted before filtering and paginating by state.
                active_rows = db.execute(
                    """SELECT operation_id FROM operations
                       WHERE (? IS NULL OR scope_key=?) AND state IN ('queued','running','unknown','partial')""",
                    (scope, scope),
                ).fetchall()
                for row in active_rows:
                    self._reconcile(db, row["operation_id"], retry_queue=pending_retries)
                rows = db.execute(
                    """SELECT operation_id FROM operations WHERE (? IS NULL OR scope_key=?) AND state=?
                       ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?""",
                    (scope, scope, status, limit, offset),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT operation_id FROM operations WHERE (? IS NULL OR scope_key=?)
                       ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?""",
                    (scope, scope, limit, offset),
                ).fetchall()
            result = [self._public(*self._reconcile(db, row["operation_id"], retry_queue=pending_retries)) for row in rows]
        self._schedule_auto_retries(pending_retries)
        return result

    def for_job(self, job_id, *, scope=None):
        with self.store.transaction() as db:
            row = db.execute("SELECT operation_id FROM operation_items WHERE job_id=?", (job_id,)).fetchone()
        return self.get(row["operation_id"], scope=scope) if row else None

    def approve(self, operation_id, *, grab=None, wait_for_gpu=False, held_only=False):
        return self._submit(operation_id, grab=grab, wait_for_gpu=wait_for_gpu, held_only=held_only)

    def retry(self, operation_id, item_keys=None, *, grab=None, wait_for_gpu=False, held_only=False):
        return self._submit(operation_id, retry=True, item_keys=item_keys, grab=grab,
                            wait_for_gpu=wait_for_gpu, held_only=held_only)

    def reopen(self, operation_id, item_keys=None):
        """Reopen canceled/failed items back to awaiting_approval so the card can be confirmed again."""
        with self.studio._lock, self.gallery._lock:
            with self.store.transaction() as db:
                op, items = self._reconcile(db, operation_id)
                targets = [
                    i for i in items
                    if i["state"] in {"canceled", "failed"} and (item_keys is None or i["item_key"] in item_keys)
                ]
                if not targets:
                    return self._public(op, items)
                self._ensure_frozen_inputs(op, operation_id)
                now = _now()
                db.executemany(
                    "UPDATE operation_items SET state='awaiting_approval',job_id=NULL,error=NULL,error_detail=NULL,updated_at=? "
                    "WHERE operation_id=? AND item_key=?",
                    ((now, operation_id, item["item_key"]) for item in targets),
                )
                db.execute("UPDATE operations SET cancel_reason=NULL WHERE operation_id=?", (operation_id,))
                op, items = self._rows(db, operation_id)
                self._aggregate(db, op, items)
            self.studio.log(f"操作 {operation_id} 已重新打开待确认（{len(targets)} 项）")
            return self.get(operation_id)

    def _ensure_frozen_inputs(self, op, operation_id):
        frozen = json.loads(op["frozen_refs_json"])
        folder = self.inputs / operation_id
        need_refs = any(not (folder / f"image{i}.bin").is_file() for i in range(frozen["count"]))
        need_last = frozen["last"] and not (folder / "last.bin").is_file()
        need_video = frozen["video"] and not (folder / "video.mp4").is_file()
        if not (need_refs or need_last or need_video):
            return
        spec = json.loads(op["spec_json"])
        mask_id = spec.pop("mask_id", None)
        _, refs, last, video = self._sources(spec, mask_id)
        self._freeze(operation_id, refs, last, video)

    def _submit(self, operation_id, *, retry=False, item_keys=None, grab=None, wait_for_gpu=False, held_only=False):
        studio = self.studio
        if grab is not None:
            try:
                grab = normalize_grab(grab)
            except ValueError as exc:
                raise HarnessError("invalid_argument", message=str(exc)) from exc
        # An approval can race a cancel, retry or another approval. Only the
        # frozen inputs are read optimistically; reconcile the states again below.
        with self.store.transaction() as db:
            _, frozen_items = self._rows(db, operation_id)
        preflight_states = {"failed", "canceled", "queued", "running", "unknown"} if retry else {"awaiting_approval"}
        checks = studio.prefetch_lora_checks(json.loads(i["frozen_input_json"]) for i in frozen_items
                                            if i["state"] in preflight_states and (item_keys is None or i["item_key"] in item_keys))
        with studio._lock, self.gallery._lock:
            with self.store.transaction() as db:
                op, items = self._reconcile(db, operation_id)
            if item_keys is not None and (len(set(item_keys)) != len(item_keys) or set(item_keys) - {i["item_key"] for i in items}):
                raise HarnessError("invalid_argument")
            target_states = {"failed", "canceled"} if retry else {"awaiting_approval"}
            targets = [i for i in items if i["state"] in target_states and (item_keys is None or i["item_key"] in item_keys)]
            if not targets:
                return self._public(op, items)
            if not studio.colab.has_credentials():
                raise HarnessError("colab_unauthed")
            if len(studio._queue) + len(targets) > LIMITS["queue_max"]:
                raise HarnessError("queue_full")
            if retry:
                try:
                    self._ensure_frozen_inputs(op, operation_id)
                except HarnessError:
                    raise
                except OSError as exc:
                    raise HarnessError("media_invalid") from exc
            frozen = json.loads(op["frozen_refs_json"])
            folder = self.inputs / operation_id
            try:
                refs = [(folder / f"image{i}.bin").read_bytes() for i in range(frozen["count"])]
                last = (folder / "last.bin").read_bytes() if frozen["last"] else None
                video = folder / "video.mp4" if frozen["video"] else None
                if video and not video.is_file():
                    raise FileNotFoundError
            except OSError as exc:
                raise HarnessError("media_invalid") from exc
            # Only legacy allocation uses the cached GPU name as a preference.
            held = [] if held_only or grab is not None or wait_for_gpu or studio._grabbing else self._held_gpus()
            jobs = []
            for item in targets:
                payload = dict(json.loads(item["frozen_input_json"]), operation_id=operation_id)
                if held_only:
                    payload["held_only"] = True
                elif held:
                    preferred = payload.get("gpu")
                    pool = [preferred, *(g for g in held if g != preferred)] if preferred in held else list(held)
                    payload.update(gpu=pool[0], gpu_pool=pool)
                jobs.append(("j" + secrets.token_hex(12), payload))
            # Commit the reserved IDs before crossing into the durable queue. An ambiguous
            # restart reconciles those IDs and leaves unverified items unknown.
            with self.store.transaction() as db:
                for item, (job_id, _) in zip(targets, jobs, strict=True):
                    next_retries = int(item.get("retry_count") or 0) + (1 if retry else 0)
                    db.execute(
                        """UPDATE operation_items SET job_id=?,state='unknown',error=NULL,error_detail=NULL,retry_count=?,updated_at=?
                           WHERE operation_id=? AND item_key=?""",
                        (job_id, next_retries, _now(), operation_id, item["item_key"]),
                    )
                if retry:
                    db.execute("UPDATE operations SET cancel_reason=NULL WHERE operation_id=?", (operation_id,))
                self._aggregate(db, *self._rows(db, operation_id))
            try:
                studio.enqueue_frozen(jobs, refs, last, video, lora_checks=checks, grab=grab, wait_for_gpu=wait_for_gpu)
            except (StateConflict, ValueError, OSError) as exc:
                # The batch writer rolls back on an unsuccessful durable enqueue.
                with self.store.transaction() as db:
                    for item in targets:
                        db.execute(
                            """UPDATE operation_items SET job_id=?,state=?,error=?,error_detail=?,retry_count=?,updated_at=?
                               WHERE operation_id=? AND item_key=?""",
                            (
                                item["job_id"], item["state"], item["error"], item.get("error_detail"),
                                int(item.get("retry_count") or 0), _now(), operation_id, item["item_key"],
                            ),
                        )
                    self._aggregate(db, *self._rows(db, operation_id))
                if isinstance(exc, LoraMismatch):
                    raise HarnessError("invalid_argument", message=str(exc), details={"fields": ["loras"]}) from exc
                if isinstance(exc, StateConflict):
                    raise HarnessError("busy", message=str(exc)) from exc
                code = "media_invalid" if isinstance(exc, ValueError) else "internal_error"
                raise HarnessError(code) from exc
            return self.get(operation_id)

    def cancel(self, operation_id, *, reason: str = "user_canceled"):
        with self.studio._lock:
            with self.store.transaction() as db:
                op, items = self._reconcile(db, operation_id)
                cancelable = [item["item_key"] for item in items if item["state"] in {"awaiting_approval", "unknown"}]
                if cancelable:
                    now = _now()
                    db.executemany(
                        "UPDATE operation_items SET state='canceled',updated_at=? WHERE operation_id=? AND item_key=?",
                        ((now, operation_id, key) for key in cancelable),
                    )
                    db.execute("UPDATE operations SET cancel_reason=? WHERE operation_id=?", (reason, operation_id))
                    op, items = self._rows(db, operation_id)
                    self._aggregate(db, op, items)
                elif any(item["state"] in {"queued", "running"} for item in items):
                    db.execute("UPDATE operations SET cancel_reason=? WHERE operation_id=?", (reason, operation_id))
            canceled_jobs = 0
            for item in items:
                if item["state"] in {"queued", "running"} and item["job_id"]:
                    if self.studio.cancel_job(item["job_id"]):
                        canceled_jobs += 1
            self.studio.log(f"操作 {operation_id} 已取消（原因：{reason}，待确认项 {len(cancelable)}，活跃任务 {canceled_jobs}）")
            return self.get(operation_id)
