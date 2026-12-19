"""Approval, frozen job inputs and lock-free reconciliation with the Studio queue."""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import random
import re
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from ..generation.job_identity import reserve_job_id
from ..errors import StateConflict
from ..generation.catalog import GPUS, IMAGE_MODELS, LIMITS, VIDEO_MODELS
from ..generation.lora_compat import LoraMismatch
from ..generation.parameters import normalize_grab
from ..generation.video_reference import probe_reference_video
from ..media import image_thumbnail
from .harness_errors import HarnessError, HarnessErrorCode
from .harness_paths import private_dir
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
    model_config = ConfigDict(extra="forbid")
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


@dataclass
class _OpenedSource:
    source_id: str
    path: Path
    fd: int
    label: str


@dataclass
class _SourceSnapshot:
    payload: dict
    refs: list[_OpenedSource]
    last: _OpenedSource | None
    video: _OpenedSource | None

    def close(self) -> None:
        handles = [*self.refs, *([self.last] if self.last else []), *([self.video] if self.video else [])]
        for handle in handles:
            if handle.fd >= 0:
                try:
                    os.close(handle.fd)
                except OSError:
                    pass
                handle.fd = -1


@dataclass
class _PreparedImage:
    source_id: str
    data: bytes
    label: str
    sha256: str


@dataclass
class _PreparedVideo:
    source_path: Path
    staged_path: Path
    sha256: str
    temp_dir: Path

    def cleanup(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def _now() -> int:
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


_MAX_VERIFY_PIXELS = 50_000_000


def _verify_image_bytes(raw: bytes) -> bytes:
    max_pixels = (
        min(_MAX_VERIFY_PIXELS, Image.MAX_IMAGE_PIXELS)
        if isinstance(Image.MAX_IMAGE_PIXELS, int) and Image.MAX_IMAGE_PIXELS > 0
        else _MAX_VERIFY_PIXELS
    )
    try:
        if not 0 < len(raw) <= LIMITS["upload_max_mb"] * 1048576:
            raise ValueError("size")
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > max_pixels:
                raise ValueError("pixels")
            img.verify()
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > max_pixels:
                raise ValueError("pixels")
            img.load()
        return raw
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise HarnessError("media_invalid") from exc


def _read_fd_bounded(fd: int, max_bytes: int) -> bytes:
    try:
        st = os.fstat(fd)
        if not 0 < st.st_size <= max_bytes:
            raise ValueError("size")
        chunks: list[bytes] = []
        total = 0
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("size")
            chunks.append(chunk)
        if total <= 0:
            raise ValueError("empty")
        return b"".join(chunks)
    except (OSError, ValueError) as exc:
        raise HarnessError("media_invalid") from exc


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(131072):
            hasher.update(chunk)
    return hasher.hexdigest()


def _copy_video_fd_to_temp(fd: int, max_bytes: int, parent: Path) -> tuple[Path, Path, str]:
    private_dir(parent)
    temp_dir = Path(tempfile.mkdtemp(prefix=".op-video-", dir=parent))
    dest = temp_dir / "video.mp4"
    hasher = hashlib.sha256()
    try:
        st = os.fstat(fd)
        if not 0 < st.st_size <= max_bytes:
            raise ValueError("size")
        os.lseek(fd, 0, os.SEEK_SET)
        total = 0
        with open(dest, "wb") as out:
            while True:
                chunk = os.read(fd, 131072)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("size")
                hasher.update(chunk)
                out.write(chunk)
        if total <= 0:
            raise ValueError("empty")
        dest.chmod(0o600)
        return temp_dir, dest, hasher.hexdigest()
    except (OSError, ValueError) as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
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
        self.events = None
        self.inputs = store.path.parent / "operation-inputs"
        self._op_locks_guard = threading.Lock()
        self._op_locks: dict[str, list] = {}
        self._auto_retry_lock = threading.Lock()
        self._auto_retry_inflight: set[tuple[str, str, str]] = set()
        self._retry_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="op-retry")
        self._closed = False
        if getattr(studio, "is_operation_job_active", None) is None:
            studio.is_operation_job_active = self.is_job_active

    def _publish_op(self, public_op: dict | None) -> None:
        events = self.events
        if events is None or not isinstance(public_op, dict):
            return
        try:
            events.publish("operation", public_op, key=public_op.get("operation_id"))
        except Exception:
            pass

    def is_job_active(self, operation_id: str, job_id: str) -> bool:
        """Return True iff SQLite still considers `job_id` an active item job for `operation_id`."""
        if not operation_id or not job_id:
            return False
        with self.store.transaction() as db:
            row = db.execute(
                """SELECT i.state
                   FROM operation_items i
                   INNER JOIN operations o ON o.operation_id = i.operation_id
                   WHERE i.operation_id = ? AND i.job_id = ?""",
                (operation_id, job_id),
            ).fetchone()
        return bool(row is not None and row["state"] in ACTIVE)

    def reconcile_studio_queue(self) -> list[str]:
        """Cancel queued operation-owned Studio jobs whose SQLite reservation/ownership is no longer active."""
        reconcile = getattr(self.studio, "reconcile_operation_queue", None)
        if callable(reconcile):
            return reconcile(self.is_job_active)
        with self.studio._lock:
            candidates = [
                (op_id, str(j["id"]))
                for j in self.studio._queue
                if isinstance((op_id := (j.get("payload") or {}).get("operation_id")), str) and op_id
            ]
        canceled: list[str] = []
        for op_id, jid in candidates:
            if not self.is_job_active(op_id, jid) and self.studio.remove_queued(jid):
                canceled.append(jid)
        return canceled

    @staticmethod
    def _enqueue_accepts_before_commit(studio) -> bool:
        fn = getattr(studio, "enqueue_frozen", None)
        if fn is None:
            return False
        side_effect = getattr(fn, "side_effect", None)
        if callable(side_effect):
            try:
                if "before_commit" in inspect.signature(side_effect).parameters:
                    return True
            except (TypeError, ValueError):
                pass
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        if "before_commit" in params:
            return True
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            cls_fn = getattr(type(studio), "enqueue_frozen", None)
            if cls_fn is not None and cls_fn is not fn:
                try:
                    cls_params = inspect.signature(cls_fn).parameters
                except (TypeError, ValueError):
                    return True
                return "before_commit" in cls_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in cls_params.values()
                )
            return True
        return False

    def shutdown(self) -> None:
        with self._auto_retry_lock:
            self._closed = True
        self._retry_executor.shutdown(wait=False)

    @contextmanager
    def _op_lock(self, operation_id: str):
        """Ref-counted per-operation mutex (Rank 5; acquire before ranked locks, release before blocking I/O)."""
        with self._op_locks_guard:
            entry = self._op_locks.get(operation_id)
            if entry is None:
                entry = [threading.RLock(), 0]
                self._op_locks[operation_id] = entry
            entry[1] += 1
            lock = entry[0]
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._op_locks_guard:
                entry[1] -= 1
                if entry[1] <= 0 and self._op_locks.get(operation_id) is entry:
                    self._op_locks.pop(operation_id, None)

    def create_mask(self, body: MaskInput):
        data = body.model_dump()
        if sum(len(stroke["points"]) for stroke in data["strokes"]) > 12000:
            raise HarnessError("invalid_argument")
        fd = -1
        try:
            with self.gallery._lock:
                path = round_media(self.gallery, data["source_id"], "image")
                try:
                    fd = os.open(path, os.O_RDONLY)
                except OSError as exc:
                    raise HarnessError("media_invalid") from exc
            # Verify image bytes completely unlocked (no Pillow decode under gallery._lock).
            raw = _read_fd_bounded(fd, LIMITS["upload_max_mb"] * 1048576)
            _verify_image_bytes(raw)
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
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

    # ── 3-phase source snapshot & unlocked media preparation ───────────

    def _snapshot_sources(self, payload: dict, mask_id: str | None) -> _SourceSnapshot:
        """Phase 1: capture immutable file descriptors and labels under short ranked locks (no Pillow/ffprobe)."""
        studio, gallery = self.studio, self.gallery
        p = dict(payload)
        mode = p["mode"]
        if mask_id:
            if mode != "image" or p.get("chain") or p.get("reference_round_ids"):
                raise HarnessError("invalid_argument")
            mask = self.get_mask(mask_id)
            p.update(edit_mask={k: mask[k] for k in ("source_id", "strokes")}, has_image=True)

        opened_refs: list[_OpenedSource] = []
        opened_last: _OpenedSource | None = None
        opened_video: _OpenedSource | None = None

        def open_handle(source_id: str, path: Path | None) -> _OpenedSource:
            if not path:
                raise HarnessError("media_invalid")
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError as exc:
                raise HarnessError("media_invalid") from exc
            record = gallery.get(source_id) if gallery.valid_id(source_id) else None
            label = str((record or {}).get("prompt") or "")[:80]
            return _OpenedSource(source_id=source_id, path=path, fd=fd, label=label)

        try:
            with studio._lock, gallery._lock:
                refs: list[tuple[str, Path | None]] = []
                last_spec: tuple[str, Path | None] | None = None
                video_path: Path | None = None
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
                    last_spec = (
                        rid or current["last"]["source"].removeprefix("round:"),
                        round_media(gallery, rid, "image") if rid else studio.ref_file("last"),
                    )
                if task := p.get("video_task"):
                    rid, slot = p.pop("video_round_id", None), p.pop("video_reference_id", None)
                    if rid:
                        video_path, source = round_media(gallery, rid, "video"), f"round:{rid}"
                    else:
                        report = current.get("video")
                        slot = slot or (report and report["id"])
                        video_path = studio.video_ref_file(slot)
                        source = report["source"] if report and report["id"] == slot else ""
                    if not video_path:
                        raise HarnessError("media_invalid")
                    if task == "motion" and not refs:
                        raise HarnessError("media_invalid")
                    p["video_reference_source"] = source
                    p["has_video"] = True
                if len(refs) > 1 and p.get("engine") == "comfyui" and p["comfy"]["template"] != "qwen-image-2.1":
                    raise HarnessError("media_invalid")
                if any(not path for _, path in refs):
                    raise HarnessError("media_invalid")
                p.update(has_image=bool(refs), ref_count=len(refs))

                for rid, path in refs:
                    opened_refs.append(open_handle(rid or "", path))
                if last_spec is not None:
                    opened_last = open_handle(last_spec[0] or "", last_spec[1])
                if video_path is not None:
                    opened_video = open_handle("", video_path)
            return _SourceSnapshot(payload=p, refs=opened_refs, last=opened_last, video=opened_video)
        except Exception:
            _SourceSnapshot(payload=p, refs=opened_refs, last=opened_last, video=opened_video).close()
            raise

    def _prepare_sources_unlocked(
        self, snapshot: _SourceSnapshot
    ) -> tuple[dict, list[_PreparedImage], _PreparedImage | None, _PreparedVideo | None]:
        """Phase 2: decode/verify images, hash inputs, copy & ffprobe video completely unlocked."""
        max_img_bytes = LIMITS["upload_max_mb"] * 1048576
        max_vid_bytes = LIMITS["video_upload_max_mb"] * 1048576
        prepared_refs: list[_PreparedImage] = []
        prepared_last: _PreparedImage | None = None
        prepared_video: _PreparedVideo | None = None
        try:
            for item in snapshot.refs:
                raw = _verify_image_bytes(_read_fd_bounded(item.fd, max_img_bytes))
                prepared_refs.append(_PreparedImage(
                    source_id=item.source_id,
                    data=raw,
                    label=item.label,
                    sha256=hashlib.sha256(raw).hexdigest(),
                ))
            if snapshot.last is not None:
                raw_last = _verify_image_bytes(_read_fd_bounded(snapshot.last.fd, max_img_bytes))
                prepared_last = _PreparedImage(
                    source_id=snapshot.last.source_id,
                    data=raw_last,
                    label=snapshot.last.label,
                    sha256=hashlib.sha256(raw_last).hexdigest(),
                )
            if snapshot.video is not None:
                temp_dir, staged_path, digest = _copy_video_fd_to_temp(snapshot.video.fd, max_vid_bytes, self.inputs)
                prepared_video = _PreparedVideo(
                    source_path=snapshot.video.path,
                    staged_path=staged_path,
                    sha256=digest,
                    temp_dir=temp_dir,
                )
                try:
                    probe_reference_video(staged_path)
                except (OSError, ValueError) as exc:
                    raise HarnessError("media_invalid") from exc
            return snapshot.payload, prepared_refs, prepared_last, prepared_video
        except Exception:
            if prepared_video is not None:
                prepared_video.cleanup()
            raise
        finally:
            snapshot.close()

    def _stage_frozen_unlocked(
        self,
        operation_id: str,
        refs: list[_PreparedImage],
        last: _PreparedImage | None,
        video: _PreparedVideo | None,
    ) -> tuple[dict, Path | None]:
        """Write frozen binaries and Pillow thumbnails into a private temp staging directory (unlocked)."""
        if not (refs or last or video):
            return {"count": 0, "last": False, "video": False, "references": [], "digests": {"images": [], "last": None, "video": None}}, None
        base = private_dir(self.inputs)
        stage_dir = private_dir(base / f".stage-{operation_id}-{secrets.token_hex(4)}")
        pictures = []
        try:
            slots = [*((f"image{n}", img) for n, img in enumerate(refs)), *([("last", last)] if last else [])]
            for slot, img in slots:
                file_path = stage_dir / f"{slot}.bin"
                file_path.write_bytes(img.data)
                file_path.chmod(0o600)
                thumb_path = stage_dir / f"{slot}.jpg"
                with Image.open(io.BytesIO(img.data)) as pil_img:
                    image_thumbnail(pil_img, thumb_path)
                thumb_path.chmod(0o600)
                pictures.append({
                    "id": slot,
                    "label": img.label,
                    "thumb": f"api/workflows/agent/operations/{operation_id}/refs/{slot}",
                })
            if video is not None:
                dest_vid = stage_dir / "video.mp4"
                os.replace(video.staged_path, dest_vid)
                dest_vid.chmod(0o600)
            frozen = {
                "count": len(refs),
                "last": bool(last),
                "video": bool(video),
                "references": pictures,
                "digests": {
                    "images": [{"id": img.source_id, "sha256": img.sha256} for img in refs],
                    "last": {"id": last.source_id, "sha256": last.sha256} if last else None,
                    "video": {"sha256": video.sha256} if video else None,
                },
            }
            return frozen, stage_dir
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    @staticmethod
    def _has_complete_digests(frozen: dict) -> bool:
        count = frozen.get("count", 0)
        if type(count) is not int or count < 0:
            return False
        has_last = bool(frozen.get("last"))
        has_video = bool(frozen.get("video"))
        if count == 0 and not has_last and not has_video:
            return True
        digests = frozen.get("digests")
        if not isinstance(digests, dict):
            return False
        if count > 0:
            images = digests.get("images")
            if not isinstance(images, list) or len(images) != count:
                return False
            if any(not isinstance(item, dict) or not isinstance(item.get("sha256"), str) or not item["sha256"] for item in images):
                return False
        if has_last:
            last = digests.get("last")
            if not isinstance(last, dict) or not isinstance(last.get("sha256"), str) or not last["sha256"]:
                return False
        if has_video:
            video = digests.get("video")
            if not isinstance(video, dict) or not isinstance(video.get("sha256"), str) or not video["sha256"]:
                return False
        return True

    @staticmethod
    def _digests_match(expected: dict, refs: list[_PreparedImage], last: _PreparedImage | None, video: _PreparedVideo | None) -> bool:
        exp_images = expected.get("images")
        if not isinstance(exp_images, list) or len(exp_images) != len(refs):
            return False
        for exp, actual in zip(exp_images, refs, strict=True):
            if not isinstance(exp, dict) or not isinstance(exp.get("sha256"), str) or exp["sha256"] != actual.sha256:
                return False
        exp_last = expected.get("last")
        if exp_last is None:
            if last is not None:
                return False
        else:
            if last is None or not isinstance(exp_last, dict) or not isinstance(exp_last.get("sha256"), str) or exp_last["sha256"] != last.sha256:
                return False
        exp_video = expected.get("video")
        if exp_video is None:
            if video is not None:
                return False
        else:
            if video is None or not isinstance(exp_video, dict) or not isinstance(exp_video.get("sha256"), str) or exp_video["sha256"] != video.sha256:
                return False
        return True

    def _ensure_frozen_inputs_unlocked(self, op: dict, operation_id: str) -> None:
        """Verify present frozen binaries against persisted digests and reconstruct missing ones UNLOCKED."""
        frozen = json.loads(op["frozen_refs_json"])
        folder = self.inputs / operation_id
        has_digests = self._has_complete_digests(frozen)
        digests = frozen.get("digests") if has_digests and isinstance(frozen.get("digests"), dict) else None

        need_refs = False
        for i in range(frozen["count"]):
            path = folder / f"image{i}.bin"
            if not path.is_file():
                need_refs = True
                continue
            if digests is not None:
                expected = digests["images"][i]["sha256"]
                if _file_sha256(path) != expected:
                    raise HarnessError(
                        "media_invalid",
                        message="冻结参考图内容校验失败，请重新发起生成确认",
                        details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": f"image{i}"},
                    )

        need_last = False
        if frozen["last"]:
            last_path = folder / "last.bin"
            if not last_path.is_file():
                need_last = True
            elif digests is not None:
                expected = digests["last"]["sha256"]
                if _file_sha256(last_path) != expected:
                    raise HarnessError(
                        "media_invalid",
                        message="冻结尾帧内容校验失败，请重新发起生成确认",
                        details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": "last"},
                    )

        need_video = False
        if frozen["video"]:
            video_path = folder / "video.mp4"
            if not video_path.is_file():
                need_video = True
            elif digests is not None:
                expected = digests["video"]["sha256"]
                if _file_sha256(video_path) != expected:
                    raise HarnessError(
                        "media_invalid",
                        message="冻结参考视频内容校验失败，请重新发起生成确认",
                        details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": "video"},
                    )

        if not (need_refs or need_last or need_video):
            return
        if not has_digests:
            # Legacy v0.10.0 records without content digests MUST fail closed instead of substituting current slots.
            raise HarnessError(
                "media_invalid",
                message="原始冻结素材已缺失且缺少内容摘要校验，请重新发起生成确认",
                details={"reason": "frozen_input_unverifiable", "operation_id": operation_id},
            )
        spec = json.loads(op["spec_json"])
        mask_id = spec.pop("mask_id", None)
        snapshot = self._snapshot_sources(spec, mask_id)
        _, refs, last, video = self._prepare_sources_unlocked(snapshot)
        try:
            expected_digests = frozen["digests"]
            if not self._digests_match(expected_digests, refs, last, video):
                raise HarnessError(
                    "media_invalid",
                    details={"reason": "frozen_input_changed", "operation_id": operation_id},
                )
            _, stage_dir = self._stage_frozen_unlocked(operation_id, refs, last, video)
            if stage_dir is not None:
                dest_dir = private_dir(folder)
                try:
                    for entry in stage_dir.iterdir():
                        target = dest_dir / entry.name
                        if not target.is_file():
                            os.replace(entry, target)
                finally:
                    shutil.rmtree(stage_dir, ignore_errors=True)
        finally:
            if video is not None:
                video.cleanup()

    def prepare(self, payload, mask_id=None):
        snapshot = self._snapshot_sources(payload, mask_id)
        p, refs, last, video = self._prepare_sources_unlocked(snapshot)
        try:
            video_path = video.source_path if video is not None else None
            return (
                p,
                [(img.source_id, img.data) for img in refs],
                (last.source_id, last.data) if last is not None else None,
                video_path,
            )
        finally:
            if video is not None:
                video.cleanup()

    def ref_thumb(self, operation_id, slot):
        path = self.inputs / operation_id / (slot + ".jpg")
        if re.fullmatch(OPERATION_ID, operation_id) and re.fullmatch(r"image[0-5]|last", slot) and path.is_file():
            with self.store.transaction() as db:
                if db.execute("SELECT 1 FROM operations WHERE operation_id=?", (operation_id,)).fetchone():
                    return path
        raise HarnessError("not_found", details={"reason": "ref_thumb_not_found", "operation_id": operation_id, "slot": slot})

    def _lookup_existing_db(self, db, scope: str, tool: str, key: str, fingerprint: str, *, retire_canceled: bool) -> str | None:
        existing = db.execute(
            "SELECT operation_id, spec_hash, state FROM operations WHERE scope_key=? AND tool=? AND idempotency_key=?",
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
        return existing["operation_id"]

    def create(self, scope, key, payload, mask_id=None, *, retry_once: bool = False):
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", key):
            raise HarnessError("invalid_argument", details={"fields": ["idempotency_key"], "reason": "提交生成需要有效的幂等键（1–96 字符）"})
        if not re.fullmatch(SCOPE_KEY, scope):
            raise HarnessError("invalid_argument")
        mode = payload["mode"]
        tool = OPERATION_TOOLS[mode]
        spec = dict(payload, mask_id=mask_id)
        fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()

        # Fast-path idempotency check outside locks.
        with self.store.transaction() as db:
            existing_oid = self._lookup_existing_db(db, scope, tool, key, fingerprint, retire_canceled=False)
        if existing_oid is not None:
            return self.get(existing_oid)

        # Phase 2 (unlocked): resolve LoRAs, snapshot sources, verify/probe media, and stage binaries + thumbnails.
        resolved_loras = None
        if payload.get("loras"):
            try:
                resolved_loras = self.studio.resolve_loras(payload)
            except LoraMismatch as exc:
                raise HarnessError("invalid_argument", message=str(exc), details={"fields": ["loras"]}) from exc

        operation_id = "op_" + secrets.token_hex(12)
        snapshot = self._snapshot_sources(payload, mask_id)
        p, refs, last, video = self._prepare_sources_unlocked(snapshot)
        stage_dir: Path | None = None
        published_dir: Path | None = None
        try:
            if resolved_loras is not None:
                p["loras"] = resolved_loras
            frozen, stage_dir = self._stage_frozen_unlocked(operation_id, refs, last, video)
        finally:
            if video is not None:
                video.cleanup()

        # Phase 3 (commit): short SQLite transaction + atomic directory publish.
        if stage_dir is not None:
            try:
                os.utime(stage_dir, None)
            except OSError:
                pass
        existing_return_oid: str | None = None
        try:
            count = p.pop("count")
            seed = p["seed"] if p["seed"] >= 0 else random.randint(0, 2**31 - 2)
            now = _now()
            with self.store.transaction() as db:
                existing_oid = self._lookup_existing_db(db, scope, tool, key, fingerprint, retire_canceled=True)
                if existing_oid is not None:
                    existing_return_oid = existing_oid
                else:
                    if stage_dir is not None:
                        dest_dir = self.inputs / operation_id
                        os.replace(stage_dir, dest_dir)
                        published_dir = dest_dir
                        stage_dir = None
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
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
            if published_dir is not None:
                shutil.rmtree(published_dir, ignore_errors=True)
            raise
        if existing_return_oid is not None:
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
            return self.get(existing_return_oid)
        created = self.get(operation_id)
        self._publish_op(created)
        return created

    # ── DB helpers & lock-free observation/reconciliation ──────────────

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

    def _aggregate_db(self, db, op, items) -> tuple[dict, bool]:
        state = _state(items)
        jobs = [r["job_id"] for r in items if r["job_id"]]
        output = [r["round_id"] for r in items if r["round_id"]]
        failed_items = [r for r in items if r["state"] == "failed"]
        error = "internal_error" if failed_items else None
        error_detail = next((r.get("error_detail") for r in failed_items if r.get("error_detail")), None) if failed_items else None
        # Preserve cancel_reason while active cancellation is draining AND on canceled/partial terminal states.
        cancel_reason = op.get("cancel_reason") if state in {"canceled", "partial", "running", "queued", "unknown"} else None
        updated = max(r["updated_at"] for r in items)
        db.execute(
            """UPDATE operations SET state=?,executor_ids_json=?,result_json=?,error_code=?,error_detail=?,cancel_reason=?,updated_at=?
               WHERE operation_id=?""",
            (state, dump(jobs), dump(output), error, error_detail, cancel_reason, updated, op["operation_id"]),
        )
        updated_op = dict(
            op,
            state=state,
            error_code=error,
            error_detail=error_detail,
            cancel_reason=cancel_reason,
            updated_at=updated,
        )
        return updated_op, state == "done"

    def _cleanup_frozen_binaries(self, operation_id: str) -> None:
        folder = self.inputs / operation_id
        remaining = False
        try:
            if folder.is_dir():
                for path in folder.iterdir():
                    if path.suffix in (".bin", ".mp4"):
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            remaining = True
        except OSError as exc:
            remaining = True
            self.studio.log(f"冻结素材清理失败 ({type(exc).__name__})")
        if not remaining and hasattr(self.store, "mark_inputs_pruned"):
            try:
                self.store.mark_inputs_pruned(operation_id, 1)
            except Exception:
                pass

    def _held_gpus(self) -> list[str]:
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

    def _schedule_auto_retry(self, operation_id: str, item_key: str, job_id: str, *, held_only: bool = False) -> None:
        if not job_id:
            return
        claim = (operation_id, item_key, job_id)
        with self._auto_retry_lock:
            if self._closed or claim in self._auto_retry_inflight:
                return
            self._auto_retry_inflight.add(claim)

        def _run() -> None:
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
            finally:
                with self._auto_retry_lock:
                    self._auto_retry_inflight.discard(claim)

        try:
            self._retry_executor.submit(_run)
        except RuntimeError:
            with self._auto_retry_lock:
                self._auto_retry_inflight.discard(claim)

    def _schedule_auto_retries(self, candidates: list[tuple[str, str, str, bool]]) -> None:
        for op_id, item_key, job_id, held_only in candidates:
            self._schedule_auto_retry(op_id, item_key, job_id, held_only=held_only)

    def _gallery_result(self, job_id: str):
        return next((asset for asset in self.gallery.list()["rounds"] if asset.get("job_id") == job_id), None)

    def _observe_items(self, items: list[dict]) -> dict[str, dict]:
        """Capture immutable Studio job and Gallery recovery observations OUTSIDE HarnessStore.transaction()."""
        observations: dict[str, dict] = {}
        for item in items:
            jid = item.get("job_id")
            if item["state"] not in ACTIVE or not jid or jid in observations:
                continue
            job = self.studio.find_job(jid)
            state = JOB_STATES.get(job["status"], "unknown") if job else "unknown"
            recovered_rid = None
            # Check Gallery by exact job_id for missing jobs or failed unlinked jobs (structured interrupted_restart
            # or legacy queue entries without that flag), never matching localized error substrings.
            if not job or (state == "failed" and not job.get("round_id")):
                recovered = self._gallery_result(jid)
                if recovered:
                    recovered_rid = recovered["id"]
            observations[jid] = {"job": job, "recovered_round_id": recovered_rid}
        return observations

    def _reconcile_db(
        self,
        db,
        operation_id: str,
        observations: dict[str, dict],
        *,
        retry_queue: list[tuple[str, str, str, bool]] | None = None,
    ) -> tuple[dict, list[dict], bool, bool]:
        """Apply pre-captured job/gallery observations inside an active SQLite transaction (zero outer locks!)."""
        op, items = self._rows(db, operation_id)
        cleanup_binaries = False
        unobserved_active = False
        for item in items:
            jid = item.get("job_id")
            if item["state"] not in ACTIVE or not jid:
                continue
            if jid not in observations:
                unobserved_active = True
                continue
            obs = observations[jid]
            job = obs["job"]
            recovered_rid = obs["recovered_round_id"]
            if recovered_rid:
                state, rid, err_text = "done", recovered_rid, ""
            else:
                state = JOB_STATES.get(job["status"], "unknown") if job else "unknown"
                rid = job.get("round_id") if job else None
                err_text = (job.get("error") or "") if job else ""
            detail = _clean_error_detail(err_text) if state == "failed" else None
            if state != item["state"] or rid != item["round_id"] or detail != item.get("error_detail"):
                self._item_update(db, jid, state, rid, error_detail=err_text)
                item.update(
                    state=state,
                    round_id=rid,
                    error="internal_error" if state == "failed" else None,
                    error_detail=detail,
                    updated_at=_now(),
                )
            if (
                retry_queue is not None
                and state == "failed"
                and op.get("retry_once")
                and int(item.get("retry_count") or 0) < 1
                and jid
            ):
                retry_queue.append((
                    operation_id,
                    item["item_key"],
                    jid,
                    bool((job or {}).get("held_only")),
                ))
        if any(item["updated_at"] > op["updated_at"] for item in items) or _state(items) != op["state"]:
            op, cleanup_binaries = self._aggregate_db(db, op, items)
        return op, items, cleanup_binaries, unobserved_active

    def _reconcile_operation(
        self,
        operation_id: str,
        *,
        retry_queue: list[tuple[str, str, str, bool]] | None = None,
    ) -> tuple[dict, list[dict]]:
        """Lock-free observation + short SQLite reconcile pass (at most 2 passes if a concurrent submit raced)."""
        cleanup_binaries = False
        with self.store.transaction() as db:
            op, items = self._rows(db, operation_id)
        for _ in range(2):
            observations = self._observe_items(items)
            if not observations:
                return op, items
            with self.store.transaction() as db:
                op, items, should_clean, unobserved = self._reconcile_db(
                    db, operation_id, observations, retry_queue=retry_queue,
                )
                cleanup_binaries = cleanup_binaries or should_clean
            if not unobserved:
                break
        if cleanup_binaries:
            self._cleanup_frozen_binaries(operation_id)
        return op, items

    def reconcile_job_id(self, job_id: str) -> None:
        """Reconcile any active/unknown operation referencing ``job_id`` and publish SSE on change."""
        jid = str(job_id or "").strip()
        if not jid:
            return
        try:
            with self.store.transaction() as db:
                op_ids = [
                    row["operation_id"]
                    for row in db.execute(
                        """SELECT DISTINCT operation_id FROM operation_items
                           WHERE job_id=? AND state IN ('queued','running','unknown')""",
                        (jid,),
                    ).fetchall()
                ]
        except sqlite3.Error:
            return
        if not op_ids:
            return
        pending_retries: list[tuple[str, str, str, bool]] = []
        for oid in op_ids:
            try:
                with self.store.transaction() as db:
                    before_op, before_items = self._rows(db, oid)
                before_sig = (before_op.get("state"), [(it.get("state"), it.get("round_id")) for it in before_items])
                op, items = self._reconcile_operation(oid, retry_queue=pending_retries)
                after_sig = (op.get("state"), [(it.get("state"), it.get("round_id")) for it in items])
                if after_sig != before_sig and self.events is not None:
                    self._publish_op(self._public(op, items))
            except Exception:
                continue
        self._schedule_auto_retries(pending_retries)

    def record_terminal(self, job):
        state = JOB_STATES.get(job.get("status"))
        jid = job["id"]
        if state not in TERMINAL or not re.fullmatch(r"j[a-f0-9]{24}", jid):
            return
        pending_retries: list[tuple[str, str, str, bool]] = []
        held_only = bool((job.get("payload") or {}).get("held_only"))
        cleanup_op_id: str | None = None
        published_pair: tuple[dict, list[dict]] | None = None
        try:
            rid = job.get("round_id")
            err_text = job.get("error") or ""
            # Capture Gallery recovery OUTSIDE HarnessStore.transaction() to preserve rank 40 -> rank 50.
            if state == "failed" and not rid:
                if asset := self._gallery_result(jid):
                    state, rid, err_text = "done", asset["id"], ""
            with self.store.transaction() as db:
                if row := self._item_update(db, jid, state, rid, error_detail=err_text):
                    op, items = self._rows(db, row["operation_id"])
                    updated_op, should_clean = self._aggregate_db(db, op, items)
                    published_pair = (updated_op, items)
                    if should_clean:
                        cleanup_op_id = row["operation_id"]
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
            return
        if cleanup_op_id:
            self._cleanup_frozen_binaries(cleanup_op_id)
        if published_pair is not None and self.events is not None:
            try:
                self._publish_op(self._public(published_pair[0], published_pair[1]))
            except Exception:
                pass
        self._schedule_auto_retries(pending_retries)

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
        op, items = self._reconcile_operation(operation_id, retry_queue=pending_retries)
        if scope is not None and scope != op["scope_key"]:
            raise HarnessError("not_found", details={"reason": "scope_mismatch", "operation_id": operation_id})
        result = self._public(op, items)
        self._schedule_auto_retries(pending_retries)
        return result

    def list(self, scope=None, limit=24, *, offset=0, status=None):
        pending_retries: list[tuple[str, str, str, bool]] = []
        active_states = ("queued", "running", "unknown", "partial")
        if status:
            with self.store.transaction() as db:
                active_ids = [
                    row["operation_id"]
                    for row in db.execute(
                        """SELECT operation_id FROM operations
                           WHERE (? IS NULL OR scope_key=?)
                             AND (
                                 state IN ('queued','running','unknown','partial')
                                 OR EXISTS (
                                     SELECT 1 FROM operation_items i
                                     WHERE i.operation_id = operations.operation_id
                                       AND i.state IN ('queued','running','unknown')
                                 )
                             )""",
                        (scope, scope),
                    ).fetchall()
                ]
            for oid in active_ids:
                try:
                    self._reconcile_operation(oid, retry_queue=pending_retries)
                except HarnessError:
                    continue
            with self.store.transaction() as db:
                ops = [
                    dict(row)
                    for row in db.execute(
                        """SELECT * FROM operations WHERE (? IS NULL OR scope_key=?) AND state=?
                           ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?""",
                        (scope, scope, status, limit, offset),
                    ).fetchall()
                ]
                items_by_op = self._batch_items_db(db, [op["operation_id"] for op in ops])
        else:
            with self.store.transaction() as db:
                ops = [
                    dict(row)
                    for row in db.execute(
                        """SELECT * FROM operations WHERE (? IS NULL OR scope_key=?)
                           ORDER BY created_at DESC,rowid DESC LIMIT ? OFFSET ?""",
                        (scope, scope, limit, offset),
                    ).fetchall()
                ]
                items_by_op = self._batch_items_db(db, [op["operation_id"] for op in ops])
        result = []
        for op in ops:
            oid = op["operation_id"]
            items = items_by_op.get(oid) or []
            if op.get("state") in active_states or any(it.get("state") in ACTIVE for it in items):
                try:
                    op, items = self._reconcile_operation(oid, retry_queue=pending_retries)
                except HarnessError:
                    continue
            if items:
                result.append(self._public(op, items))
        self._schedule_auto_retries(pending_retries)
        return result

    @staticmethod
    def _batch_items_db(db, op_ids: list[str]) -> dict[str, list[dict]]:
        if not op_ids:
            return {}
        placeholders = ",".join("?" for _ in op_ids)
        grouped: dict[str, list[dict]] = {oid: [] for oid in op_ids}
        rows = db.execute(
            f"SELECT * FROM operation_items WHERE operation_id IN ({placeholders}) ORDER BY operation_id, seq",
            op_ids,
        ).fetchall()
        for row in rows:
            grouped.setdefault(row["operation_id"], []).append(dict(row))
        return grouped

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
        """Reopen canceled/failed items back to awaiting_approval (3-phase: snapshot -> prepare unlocked -> commit)."""
        # Phase 1: snapshot under op-lock, then release ALL locks before Phase 2 I/O.
        with self._op_lock(operation_id):
            op, items = self._reconcile_operation(operation_id)
            targets = [
                i for i in items
                if i["state"] in {"canceled", "failed"} and (item_keys is None or i["item_key"] in item_keys)
            ]
            if not targets:
                return self._public(op, items)
            target_keys = [item["item_key"] for item in targets]
        # Phase 2 (UNLOCKED): verify/reconstruct missing frozen binaries with zero locks held.
        self._ensure_frozen_inputs_unlocked(op, operation_id)
        # Phase 3 (commit): reacquire op-lock -> short SQLite transaction revalidating item states.
        now = _now()
        reopenable: list[str] = []
        prior_job_ids: list[str] = []
        with self._op_lock(operation_id):
            with self.store.transaction() as db:
                op_cur, cur_items = self._rows(db, operation_id)
                reopen_items = [
                    i for i in cur_items
                    if i["item_key"] in target_keys and i["state"] in {"canceled", "failed"}
                ]
                reopenable = [i["item_key"] for i in reopen_items]
                prior_job_ids = [i["job_id"] for i in reopen_items if i.get("job_id")]
                if reopenable:
                    db.executemany(
                        "UPDATE operation_items SET state='awaiting_approval',job_id=NULL,error=NULL,error_detail=NULL,updated_at=? "
                        "WHERE operation_id=? AND item_key=? AND state IN ('canceled','failed')",
                        ((now, operation_id, key) for key in reopenable),
                    )
                    db.execute("UPDATE operations SET cancel_reason=NULL, inputs_pruned=0 WHERE operation_id=?", (operation_id,))
                    op_cur, cur_items = self._rows(db, operation_id)
                    self._aggregate_db(db, op_cur, cur_items)
            if prior_job_ids and hasattr(self.studio, "invalidate_job_ids"):
                self.studio.invalidate_job_ids(prior_job_ids)
            if not reopenable:
                return self._public(op_cur, cur_items)
        self.studio.log(f"操作 {operation_id} 已重新打开待确认（{len(reopenable)} 项）")
        updated = self.get(operation_id)
        self._publish_op(updated)
        return updated

    def _submit(self, operation_id, *, retry=False, item_keys=None, grab=None, wait_for_gpu=False, held_only=False):
        studio = self.studio
        if grab is not None:
            try:
                grab = normalize_grab(grab)
            except ValueError as exc:
                raise HarnessError("invalid_argument", message=str(exc)) from exc

        # Phase 1: snapshot under op-lock, then release ALL locks before Phase 2 I/O.
        with self._op_lock(operation_id):
            op, items = self._reconcile_operation(operation_id)
            if item_keys is not None and (len(set(item_keys)) != len(item_keys) or set(item_keys) - {i["item_key"] for i in items}):
                raise HarnessError("invalid_argument")
            target_states = {"failed", "canceled"} if retry else {"awaiting_approval"}
            targets = [i for i in items if i["state"] in target_states and (item_keys is None or i["item_key"] in item_keys)]
            if not targets:
                return self._public(op, items)
            captured_targets = [dict(i) for i in targets]
            captured_cancel_reason = op.get("cancel_reason")

        # Phase 2 (UNLOCKED): LoRA prefetch, frozen-input verification, binary reads, held GPU preference.
        if retry:
            try:
                self.reconcile_studio_queue()
            except OSError as exc:
                studio.log(f"重试前核对排队操作任务失败（稍后继续清理）：{exc}")
        checks = studio.prefetch_lora_checks(json.loads(i["frozen_input_json"]) for i in captured_targets)
        if not studio.colab.has_credentials():
            raise HarnessError("colab_unauthed")
        try:
            self._ensure_frozen_inputs_unlocked(op, operation_id)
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
        if self._has_complete_digests(frozen) and isinstance(frozen.get("digests"), dict):
            digests = frozen["digests"]
            for i, raw in enumerate(refs):
                if hashlib.sha256(raw).hexdigest() != digests["images"][i]["sha256"]:
                    raise HarnessError(
                        "media_invalid",
                        message="冻结参考图内容校验失败，请重新发起生成确认",
                        details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": f"image{i}"},
                    )
            if last is not None and hashlib.sha256(last).hexdigest() != digests["last"]["sha256"]:
                raise HarnessError(
                    "media_invalid",
                    message="冻结尾帧内容校验失败，请重新发起生成确认",
                    details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": "last"},
                )
            if video is not None and _file_sha256(video) != digests["video"]["sha256"]:
                raise HarnessError(
                    "media_invalid",
                    message="冻结参考视频内容校验失败，请重新发起生成确认",
                    details={"reason": "frozen_input_digest_mismatch", "operation_id": operation_id, "slot": "video"},
                )

        # Capture held GPUs unlocked before entering studio._lock.
        held = [] if held_only or grab is not None or wait_for_gpu or studio._grabbing else self._held_gpus()
        jobs: list[tuple[str, dict]] = []
        for item in captured_targets:
            payload = dict(json.loads(item["frozen_input_json"]), operation_id=operation_id)
            if held_only:
                payload["held_only"] = True
            elif held:
                preferred = payload.get("gpu")
                pool = [preferred, *(g for g in held if g != preferred)] if preferred in held else list(held)
                payload.update(gpu=pool[0], gpu_pool=pool)
            jobs.append((reserve_job_id(), payload))

        # Ensure every LoRA payload has prefetched evidence before taking studio._lock.
        if any(p.get("loras") and studio._lora_key(p) not in checks for _, p in jobs):
            checks.update(studio.prefetch_lora_checks(p for _, p in jobs if p.get("loras")))

        # Phase 3a (short reservation): revalidate item states and reserve job IDs without holding locks across enqueue/staging.
        reconcile_after_error = False
        stale_snapshot: tuple[dict, list[dict]] | None = None
        captured_cancel_reason: str | None = None
        enqueue_exc: Exception | None = None
        with self._op_lock(operation_id):
            studio_op_jobs: list[tuple[str, bool]] = []
            with studio._lock:
                if not studio.colab.has_credentials():
                    raise HarnessError("colab_unauthed")
                if getattr(studio, "_releasing_all", False) or getattr(studio, "_closing", False):
                    raise HarnessError("busy", message="算力正在释放或服务正在关闭，请稍后再提交")
                if retry:
                    for qj in studio._queue:
                        if (qj.get("payload") or {}).get("operation_id") == operation_id:
                            studio_op_jobs.append((str(qj["id"]), bool(qj.get("cancel_pending"))))
                    for rj in studio._running.values():
                        if (rj.get("payload") or {}).get("operation_id") == operation_id:
                            studio_op_jobs.append((str(rj["id"]), bool(rj.get("cancel_pending"))))
                if len(studio._queue) + len(captured_targets) > LIMITS["queue_max"]:
                    raise HarnessError("queue_full")

            with self.store.transaction() as db:
                cur_op, cur_items = self._rows(db, operation_id)
                cur_by_key = {row["item_key"]: row for row in cur_items}
                captured_cancel_reason = cur_op.get("cancel_reason")
                if retry and studio_op_jobs:
                    active_item_jids = {
                        row["job_id"] for row in cur_items
                        if row["state"] in ACTIVE and row.get("job_id")
                    }
                    target_prev_jids = {
                        item["job_id"] for item in captured_targets if item.get("job_id")
                    }
                    unresolved = [
                        jid for jid, cancel_pending in studio_op_jobs
                        if cancel_pending or jid in target_prev_jids or jid not in active_item_jids
                    ]
                    if unresolved:
                        raise HarnessError(
                            "busy",
                            message="已取消的旧任务尚未完成清理，请稍后重试",
                            details={
                                "reason": "stale_job_cleanup_pending",
                                "operation_id": operation_id,
                                "job_ids": unresolved,
                            },
                        )
                # Revalidate captured item states before reserving IDs.
                for item in captured_targets:
                    live = cur_by_key.get(item["item_key"])
                    if (
                        not live
                        or live["state"] != item["state"]
                        or live["job_id"] != item["job_id"]
                        or int(live.get("retry_count") or 0) != int(item.get("retry_count") or 0)
                    ):
                        stale_snapshot = (cur_op, cur_items)
                        break
                if stale_snapshot is None:
                    now = _now()
                    for item, (job_id, _) in zip(captured_targets, jobs, strict=True):
                        next_retries = int(item.get("retry_count") or 0) + (1 if retry else 0)
                        db.execute(
                            """UPDATE operation_items
                               SET job_id=?,state='unknown',error=NULL,error_detail=NULL,retry_count=?,updated_at=?
                               WHERE operation_id=? AND item_key=? AND state=?""",
                            (job_id, next_retries, now, operation_id, item["item_key"], item["state"]),
                        )
                    if retry:
                        db.execute("UPDATE operations SET cancel_reason=NULL WHERE operation_id=?", (operation_id,))
                    self._aggregate_db(db, *self._rows(db, operation_id))

        if stale_snapshot is not None:
            return self._public(*stale_snapshot)

        # Phase 3b (UNLOCKED): enqueue & reference staging execute with zero Operations/Studio/Gallery/SQLite locks held.
        # Pass before_commit (invoked unlocked before studio._lock) alongside nonblocking in-memory
        # studio._invalidated_job_ids revalidation at commit so canceled/superseded/deleted reservations
        # abort cleanly without ever running callbacks or SQLite under studio._lock.
        def _reservation_still_owned() -> bool:
            with self.store.transaction() as db:
                if db.execute("SELECT 1 FROM operations WHERE operation_id=?", (operation_id,)).fetchone() is None:
                    return False
                cur_by_key = {
                    row["item_key"]: row
                    for row in db.execute(
                        "SELECT item_key, job_id, state FROM operation_items WHERE operation_id=?",
                        (operation_id,),
                    ).fetchall()
                }
                for item, (reserved_jid, _) in zip(captured_targets, jobs, strict=True):
                    live = cur_by_key.get(item["item_key"])
                    if live is None or live["job_id"] != reserved_jid or live["state"] not in ACTIVE:
                        return False
            return True

        enqueued: list[dict] | None = None
        try:
            if self._enqueue_accepts_before_commit(studio):
                enqueued = studio.enqueue_frozen(
                    jobs,
                    refs,
                    last,
                    video,
                    lora_checks=checks,
                    grab=grab,
                    wait_for_gpu=wait_for_gpu,
                    before_commit=_reservation_still_owned,
                )
            elif _reservation_still_owned():
                enqueued = studio.enqueue_frozen(
                    jobs,
                    refs,
                    last,
                    video,
                    lora_checks=checks,
                    grab=grab,
                    wait_for_gpu=wait_for_gpu,
                )
            else:
                enqueued = []
        except Exception as exc:
            enqueue_exc = exc

        # Phase 3c: roll back failed pre-commit reservations, or reconcile post-commit / concurrent cancellation.
        if enqueue_exc is not None:
            durable = any(studio.find_job(jid) is not None for jid, _ in jobs)
            if durable:
                reconcile_after_error = True
                studio.log(f"操作 {operation_id} 队列已提交但后续通知异常 ({type(enqueue_exc).__name__})")
            else:
                with self._op_lock(operation_id):
                    with self.store.transaction() as db:
                        rolled_back = 0
                        for item, (reserved_jid, _) in zip(captured_targets, jobs, strict=True):
                            cur = db.execute(
                                """UPDATE operation_items
                                   SET job_id=?,state=?,round_id=?,error=?,error_detail=?,retry_count=?,updated_at=?
                                   WHERE operation_id=? AND item_key=? AND job_id=? AND state='unknown'""",
                                (
                                    item["job_id"], item["state"], item["round_id"], item["error"],
                                    item.get("error_detail"), int(item.get("retry_count") or 0),
                                    item["updated_at"], operation_id, item["item_key"], reserved_jid,
                                ),
                            )
                            rolled_back += cur.rowcount
                        if rolled_back == len(captured_targets):
                            db.execute(
                                "UPDATE operations SET cancel_reason=? WHERE operation_id=?",
                                (captured_cancel_reason, operation_id),
                            )
                        self._aggregate_db(db, *self._rows(db, operation_id))
                if isinstance(enqueue_exc, HarnessError):
                    raise enqueue_exc
                if isinstance(enqueue_exc, LoraMismatch):
                    raise HarnessError("invalid_argument", message=str(enqueue_exc), details={"fields": ["loras"]}) from enqueue_exc
                if isinstance(enqueue_exc, StateConflict):
                    with studio._lock:
                        queue_full = len(studio._queue) + len(captured_targets) > LIMITS["queue_max"]
                    if queue_full:
                        raise HarnessError("queue_full") from enqueue_exc
                    raise HarnessError("busy", message=str(enqueue_exc)) from enqueue_exc
                if isinstance(enqueue_exc, ValueError):
                    raise HarnessError("media_invalid", details={"reason": str(enqueue_exc)} if str(enqueue_exc) else None) from enqueue_exc
                raise HarnessError("internal_error") from enqueue_exc

        # Cancel any enqueued reservation whose item was canceled, reopened, superseded by a retry, or deleted.
        # When before_commit aborted cleanly (enqueued == []), nothing was committed to Studio's queue.
        if not (isinstance(enqueued, list) and not enqueued):
            orphaned_jids: list[str] = []
            with self._op_lock(operation_id):
                with self.store.transaction() as db:
                    op_row = db.execute("SELECT 1 FROM operations WHERE operation_id=?", (operation_id,)).fetchone()
                    if op_row is None:
                        orphaned_jids = [jid for jid, _ in jobs]
                    else:
                        _, cur_items = self._rows(db, operation_id)
                        cur_by_key = {row["item_key"]: row for row in cur_items}
                        for item, (reserved_jid, _) in zip(captured_targets, jobs, strict=True):
                            live = cur_by_key.get(item["item_key"])
                            if live is None or live["job_id"] != reserved_jid or live["state"] == "canceled":
                                orphaned_jids.append(reserved_jid)
            for jid in orphaned_jids:
                try:
                    studio.cancel_job(jid)
                except OSError as exc:
                    studio.log(f"取消已失效的操作任务 {jid} 失败（将在调度或恢复时继续核对清理）：{exc}")
        if reconcile_after_error:
            self._reconcile_operation(operation_id)
        updated = self.get(operation_id)
        self._publish_op(updated)
        return updated

    def cancel(self, operation_id, *, reason: str = "user_canceled"):
        """Mark cancelable items canceled and collect active job IDs, then release ALL locks before cancel_job HTTP."""
        active_job_ids: list[str] = []
        unknown_job_ids: list[str] = []
        cancelable: list[str] = []
        with self._op_lock(operation_id):
            op, items = self._reconcile_operation(operation_id)
            observations = self._observe_items(items)
            with self.store.transaction() as db:
                if observations:
                    op, items, _, _ = self._reconcile_db(db, operation_id, observations)
                else:
                    op, items = self._rows(db, operation_id)
                cancelable = [item["item_key"] for item in items if item["state"] in {"awaiting_approval", "unknown"}]
                active_job_ids = [
                    item["job_id"] for item in items
                    if item["state"] in {"queued", "running"} and item.get("job_id")
                ]
                unknown_job_ids = [
                    item["job_id"] for item in items
                    if item["state"] == "unknown" and item.get("job_id")
                ]
                if cancelable:
                    now = _now()
                    db.executemany(
                        "UPDATE operation_items SET state='canceled',updated_at=? WHERE operation_id=? AND item_key=?",
                        ((now, operation_id, key) for key in cancelable),
                    )
                    db.execute("UPDATE operations SET cancel_reason=? WHERE operation_id=?", (reason, operation_id))
                    op, items = self._rows(db, operation_id)
                    self._aggregate_db(db, op, items)
                elif active_job_ids:
                    db.execute("UPDATE operations SET cancel_reason=? WHERE operation_id=?", (reason, operation_id))
            if (active_job_ids or unknown_job_ids) and hasattr(self.studio, "invalidate_job_ids"):
                self.studio.invalidate_job_ids([*active_job_ids, *unknown_job_ids])
        # ALL locks (including _op_lock, studio._lock, store.lock) are released before calling studio.cancel_job().
        canceled_jobs = 0
        for jid in active_job_ids:
            try:
                if self.studio.cancel_job(jid):
                    canceled_jobs += 1
            except OSError as exc:
                self.studio.log(f"取消操作任务 {jid} 持久化失败（已在内存中拦截派发，将在恢复或重试前继续清理）：{exc}")
        for jid in dict.fromkeys(unknown_job_ids):
            if jid in active_job_ids:
                continue
            try:
                if self.studio.cancel_job(jid):
                    canceled_jobs += 1
            except OSError as exc:
                self.studio.log(f"取消待提交操作任务 {jid} 失败（将在调度或恢复时继续核对清理）：{exc}")
        self.studio.log(f"操作 {operation_id} 已取消（原因：{reason}，待确认项 {len(cancelable)}，活跃任务 {canceled_jobs}）")
        updated = self.get(operation_id)
        self._publish_op(updated)
        return updated
