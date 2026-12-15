"""Ordered reference images, dedicated last-frame slot, and video reference storage."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from ..errors import StateConflict
from .catalog import LIMITS
from .video_reference import probe_reference_video

_REF_ID_RE = re.compile(r"r[A-Za-z0-9_-]{4,32}")


def _new_ref_id() -> str:
    return "r" + uuid.uuid4().hex[:16]


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(dest: Path, payload: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def ref_file(studio, slot: str) -> Path:
    return studio.root / ("last_frame.bin" if slot == "last" else "reference.bin")


def ref_item_path(studio, ref_id: str) -> Path:
    return studio.refs_dir / f"{ref_id}.bin"


def ref_item_file(studio, ref_id: str) -> Path | None:
    rid = str(ref_id or "").strip()
    if rid == "legacy":
        f = ref_file(studio, "first")
        return f if f.exists() else None
    if not _REF_ID_RE.fullmatch(rid):
        return None
    p = ref_item_path(studio, rid)
    return p if p.exists() else None


def read_last_ref_bytes(studio) -> bytes | None:
    """TOCTOU-safe read of last_frame.bin under studio._lock."""
    with studio._lock:
        f = ref_file(studio, "last")
        try:
            return f.read_bytes()
        except FileNotFoundError:
            return None


def refs_meta(studio) -> dict:
    try:
        data = json.loads(studio.refs_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_refs_meta_locked(studio, meta: dict) -> None:
    _atomic_write_json(studio.refs_path, meta)


def ref_items_locked(studio) -> list[dict]:
    meta = refs_meta(studio)
    raw_items = meta.get("items")
    items: list[dict] = []
    if isinstance(raw_items, list):
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            rid = str(it.get("id") or "").strip()
            if not _REF_ID_RE.fullmatch(rid):
                continue
            p = ref_item_path(studio, rid)
            if not p.exists():
                continue
            items.append({
                "id": rid,
                "bytes": p.stat().st_size,
                "source": str(it.get("source") or "upload"),
                "updated_at": float(it.get("updated_at") or p.stat().st_mtime),
            })
    if not items:
        first_f = ref_file(studio, "first")
        if first_f.exists():
            finfo = meta.get("first") if isinstance(meta.get("first"), dict) else {}
            items.append({
                "id": "legacy",
                "bytes": first_f.stat().st_size,
                "source": str(finfo.get("source") or "legacy"),
                "updated_at": float(finfo.get("updated_at") or first_f.stat().st_mtime),
            })
    return items


def materialize_legacy_locked(studio, items: list[dict]) -> list[dict]:
    """Promote a legacy reference.bin entry into refs/ before mutating the list."""
    if len(items) == 1 and items[0]["id"] == "legacy":
        first_f = ref_file(studio, "first")
        if first_f.exists():
            studio.refs_dir.mkdir(parents=True, exist_ok=True)
            rid = _new_ref_id()
            dest = ref_item_path(studio, rid)
            _atomic_write_bytes(dest, first_f.read_bytes())
            items = [{
                "id": rid,
                "bytes": dest.stat().st_size,
                "source": items[0]["source"],
                "updated_at": items[0]["updated_at"],
            }]
        else:
            items = []
    return items


def sync_first_locked(studio, items: list[dict], meta: dict) -> None:
    """Keep legacy reference.bin and meta['first'] in sync with items[0]."""
    first_f = ref_file(studio, "first")
    if items:
        head = items[0]
        src_path = ref_item_file(studio, head["id"])
        if src_path and src_path.exists() and src_path != first_f:
            _atomic_write_bytes(first_f, src_path.read_bytes())
        meta["first"] = {"source": head["source"], "updated_at": head["updated_at"]}
        meta["items"] = [
            {"id": it["id"], "source": it["source"], "updated_at": it["updated_at"]}
            for it in items
        ]
    else:
        first_f.unlink(missing_ok=True)
        meta.pop("first", None)
        meta["items"] = []
    save_refs_meta_locked(studio, meta)


def ref_blobs(studio) -> list[bytes]:
    with studio._lock:
        blobs: list[bytes] = []
        for it in ref_items_locked(studio):
            p = ref_item_file(studio, it["id"])
            if p and p.exists():
                try:
                    blobs.append(p.read_bytes())
                except FileNotFoundError:
                    continue
        return blobs


def ref_count(studio) -> int:
    with studio._lock:
        return len(ref_items_locked(studio))


def refs_report(studio) -> dict:
    with studio._lock:
        meta = refs_meta(studio)
        items = ref_items_locked(studio)
        first_item = items[0] if items else None
        last_f = ref_file(studio, "last")
        last_info = meta.get("last") if isinstance(meta.get("last"), dict) else {}
        last_exists = last_f.exists()
        last_stat = last_f.stat() if last_exists else None
        return {
            "first": {
                "set": first_item is not None,
                "bytes": first_item["bytes"] if first_item else 0,
                "source": first_item["source"] if first_item else "",
                "updated_at": first_item["updated_at"] if first_item else 0,
            },
            "last": {
                "set": last_exists,
                "bytes": last_stat.st_size if last_stat else 0,
                "source": last_info.get("source") or ("legacy" if last_exists else ""),
                "updated_at": float(last_info.get("updated_at") or (last_stat.st_mtime if last_stat else 0)),
            },
            "items": items,
            "video": meta.get("video"),
            "max": LIMITS["refs_max"],
        }


def video_ref_file(studio, ref_id: str) -> Path | None:
    with studio._lock:
        entry = refs_meta(studio).get("video")
        if not entry or entry["id"] != ref_id:
            return None
        return studio.refs_dir / f"{ref_id}.mp4"


def set_video_ref(studio, data: bytes | Path, source: str) -> None:
    size = len(data) if isinstance(data, bytes) else data.stat().st_size
    if not 0 < size <= LIMITS["video_upload_max_mb"] * 1048576:
        raise ValueError(f"参考视频为空或超过 {LIMITS['video_upload_max_mb']} MB")
    studio.refs_dir.mkdir(parents=True, exist_ok=True)
    ref_id = "v" + uuid.uuid4().hex
    path = studio.refs_dir / f"{ref_id}.mp4"
    previous = None
    try:
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            shutil.copyfile(data, path)
        duration = probe_reference_video(path)
        with studio._lock:
            meta = refs_meta(studio)
            previous = meta.get("video")
            meta["video"] = {"id": ref_id, "source": source, "bytes": size, "duration_s": duration}
            save_refs_meta_locked(studio, meta)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if previous:
        (studio.refs_dir / f"{previous['id']}.mp4").unlink(missing_ok=True)


def clear_video_ref(studio, ref_id: str) -> None:
    with studio._lock:
        meta = refs_meta(studio)
        entry = meta.get("video")
        if entry:
            if entry["id"] != ref_id:
                raise StateConflict("参考视频已更换，请刷新后重试")
            del meta["video"]
            save_refs_meta_locked(studio, meta)
            (studio.refs_dir / f"{ref_id}.mp4").unlink(missing_ok=True)


def add_ref(studio, data: bytes, source: str) -> dict:
    now = time.time()
    with studio._lock:
        meta = refs_meta(studio)
        items = materialize_legacy_locked(studio, ref_items_locked(studio))
        if len(items) >= LIMITS["refs_max"]:
            raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
        studio.refs_dir.mkdir(parents=True, exist_ok=True)
        rid = _new_ref_id()
        _atomic_write_bytes(ref_item_path(studio, rid), data)
        entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
        items.append(entry)
        sync_first_locked(studio, items, meta)
        total = len(items)
    studio.log(f"已添加参考图 #{total}（{source}，{len(data) // 1024} KB）")
    return entry


def replace_ref(studio, ref_id: str, data: bytes, source: str) -> dict:
    now = time.time()
    with studio._lock:
        meta = refs_meta(studio)
        items = materialize_legacy_locked(studio, ref_items_locked(studio))
        idx = next((i for i, it in enumerate(items) if it["id"] == ref_id), -1)
        if idx < 0:
            if ref_id == "legacy" and items:
                idx = 0
            else:
                raise ValueError("未找到要替换的参考图")
        rid = items[idx]["id"]
        studio.refs_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(ref_item_path(studio, rid), data)
        items[idx] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
        sync_first_locked(studio, items, meta)
    studio.log(f"已替换参考图 #{idx + 1}（{source}，{len(data) // 1024} KB）")
    return items[idx]


def remove_ref(studio, ref_id: str) -> bool:
    with studio._lock:
        meta = refs_meta(studio)
        items = ref_items_locked(studio)
        if ref_id == "legacy":
            if not items or items[0]["id"] != "legacy":
                return False
            sync_first_locked(studio, [], meta)
            return True
        kept = []
        removed = False
        for it in items:
            if it["id"] == ref_id:
                ref_item_path(studio, ref_id).unlink(missing_ok=True)
                removed = True
            else:
                kept.append(it)
        if not removed:
            return False
        sync_first_locked(studio, kept, meta)
        return True


def set_ref(studio, slot: str, data: bytes, source: str) -> None:
    now = time.time()
    with studio._lock:
        if slot == "last":
            _atomic_write_bytes(ref_file(studio, "last"), data)
            meta = refs_meta(studio)
            meta["last"] = {"source": source, "updated_at": now}
            save_refs_meta_locked(studio, meta)
        else:
            meta = refs_meta(studio)
            items = materialize_legacy_locked(studio, ref_items_locked(studio))
            studio.refs_dir.mkdir(parents=True, exist_ok=True)
            if items:
                rid = items[0]["id"]
                _atomic_write_bytes(ref_item_path(studio, rid), data)
                items[0] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
            else:
                rid = _new_ref_id()
                _atomic_write_bytes(ref_item_path(studio, rid), data)
                items = [{"id": rid, "bytes": len(data), "source": source, "updated_at": now}]
            sync_first_locked(studio, items, meta)
    studio.log(f"已设置{'尾帧' if slot == 'last' else '参考图 / 首帧'}（{source}，{len(data) // 1024} KB）")


def clear_ref(studio, slot: str) -> None:
    with studio._lock:
        meta = refs_meta(studio)
        if slot == "last":
            ref_file(studio, "last").unlink(missing_ok=True)
            meta.pop("last", None)
            save_refs_meta_locked(studio, meta)
        else:
            for it in ref_items_locked(studio):
                if it["id"] != "legacy":
                    ref_item_path(studio, it["id"]).unlink(missing_ok=True)
            sync_first_locked(studio, [], meta)


def prepend_ref(studio, data: bytes, source: str) -> dict:
    now = time.time()
    with studio._lock:
        meta = refs_meta(studio)
        items = materialize_legacy_locked(studio, ref_items_locked(studio))
        existing_idx = next((i for i, it in enumerate(items) if it.get("source") == source), -1)
        if existing_idx >= 0:
            rid = items.pop(existing_idx)["id"]
        else:
            if len(items) >= LIMITS["refs_max"]:
                raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
            rid = _new_ref_id()
        studio.refs_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(ref_item_path(studio, rid), data)
        entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now}
        items.insert(0, entry)
        sync_first_locked(studio, items, meta)
    studio.log(f"已设为首帧并保留其余参考图（{source}，{len(data) // 1024} KB）")
    return entry


def use_round(studio, rid: str, slot: str = "first", append: bool = False, prepend: bool = False) -> None:
    found = studio.store.media_path(rid)
    if slot == "video":
        if not found or found[0] != "video":
            raise ValueError("请选择视频作品作为参考视频")
        try:
            set_video_ref(studio, found[1], f"round:{rid}")
        except FileNotFoundError as exc:
            raise ValueError("视频作品已移除，请重新选择") from exc
        return
    if not found or found[0] != "image":
        raise RuntimeError("只能把图片作品设为参考图或首尾帧")
    data = found[1].read_bytes()
    if slot == "last":
        set_ref(studio, "last", data, f"round:{rid}")
    elif prepend:
        prepend_ref(studio, data, f"round:{rid}")
    elif append:
        add_ref(studio, data, f"round:{rid}")
    else:
        set_ref(studio, "first", data, f"round:{rid}")
