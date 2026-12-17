"""Ordered reference images, dedicated last-frame slot, and video reference storage."""
from __future__ import annotations

import copy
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
_REF_BLOB_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}\.bin$")
_ALIAS_LINK_RE = re.compile(r"^\.(?:reference|last_frame|r[A-Za-z0-9_-]{4,32})\.bin\.[0-9a-f]{12}\.lnk$")


def _new_ref_id() -> str:
    return "r" + uuid.uuid4().hex[:16]


def _new_blob_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}.bin"


def _valid_blob_name(value: object) -> str | None:
    name = str(value or "").strip()
    return name if _REF_BLOB_RE.fullmatch(name) else None


def _public_ref_item(item: dict) -> dict:
    return {
        "id": item["id"],
        "bytes": item["bytes"],
        "source": item["source"],
        "updated_at": item["updated_at"],
    }


def stage_bytes(dest_dir: Path, data: bytes, prefix: str = ".stage-") -> Path:
    """Write and fsync ``data`` into a hidden temp file in ``dest_dir`` (call outside state locks)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=prefix, suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        closed = True
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp_path
    except Exception:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def stage_file(src: Path, dest_dir: Path, prefix: str = ".stage-") -> Path:
    """Copy and fsync ``src`` into a hidden temp file in ``dest_dir`` (call outside state locks)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=prefix, suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        closed = True
        with os.fdopen(fd, "wb") as dst_f, src.open("rb") as src_f:
            shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        return tmp_path
    except Exception:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    tmp_path = stage_bytes(dest.parent, data, prefix=f".{dest.name}.")
    try:
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_json(
    dest: Path,
    payload: dict,
    *,
    ensure_ascii: bool = True,
    indent: int | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        closed = True
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=ensure_ascii, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _cleanup_abandoned_links(folder: Path, prefix_name: str | None = None) -> None:
    """Conservatively unlink abandoned alias hardlink temp files matching our exact pattern."""
    if not folder.exists():
        return
    expected_prefix = f".{prefix_name}." if prefix_name else None
    try:
        entries = list(folder.iterdir())
    except OSError:
        return
    for p in entries:
        name = p.name
        if expected_prefix is not None and not name.startswith(expected_prefix):
            continue
        if _ALIAS_LINK_RE.fullmatch(name):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def _atomic_link_or_copy(src: Path, dest: Path) -> None:
    """Publish ``src`` at ``dest`` via same-filesystem hardlink + os.replace (fallback: staged atomic copy)."""
    if _same_file(src, dest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:12]}.lnk"
    try:
        os.link(src, tmp_link)
        os.replace(tmp_link, dest)
        return
    except OSError:
        pass
    finally:
        tmp_link.unlink(missing_ok=True)
    staged = stage_file(src, dest.parent, prefix=f".{dest.name}.")
    try:
        os.replace(staged, dest)
    finally:
        staged.unlink(missing_ok=True)


def _safe_sync_alias(studio, src: Path, dest: Path) -> None:
    """Best-effort post-commit alias sync (legacy reference.bin / last_frame.bin / refs/<id>.bin)."""
    try:
        _atomic_link_or_copy(src, dest)
    except OSError as exc:
        studio.log(f"同步参考图兼容文件 {dest.name} 失败：{exc}")


def _legacy_ref_file(studio, slot: str) -> Path:
    return studio.root / ("last_frame.bin" if slot == "last" else "reference.bin")


def ref_item_path(studio, ref_id: str) -> Path:
    return studio.refs_dir / f"{ref_id}.bin"


def _resolve_item_blob_locked(studio, rid: str, blob_name: object = None) -> Path | None:
    if rid == "legacy":
        f = _legacy_ref_file(studio, "first")
        return f if f.exists() else None
    bname = _valid_blob_name(blob_name)
    if bname:
        bp = studio.refs_dir / bname
        if bp.exists():
            return bp
    p = ref_item_path(studio, rid)
    return p if p.exists() else None


def ref_file(studio, slot: str) -> Path:
    with studio._lock:
        if slot == "last":
            meta = refs_meta(studio)
            last_info = meta.get("last") if isinstance(meta.get("last"), dict) else {}
            bname = _valid_blob_name(last_info.get("blob"))
            if bname:
                bp = studio.refs_dir / bname
                if bp.exists():
                    return bp
            return _legacy_ref_file(studio, "last")
        items = _ref_items_with_blobs_locked(studio)
        if items:
            p = _resolve_item_blob_locked(studio, items[0]["id"], items[0].get("blob"))
            if p is not None and p.exists():
                return p
        return _legacy_ref_file(studio, "first")


def ref_item_file(studio, ref_id: str) -> Path | None:
    rid = str(ref_id or "").strip()
    if rid == "legacy":
        with studio._lock:
            f = _legacy_ref_file(studio, "first")
            return f if f.exists() else None
    if not _REF_ID_RE.fullmatch(rid):
        return None
    with studio._lock:
        meta = refs_meta(studio)
        raw_items = meta.get("items")
        if isinstance(raw_items, list):
            for it in raw_items:
                if isinstance(it, dict) and str(it.get("id") or "").strip() == rid:
                    return _resolve_item_blob_locked(studio, rid, it.get("blob"))
        p = ref_item_path(studio, rid)
        return p if p.exists() else None


def read_last_ref_bytes(studio) -> bytes | None:
    """TOCTOU-safe read of the committed last-frame blob without reading bytes under studio._lock."""
    with studio._lock:
        f = ref_file(studio, "last")
        try:
            fh = f.open("rb")
        except FileNotFoundError:
            return None
    with fh:
        return fh.read()


def refs_meta_strict(studio) -> dict:
    """Read refs.json strictly for mutating operations.

    Returns ``{}`` only when ``refs.json`` genuinely does not exist.
    Raises ``OSError`` or ``ValueError`` (including ``UnicodeDecodeError`` and
    ``json.JSONDecodeError``) when an existing ``refs.json`` is unreadable or invalid.
    """
    try:
        raw = studio.refs_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("参考图元数据 refs.json 格式无效（非 JSON 对象）")
    return data


def refs_meta(studio) -> dict:
    try:
        return refs_meta_strict(studio)
    except (OSError, ValueError):
        return {}


def save_refs_meta_locked(studio, meta: dict) -> None:
    atomic_write_json(studio.refs_path, meta)


def _ref_items_with_blobs_locked(studio, *, meta: dict | None = None) -> list[dict]:
    if meta is None:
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
            bname = _valid_blob_name(it.get("blob"))
            p = _resolve_item_blob_locked(studio, rid, bname)
            if p is None or not p.exists():
                continue
            entry: dict = {
                "id": rid,
                "bytes": p.stat().st_size,
                "source": str(it.get("source") or "upload"),
                "updated_at": float(it.get("updated_at") or p.stat().st_mtime),
            }
            if bname and p == studio.refs_dir / bname:
                entry["blob"] = bname
            items.append(entry)
    if not items:
        first_f = _legacy_ref_file(studio, "first")
        if first_f.exists():
            finfo = meta.get("first") if isinstance(meta.get("first"), dict) else {}
            items.append({
                "id": "legacy",
                "bytes": first_f.stat().st_size,
                "source": str(finfo.get("source") or "legacy"),
                "updated_at": float(finfo.get("updated_at") or first_f.stat().st_mtime),
            })
    return items


def ref_items_locked(studio) -> list[dict]:
    return [_public_ref_item(it) for it in _ref_items_with_blobs_locked(studio)]


def _materialize_legacy_locked(studio, items: list[dict]) -> tuple[list[dict], Path | None]:
    """Promote a legacy reference.bin entry into refs/ before mutating the list; return promoted path for rollback."""
    if len(items) == 1 and items[0]["id"] == "legacy":
        first_f = _legacy_ref_file(studio, "first")
        if first_f.exists():
            studio.refs_dir.mkdir(parents=True, exist_ok=True)
            rid = _new_ref_id()
            dest = ref_item_path(studio, rid)
            _atomic_link_or_copy(first_f, dest)
            promoted = [{
                "id": rid,
                "bytes": dest.stat().st_size,
                "source": items[0]["source"],
                "updated_at": items[0]["updated_at"],
            }]
            return promoted, dest
        return [], None
    return items, None


def materialize_legacy_locked(studio, items: list[dict]) -> list[dict]:
    promoted, _ = _materialize_legacy_locked(studio, items)
    return promoted


def sync_first_locked(studio, items: list[dict], meta: dict) -> None:
    """Commit refs.json FIRST, then sync legacy reference.bin and refs/<id>.bin aliases."""
    first_f = _legacy_ref_file(studio, "first")
    new_meta = copy.deepcopy(meta)
    if items:
        head = items[0]
        new_meta["first"] = {"source": head["source"], "updated_at": head["updated_at"]}
        meta_items: list[dict] = []
        for it in items:
            row = {"id": it["id"], "source": it["source"], "updated_at": it["updated_at"]}
            bname = _valid_blob_name(it.get("blob"))
            if bname:
                row["blob"] = bname
            meta_items.append(row)
        new_meta["items"] = meta_items
    else:
        new_meta.pop("first", None)
        new_meta["items"] = []

    # Durable commit point: refs.json MUST succeed before any legacy file is overwritten or unlinked.
    save_refs_meta_locked(studio, new_meta)

    if items:
        head = items[0]
        head_path = _resolve_item_blob_locked(studio, head["id"], head.get("blob"))
        if head_path and head_path.exists() and head_path != first_f and not _same_file(head_path, first_f):
            _safe_sync_alias(studio, head_path, first_f)
        for it in items:
            bname = _valid_blob_name(it.get("blob"))
            if bname:
                src = studio.refs_dir / bname
                legacy_item = ref_item_path(studio, it["id"])
                if src.exists() and src != legacy_item and not _same_file(src, legacy_item):
                    _safe_sync_alias(studio, src, legacy_item)
    else:
        try:
            first_f.unlink(missing_ok=True)
        except OSError:
            pass
    _cleanup_abandoned_links(studio.root, first_f.name)
    _cleanup_abandoned_links(studio.refs_dir)


def ref_blobs(studio) -> list[bytes]:
    handles = []
    with studio._lock:
        for it in _ref_items_with_blobs_locked(studio):
            p = _resolve_item_blob_locked(studio, it["id"], it.get("blob"))
            if p and p.exists():
                try:
                    handles.append(p.open("rb"))
                except FileNotFoundError:
                    continue
    blobs: list[bytes] = []
    try:
        for fh in handles:
            blobs.append(fh.read())
    finally:
        for fh in handles:
            fh.close()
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
    # Phase 1: Validate, stage (write/copy + fsync), and probe outside studio._lock.
    size = len(data) if isinstance(data, bytes) else data.stat().st_size
    if not 0 < size <= LIMITS["video_upload_max_mb"] * 1048576:
        raise ValueError(f"参考视频为空或超过 {LIMITS['video_upload_max_mb']} MB")
    ref_id = "v" + uuid.uuid4().hex
    final_path = studio.refs_dir / f"{ref_id}.mp4"
    staged: Path | None = None
    previous = None
    try:
        if isinstance(data, bytes):
            staged = stage_bytes(studio.refs_dir, data, prefix=f".{ref_id}.mp4.")
        else:
            staged = stage_file(data, studio.refs_dir, prefix=f".{ref_id}.mp4.")
        duration = probe_reference_video(staged)
        # Phase 2: Atomic swap + metadata commit under short studio._lock.
        with studio._lock:
            meta = refs_meta_strict(studio)
            os.replace(staged, final_path)
            staged = None
            try:
                previous = meta.get("video")
                new_meta = copy.deepcopy(meta)
                new_meta["video"] = {"id": ref_id, "source": source, "bytes": size, "duration_s": duration}
                save_refs_meta_locked(studio, new_meta)
            except Exception:
                final_path.unlink(missing_ok=True)
                raise
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    if previous:
        (studio.refs_dir / f"{previous['id']}.mp4").unlink(missing_ok=True)


def clear_video_ref(studio, ref_id: str) -> None:
    to_remove: Path | None = None
    with studio._lock:
        meta = refs_meta_strict(studio)
        entry = meta.get("video")
        if entry:
            if entry["id"] != ref_id:
                raise StateConflict("参考视频已更换，请刷新后重试")
            del meta["video"]
            save_refs_meta_locked(studio, meta)
            to_remove = studio.refs_dir / f"{ref_id}.mp4"
    if to_remove is not None:
        to_remove.unlink(missing_ok=True)


def add_ref(studio, data: bytes, source: str) -> dict:
    now = time.time()
    # Stage payload bytes (write + fsync) outside studio._lock.
    staged: Path | None = stage_bytes(studio.refs_dir, data, prefix=".ref-add-")
    try:
        with studio._lock:
            meta = refs_meta_strict(studio)
            items, promoted_path = _materialize_legacy_locked(studio, _ref_items_with_blobs_locked(studio, meta=meta))
            if len(items) >= LIMITS["refs_max"]:
                if promoted_path is not None:
                    promoted_path.unlink(missing_ok=True)
                raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
            rid = _new_ref_id()
            blob_name = _new_blob_name(rid)
            dest = studio.refs_dir / blob_name
            os.replace(staged, dest)
            staged = None
            entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now, "blob": blob_name}
            items.append(entry)
            try:
                sync_first_locked(studio, items, meta)
            except Exception:
                dest.unlink(missing_ok=True)
                if promoted_path is not None:
                    promoted_path.unlink(missing_ok=True)
                raise
            total = len(items)
            result = _public_ref_item(entry)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    studio.log(f"已添加参考图 #{total}（{source}，{len(data) // 1024} KB）")
    return result


def replace_ref(studio, ref_id: str, data: bytes, source: str) -> dict:
    now = time.time()
    # Stage payload bytes (write + fsync) outside studio._lock.
    staged: Path | None = stage_bytes(studio.refs_dir, data, prefix=".ref-replace-")
    old_blob_to_remove: Path | None = None
    try:
        with studio._lock:
            meta = refs_meta_strict(studio)
            items, promoted_path = _materialize_legacy_locked(studio, _ref_items_with_blobs_locked(studio, meta=meta))
            idx = next((i for i, it in enumerate(items) if it["id"] == ref_id), -1)
            if idx < 0:
                if ref_id == "legacy" and items:
                    idx = 0
                else:
                    if promoted_path is not None:
                        promoted_path.unlink(missing_ok=True)
                    raise ValueError("未找到要替换的参考图")
            rid = items[idx]["id"]
            old_bname = _valid_blob_name(items[idx].get("blob"))
            new_bname = _new_blob_name(rid)
            new_path = studio.refs_dir / new_bname
            os.replace(staged, new_path)
            staged = None
            items[idx] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now, "blob": new_bname}
            try:
                sync_first_locked(studio, items, meta)
            except Exception:
                new_path.unlink(missing_ok=True)
                if promoted_path is not None:
                    promoted_path.unlink(missing_ok=True)
                raise
            if old_bname and old_bname != new_bname:
                old_blob_to_remove = studio.refs_dir / old_bname
            result = _public_ref_item(items[idx])
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    if old_blob_to_remove is not None:
        old_blob_to_remove.unlink(missing_ok=True)
    studio.log(f"已替换参考图 #{idx + 1}（{source}，{len(data) // 1024} KB）")
    return result


def remove_ref(studio, ref_id: str) -> bool:
    to_remove: list[Path] = []
    with studio._lock:
        meta = refs_meta_strict(studio)
        items = _ref_items_with_blobs_locked(studio, meta=meta)
        if ref_id == "legacy":
            if not items or items[0]["id"] != "legacy":
                return False
            sync_first_locked(studio, [], meta)
            return True
        kept = []
        removed = False
        for it in items:
            if it["id"] == ref_id:
                bname = _valid_blob_name(it.get("blob"))
                if bname:
                    to_remove.append(studio.refs_dir / bname)
                to_remove.append(ref_item_path(studio, ref_id))
                removed = True
            else:
                kept.append(it)
        if not removed:
            return False
        sync_first_locked(studio, kept, meta)
    for path in to_remove:
        path.unlink(missing_ok=True)
    return True


def set_ref(studio, slot: str, data: bytes, source: str) -> str:
    now = time.time()
    # Stage payload bytes (write + fsync) into refs_dir outside studio._lock.
    staged: Path | None = stage_bytes(
        studio.refs_dir,
        data,
        prefix=".last_frame-" if slot == "last" else ".ref-set-",
    )
    old_blob_to_remove: Path | None = None
    committed_id = ""
    try:
        with studio._lock:
            if slot == "last":
                meta = refs_meta_strict(studio)
                old_last = meta.get("last") if isinstance(meta.get("last"), dict) else {}
                old_bname = _valid_blob_name(old_last.get("blob"))
                new_bname = _new_blob_name("last")
                new_path = studio.refs_dir / new_bname
                os.replace(staged, new_path)
                staged = None
                new_meta = copy.deepcopy(meta)
                new_meta["last"] = {"source": source, "updated_at": now, "blob": new_bname}
                try:
                    save_refs_meta_locked(studio, new_meta)
                except Exception:
                    new_path.unlink(missing_ok=True)
                    raise
                last_alias = _legacy_ref_file(studio, "last")
                _safe_sync_alias(studio, new_path, last_alias)
                _cleanup_abandoned_links(studio.root, last_alias.name)
                if old_bname and old_bname != new_bname:
                    old_blob_to_remove = studio.refs_dir / old_bname
            else:
                meta = refs_meta_strict(studio)
                items, promoted_path = _materialize_legacy_locked(studio, _ref_items_with_blobs_locked(studio, meta=meta))
                old_bname = None
                if items:
                    rid = items[0]["id"]
                    old_bname = _valid_blob_name(items[0].get("blob"))
                    new_bname = _new_blob_name(rid)
                    new_path = studio.refs_dir / new_bname
                    os.replace(staged, new_path)
                    staged = None
                    items[0] = {"id": rid, "bytes": len(data), "source": source, "updated_at": now, "blob": new_bname}
                else:
                    rid = _new_ref_id()
                    new_bname = _new_blob_name(rid)
                    new_path = studio.refs_dir / new_bname
                    os.replace(staged, new_path)
                    staged = None
                    items = [{"id": rid, "bytes": len(data), "source": source, "updated_at": now, "blob": new_bname}]
                try:
                    sync_first_locked(studio, items, meta)
                except Exception:
                    new_path.unlink(missing_ok=True)
                    if promoted_path is not None:
                        promoted_path.unlink(missing_ok=True)
                    raise
                committed_id = rid
                if old_bname and old_bname != new_bname:
                    old_blob_to_remove = studio.refs_dir / old_bname
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    if old_blob_to_remove is not None:
        old_blob_to_remove.unlink(missing_ok=True)
    studio.log(f"已设置{'尾帧' if slot == 'last' else '参考图 / 首帧'}（{source}，{len(data) // 1024} KB）")
    return committed_id


def clear_ref(studio, slot: str) -> None:
    to_remove: list[Path] = []
    with studio._lock:
        meta = refs_meta_strict(studio)
        if slot == "last":
            old_last = meta.get("last") if isinstance(meta.get("last"), dict) else {}
            old_bname = _valid_blob_name(old_last.get("blob"))
            new_meta = copy.deepcopy(meta)
            new_meta.pop("last", None)
            save_refs_meta_locked(studio, new_meta)
            last_alias = _legacy_ref_file(studio, "last")
            to_remove.append(last_alias)
            if old_bname:
                to_remove.append(studio.refs_dir / old_bname)
            _cleanup_abandoned_links(studio.root, last_alias.name)
        else:
            for it in _ref_items_with_blobs_locked(studio, meta=meta):
                if it["id"] != "legacy":
                    bname = _valid_blob_name(it.get("blob"))
                    if bname:
                        to_remove.append(studio.refs_dir / bname)
                    to_remove.append(ref_item_path(studio, it["id"]))
            sync_first_locked(studio, [], meta)
    for path in to_remove:
        path.unlink(missing_ok=True)


def prepend_ref(studio, data: bytes, source: str) -> dict:
    now = time.time()
    # Stage payload bytes (write + fsync) outside studio._lock.
    staged: Path | None = stage_bytes(studio.refs_dir, data, prefix=".ref-prepend-")
    old_blob_to_remove: Path | None = None
    try:
        with studio._lock:
            meta = refs_meta_strict(studio)
            items, promoted_path = _materialize_legacy_locked(studio, _ref_items_with_blobs_locked(studio, meta=meta))
            existing_idx = next((i for i, it in enumerate(items) if it.get("source") == source), -1)
            old_bname = None
            if existing_idx >= 0:
                existing = items.pop(existing_idx)
                rid = existing["id"]
                old_bname = _valid_blob_name(existing.get("blob"))
            else:
                if len(items) >= LIMITS["refs_max"]:
                    if promoted_path is not None:
                        promoted_path.unlink(missing_ok=True)
                    raise ValueError(f"最多可添加 {LIMITS['refs_max']} 张参考图，请先移除不需要的图片")
                rid = _new_ref_id()
            new_bname = _new_blob_name(rid)
            new_path = studio.refs_dir / new_bname
            os.replace(staged, new_path)
            staged = None
            entry = {"id": rid, "bytes": len(data), "source": source, "updated_at": now, "blob": new_bname}
            items.insert(0, entry)
            try:
                sync_first_locked(studio, items, meta)
            except Exception:
                new_path.unlink(missing_ok=True)
                if promoted_path is not None:
                    promoted_path.unlink(missing_ok=True)
                raise
            if old_bname and old_bname != new_bname:
                old_blob_to_remove = studio.refs_dir / old_bname
            result = _public_ref_item(entry)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    if old_blob_to_remove is not None:
        old_blob_to_remove.unlink(missing_ok=True)
    studio.log(f"已设为首帧并保留其余参考图（{source}，{len(data) // 1024} KB）")
    return result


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
        raise ValueError("只能把图片作品设为参考图或首尾帧")
    try:
        data = found[1].read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("图片作品已移除，请重新选择") from exc
    if slot == "last":
        set_ref(studio, "last", data, f"round:{rid}")
    elif prepend:
        prepend_ref(studio, data, f"round:{rid}")
    elif append:
        add_ref(studio, data, f"round:{rid}")
    else:
        set_ref(studio, "first", data, f"round:{rid}")
