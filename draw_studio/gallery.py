#!/usr/bin/env python3
"""Gallery storage for ColabReel.

Layout (all under ``<root>/out``):

    rounds/<id>.png | <id>.mp4     generated media (id = zero padded, monotonic, never reused)
    rounds/<id>.json               metadata (prompt, model, params, starred, created_at ...)
    rounds/<id>.thumb.jpg          optional thumbnail produced on the Colab side
    rounds/.seq                    last allocated id
    trash/<same files>             soft-deleted rounds, auto purged after TRASH_DAYS

Deleting a round moves it to ``trash/`` first; it can be restored until it is purged.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol

from .errors import StateConflict
from .media import video_info

ID_RE = re.compile(r"\d{3,7}")
MEDIA_RE = re.compile(r"(\d{3,7})\.(png|mp4)")


def _parse_trash_days(raw: str | None, default: int = 7) -> int:
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        return max(1, value)
    except ValueError:
        return default


TRASH_DAYS = _parse_trash_days(os.environ.get("QP_TRASH_DAYS"))
META_KEEP = (
    "prompt", "prompt_template", "negative", "engine", "model", "comfy",
    "custom_transformer_repo", "custom_transformer_file",
    "workflow", "gpu", "width", "height", "steps",
    "cfg", "seed", "num_frames", "loras", "has_image", "has_last_image", "chain",
    "offload_mode", "auto_offload", "h3_precision", "h3_attempt", "h3_plan", "h3_peak_gib", "duration_s", "boot_s", "infer_s", "job_id", "idea", "chain_from",
    "task_id", "attempt_number", "retry_of",
    "workflow_run_id", "workflow_step_id", "source_rounds", "transition", "video_task", "video_reference_source",
    "media_duration_s", "media_operation", "source_range_s", "source_time_s", "muted", "edit_source_id",
)


_QUERY_NUM_RE = re.compile(r"^#?([0-9]+)$")


def _query_matches_item(item: dict, parsed_terms: list[tuple[str, int | None]]) -> bool:
    prompt = str(item.get("prompt") or "").lower()
    idea = str(item.get("idea") or "").lower()
    model = str(item.get("model") or "").lower()
    rid = str(item.get("id") or "")
    rid_num = int(rid) if (rid.isascii() and rid.isdigit()) else None
    return all(
        term in prompt
        or term in idea
        or term in model
        or (term_num is not None and rid_num is not None and term_num == rid_num)
        for term, term_num in parsed_terms
    )


def _size(n: int) -> str:
    return f"{n / 1048576:.1f} MB" if n >= 1048576 else f"{max(1, n // 1024)} KB"


def _stage_copy(src: Path, dest_dir: Path, prefix: str) -> Path:
    """Copy ``src`` into a fsynced hidden temp file in ``dest_dir`` ready for atomic ``os.replace``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=prefix, suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        try:
            os.fchmod(fd, 0o644)
        except OSError:
            pass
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


def _atomic_copy(src: Path, dest: Path) -> None:
    """Copy ``src`` to ``dest`` atomically via a unique temp file in ``dest.parent`` + fsync + os.replace."""
    tmp_path = _stage_copy(src, dest.parent, f".{dest.name}.")
    try:
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_text(dest: Path, content: str) -> None:
    """Write UTF-8 text to ``dest`` atomically via a unique temp file + fsync + os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        try:
            os.fchmod(fd, 0o644)
        except OSError:
            pass
        closed = True
        with os.fdopen(fd, "w", encoding="utf-8") as dst_f:
            dst_f.write(content)
            dst_f.flush()
            os.fsync(dst_f.fileno())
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


def probe_image_dimensions(path: Path) -> tuple[int | None, int | None]:
    """Read pixel dimensions from PNG / JPEG / WebP headers using stdlib only."""
    try:
        with path.open("rb") as fh:
            head = fh.read(32)
            if len(head) < 12:
                return None, None
            if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                chunk = head[12:16]
                if chunk == b"VP8X" and len(head) >= 30:
                    return 1 + int.from_bytes(head[24:27], "little"), 1 + int.from_bytes(head[27:30], "little")
                if chunk == b"VP8L" and len(head) >= 25:
                    b0, b1, b2, b3 = head[21:25]
                    return 1 + (((b1 & 0x3F) << 8) | b0), 1 + (((b3 & 0x0F) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
                if chunk == b"VP8 " and len(head) >= 30:
                    return int(struct.unpack("<H", head[26:28])[0] & 0x3FFF), int(struct.unpack("<H", head[28:30])[0] & 0x3FFF)
            if head[:2] == b"\xff\xd8":
                fh.seek(2)
                while True:
                    prefix = fh.read(1)
                    if not prefix:
                        break
                    if prefix != b"\xff":
                        continue
                    marker = fh.read(1)
                    while marker == b"\xff":
                        marker = fh.read(1)
                    if not marker:
                        break
                    m = marker[0]
                    if m in {0xD8, 0xD9, 0x01} or 0xD0 <= m <= 0xD7:
                        continue
                    seg_b = fh.read(2)
                    if len(seg_b) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_b)[0]
                    if seg_len < 2:
                        break
                    if m in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                        sof = fh.read(5)
                        if len(sof) == 5:
                            h, w = struct.unpack(">HH", sof[1:5])
                            return int(w), int(h)
                        break
                    fh.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None, None
    return None, None


class VideoTimebase(Protocol):
    def duration(self, frames: int) -> float: ...


class Store:
    def __init__(
        self, out_dir: Path, logger: Callable[[str], None], *,
        video_timings: Mapping[str, VideoTimebase] | None = None, default_video_repo: str = "",
    ) -> None:
        self._video_timings = dict(video_timings or {})
        self._default_video_repo = default_video_repo
        self.out = out_dir
        self.rounds = out_dir / "rounds"
        self.trash = out_dir / "trash"
        self.log = logger
        self._lock = threading.RLock()
        self.rev = 1  # bumps on every gallery mutation; UI uses it to know when to reload
        self._latest_synced: dict[str, str | None] = {}
        self.on_change: Callable[[dict], None] | None = None
        self.rounds.mkdir(parents=True, exist_ok=True)
        self.trash.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._reconcile_trash_locked()

    # ── helpers ───────────────────────────────────────────────────────

    def _notify_change(self, payload: dict) -> None:
        cb = self.on_change
        if callable(cb):
            try:
                cb(payload)
            except Exception:
                pass

    def _stats_locked(self) -> dict:
        items = [self._item(self.rounds, rid, p) for rid, p in self._media_in(self.rounds).items()]
        return {
            "count": len(items),
            "images": sum(1 for i in items if i["kind"] == "image"),
            "videos": sum(1 for i in items if i["kind"] == "video"),
            "starred": sum(1 for i in items if i["starred"]),
            "bytes": sum(i["bytes"] for i in items),
        }

    @staticmethod
    def valid_id(rid: str) -> bool:
        return isinstance(rid, str) and bool(ID_RE.fullmatch(rid))

    def _bump(self) -> None:
        self.rev += 1

    @staticmethod
    def _media_in(folder: Path) -> dict[str, Path]:
        found: dict[str, Path] = {}
        if not folder.exists():
            return found
        for p in folder.iterdir():
            m = MEDIA_RE.fullmatch(p.name)
            if m:
                found[m.group(1)] = p
        return found

    @staticmethod
    def _files_for(folder: Path, rid: str) -> list[Path]:
        names = [f"{rid}.png", f"{rid}.mp4", f"{rid}.json", f"{rid}.thumb.jpg"]
        return [folder / n for n in names if (folder / n).exists()]

    @staticmethod
    def _read_meta_strict(path: Path) -> dict:
        """Read a JSON sidecar strictly for mutations/reconciliation.

        Returns ``{}`` only when ``path`` genuinely does not exist. Raises
        ``OSError`` or ``ValueError`` (including ``UnicodeDecodeError`` and
        ``json.JSONDecodeError``) when an existing sidecar is unreadable or invalid.
        """
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"元数据文件格式无效（非 JSON 对象）：{path.name}")
        return data

    @staticmethod
    def _read_meta(path: Path) -> dict:
        try:
            return Store._read_meta_strict(path)
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _write_meta(path: Path, meta: dict) -> None:
        _atomic_write_text(path, json.dumps(meta, ensure_ascii=False, indent=2))

    def _item(self, folder: Path, rid: str, media: Path) -> dict:
        meta = self._read_meta(folder / f"{rid}.json")
        st = media.stat()
        kind = "video" if media.suffix == ".mp4" else "image"
        thumb = folder / f"{rid}.thumb.jpg"
        size_bytes = st.st_size + (thumb.stat().st_size if thumb.exists() else 0)
        item = {
            "id": rid,
            "kind": kind,
            "prompt": str(meta.get("prompt") or ""),
            "model": meta.get("model") or (self._default_video_repo if kind == "video" else ""),
            "created_at": int(meta.get("created_at") or st.st_mtime),
            "bytes": size_bytes,
            "starred": bool(meta.get("starred")),
            "has_thumb": thumb.exists(),
            "mtime": int(st.st_mtime),
        }
        for key in META_KEEP:
            if key in meta and key not in item:
                item[key] = meta[key]
        if kind == "video" and "media_duration_s" not in item:
            if meta.get("workflow") == "stitch" and meta.get("duration_s"):
                item["media_duration_s"] = meta["duration_s"]
            elif isinstance(meta.get("num_frames"), int) and meta["num_frames"] > 0:
                n = meta["num_frames"]
                # New records include the measured media duration. Only legacy
                # records without it need a timebase supplied by the application.
                timing = self._video_timings.get(str(item["model"]).casefold(),
                                                 self._video_timings.get(self._default_video_repo.casefold()))
                if timing is not None:
                    item["media_duration_s"] = round(timing.duration(n), 3)
        if kind == "image" and (not item.get("width") or not item.get("height")):
            pw, ph = probe_image_dimensions(media)
            if pw and ph:
                item["width"] = pw
                item["height"] = ph
        if "deleted_at" in meta:
            item["deleted_at"] = int(meta["deleted_at"])
        return item

    # ── id allocation ─────────────────────────────────────────────────

    def _next_id(self) -> str:
        seq_file = self.rounds / ".seq"
        last = 0
        try:
            last = int(seq_file.read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            last = 0
        existing = [int(r) for r in self._media_in(self.rounds)] + [
            int(r) for r in self._media_in(self.trash)
        ]
        nxt = max([last, *existing]) + 1
        _atomic_write_text(seq_file, str(nxt))
        return f"{nxt:03d}"

    # ── queries ───────────────────────────────────────────────────────

    def list(
        self,
        kind: str = "",
        starred: bool | None = None,
        q: str = "",
        order: str = "desc",
        offset: int = 0,
        limit: int = 0,
        *,
        round_ids: list[str] | set[str] | tuple[str, ...] | None = None,
        created_after: int | None = None,
        created_before: int | None = None,
    ) -> dict:
        with self._lock:
            items = [self._item(self.rounds, rid, p) for rid, p in self._media_in(self.rounds).items()]
            rev = self.rev
        stats = {
            "count": len(items),
            "images": sum(1 for i in items if i["kind"] == "image"),
            "videos": sum(1 for i in items if i["kind"] == "video"),
            "starred": sum(1 for i in items if i["starred"]),
            "bytes": sum(i["bytes"] for i in items),
        }
        if kind in {"image", "video"}:
            items = [i for i in items if i["kind"] == kind]
        if starred is not None:
            items = [i for i in items if i["starred"] == starred]
        if round_ids is not None:
            wanted = {str(r).strip() for r in round_ids if str(r).strip()}
            wanted_nums = {r.lstrip("0") for r in wanted if r.isdigit()}
            items = [
                i for i in items
                if i["id"] in wanted or (i["id"].lstrip("0") in wanted_nums)
            ]
        if created_after is not None:
            items = [i for i in items if i["created_at"] >= created_after]
        if created_before is not None:
            items = [i for i in items if i["created_at"] <= created_before]
        if q:
            terms = q.lower().split()
            if terms:
                parsed_terms = [
                    (t, int(m.group(1)) if (m := _QUERY_NUM_RE.fullmatch(t)) else None)
                    for t in terms
                ]
                items = [i for i in items if _query_matches_item(i, parsed_terms)]
        items.sort(key=lambda i: int(i["id"]), reverse=(order != "asc"))
        total = len(items)
        if offset:
            items = items[offset:]
        if limit:
            items = items[:limit]
        return {"rounds": items, "total": total, "stats": stats, "rev": rev}

    def get(self, rid: str) -> dict | None:
        if not self.valid_id(rid):
            return None
        with self._lock:
            media = self.media_path(rid)
            if not media:
                return None
            item = self._item(self.rounds, rid, media[1])
            item["meta"] = self._read_meta(self.rounds / f"{rid}.json")
            return item

    def is_trashed(self, rid: str) -> bool:
        return self.media_path(rid, trash=True) is not None

    def media_path(self, rid: str, trash: bool = False) -> tuple[str, Path] | None:
        if not self.valid_id(rid):
            return None
        folder = self.trash if trash else self.rounds
        for ext, kind in ((".mp4", "video"), (".png", "image")):
            p = folder / f"{rid}{ext}"
            if p.exists():
                return kind, p
        return None

    def thumb_path(self, rid: str, trash: bool = False) -> Path | None:
        if not self.valid_id(rid):
            return None
        p = (self.trash if trash else self.rounds) / f"{rid}.thumb.jpg"
        return p if p.exists() else None

    @staticmethod
    def _valid_deleted_at(value) -> int | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
        return None

    def _reconcile_trash_locked(self) -> None:
        """Reconcile partially completed soft-delete moves and stamp missing deletion timestamps conservatively."""
        trash_media = self._media_in(self.trash)
        rounds_media = self._media_in(self.rounds)
        # Drop any uncommitted trash metadata left behind if a crash happened before moving media.
        for p in list(self.trash.glob("*.json")):
            rid = p.stem
            if self.valid_id(rid) and rid in rounds_media and rid not in trash_media:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        now = int(time.time())
        for rid in trash_media:
            trash_meta_path = self.trash / f"{rid}.json"
            rounds_meta_path = self.rounds / f"{rid}.json"
            rounds_thumb_path = self.rounds / f"{rid}.thumb.jpg"
            trash_thumb_path = self.trash / f"{rid}.thumb.jpg"
            if rid not in rounds_media and rounds_thumb_path.exists() and not trash_thumb_path.exists():
                try:
                    os.replace(rounds_thumb_path, trash_thumb_path)
                except OSError:
                    pass
            trash_meta_missing = False
            try:
                raw_trash_meta = trash_meta_path.read_text(encoding="utf-8")
                parsed = json.loads(raw_trash_meta)
                if not isinstance(parsed, dict):
                    raise ValueError("metadata is not a JSON object")
                meta: dict = parsed
            except FileNotFoundError:
                trash_meta_missing = True
                meta = {}
            except (OSError, ValueError) as exc:
                self.log(f"回收站作品 #{rid} 元数据不可读或损坏，已跳过修复：{exc}")
                continue

            has_valid_ts = self._valid_deleted_at(meta.get("deleted_at")) is not None
            if rid not in rounds_media and rounds_meta_path.exists():
                if trash_meta_missing or not has_valid_ts:
                    try:
                        rounds_meta = self._read_meta_strict(rounds_meta_path)
                    except (OSError, ValueError) as exc:
                        self.log(f"作品 #{rid} 原元数据不可读，已跳过回收站元数据合并：{exc}")
                        continue
                    merged = {**rounds_meta, **meta}
                    ts = self._valid_deleted_at(merged.get("deleted_at")) or now
                    merged["deleted_at"] = ts
                    try:
                        self._write_meta(trash_meta_path, merged)
                        rounds_meta_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    try:
                        rounds_meta_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            elif not has_valid_ts:
                meta["deleted_at"] = now
                try:
                    self._write_meta(trash_meta_path, meta)
                except OSError:
                    pass

    def job_round_map_checked(self) -> tuple[dict[str, str], bool]:
        """Map persisted ``job_id`` -> committed round ID and report whether any sidecar was unreadable."""
        mapping: dict[str, str] = {}
        incomplete = False
        with self._lock:
            for folder in (self.trash, self.rounds):
                media = self._media_in(folder)
                for rid in sorted(media, key=int):
                    meta_path = folder / f"{rid}.json"
                    try:
                        meta = self._read_meta_strict(meta_path)
                    except (OSError, ValueError) as exc:
                        incomplete = True
                        self.log(f"作品 #{rid} 元数据不可读，已保守跳过：{exc}")
                        continue
                    jid = meta.get("job_id")
                    if isinstance(jid, str) and jid.strip():
                        mapping[jid.strip()] = rid
        return mapping, incomplete

    def job_round_map(self) -> dict[str, str]:
        """Map persisted ``job_id`` -> committed round ID (prefers live rounds over trash)."""
        mapping, _ = self.job_round_map_checked()
        return mapping

    def latest(self, kind: str = "") -> dict | None:
        with self._lock:
            media = self._media_in(self.rounds)
            for rid in sorted(media, key=int, reverse=True):
                p = media[rid]
                k = "video" if p.suffix == ".mp4" else "image"
                if not kind or k == kind:
                    return self._item(self.rounds, rid, p)
        return None

    def latest_media_path(self, kind: str = "image", *, repair: bool = True) -> Path | None:
        """Resolve latest media from the committed round index and atomically repair drifted latest.* cache."""
        ext = ".mp4" if kind == "video" else ".png"
        fname = "latest.mp4" if kind == "video" else "latest.png"
        cache_path = self.out / fname
        with self._lock:
            latest = self.latest(kind)
            if not latest:
                if repair:
                    try:
                        cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self._latest_synced[kind] = None
                return None
            rid = latest["id"]
            canonical = self.rounds / f"{rid}{ext}"
            if not canonical.exists():
                return None
            needs_repair = repair and (self._latest_synced.get(kind) != rid or not cache_path.exists())
        if needs_repair:
            staged: Path | None = None
            try:
                staged = _stage_copy(canonical, self.out, f".{fname}.")
                with self._lock:
                    current = self.latest(kind)
                    if current and current["id"] == rid:
                        os.replace(staged, cache_path)
                        staged = None
                        self._latest_synced[kind] = rid
            except OSError as exc:
                self.log(f"修复 {fname} 缓存失败：{exc}")
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
        return canonical

    def storage_stats(self) -> dict:
        with self._lock:
            rounds = self.list()["stats"]
            trash = self.trash_list()
            disk = shutil.disk_usage(self.out)
        return {
            "rounds": rounds,
            "trash": {
                "count": trash["count"],
                "bytes": trash["bytes"],
                "retention_days": trash["retention_days"],
            },
            "total_bytes": rounds["bytes"] + trash["bytes"],
            "disk_free_bytes": int(disk.free),
            "disk_total_bytes": int(disk.total),
        }

    # ── mutations ─────────────────────────────────────────────────────

    def save(self, src: Path, kind: str, meta: dict, thumb: Path | None = None) -> str:
        # Phase 1: Probe media and stage all large files outside Store._lock (no ffprobe/fsync under lock).
        if kind == "video" and not meta.get("media_duration_s"):
            try:
                meta = {**meta, **video_info(src)}
            except ValueError:
                pass  # Keep generated media when the local FFmpeg installation is unavailable.
        probed_dims: tuple[int | None, int | None] = (None, None)
        if kind == "image" and (not meta.get("width") or not meta.get("height")):
            probed_dims = probe_image_dimensions(src)
        has_thumb = thumb is not None and thumb.exists() and thumb.stat().st_size > 64

        ext = ".mp4" if kind == "video" else ".png"
        latest_name = "latest.mp4" if kind == "video" else "latest.png"
        latest = self.out / latest_name
        staged_media: Path | None = None
        staged_thumb: Path | None = None
        staged_latest: Path | None = None
        latest_stage_err: OSError | None = None
        try:
            staged_media = _stage_copy(src, self.rounds, ".stage-media-")
            if has_thumb and thumb is not None:
                staged_thumb = _stage_copy(thumb, self.rounds, ".stage-thumb-")
            try:
                staged_latest = _stage_copy(staged_media, self.out, f".{latest_name}.")
            except OSError as exc:
                latest_stage_err = exc

            data = {k: v for k, v in meta.items() if v is not None}
            data["kind"] = kind
            data["created_at"] = int(time.time())
            data.setdefault("starred", False)
            if kind == "image" and (not data.get("width") or not data.get("height")):
                pw, ph = probed_dims if all(probed_dims) else probe_image_dimensions(staged_media)
                if pw and ph:
                    data["width"] = pw
                    data["height"] = ph

            # Phase 2: Commit metadata + thumbnail BEFORE publishing visible media file under Store._lock.
            # _media_in() discovers rounds by <rid>.png/.mp4, so committing media last guarantees
            # a round can never become visible without its metadata.
            with self._lock:
                rid = self._next_id()
                dest = self.rounds / f"{rid}{ext}"
                meta_dest = self.rounds / f"{rid}.json"
                thumb_dest = self.rounds / f"{rid}.thumb.jpg"
                try:
                    self._write_meta(meta_dest, data)
                    if staged_thumb is not None:
                        os.replace(staged_thumb, thumb_dest)
                        staged_thumb = None
                    os.replace(staged_media, dest)
                    staged_media = None
                except Exception:
                    dest.unlink(missing_ok=True)
                    thumb_dest.unlink(missing_ok=True)
                    meta_dest.unlink(missing_ok=True)
                    raise
                if staged_latest is not None:
                    try:
                        os.replace(staged_latest, latest)
                        staged_latest = None
                        self._latest_synced[kind] = rid
                    except OSError as exc:
                        self._latest_synced[kind] = None
                        self.log(f"更新最新作品缓存失败（作品 #{rid} 已保存）：{exc}")
                elif latest_stage_err is not None:
                    self._latest_synced[kind] = None
                    self.log(f"更新最新作品缓存失败（作品 #{rid} 已保存）：{latest_stage_err}")
                self._bump()
                saved_item = self._item(self.rounds, rid, dest) if self.on_change else None
                saved_rev = self.rev
                saved_stats = self._stats_locked() if self.on_change else None
            if saved_item is not None:
                self._notify_change({
                    "action": "upsert",
                    "round_id": rid,
                    "round": saved_item,
                    "rev": saved_rev,
                    "stats": saved_stats,
                })
            return rid
        finally:
            for p in (staged_media, staged_thumb, staged_latest):
                if p is not None:
                    p.unlink(missing_ok=True)

    def set_star(self, rid: str, starred: bool) -> bool:
        event_payload = None
        with self._lock:
            found = self.media_path(rid)
            if not found:
                return False
            path = self.rounds / f"{rid}.json"
            meta = self._read_meta_strict(path)
            meta["starred"] = bool(starred)
            self._write_meta(path, meta)
            self._bump()
            if self.on_change:
                event_payload = {
                    "action": "upsert",
                    "round_id": rid,
                    "round": self._item(self.rounds, rid, found[1]),
                    "rev": self.rev,
                    "stats": self._stats_locked(),
                }
        if event_payload is not None:
            self._notify_change(event_payload)
        return True

    def _invalidate_stale_latest_locked(self) -> None:
        """Unlink emptied latest.* caches and invalidate drifted markers without copying data under Store._lock."""
        for kind, fname in (("image", "latest.png"), ("video", "latest.mp4")):
            latest = self.latest(kind)
            target = self.out / fname
            if not latest:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                self._latest_synced[kind] = None
            elif self._latest_synced.get(kind) != latest["id"] or not target.exists():
                self._latest_synced[kind] = None

    def _sync_latest_unlocked(self) -> None:
        """Stage and atomically publish stale latest.* caches outside Store._lock."""
        for kind, ext, fname in (("image", ".png", "latest.png"), ("video", ".mp4", "latest.mp4")):
            target = self.out / fname
            for _ in range(3):
                with self._lock:
                    latest = self.latest(kind)
                    if not latest:
                        try:
                            target.unlink(missing_ok=True)
                        except OSError:
                            pass
                        self._latest_synced[kind] = None
                        break
                    rid = latest["id"]
                    if self._latest_synced.get(kind) == rid and target.exists():
                        break
                    src = self.rounds / f"{rid}{ext}"
                    if not src.exists():
                        self._latest_synced[kind] = None
                        break
                staged: Path | None = None
                try:
                    staged = _stage_copy(src, self.out, f".{fname}.")
                except OSError as exc:
                    with self._lock:
                        current = self.latest(kind)
                        if not current or current["id"] != rid:
                            continue
                        self._latest_synced[kind] = None
                    self.log(f"刷新 {fname} 失败：{exc}")
                    break
                try:
                    with self._lock:
                        current = self.latest(kind)
                        if current and current["id"] == rid:
                            try:
                                os.replace(staged, target)
                                staged = None
                                self._latest_synced[kind] = rid
                            except OSError as exc:
                                self._latest_synced[kind] = None
                                self.log(f"刷新 {fname} 失败：{exc}")
                            break
                finally:
                    if staged is not None:
                        staged.unlink(missing_ok=True)

    def _delete_soft_locked(self, rid: str, media_path: Path) -> None:
        """Persist trash metadata with deleted_at BEFORE moving media into trash/."""
        rounds_meta_path = self.rounds / f"{rid}.json"
        trash_meta_path = self.trash / f"{rid}.json"
        rounds_thumb_path = self.rounds / f"{rid}.thumb.jpg"
        trash_thumb_path = self.trash / f"{rid}.thumb.jpg"
        meta = self._read_meta_strict(rounds_meta_path)
        meta["deleted_at"] = int(time.time())
        self._write_meta(trash_meta_path, meta)
        moved_thumb = False
        try:
            if rounds_thumb_path.exists():
                os.replace(rounds_thumb_path, trash_thumb_path)
                moved_thumb = True
            os.replace(media_path, self.trash / media_path.name)
        except Exception:
            if moved_thumb:
                try:
                    os.replace(trash_thumb_path, rounds_thumb_path)
                except OSError:
                    pass
            try:
                trash_meta_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        try:
            rounds_meta_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _delete_locked(self, ids: Iterable[str], permanent: bool = False) -> dict:
        deleted, missing, freed = [], [], 0
        try:
            for rid in dict.fromkeys(ids):
                rid = str(rid)
                found = self.media_path(rid)
                if not found:
                    missing.append(rid)
                    continue
                files = self._files_for(self.rounds, rid)
                item_bytes = sum(f.stat().st_size for f in files)
                if permanent:
                    for f in files:
                        f.unlink(missing_ok=True)
                else:
                    self._delete_soft_locked(rid, found[1])
                freed += item_bytes
                deleted.append(rid)
        finally:
            if deleted:
                self._invalidate_stale_latest_locked()
                self._bump()
        return {"deleted": deleted, "missing": missing, "bytes": freed, "permanent": permanent}

    def _log_deleted(self, deleted: list[str], freed: int, permanent: bool) -> None:
        self.log(
            f"{'永久删除' if permanent else '已移入回收站'} {len(deleted)} 个作品："
            + "、".join(deleted[:12]) + ("…" if len(deleted) > 12 else "")
            + f"（{_size(freed)}）"
        )

    def delete(self, ids: Iterable[str], permanent: bool = False) -> dict:
        result: dict | None = None
        event_payload = None
        try:
            with self._lock:
                result = self._delete_locked(ids, permanent=permanent)
                if result["deleted"] and self.on_change:
                    event_payload = {
                        "action": "delete",
                        "round_ids": list(result["deleted"]),
                        **({"round_id": result["deleted"][0]} if len(result["deleted"]) == 1 else {}),
                        "permanent": bool(permanent),
                        "rev": self.rev,
                        "stats": self._stats_locked(),
                    }
        finally:
            if result is None or result["deleted"]:
                self._sync_latest_unlocked()
        if result["deleted"]:
            self._log_deleted(result["deleted"], result["bytes"], permanent)
        if event_payload is not None:
            self._notify_change(event_payload)
        return result

    def cleanup_plan(
        self,
        older_than_days: float | None,
        keep_latest: int | None,
        kind: str = "",
        include_starred: bool = False,
        max_mb: float | None = None,
    ) -> list[dict]:
        items = self.list(kind=kind)["rounds"]  # newest first
        protected: set[str] = set()
        if keep_latest is not None and keep_latest > 0:
            protected = {i["id"] for i in items[:keep_latest]}
        cutoff = time.time() - older_than_days * 86400 if older_than_days is not None else None

        if max_mb is not None and older_than_days is None and keep_latest is None:
            limit_bytes = int(max(0.0, max_mb) * 1048576)
            total_bytes = sum(i["bytes"] for i in items)
            plan = []
            for it in reversed(items):
                if total_bytes <= limit_bytes:
                    break
                if it["starred"] and not include_starred:
                    continue
                plan.append(it)
                total_bytes -= it["bytes"]
            plan.reverse()
            return plan

        plan = []
        for it in items:
            if it["id"] in protected:
                continue
            if it["starred"] and not include_starred:
                continue
            if cutoff is not None and it["created_at"] >= cutoff:
                continue
            plan.append(it)
        return plan

    def apply_cleanup(
        self, expected_ids: list[str], *, older_than_days: float | None, keep_latest: int | None,
        kind: str, include_starred: bool, max_mb: float | None, permanent: bool,
    ) -> tuple[list[dict], dict]:
        # Revalidate and apply under the same lock as saves, stars and deletes; sync latest.* unlocked.
        applied: dict | None = None
        event_payload = None
        sync_needed = False
        try:
            with self._lock:
                plan = self.cleanup_plan(older_than_days, keep_latest, kind, include_starred, max_mb)
                if sorted(item["id"] for item in plan) != sorted(expected_ids):
                    raise StateConflict("作品列表已变化，请重新预览后再清理")
                sync_needed = bool(plan)
                applied = self._delete_locked((item["id"] for item in plan), permanent=permanent)
                if applied["deleted"] and self.on_change:
                    event_payload = {
                        "action": "delete",
                        "round_ids": list(applied["deleted"]),
                        **({"round_id": applied["deleted"][0]} if len(applied["deleted"]) == 1 else {}),
                        "permanent": bool(permanent),
                        "rev": self.rev,
                        "stats": self._stats_locked(),
                    }
        finally:
            if sync_needed and (applied is None or applied["deleted"]):
                self._sync_latest_unlocked()
        if applied["deleted"]:
            self._log_deleted(applied["deleted"], applied["bytes"], permanent)
        if event_payload is not None:
            self._notify_change(event_payload)
        return plan, applied

    # ── trash ─────────────────────────────────────────────────────────

    def trash_list(self) -> dict:
        with self._lock:
            self._reconcile_trash_locked()
            items = [self._item(self.trash, rid, p) for rid, p in self._media_in(self.trash).items()]
        now = int(time.time())
        for it in items:
            deleted_at = self._valid_deleted_at(it.get("deleted_at")) or now
            it["deleted_at"] = deleted_at
            it["purge_at"] = int(deleted_at + TRASH_DAYS * 86400)
        items.sort(key=lambda i: i["deleted_at"], reverse=True)
        return {
            "items": items,
            "count": len(items),
            "bytes": sum(i["bytes"] for i in items),
            "retention_days": TRASH_DAYS,
            "now": now,
        }

    def restore(self, ids: Iterable[str]) -> dict:
        restored, missing = [], []
        event_payload = None
        try:
            with self._lock:
                try:
                    for rid in dict.fromkeys(ids):
                        rid = str(rid)
                        found = self.media_path(rid, trash=True)
                        if not found:
                            missing.append(rid)
                            continue
                        trash_meta_path = self.trash / f"{rid}.json"
                        rounds_meta_path = self.rounds / f"{rid}.json"
                        trash_thumb_path = self.trash / f"{rid}.thumb.jpg"
                        rounds_thumb_path = self.rounds / f"{rid}.thumb.jpg"
                        meta = self._read_meta_strict(trash_meta_path)
                        meta.pop("deleted_at", None)
                        self._write_meta(rounds_meta_path, meta)
                        moved_thumb = False
                        try:
                            if trash_thumb_path.exists():
                                os.replace(trash_thumb_path, rounds_thumb_path)
                                moved_thumb = True
                            os.replace(found[1], self.rounds / found[1].name)
                        except Exception:
                            if moved_thumb:
                                try:
                                    os.replace(rounds_thumb_path, trash_thumb_path)
                                except OSError:
                                    pass
                            try:
                                rounds_meta_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                            raise
                        try:
                            trash_meta_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        restored.append(rid)
                finally:
                    if restored:
                        self._invalidate_stale_latest_locked()
                        self._bump()
                        if self.on_change:
                            restored_items = []
                            for r in restored:
                                mp = self.media_path(r)
                                if mp:
                                    restored_items.append(self._item(self.rounds, r, mp[1]))
                            event_payload = {
                                "action": "restore",
                                "round_ids": list(restored),
                                **({"round_id": restored[0]} if len(restored) == 1 else {}),
                                "rounds": restored_items,
                                "rev": self.rev,
                                "stats": self._stats_locked(),
                            }
        finally:
            if restored:
                self._sync_latest_unlocked()
        if restored:
            self.log(f"已从回收站恢复 {len(restored)} 个作品：" + "、".join(restored[:12]))
        if event_payload is not None:
            self._notify_change(event_payload)
        return {"restored": restored, "missing": missing}

    def purge(self, ids: Iterable[str] | None = None, older_than_days: float | None = None) -> dict:
        purged, freed = [], 0
        event_payload = None
        with self._lock:
            listing = self.trash_list()["items"]
            wanted = None if ids is None else {str(i) for i in ids}
            cutoff = time.time() - older_than_days * 86400 if older_than_days is not None else None
            for it in listing:
                if wanted is not None and it["id"] not in wanted:
                    continue
                if cutoff is not None and it["deleted_at"] > cutoff:
                    continue
                for f in self._files_for(self.trash, it["id"]):
                    freed += f.stat().st_size
                    f.unlink(missing_ok=True)
                purged.append(it["id"])
            if purged and self.on_change:
                event_payload = {
                    "action": "purge",
                    "round_ids": list(purged),
                    **({"round_id": purged[0]} if len(purged) == 1 else {}),
                    "rev": self.rev,
                    "stats": self._stats_locked(),
                }
        if purged:
            self.log(f"回收站已彻底删除 {len(purged)} 个作品（释放 {_size(freed)}）")
        if event_payload is not None:
            self._notify_change(event_payload)
        return {"purged": purged, "bytes": freed}

    def auto_purge(self) -> None:
        try:
            self.purge(older_than_days=TRASH_DAYS)
        except Exception as exc:  # never let housekeeping crash the server
            self.log(f"回收站自动清理失败：{exc}")
