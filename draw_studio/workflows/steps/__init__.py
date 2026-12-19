"""Shared helpers and step executors for WorkflowEngine."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from ...errors import StateConflict
from ...gallery import probe_image_dimensions
from ...generation.catalog import LIMITS, VIDEO_H3_PRECISIONS, VIDEO_OFFLOAD_MODES
from ...generation.job_identity import input_digest, outcome_unknown
from ...generation.masked_edit import source_image
from ..execution_inputs import MEMORY_FIELDS, RUNTIME_FIELDS, StepExecution
from ..graph import active_port
from ..scene_identity import matching_shots

_FENCE_OPEN_RE = re.compile(r"```(?:json)?\s*\r?\n", re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"\r?\n\s*```(?:\s*$|\r?\n)")


def safe_int(value: Any, default: int, *, low: int | None = None, high: int | None = None) -> int:
    """Parse an integer safely from LLM/config values without crashing on malformed strings or bools."""
    parsed: int | None = None
    if isinstance(value, bool) or value is None:
        parsed = None
    elif isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if math.isfinite(value):
            parsed = int(round(value))
    elif isinstance(value, str):
        text = value.strip()
        if text:
            try:
                fval = float(text)
                if math.isfinite(fval):
                    parsed = int(round(fval))
            except ValueError:
                match = re.search(r"-?\d+(?:\.\d+)?", text)
                if match:
                    try:
                        fval = float(match.group(0))
                        if math.isfinite(fval):
                            parsed = int(round(fval))
                    except ValueError:
                        parsed = None
    result = default if parsed is None else parsed
    if low is not None:
        result = max(low, result)
    if high is not None:
        result = min(high, result)
    return result


def _decode_first_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            return None
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract a JSON object from fenced markdown or mixed prose using balanced decoding."""
    text = str(raw or "").strip()
    if not text:
        return None
    # 1. Inspect fenced markdown blocks properly (handles inner backticks inside JSON strings).
    search_pos = 0
    while True:
        m_open = _FENCE_OPEN_RE.search(text, search_pos)
        if not m_open:
            break
        body_start = m_open.end()
        m_close = _FENCE_CLOSE_RE.search(text, body_start)
        block = text[body_start : m_close.start()] if m_close else text[body_start:]
        parsed = _decode_first_object(block.strip())
        if parsed is not None:
            return parsed
        if not m_close:
            break
        search_pos = m_close.end()
    # 2. Direct full-text parse.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 3. Balanced scan across the raw string.
    return _decode_first_object(text)


def template_ctx(run: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ctx: dict[str, Any] = {"topic": run.get("topic") or ""}
    for sid, ss in (run.get("step_states") or {}).items():
        out = ss.get("output") or {}
        ctx[sid] = out
    if extra:
        ctx.update(extra)
    if variables := run.get("workflow", {}).get("variables"):
        ctx["vars"] = variables
    return ctx


def collect_ref_blobs_from_sources(
    engine: Any,
    run: dict[str, Any],
    source_ids: list[str],
    *,
    scene_index: int | None = None,
    shot_id: str | None = None,
) -> list[bytes]:
    """Collect image bytes from referenced steps (asset_input, web_asset_fetch, image_gen)."""
    blobs: list[bytes] = []
    run_id = run["id"]
    states = run.get("step_states") or {}
    steps_by_id = {s["id"]: s for s in run["workflow"]["steps"]}

    for src_id in source_ids or []:
        st = steps_by_id.get(src_id)
        ss = states.get(src_id) or {}
        out = ss.get("output") or {}
        if not st:
            continue
        if st["type"] == "asset_input":
            files = out.get("asset_files") or st["config"].get("asset_files") or []
            for fn in files:
                p = engine.asset_path(run_id, fn)
                if p:
                    blobs.append(p.read_bytes())
            for rid in (out.get("round_ids") or st["config"].get("round_ids") or []):
                found = engine.store.media_path(str(rid))
                if found and found[0] == "image":
                    blobs.append(found[1].read_bytes())
        elif st["type"] == "web_asset_fetch":
            imgs = out.get("images") or []
            if scene_index is not None:
                linked = matching_shots(imgs, shot_id)
                matched = [im for im in imgs if im.get("scene_index") == scene_index]
                if linked is not None:
                    pick = linked
                elif matched:
                    pick = matched
                elif imgs and any(im.get("scene_index") is not None for im in imgs):
                    pick = [imgs[(scene_index - 1) % len(imgs)]]
                else:
                    pick = imgs
            else:
                pick = imgs
            for im in pick:
                p = engine.asset_path(run_id, str(im.get("filename") or ""))
                if p:
                    blobs.append(p.read_bytes())
        elif st["type"] == "image_gen":
            items = out.get("items") or []
            valid_items = [it for it in items if isinstance(it, dict) and it.get("round_id")]
            if scene_index is not None:
                linked = matching_shots(valid_items, shot_id, share_single=not out.get("partial"))
                matched = [it for it in valid_items if it.get("scene_index") == scene_index]
                if linked is not None:
                    pick_rids = [it["round_id"] for it in linked]
                elif matched:
                    pick_rids = [it["round_id"] for it in matched]
                else:
                    pick_rids = []
                    if valid_items and hasattr(engine, "_append_run_log"):
                        engine._append_run_log(
                            run,
                            f"第 {scene_index} 镜未在上游「{st.get('name') or src_id}」中找到对应参考图（共 {len(valid_items)} 张）",
                        )
            else:
                pick_rids = [it["round_id"] for it in valid_items]
            for rid in pick_rids:
                found = engine.store.media_path(str(rid))
                if found and found[0] == "image":
                    blobs.append(found[1].read_bytes())
    return blobs[: LIMITS["refs_max"]]


def get_scenes(run: dict[str, Any], scenes_from: str) -> list[dict[str, Any]]:
    if not scenes_from:
        return []
    ss = (run.get("step_states") or {}).get(scenes_from) or {}
    out = ss.get("output") or {}
    scenes = out.get("scenes")
    if isinstance(scenes, list) and scenes:
        return [s for s in scenes if isinstance(s, dict)]
    return []


def select_scenes(scenes: list[dict[str, Any]], scene_index: int | None) -> list[dict[str, Any]]:
    if scene_index is None:
        return scenes
    if not scenes:
        return [{"index": scene_index, "title": f"镜头 {scene_index}"}]
    for pos, sc in enumerate(scenes, start=1):
        idx = sc.get("index", sc.get("scene_index", pos))
        if idx == scene_index:
            return [sc]
    if 1 <= scene_index <= len(scenes):
        return [scenes[scene_index - 1]]
    raise ValueError(f"上游分镜中不存在第 {scene_index} 镜（共 {len(scenes)} 镜）")


def match_item_for_scene(
    items: list[dict[str, Any]],
    sc_idx: int,
    pos_idx: int,
    *,
    explicit_scene: bool,
    shot_id: str | None = None,
    share_single: bool = False,
) -> dict[str, Any]:
    if not items:
        return {}
    linked = matching_shots(items, shot_id, share_single=share_single)
    if linked is not None:
        return linked[0] if linked else {}
    for item in items:
        if isinstance(item, dict) and item.get("scene_index") == sc_idx:
            return item
    if explicit_scene:
        if len(items) == 1:
            return items[0]
        if 1 <= sc_idx <= len(items):
            return items[sc_idx - 1]
        return {}
    return items[pos_idx] if pos_idx < len(items) else (items[0] if len(items) == 1 else {})


def keyframe_items(run: dict[str, Any], source_id: str) -> list[dict[str, Any]]:
    sid = str(source_id or "").strip()
    if not sid:
        return []
    st = next((s for s in run.get("workflow", {}).get("steps", []) if s["id"] == sid), None)
    out = ((run.get("step_states") or {}).get(sid) or {}).get("output") or {}
    if st and st.get("type") == "asset_input":
        cfg = st.get("config") or {}
        rids = [str(r) for r in (out.get("round_ids") or cfg.get("round_ids") or []) if str(r)]
        files = [str(f) for f in (out.get("asset_files") or cfg.get("asset_files") or []) if str(f)]
        items: list[dict[str, Any]] = []
        for idx, rid in enumerate(rids, start=1):
            items.append({"scene_index": idx, "round_id": rid})
        base_idx = len(items)
        for idx, fname in enumerate(files, start=1):
            items.append({"scene_index": base_idx + idx, "asset_file": fname})
        return items
    if out.get("partial"):
        raise ValueError("关键帧尚未完整生成，请先完成上游步骤")
    return list(out.get("items") or [])


def load_keyframe_blob(engine: Any, run_id: str, kf: dict[str, Any]) -> tuple[str, bytes | None]:
    rid = str(kf.get("round_id") or "")
    if rid:
        return rid, source_image(engine.store, rid)
    fname = str(kf.get("asset_file") or "")
    if fname:
        p = engine._assets_dir(run_id) / Path(fname).name
        if p.is_file():
            return "", p.read_bytes()
    return "", None


def video_images(
    engine: Any,
    run: dict,
    workflow: str,
    keyframe: str,
    sources: list[str] | None,
    scene_index: int,
    task: str | None,
    *,
    keyframe_blob: bytes | None = None,
    shot_id: str | None = None,
) -> list[bytes]:
    if workflow == "t2va":
        return []
    if keyframe_blob is not None:
        frames = [keyframe_blob]
    elif keyframe:
        frames = [source_image(engine.store, keyframe)]
    else:
        frames = []
    refs = collect_ref_blobs_from_sources(engine, run, sources, scene_index=scene_index, shot_id=shot_id) if sources else []
    if task == "motion" and sources and not refs:
        raise ValueError("所选上游步骤没有可用的人设图，请检查素材")
    images = refs + frames if task == "motion" else frames + refs
    if task == "motion" and not images:
        raise ValueError("白模动作参考需要人设图，请选择上游参考图或关键帧")
    return images[: LIMITS["refs_max"]]


def upstream_video_shots(run: dict, step: dict) -> dict[int, dict]:
    cfg = step["config"]
    source = cfg.get("video_from")
    if not active_port("video_from", cfg) or not source:
        return {}
    for upstream in run["workflow"]["steps"]:
        if upstream["id"] != source:
            continue
        state = run["step_states"].get(source) or {}
        output = state.get("output") or {}
        if state.get("status") == "done" and not output.get("partial"):
            if upstream["type"] == "video_stitch" and output.get("final_round_id"):
                return {1: {"scene_index": 1, "title": upstream["name"], "round_id": output["final_round_id"]}}
            if upstream["type"] == "video_gen" and output.get("items"):
                return {safe_int(item.get("scene_index"), idx + 1, low=1): item for idx, item in enumerate(output["items"])}
        break
    raise ValueError(f"上游步骤 {source} 没有可用的视频产出，请检查所选步骤及运行结果")


def previous_clip(shots: dict[int, dict], scene_index: int, shot_id: str | None, previous_id: str | None) -> dict | None:
    """Follow storyboard order. An explicit single-shot run can start mid-sequence."""
    items = list(shots.values())
    linked = matching_shots(items, previous_id or shot_id, share_single=True)
    if linked is None:
        return shots.get(scene_index - 1) or shots.get(scene_index) or items[-1]
    if not linked:
        return None
    if previous_id:
        return linked[0]
    return items[max(0, items.index(linked[0]) - 1)]


def video_reference(
    cfg: dict,
    shots: dict[int, dict],
    scene_index: int,
    inherited: dict | None = None,
    *,
    allow_previous_fallback: bool = False,
    shot_id: str | None = None,
    previous_id: str | None = None,
) -> dict:
    if cfg.get("workflow") != "ref2va":
        return {}
    if not shots:
        return cfg if cfg.get("video_round_id") else (inherited or {})
    linked = matching_shots(list(shots.values()), shot_id, share_single=True)
    shot = shots.get(scene_index) if linked is None else next(iter(linked), None)
    if shot is None and allow_previous_fallback:
        if linked is None:
            shot = shots.get(scene_index - 1)
        elif previous_id:
            shot = previous_clip(shots, scene_index, shot_id, previous_id)
    if not shot or not shot.get("round_id"):
        raise ValueError(f"上游视频步骤没有镜头 {scene_index} 的片段")
    return {**cfg, "video_round_id": shot["round_id"]}


def scene_job_fingerprint(
    payload: dict[str, Any],
    ref_blobs: list[bytes] | tuple[bytes, ...] = (),
    last_ref: bytes | None = None,
    *,
    include_offload: bool = False,
) -> str:
    """Deterministic digest of a scene generation payload + ref bytes for restart reconciliation."""
    excluded = RUNTIME_FIELDS if include_offload else (RUNTIME_FIELDS | MEMORY_FIELDS)
    canonical = {k: v for k, v in payload.items() if k not in excluded}
    # The on-disk digest used by v0.14.1 includes this normalized default.
    # Retain its wire shape for rollback without hashing the live GPU policy.
    canonical["auto_fallback"] = False
    return input_digest(canonical, ref_blobs or (), last_ref)


def legacy_video_scene_fingerprints(
    payload: dict[str, Any],
    ref_blobs: list[bytes] | tuple[bytes, ...] = (),
    last_ref: bytes | None = None,
) -> set[str]:
    """Legacy digests (pre-offload-exclusion) across all valid offload/precision combinations."""
    digests = {scene_job_fingerprint(payload, ref_blobs, last_ref, include_offload=True)}
    for mode_item in VIDEO_OFFLOAD_MODES:
        mode = mode_item["id"]
        for prec_item in VIDEO_H3_PRECISIONS:
            digests.add(
                scene_job_fingerprint(
                    {**payload, "offload_mode": mode, "auto_offload": mode != "none", "h3_precision": prec_item["id"]},
                    ref_blobs,
                    last_ref,
                    include_offload=True,
                )
            )
    return digests


def reconcile_scene_job(
    engine: Any,
    prev_entry: dict[str, Any] | None,
    *,
    expected_kind: str,
    fingerprint: str,
    legacy_fingerprints: set[str] | tuple[str, ...] = (),
) -> tuple[str | None, Any, str | None]:
    """Return `(completed_round_id, seed, existing_job_id_to_wait)` from persisted per-scene state."""
    accepted = {fingerprint, *legacy_fingerprints}
    if not isinstance(prev_entry, dict) or prev_entry.get("fingerprint") not in accepted:
        return None, None, None

    prev_rid = str(prev_entry.get("round_id") or "").strip()
    if prev_rid:
        found = engine.store.media_path(prev_rid)
        if found and found[0] == expected_kind:
            return prev_rid, prev_entry.get("seed"), None

    prev_jid = str(prev_entry.get("job_id") or "").strip()
    if not prev_jid:
        return None, None, None

    if prev_entry.get("rejected"):
        return None, None, None
    # Publication and the queue receipt are two separate durable commits.
    # Check the gallery even if the last queue snapshot still says running.
    mapping, incomplete = engine.store.job_round_map_checked()
    published = mapping.get(prev_jid)
    if published:
        media = engine.store.media_path(published)
        if media and media[0] == expected_kind:
            metadata = engine.store.get(published) or {}
            return published, metadata.get("seed"), None

    job = engine.studio.find_job(prev_jid)
    if job:
        status = job.get("status")
        if status == "done" and job.get("round_id"):
            rid = str(job["round_id"])
            found = engine.store.media_path(rid)
            if found and found[0] == expected_kind:
                return rid, job.get("seed"), None
        if status in {"queued", "running"}:
            return None, None, prev_jid
        if status in {"error", "canceled"} and not outcome_unknown(job) and not incomplete:
            return None, None, None

    raise unknown_scene_outcome(prev_jid, incomplete=incomplete)


def unknown_scene_outcome(job_id: str, *, incomplete: bool = False) -> StateConflict:
    return StateConflict(
        "无法确认上次生成结果，已暂停自动重试。请检查队列和作品库，确认后可清除断点并重新生成。",
        code="job_outcome_unknown",
        details={"job_id": job_id, "gallery_incomplete": incomplete},
    )


def exec_asset_input(engine: Any, execution: StepExecution) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    files: list[str] = []
    assets_meta: list[dict[str, Any]] = []
    for fn in cfg.get("asset_files") or []:
        p = engine.asset_path(run["id"], str(fn))
        if p:
            w, h = probe_image_dimensions(p)
            files.append(p.name)
            assets_meta.append({"filename": p.name, "bytes": p.stat().st_size, "width": w, "height": h})
    rids: list[str] = []
    for rid in cfg.get("round_ids") or []:
        found = engine.store.media_path(str(rid))
        if found and found[0] == "image":
            rids.append(str(rid))
    return {
        "role": str(cfg.get("role") or "character"),
        "asset_files": files,
        "assets": assets_meta,
        "round_ids": rids,
        "count": len(files) + len(rids),
    }
