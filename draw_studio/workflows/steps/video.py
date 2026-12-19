"""Executor for the `video_gen` workflow step."""
from __future__ import annotations

import random
import secrets
from typing import Any

from ... import media as default_media
from ...errors import JobCanceled, StepCanceled
from ...generation.catalog import DEFAULTS, LIMITS, VIDEO_WORKFLOWS
from ...generation.masked_edit import source_image
from ...generation.parameters import normalize_job
from ...generation.studio import Studio
from ..definitions import normalize_auto_chain, normalize_scene_index
from ..execution_inputs import StepExecution
from ..graph import active_port
from . import (
    get_scenes,
    keyframe_items,
    legacy_video_scene_fingerprints,
    load_keyframe_blob,
    match_item_for_scene,
    reconcile_scene_job,
    safe_int,
    scene_job_fingerprint,
    select_scenes,
    upstream_video_shots,
    video_images,
    video_reference,
)


def _best_effort_cancel(studio: Any, job_id: str) -> None:
    cancel_fn = getattr(studio, "cancel_job", None)
    if callable(cancel_fn):
        try:
            cancel_fn(job_id)
        except Exception:
            pass


def _enqueue_preallocated_video(
    studio: Any,
    reserved_job_id: str,
    payload: dict[str, Any],
    ref_blobs: list[bytes],
    last_ref: bytes | None,
) -> str:
    """Admit a preallocated video job using `enqueue_frozen` on real Studio so IDs match pre-persisted `scene_jobs`."""
    use_frozen = (
        isinstance(studio, Studio)
        and getattr(type(studio), "enqueue_with_refs", None) is Studio.enqueue_with_refs
        and "enqueue_with_refs" not in studio.__dict__
        and hasattr(studio, "enqueue_frozen")
    )
    if use_frozen:
        p = dict(payload)
        p.pop("count", None)
        if p.get("seed") is None or p["seed"] < 0:
            p["seed"] = random.randint(0, 2**31 - 2)
        blobs = [b for b in (ref_blobs or []) if b][: LIMITS["refs_max"]]
        if p.get("workflow") == "fl2va":
            blobs = blobs[:1]
        p["has_image"] = bool(blobs)
        p["ref_count"] = len(blobs)
        if p.get("has_last_image") and last_ref:
            p["has_last_image"] = True
            eff_last = last_ref
        else:
            p["has_last_image"] = False
            eff_last = None
        created = studio.enqueue_frozen([(reserved_job_id, p)], blobs, eff_last, None)
        return str(created[0]["id"])
    created = studio.enqueue_with_refs(payload, ref_blobs=ref_blobs, last_ref=last_ref)
    return str(created[0]["id"])


def exec_video_gen(engine: Any, execution: StepExecution, *, media=default_media) -> dict[str, Any]:
    run, step = execution.run, execution.step
    if not engine.studio.colab.has_credentials():
        raise RuntimeError("尚未完成 Google Colab 授权，无法执行生视频步骤")
    cfg = step["config"]
    wf = str(cfg.get("workflow") or "fl2va")
    if wf not in {w["id"] for w in VIDEO_WORKFLOWS}:
        wf = "fl2va"
    target_scene = normalize_scene_index(cfg.get("scene_index"))
    auto_chain = normalize_auto_chain(cfg.get("auto_chain"))
    upstream = upstream_video_shots(run, step)
    kf_items = keyframe_items(run, str(cfg.get("keyframe_from") or ""))
    pr_items = ((run.get("step_states") or {}).get(str(cfg.get("prompts_from") or "")) or {}).get("output", {}).get("items") or []
    script_scenes = get_scenes(run, str(cfg.get("scenes_from") or ""))
    extra_refs = cfg.get("extra_ref_sources") or []
    use_extra_refs = active_port("extra_ref_sources", cfg)

    if target_scene is not None:
        if script_scenes:
            scenes = select_scenes(script_scenes, target_scene)
        elif len(pr_items) > 1:
            scenes = select_scenes(pr_items, target_scene)
        elif not pr_items and len(kf_items) > 1:
            scenes = select_scenes(kf_items, target_scene)
        else:
            scenes = [{"index": target_scene, "title": f"镜头 {target_scene}"}]
        total = 1
    else:
        scenes = script_scenes or pr_items or kf_items or list(upstream.values())
        total = max(len(pr_items), len(kf_items), len(scenes), 1)
    existing_jobs = engine._get_step_scene_jobs(run["id"], step["id"]) if hasattr(engine, "_get_step_scene_jobs") else {}
    items: list[dict[str, Any]] = []
    round_ids: list[str] = []

    for idx in range(total):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc = scenes[idx] if idx < len(scenes) else {"index": idx + 1, "title": f"镜头 {idx + 1}"}
        sc_idx = target_scene if target_scene is not None else safe_int(
            sc.get("index", sc.get("scene_index")), idx + 1, low=1,
        )
        pr = match_item_for_scene(pr_items, sc_idx, idx, explicit_scene=target_scene is not None)
        if target_scene is None and pr.get("scene_index") is not None:
            sc_idx = safe_int(pr.get("scene_index"), sc_idx, low=1)
        scene_key = f"{idx + 1}:{sc_idx}"
        prev_entry = existing_jobs.get(scene_key)
        kf = match_item_for_scene(kf_items, sc_idx, idx, explicit_scene=target_scene is not None)
        title = pr.get("title") or sc.get("title") or f"镜头 {sc_idx}"

        prompt = str(pr.get("video_prompt") or sc.get("video_prompt") or sc.get("keyframe_prompt") or execution.topic).strip()
        if not prompt:
            raise RuntimeError(f"第 {idx + 1} 镜缺少视频提示词")

        kf_rid = str(pr.get("keyframe_round_id") or "")
        kf_blob: bytes | None = None
        if not kf_rid and pr.get("keyframe_asset_file"):
            kf_rid, kf_blob = load_keyframe_blob(engine, run["id"], {"asset_file": pr["keyframe_asset_file"]})
        if not kf_rid and kf_blob is None and kf:
            kf_rid, kf_blob = load_keyframe_blob(engine, run["id"], kf)

        auto_chain_vid_rid = ""
        # auto_chain extracts the previous segment's last frame as this segment's first frame.
        if auto_chain["enabled"] and wf != "t2va" and not kf_rid and kf_blob is None and upstream:
            prev_shot = (
                next(iter(upstream.values()))
                if len(upstream) == 1
                else (upstream.get(sc_idx - 1) or upstream.get(sc_idx) or list(upstream.values())[-1])
            )
            prev_vid_rid = str((prev_shot or {}).get("round_id") or "")
            found_prev = engine.store.media_path(prev_vid_rid) if prev_vid_rid else None
            if not found_prev or found_prev[0] != "video":
                raise ValueError(f"auto_chain 未找到上游视频片段 {prev_vid_rid or '(空)'}")
            auto_chain_vid_rid = prev_vid_rid
            reused_kf = (
                str(prev_entry.get("keyframe_round_id") or "")
                if isinstance(prev_entry, dict) and prev_entry.get("auto_chain_video_id") == prev_vid_rid
                else ""
            )
            found_reused = engine.store.media_path(reused_kf) if reused_kf else None
            if found_reused and found_reused[0] == "image":
                kf_rid = reused_kf
            else:
                kf_rid = str(media.video_frame(engine.store, prev_vid_rid, found_prev[1], "last", 0.0))
                engine._append_run_log(run, f"auto_chain 已从上游片段 {prev_vid_rid} 抽取末帧 {kf_rid} 作为第 {sc_idx} 镜首帧")

        reference = video_reference(
            cfg,
            upstream,
            sc_idx,
            pr,
            allow_previous_fallback=bool(auto_chain["enabled"]),
        )
        clip_id = reference.get("video_round_id")
        task = (reference.get("video_task") or "edit") if clip_id else None
        sources = (extra_refs or (reference.get("extra_ref_sources") if clip_id else [])) if use_extra_refs else []
        ref_blobs = video_images(engine, run, wf, kf_rid, sources, sc_idx, task, keyframe_blob=kf_blob)
        tail_id = (cfg.get("last_frame_round_id") or pr.get("last_frame_round_id")) if wf == "fl2va" else None
        tail = source_image(engine.store, tail_id) if tail_id else None
        if wf != "t2va" and not (ref_blobs or clip_id or tail):
            raise ValueError(f"第 {idx + 1} 镜缺少参考素材，请选择关键帧、参考素材或文生视频模式")
        raw_body: dict[str, Any] = {
            "mode": "video",
            "model": cfg.get("model") or DEFAULTS["video"]["model"],
            "workflow": wf,
            **({"video_round_id": clip_id, "video_task": task} if clip_id else {}),
            **({"last_frame_round_id": tail_id} if tail else {}),
            "prompt": prompt,
            "negative": cfg.get("negative") or "",
            "width": cfg.get("width") or 1280,
            "height": cfg.get("height") or 768,
            "num_frames": cfg.get("num_frames") or 124,
            "steps": cfg.get("steps") or 30,
            "cfg": cfg.get("cfg") or 5.0,
            "seed": cfg.get("seed", -1),
            "auto_offload": cfg.get("auto_offload", True),
            "offload_mode": cfg.get("offload_mode"),
            "h3_precision": cfg.get("h3_precision", "bf16"),
            "gpu": cfg.get("gpu") or DEFAULTS["gpu"],
            "gpu_pool": cfg.get("gpu_pool") or [cfg.get("gpu") or DEFAULTS["gpu"]],
            "poll_rounds": cfg.get("poll_rounds") or 2,
            "poll_all_proxies": cfg.get("poll_all_proxies", False),
            "loras": cfg.get("loras") or [],
            "has_image": bool(ref_blobs),
            "idea": f"[工作流 {run['id']}] {title}",
        }
        payload = normalize_job(raw_body)
        payload.update(
            workflow_run_id=run["id"],
            workflow_step_id=step["id"],
            held_only=True,
            runtime_endpoint=cfg.get("runtime_endpoint", ""),
        )
        fp = scene_job_fingerprint(payload, ref_blobs, tail)
        legacy_fps = (
            legacy_video_scene_fingerprints(payload, ref_blobs, tail)
            if isinstance(prev_entry, dict) and prev_entry.get("fingerprint") != fp
            else ()
        )
        rid, seed_val, attach_job_id = reconcile_scene_job(
            engine, prev_entry, expected_kind="video", fingerprint=fp, legacy_fingerprints=legacy_fps,
        )
        completed_entry: dict[str, Any] | None = None
        if rid is not None:
            engine._append_run_log(run, f"复用已完成视频片段 {idx + 1}/{total}（#{rid}），跳过重算")
            if isinstance(prev_entry, dict):
                completed_entry = {
                    **prev_entry,
                    "round_id": rid,
                    "scene_index": sc_idx,
                    "keyframe_round_id": kf_rid,
                    **({"auto_chain_video_id": auto_chain_vid_rid} if auto_chain_vid_rid else {}),
                    "fingerprint": fp,
                    "seed": seed_val,
                }
        else:
            if attach_job_id is not None:
                job_id = attach_job_id
                engine._set_step_progress(
                    run["id"], step["id"], f"正在生成视频片段 {idx + 1}/{total}：{title}", active_job_id=job_id
                )
            else:
                reserved_job_id = "j" + secrets.token_hex(12)
                engine._set_step_progress(
                    run["id"], step["id"], f"正在生成视频片段 {idx + 1}/{total}：{title}", active_job_id=reserved_job_id
                )
                reservation = {
                    "job_id": reserved_job_id,
                    "round_id": None,
                    "scene_index": sc_idx,
                    "keyframe_round_id": kf_rid,
                    **({"auto_chain_video_id": auto_chain_vid_rid} if auto_chain_vid_rid else {}),
                    "fingerprint": fp,
                }
                # Persist reservation BEFORE queue admission so ENOSPC/crash can never leave an untracked duplicate job.
                if hasattr(engine, "_record_step_scene_job"):
                    if engine._record_step_scene_job(run["id"], step["id"], scene_key, reservation) is False:
                        raise StepCanceled()
                existing_jobs[scene_key] = dict(reservation)
                job_id = _enqueue_preallocated_video(engine.studio, reserved_job_id, payload, ref_blobs, tail)
                if job_id != reserved_job_id:
                    engine._set_step_progress(
                        run["id"], step["id"], f"正在生成视频片段 {idx + 1}/{total}：{title}", active_job_id=job_id
                    )
                    if hasattr(engine, "_record_step_scene_job"):
                        updated_res = {**reservation, "job_id": job_id}
                        try:
                            if engine._record_step_scene_job(run["id"], step["id"], scene_key, updated_res) is False:
                                _best_effort_cancel(engine.studio, job_id)
                                raise StepCanceled()
                        except BaseException:
                            _best_effort_cancel(engine.studio, job_id)
                            raise
                        existing_jobs[scene_key] = updated_res
            done = engine.studio.wait_for_job(job_id, cancel_check=engine._cancel_event.is_set)
            if done.get("status") == "canceled":
                raise JobCanceled()
            if done.get("status") != "done" or not done.get("round_id"):
                raise RuntimeError(f"第 {idx + 1} 镜视频生成失败：{done.get('error') or done.get('status')}")
            rid = str(done["round_id"])
            seed_val = done.get("seed")
            completed_entry = {
                "job_id": job_id,
                "round_id": rid,
                "scene_index": sc_idx,
                "keyframe_round_id": kf_rid,
                **({"auto_chain_video_id": auto_chain_vid_rid} if auto_chain_vid_rid else {}),
                "fingerprint": fp,
                "seed": seed_val,
            }
        round_ids.append(rid)
        items.append({
            "scene_index": sc_idx,
            "title": title,
            "keyframe_round_id": kf_rid,
            "prompt": prompt[:400],
            "round_id": rid,
            "seed": seed_val,
        })
        partial_out = (
            {
                "items": items,
                "round_ids": round_ids,
                "count": len(items),
                "partial": True,
                "completed": len(items),
                "total": total,
            }
            if total > 1 and idx + 1 < total
            else None
        )
        if completed_entry is not None and hasattr(engine, "_record_step_scene_job"):
            if partial_out is not None:
                engine._record_step_scene_job(run["id"], step["id"], scene_key, completed_entry, partial_output=partial_out)
            elif prev_entry != completed_entry:
                engine._record_step_scene_job(run["id"], step["id"], scene_key, completed_entry)

    return {"items": items, "round_ids": round_ids, "count": len(items)}
