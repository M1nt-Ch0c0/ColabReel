"""Executor for the `video_gen` workflow step."""
from __future__ import annotations

from typing import Any

from ... import media as default_media
from ...errors import StepCanceled
from ...colab.model_registry import runtime_profile
from ...generation.catalog import DEFAULTS
from ...generation.masked_edit import source_image
from ...generation.parameters import normalize_job
from ..definitions import normalize_auto_chain, normalize_scene_index
from ..execution_inputs import StepExecution
from ..graph import active_port
from ..scene_identity import Scene, source_shot
from . import (
    get_scenes,
    keyframe_items,
    load_keyframe_blob,
    match_item_for_scene,
    previous_clip,
    safe_int,
    select_scenes,
    upstream_video_shots,
    video_images,
    video_reference,
)
from .scene_jobs import SceneBatch


def exec_video_gen(engine: Any, execution: StepExecution, *, media=default_media) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    profile = runtime_profile("video", cfg.get("model"))
    wf = profile.workflow(cfg.get("workflow"), preferred="fl2va")
    assert profile.timing is not None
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
    batch = SceneBatch(engine, execution, total)

    for idx in range(total):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc = scenes[idx] if idx < len(scenes) else {"index": idx + 1, "title": f"镜头 {idx + 1}"}
        sc_idx = target_scene if target_scene is not None else safe_int(
            sc.get("index", sc.get("scene_index")), idx + 1, low=1,
        )
        source = source_shot(sc)
        pr = match_item_for_scene(pr_items, sc_idx, idx, explicit_scene=target_scene is not None, shot_id=source)
        if target_scene is None and not source and pr.get("scene_index") is not None:
            sc_idx = safe_int(pr.get("scene_index"), sc_idx, low=1)
        source = source or source_shot(pr)
        kf = match_item_for_scene(kf_items, sc_idx, idx, explicit_scene=target_scene is not None,
                                  shot_id=source, share_single=True)
        scene = Scene(idx + 1, sc_idx, source or source_shot(kf))
        prev_entry = batch.previous(scene)
        title = pr.get("title") or sc.get("title") or f"镜头 {sc_idx}"

        if batch.use_adoption(scene, title):
            continue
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
        previous_id = source_shot(batch.items[-1]) if batch.items else None
        # auto_chain extracts the previous segment's last frame as this segment's first frame.
        if auto_chain["enabled"] and wf != "t2va" and not kf_rid and kf_blob is None and upstream:
            prev_shot = previous_clip(upstream, sc_idx, scene.source, previous_id)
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
            allow_previous_fallback=bool(auto_chain["enabled"]), shot_id=scene.source, previous_id=previous_id,
        )
        clip_id = reference.get("video_round_id")
        task = (reference.get("video_task") or "edit") if clip_id else None
        sources = (extra_refs or (reference.get("extra_ref_sources") if clip_id else [])) if use_extra_refs else []
        ref_blobs = video_images(engine, run, wf, kf_rid, sources, sc_idx, task, keyframe_blob=kf_blob, shot_id=scene.source)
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
            "num_frames": cfg.get("num_frames") or profile.timing.default,
            "steps": cfg.get("steps") or 30,
            "cfg": cfg.get("cfg") or 5.0,
            "seed": cfg.get("seed", -1),
            "auto_offload": cfg.get("auto_offload", True),
            "offload_mode": cfg.get("offload_mode"),
            **({"h3_precision": cfg.get("h3_precision", profile.precisions[0])} if profile.precisions else {}),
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
        batch.generate(
            scene, payload, ref_blobs, tail=tail,
            row={"title": title, "keyframe_round_id": kf_rid, "prompt": prompt[:400]},
            references={
                "keyframe_round_id": kf_rid,
                **({"auto_chain_video_id": auto_chain_vid_rid} if auto_chain_vid_rid else {}),
            },
        )

    return batch.output()
