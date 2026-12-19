"""Executor for the `h3_prompt` workflow step."""
from __future__ import annotations

from typing import Any

from ...errors import StepCanceled
from ...generation.catalog import DEFAULTS, VIDEO_WORKFLOWS
from ...generation.job_identity import input_digest
from ...generation.masked_edit import source_image
from ...generation.video_reference import VIDEO_TASKS, probe_reference_video
from ..definitions import normalize_scene_index, render_template
from ..execution_inputs import StepExecution
from ..graph import active_port
from ..prompt_rules import PromptConversation, normalize_h3_prompt
from ..scene_identity import Scene, source_shot
from . import (
    get_scenes,
    keyframe_items,
    load_keyframe_blob,
    match_item_for_scene,
    safe_int,
    select_scenes,
    template_ctx,
    upstream_video_shots,
    video_images,
    video_reference,
)


def exec_h3_prompt(engine: Any, execution: StepExecution) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    wf = str(cfg.get("workflow") or "fl2va")
    if wf not in {w["id"] for w in VIDEO_WORKFLOWS}:
        wf = "fl2va"
    num_frames = safe_int(cfg.get("num_frames"), DEFAULTS["video"]["num_frames"], low=1)
    scenes_from = str(cfg.get("scenes_from") or "").strip()
    keyframe_from = str(cfg.get("keyframe_from") or "").strip()
    extra_refs = (cfg.get("extra_ref_sources") or []) if active_port("extra_ref_sources", cfg) else []
    target_scene = normalize_scene_index(cfg.get("scene_index"))
    upstream = upstream_video_shots(run, step)
    checked_clips: set[str] = set()
    tail_id = cfg.get("last_frame_round_id") if wf == "fl2va" else None
    tail = source_image(engine.store, tail_id) if tail_id else None
    ctx_base = template_ctx(run)
    extra_inst = render_template(cfg.get("instruction") or "", ctx_base).strip()

    kf_items = keyframe_items(run, keyframe_from)
    script_scenes = get_scenes(run, scenes_from)
    if target_scene is not None:
        if script_scenes:
            scenes = select_scenes(script_scenes, target_scene)
        elif len(kf_items) > 1:
            scenes = select_scenes(kf_items, target_scene)
        else:
            scenes = [{"index": target_scene, "title": f"镜头 {target_scene}"}]
        total = 1
    else:
        scenes = script_scenes or kf_items or list(upstream.values())
        total = max(len(scenes), len(kf_items), 1)
    items: list[dict[str, Any]] = []
    prior = run["step_states"].get(step["id"]) or {}
    previous_prompts = {
        item["source_shot_id"]: item for item in (prior.get("output") or {}).get("items", [])
        if isinstance(item, dict) and item.get("source_shot_id") and item.get("shot_id")
    }
    saved = {
        row["source_shot_id"]: row.get("fingerprint") for row in (prior.get("scene_jobs") or {}).values()
        if isinstance(row, dict) and row.get("source_shot_id")
    }
    conversation = PromptConversation(
        run["id"], "workflow", "", run["id"], step["id"], engine._cancel_event, parallel_step=True,
    )

    for idx in range(total):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc = scenes[idx] if idx < len(scenes) else {"index": idx + 1, "title": f"镜头 {idx + 1}"}
        sc_idx = target_scene if target_scene is not None else safe_int(
            sc.get("index", sc.get("scene_index")), idx + 1, low=1,
        )
        source = source_shot(sc)
        kf = match_item_for_scene(kf_items, sc_idx, idx, explicit_scene=target_scene is not None,
                                  shot_id=source, share_single=True)
        scene = Scene(idx + 1, sc_idx, source or source_shot(kf))
        reference = video_reference(cfg, upstream, sc_idx, shot_id=scene.source)
        clip_id = reference.get("video_round_id")
        task = (reference.get("video_task") or "edit") if clip_id else None
        if clip_id and clip_id not in checked_clips:
            found = engine.store.media_path(clip_id)
            if not found or found[0] != "video" or task not in VIDEO_TASKS:
                raise ValueError("请在 H3 提示词步骤重新选择参考视频和用途")
            probe_reference_video(found[1])
            checked_clips.add(clip_id)
        engine._set_step_progress(run["id"], step["id"], f"正在看图写 H3 视频提示词 {idx + 1}/{total}…")

        kf_asset = str(kf.get("asset_file") or "") if kf and not kf.get("round_id") else ""
        kf_rid, kf_blob = load_keyframe_blob(engine, run["id"], kf) if kf else ("", None)
        image_blobs = video_images(engine, run, wf, kf_rid, extra_refs, sc_idx, task, keyframe_blob=kf_blob, shot_id=scene.source)
        override_images = [
            ("<Picture 1> (First Frame at 0.00s)" if wf == "fl2va" else f"<Picture {i}>", blob)
            for i, blob in enumerate(image_blobs, 1)
        ]
        if tail:
            override_images.append((f"<Picture {len(override_images) + 1}> (Last Frame at end)", tail))

        brief_parts = [
            f"Shot title: {sc.get('title') or f'Shot {sc_idx}'}",
            f"Action & camera: {sc.get('video_prompt') or sc.get('keyframe_prompt') or execution.topic}",
        ]
        if sc.get("audio_notes"):
            brief_parts.append(f"Audio & dialogue notes: {sc['audio_notes']}")
        if extra_inst:
            brief_parts.append(f"Director guidance: {extra_inst}")
        brief = "\n".join(brief_parts)

        # A human-edited prompt remains authoritative for the same material.
        # The reference id matters even if two gallery files have identical bytes.
        if scene.source:
            digest = input_digest(
                {"brief": brief, "workflow": wf, "frames": num_frames, "keyframe": kf_rid,
                 "asset": kf_asset, "clip": clip_id, "task": task, "tail": tail_id, "sources": extra_refs},
                image_blobs, tail,
            )
            execution.scene_products[scene.legacy_key] = {**scene.fields(), "fingerprint": digest}
            if saved.get(scene.source) == digest and scene.source in previous_prompts:
                saved_prompt = previous_prompts[scene.source]
                execution.reused_shots.add(saved_prompt["shot_id"])
                items.append({**saved_prompt, **scene.fields()})
                continue

        conversation.title = f"{step.get('name') or 'H3 视频提示词'} · 第 {sc_idx} 镜"
        res = engine.studio.write_prompt_rich(
            brief,
            mode="video",
            workflow=wf,
            num_frames=num_frames,
            ref_count=len(override_images),
            override_images=override_images,
            conversation=conversation,
            **({"video_task": task} if task else {}),
            **({"has_last_image": True} if tail else {}),
        )
        prompt_text = normalize_h3_prompt(
            res["prompt"],
            workflow=wf,
            num_frames=num_frames,
            has_first_image=bool(image_blobs),
            has_last_image=bool(tail),
        )
        items.append({
            **scene.fields(),
            "title": sc.get("title") or f"镜头 {sc_idx}",
            "keyframe_round_id": kf_rid,
            **({"keyframe_asset_file": kf_asset} if kf_asset and kf_blob is not None else {}),
            **({"video_round_id": clip_id, "video_task": task, "extra_ref_sources": extra_refs} if clip_id else {}),
            **({"last_frame_round_id": tail_id} if tail else {}),
            "video_prompt": prompt_text,
            "format": res.get("format") or "",
            "images_used": res.get("images_used") or 0,
        })

    return {"workflow": wf, "num_frames": num_frames, "items": items, "count": len(items)}
