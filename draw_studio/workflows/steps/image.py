"""Executor for the `image_gen` workflow step."""
from __future__ import annotations

from typing import Any

from ...errors import JobCanceled, StepCanceled
from ...generation.catalog import DEFAULTS
from ...generation.parameters import normalize_job
from ..definitions import normalize_scene_index, render_template
from . import (
    collect_ref_blobs_from_sources,
    get_scenes,
    reconcile_scene_job,
    safe_int,
    scene_job_fingerprint,
    select_scenes,
    template_ctx,
)


def exec_image_gen(engine: Any, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    if not engine.studio.colab.has_credentials():
        raise RuntimeError("尚未完成 Google Colab 授权，无法执行生图步骤")
    cfg = step["config"]
    scenes_from = str(cfg.get("scenes_from") or "").strip()
    scenes = get_scenes(run, scenes_from)
    target_scene = normalize_scene_index(cfg.get("scene_index"))
    max_scenes = safe_int(cfg.get("max_scenes"), 6, low=1, high=8)
    if target_scene is not None:
        if scenes:
            scenes = select_scenes(scenes, target_scene)
        else:
            scenes = [{"index": target_scene, "title": f"镜头 {target_scene}", "keyframe_prompt": run.get("topic") or ""}]
    elif scenes:
        scenes = scenes[:max_scenes]
    else:
        scenes = [{"index": 1, "title": "单张关键帧", "keyframe_prompt": run.get("topic") or ""}]

    ref_sources = cfg.get("ref_sources") or []
    prompt_tpl = str(cfg.get("prompt_template") or "{{scene.keyframe_prompt}}")
    prefix = str(cfg.get("prompt_prefix") or "").strip()
    existing_jobs = engine._get_step_scene_jobs(run["id"], step["id"]) if hasattr(engine, "_get_step_scene_jobs") else {}
    items: list[dict[str, Any]] = []
    round_ids: list[str] = []

    for pos, sc in enumerate(scenes, start=1):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc_idx = target_scene if target_scene is not None else safe_int(sc.get("index"), pos, low=1)
        scene_key = f"{pos}:{sc_idx}"
        engine._set_step_progress(run["id"], step["id"], f"正在生成关键帧 {pos}/{len(scenes)}：{sc.get('title', '')}")
        ctx = template_ctx(run, {"scene": sc})
        prompt = render_template(prompt_tpl, ctx).strip()
        if prefix:
            prompt = f"{prefix}, {prompt}" if prompt else prefix
        if not prompt:
            prompt = str(sc.get("keyframe_prompt") or run.get("topic") or "").strip()
        width = safe_int(cfg.get("width"), 1280, low=64)
        height = safe_int(cfg.get("height"), 768, low=64)
        ref_blobs = collect_ref_blobs_from_sources(engine, run, ref_sources, scene_index=sc_idx)

        raw_body: dict[str, Any] = {
            "mode": "image",
            "engine": cfg.get("engine") or "diffusers",
            "model": cfg.get("model") or DEFAULTS["image"]["model"],
            "prompt": prompt,
            "negative": cfg.get("negative") or "",
            "width": width,
            "height": height,
            "steps": cfg.get("steps") or 35,
            "cfg": cfg.get("cfg") or 5.0,
            "seed": cfg.get("seed", -1),
            "gpu": cfg.get("gpu") or DEFAULTS["gpu"],
            "gpu_pool": cfg.get("gpu_pool") or [cfg.get("gpu") or DEFAULTS["gpu"]],
            "poll_rounds": cfg.get("poll_rounds") or 2,
            "poll_all_proxies": cfg.get("poll_all_proxies", False),
            "loras": cfg.get("loras") or [],
            "has_image": bool(ref_blobs),
            "idea": f"[工作流 {run['id']}] {sc.get('title', '')}",
        }
        if cfg.get("comfy"):
            raw_body["comfy"] = cfg["comfy"]
        payload = normalize_job(raw_body)
        payload.update(
            workflow_run_id=run["id"],
            workflow_step_id=step["id"],
            held_only=True,
            runtime_endpoint=cfg.get("runtime_endpoint", ""),
        )
        fp = scene_job_fingerprint(payload, ref_blobs)
        prev_entry = existing_jobs.get(scene_key)
        rid, seed_val, attach_job_id = reconcile_scene_job(
            engine, prev_entry, expected_kind="image", fingerprint=fp,
        )
        if rid is None:
            if attach_job_id is not None:
                job_id = attach_job_id
            else:
                created = engine.studio.enqueue_with_refs(payload, ref_blobs=ref_blobs)
                job_id = created[0]["id"]
                if hasattr(engine, "_record_step_scene_job"):
                    engine._record_step_scene_job(
                        run["id"],
                        step["id"],
                        scene_key,
                        {"job_id": job_id, "round_id": None, "scene_index": sc_idx, "fingerprint": fp},
                    )
            done = engine.studio.wait_for_job(job_id, cancel_check=engine._cancel_event.is_set)
            if done.get("status") == "canceled":
                raise JobCanceled()
            if done.get("status") != "done" or not done.get("round_id"):
                raise RuntimeError(f"第 {pos} 镜关键帧生成失败：{done.get('error') or done.get('status')}")
            rid = str(done["round_id"])
            seed_val = done.get("seed")
            if hasattr(engine, "_record_step_scene_job"):
                engine._record_step_scene_job(
                    run["id"],
                    step["id"],
                    scene_key,
                    {"job_id": job_id, "round_id": rid, "scene_index": sc_idx, "fingerprint": fp, "seed": seed_val},
                )
        round_ids.append(rid)
        items.append({
            "scene_index": sc_idx,
            "title": sc.get("title") or f"镜头 {sc_idx}",
            "prompt": prompt,
            "round_id": rid,
            "ref_count": len(ref_blobs),
            "seed": seed_val,
        })

    return {"items": items, "round_ids": round_ids, "count": len(items)}
