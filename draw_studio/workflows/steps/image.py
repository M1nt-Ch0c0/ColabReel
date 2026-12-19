"""Executor for the `image_gen` workflow step."""
from __future__ import annotations

from typing import Any

from ...errors import StepCanceled
from ...generation.catalog import DEFAULTS
from ...generation.parameters import normalize_job
from ..definitions import normalize_scene_index, render_template
from ..execution_inputs import IMAGE_DEFAULT, StepExecution
from ..graph import VAR_RE
from ..scene_identity import Scene, source_shot
from . import (
    collect_ref_blobs_from_sources,
    get_scenes,
    safe_int,
    select_scenes,
    template_ctx,
)
from .scene_jobs import SceneBatch


def exec_image_gen(engine: Any, execution: StepExecution) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    prompt_tpl = str(cfg.get("prompt_template") or IMAGE_DEFAULT)

    def standalone_scene(index, title):
        scene = {"index": index, "title": title}
        if any(t in {"scene", "scene.keyframe_prompt"} for t in VAR_RE.findall(prompt_tpl)):
            scene["keyframe_prompt"] = execution.topic
        return scene

    scenes_from = str(cfg.get("scenes_from") or "").strip()
    scenes = get_scenes(run, scenes_from)
    target_scene = normalize_scene_index(cfg.get("scene_index"))
    max_scenes = safe_int(cfg.get("max_scenes"), 8, low=1, high=8)
    if target_scene is not None:
        if scenes:
            scenes = select_scenes(scenes, target_scene)
        else:
            scenes = [standalone_scene(target_scene, f"镜头 {target_scene}")]
    elif scenes:
        if len(scenes) > max_scenes:
            engine._append_run_log(
                run,
                f"步骤「{step['name']}」的 max_scenes={max_scenes} 小于上游分镜数（{len(scenes)}），仅处理前 {max_scenes} 镜",
            )
        scenes = scenes[:max_scenes]
    else:
        scenes = [standalone_scene(1, "单张关键帧")]

    ref_sources = cfg.get("ref_sources") or []
    prefix = str(cfg.get("prompt_prefix") or "").strip()
    batch = SceneBatch(engine, execution, len(scenes))

    for pos, sc in enumerate(scenes, start=1):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc_idx = target_scene if target_scene is not None else safe_int(sc.get("index"), pos, low=1)
        scene = Scene(pos, sc_idx, source_shot(sc))
        title = sc.get("title") or f"镜头 {sc_idx}"
        if batch.use_adoption(scene, title):
            continue
        ctx = template_ctx(run, {"scene": sc})
        prompt = render_template(prompt_tpl, ctx).strip()
        if prefix:
            prompt = f"{prefix}, {prompt}" if prompt else prefix
        if not prompt:
            prompt = str(sc.get("keyframe_prompt") or execution.topic).strip()
        width = safe_int(cfg.get("width"), 1280, low=64)
        height = safe_int(cfg.get("height"), 768, low=64)
        ref_blobs = collect_ref_blobs_from_sources(engine, run, ref_sources, scene_index=sc_idx, shot_id=scene.source)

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
        batch.generate(scene, payload, ref_blobs, row={
            "title": title,
            "prompt": prompt, "ref_count": len(ref_blobs),
        })

    return batch.output()
