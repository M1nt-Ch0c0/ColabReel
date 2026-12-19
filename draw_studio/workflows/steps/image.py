"""Executor for the `image_gen` workflow step."""
from __future__ import annotations

import random
import secrets
from typing import Any

from ...errors import JobCanceled, StepCanceled
from ...generation.catalog import DEFAULTS, LIMITS
from ...generation.parameters import normalize_job
from ...generation.studio import Studio
from ..definitions import normalize_scene_index, render_template
from ..execution_inputs import IMAGE_DEFAULT, StepExecution
from ..graph import VAR_RE
from . import (
    collect_ref_blobs_from_sources,
    get_scenes,
    reconcile_scene_job,
    safe_int,
    scene_job_fingerprint,
    select_scenes,
    template_ctx,
)


def _best_effort_cancel(studio: Any, job_id: str) -> None:
    cancel_fn = getattr(studio, "cancel_job", None)
    if callable(cancel_fn):
        try:
            cancel_fn(job_id)
        except Exception:
            pass


def _enqueue_preallocated_image(studio: Any, reserved_job_id: str, payload: dict[str, Any], ref_blobs: list[bytes]) -> str:
    """Admit a preallocated image job using `enqueue_frozen` on real Studio so IDs match pre-persisted `scene_jobs`."""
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
        if p.get("edit_mask") and not blobs:
            raise ValueError("局部改图缺少原图素材，请重新选择图片")
        p["has_image"] = bool(blobs)
        p["ref_count"] = len(blobs)
        p["has_last_image"] = False
        created = studio.enqueue_frozen([(reserved_job_id, p)], blobs, None, None)
        return str(created[0]["id"])
    created = studio.enqueue_with_refs(payload, ref_blobs=ref_blobs)
    return str(created[0]["id"])


def exec_image_gen(engine: Any, execution: StepExecution) -> dict[str, Any]:
    run, step = execution.run, execution.step
    if not engine.studio.colab.has_credentials():
        raise RuntimeError("尚未完成 Google Colab 授权，无法执行生图步骤")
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
    existing_jobs = engine._get_step_scene_jobs(run["id"], step["id"]) if hasattr(engine, "_get_step_scene_jobs") else {}
    items: list[dict[str, Any]] = []
    round_ids: list[str] = []

    for pos, sc in enumerate(scenes, start=1):
        if engine._cancel_event.is_set():
            raise StepCanceled()
        sc_idx = target_scene if target_scene is not None else safe_int(sc.get("index"), pos, low=1)
        scene_key = f"{pos}:{sc_idx}"
        ctx = template_ctx(run, {"scene": sc})
        prompt = render_template(prompt_tpl, ctx).strip()
        if prefix:
            prompt = f"{prefix}, {prompt}" if prompt else prefix
        if not prompt:
            prompt = str(sc.get("keyframe_prompt") or execution.topic).strip()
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
        completed_entry: dict[str, Any] | None = None
        if rid is not None:
            engine._append_run_log(run, f"复用已完成关键帧 {pos}/{len(scenes)}（#{rid}），跳过重算")
            if isinstance(prev_entry, dict):
                completed_entry = {**prev_entry, "round_id": rid, "scene_index": sc_idx, "fingerprint": fp, "seed": seed_val}
        else:
            if attach_job_id is not None:
                job_id = attach_job_id
                engine._set_step_progress(
                    run["id"], step["id"], f"正在生成关键帧 {pos}/{len(scenes)}：{sc.get('title', '')}", active_job_id=job_id
                )
            else:
                reserved_job_id = "j" + secrets.token_hex(12)
                engine._set_step_progress(
                    run["id"], step["id"], f"正在生成关键帧 {pos}/{len(scenes)}：{sc.get('title', '')}", active_job_id=reserved_job_id
                )
                reservation = {
                    "job_id": reserved_job_id,
                    "round_id": None,
                    "scene_index": sc_idx,
                    "fingerprint": fp,
                }
                # Persist reservation BEFORE queue admission so ENOSPC/crash can never leave an untracked duplicate job.
                if hasattr(engine, "_record_step_scene_job"):
                    if engine._record_step_scene_job(run["id"], step["id"], scene_key, reservation) is False:
                        raise StepCanceled()
                existing_jobs[scene_key] = dict(reservation)
                job_id = _enqueue_preallocated_image(engine.studio, reserved_job_id, payload, ref_blobs)
                if job_id != reserved_job_id:
                    engine._set_step_progress(
                        run["id"], step["id"], f"正在生成关键帧 {pos}/{len(scenes)}：{sc.get('title', '')}", active_job_id=job_id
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
                raise RuntimeError(f"第 {pos} 镜关键帧生成失败：{done.get('error') or done.get('status')}")
            rid = str(done["round_id"])
            seed_val = done.get("seed")
            completed_entry = {"job_id": job_id, "round_id": rid, "scene_index": sc_idx, "fingerprint": fp, "seed": seed_val}
        round_ids.append(rid)
        items.append({
            "scene_index": sc_idx,
            "title": sc.get("title") or f"镜头 {sc_idx}",
            "prompt": prompt,
            "round_id": rid,
            "ref_count": len(ref_blobs),
            "seed": seed_val,
        })
        partial_out = (
            {
                "items": items,
                "round_ids": round_ids,
                "count": len(items),
                "partial": True,
                "completed": len(items),
                "total": len(scenes),
            }
            if len(scenes) > 1 and pos < len(scenes)
            else None
        )
        if completed_entry is not None and hasattr(engine, "_record_step_scene_job"):
            if partial_out is not None:
                engine._record_step_scene_job(run["id"], step["id"], scene_key, completed_entry, partial_output=partial_out)
            elif prev_entry != completed_entry:
                engine._record_step_scene_job(run["id"], step["id"], scene_key, completed_entry)

    return {"items": items, "round_ids": round_ids, "count": len(items)}
