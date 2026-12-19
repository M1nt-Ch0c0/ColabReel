"""Executor for the `video_stitch` workflow step."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ...errors import StepCanceled
from .. import video as default_video
from ..execution_inputs import StepExecution
from ..graph import active_port, clips_from_list
from . import safe_int


def exec_video_stitch(engine: Any, execution: StepExecution, *, video=default_video) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    if active_port("clips_from", cfg):
        src_ids = clips_from_list(cfg.get("clips_from"))
        if not src_ids:
            raise RuntimeError("没有找到可拼接的视频作品（请确认上一步视频生成已完成或手动填入作品 ID）")
        clip_rids: list[str] = []
        invalid_sources: list[str] = []
        states = run.get("step_states") or {}
        for src_id in src_ids:
            src_state = states.get(src_id) or {}
            src_out = src_state.get("output") or {}
            raw_rids = src_out.get("round_ids")
            if src_state.get("status") != "done" or not isinstance(raw_rids, list) or not raw_rids:
                invalid_sources.append(src_id)
                continue
            src_rids = [str(r or "").strip() for r in raw_rids]
            if any(not rid for rid in src_rids):
                invalid_sources.append(src_id)
                continue
            clip_rids.extend(src_rids)
        if invalid_sources:
            raise RuntimeError(
                f"所选上游视频步骤缺少可拼接的视频片段，已中止合成：{', '.join(invalid_sources)}"
            )
    else:
        clip_rids = [str(r).strip() for r in cfg["clip_round_ids"] if str(r).strip()]

    if not clip_rids:
        raise RuntimeError("没有找到可拼接的视频作品（请确认上一步视频生成已完成或手动填入作品 ID）")

    clip_paths: list[Path] = []
    valid_rids: list[str] = []
    missing_rids: list[str] = []
    for rid in clip_rids:
        found = engine.store.media_path(rid)
        if found and found[0] == "video":
            clip_paths.append(found[1])
            valid_rids.append(rid)
        else:
            missing_rids.append(rid)
    if missing_rids:
        raise RuntimeError(
            f"部分待拼接的视频片段缺失或非视频作品，已中止合成：{', '.join(missing_rids)}"
        )

    engine._set_step_progress(run["id"], step["id"], f"FFmpeg 正在剪辑合成 {len(clip_paths)} 段视频…")
    with tempfile.TemporaryDirectory(prefix=".stitch-", dir=engine._run_dir(run["id"])) as stage:
        out_mp4 = Path(stage) / "final.mp4"
        out_thumb = Path(stage) / "thumb.jpg"
        raw_fade = cfg.get("fade_s")
        fade_s = 0.35 if raw_fade is None else float(raw_fade)
        transition = cfg.get("transition", "fade")
        if transition == "fade" and fade_s <= 0:
            transition = "cut"
        info = video.stitch_videos(
            clip_paths,
            out_mp4,
            out_thumb,
            target_width=safe_int(cfg.get("target_width"), 1280, low=256, high=4096),
            target_height=safe_int(cfg.get("target_height"), 768, low=256, high=4096),
            fps=safe_int(cfg.get("fps"), 24, low=12, high=60),
            transition=transition,
            fade_s=fade_s,
            cancel=engine._cancel_event,
        )
        if engine._cancel_event.is_set():
            raise StepCanceled()
        meta = {
            "prompt": f"[长视频工作流成片] {run.get('topic') or run['workflow'].get('name')}",
            "model": "Workflow Studio · FFmpeg",
            "workflow": "stitch",
            "width": info["width"],
            "height": info["height"],
            "duration_s": info["duration_s"],
            "workflow_run_id": run["id"],
            "workflow_step_id": step["id"],
            "source_rounds": valid_rids,
            "transition": info["transition"],
        }
        final_rid = engine.store.save(out_mp4, "video", meta, out_thumb if out_thumb.exists() else None)
    return {
        "final_round_id": final_rid,
        "source_rounds": valid_rids,
        **info,
    }
