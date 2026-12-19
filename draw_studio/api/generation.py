import re
import time

from fastapi import APIRouter, Body, HTTPException

from .. import release_version
from ..colab.client import ColabOAuthError
from ..colab.resources import ResourceReport
from ..errors import StateConflict
from ..gallery import TRASH_DAYS
from ..generation.catalog import (
    COMFY_BUILTIN_PRESETS,
    COMFY_CLIP_TYPES,
    COMFY_SAMPLERS,
    COMFY_SCHEDULERS,
    COMFY_TEMPLATES,
    DEFAULTS,
    GPUS,
    IMAGE_MODELS,
    IMAGE_SIZES,
    LIMITS,
    STUDIO_BUILTIN_PRESETS,
    VIDEO_ALIGNED_FRAMES,
    VIDEO_FPS,
    VIDEO_FRAME_ALIGN_OFFSET,
    VIDEO_FRAME_ALIGN_STEP,
    VIDEO_FRAME_PRESETS,
    VIDEO_H3_PRECISIONS,
    VIDEO_MODELS,
    VIDEO_OFFLOAD_MODES,
    VIDEO_WORKFLOWS,
)
from ..generation.diffusion_estimate import DiffusionEstimate, EstimateInput, estimate
from ..generation.parameters import normalize_grab, normalize_job, parse_model_link
from ..generation.video_reference import VIDEO_TASKS
from ..logs import redact_secrets
from ..workflows.definitions import STEP_CATALOG
from ..workflows.video import ffmpeg_available
from . import responses
from .core import State, flag, readable
from .requests.generation import (
    ComfyPresetInput,
    GenerateInput,
    GrabInput,
    HfTokenInput,
    LoraCheckInput,
    LoraInput,
    LoraListInput,
    OAuthCompleteInput,
    ParseModelLinkInput,
    RecentModelInput,
    ReleaseInput,
    RemoveRecentModelInput,
    StopInput,
    StudioPresetInput,
    StudioSettingsInput,
)

router = APIRouter(prefix="/api", tags=["工作台与算力"])


@readable(router, "/config")
def config(s: State) -> responses.StudioConfig:
    return {
        "version": release_version(),
        "gpus": GPUS,
        "image_models": IMAGE_MODELS,
        "image_sizes": IMAGE_SIZES,
        "video_models": VIDEO_MODELS,
        "recent_models": s.studio.recent_models(),
        "video_workflows": VIDEO_WORKFLOWS,
        "video_offload_modes": VIDEO_OFFLOAD_MODES,
        "video_h3_precisions": VIDEO_H3_PRECISIONS,
        "video_frame_presets": VIDEO_FRAME_PRESETS,
        "video_fps": VIDEO_FPS,
        "video_frame_alignment": {
            "fps": VIDEO_FPS,
            "step": VIDEO_FRAME_ALIGN_STEP,
            "offset": VIDEO_FRAME_ALIGN_OFFSET,
            "min": VIDEO_ALIGNED_FRAMES[0],
            "max": VIDEO_ALIGNED_FRAMES[-1],
            "valid_values": list(VIDEO_ALIGNED_FRAMES),
        },
        "video_tasks": list(VIDEO_TASKS),
        "comfy": {
            "templates": COMFY_TEMPLATES,
            "samplers": COMFY_SAMPLERS,
            "schedulers": COMFY_SCHEDULERS,
            "clip_types": COMFY_CLIP_TYPES,
            "builtin_presets": COMFY_BUILTIN_PRESETS,
            "presets": s.studio.comfy_presets(),
        },
        "studio_presets": {"builtin": STUDIO_BUILTIN_PRESETS, "custom": s.studio.studio_presets()},
        "workflow_step_catalog": STEP_CATALOG,
        "ffmpeg_available": ffmpeg_available(),
        "proxy": s.studio.proxies.state(),
        "limits": LIMITS,
        "defaults": DEFAULTS,
        "trash_retention_days": TRASH_DAYS,
    }


@readable(router, "/status")
def status(s: State, log_since: int = 0) -> responses.StudioStatus:
    event_seq = s.events.seq
    logs, seq = s.log.since(log_since)
    return {
        **s.studio.snapshot(),
        "logs": logs,
        "log_seq": seq,
        "event_seq": event_seq,
        "gallery_rev": s.store.rev,
        "latest": s.store.latest(),
        "references": s.studio.refs_report(),
        "recent_models": s.studio.recent_models(),
        "recent_loras": s.studio.recent_loras(),
        "comfy_presets": s.studio.comfy_presets(),
        "studio_presets": s.studio.studio_presets(),
        "workflow_active": s.workflows.active_summary(),
        "proxy": s.studio.proxies.state(),
        "colab": s.colab.status_report(blocking=False),
        "server_time": int(time.time()),
    }


@readable(router, "/presets")
def presets(s: State) -> responses.Presets:
    return {"builtin": STUDIO_BUILTIN_PRESETS, "custom": s.studio.studio_presets()}


@router.post("/presets")
def save_preset(body: StudioPresetInput, s: State) -> responses.SavedPreset:
    preset, custom = s.studio.save_studio_preset(body.model_dump(exclude_unset=True))
    return {"ok": True, "preset": preset, "custom": custom}


@router.delete("/presets/{preset_id}")
def delete_preset(preset_id: str, s: State) -> responses.ChangedPresets:
    removed, custom = s.studio.delete_studio_preset(preset_id)
    if not removed:
        raise HTTPException(404, "未找到该参数预设")
    return {"ok": True, "custom": custom}


@readable(router, "/models/recent")
def recent_models(s: State) -> responses.RecentModels:
    return {"recent_models": s.studio.recent_models()}


@router.post("/models/recent")
def add_recent(body: RecentModelInput, s: State) -> responses.UpdatedModels:
    name = body.model.strip()
    if not name:
        raise ValueError("请先填写模型名称或 Hugging Face 仓库 ID")
    return {"ok": True, "recent_models": s.studio.add_recent_model(name)}


@router.delete("/models/recent")
def delete_recent(
    s: State,
    model: str = "",
    body: RemoveRecentModelInput = Body(default_factory=RemoveRecentModelInput),
) -> responses.UpdatedModels:
    name = str(body.model or model).strip()
    if not name:
        raise ValueError("缺少要移除的 model")
    return {"ok": True, "recent_models": s.studio.remove_recent_model(name)}


@router.post("/settings")
def settings(body: StudioSettingsInput, s: State) -> responses.StudioSettings:
    if "idle_minutes" not in body.model_fields_set:
        return {"ok": True}
    if body.idle_minutes is None:
        raise ValueError("idle_minutes 必须是整数，0 表示永不超期")
    minutes = s.studio.set_idle_minutes(body.idle_minutes)
    return {"ok": True, "idle_minutes": minutes}


@router.post("/generate", status_code=202)
def generate(body: GenerateInput, s: State) -> responses.GenerationResult:
    if not s.colab.has_credentials():
        raise ValueError("请先在「设置」里完成 Google Colab 授权")
    raw = body.model_dump(exclude_unset=True)
    grab = raw.get("grab")
    jobs = s.studio.enqueue(
        normalize_job(raw),
        grab=normalize_grab(grab) if grab is not None else None,
        wait_for_gpu=flag(raw.get("wait_for_gpu")),
    )
    return {"ok": True, "jobs": jobs}


@readable(router, "/queue")
def queue(s: State) -> responses.Queue:
    snap = s.studio.snapshot()
    return {k: snap[k] for k in ("current", "running", "queue", "history")}


@router.post("/queue/clear")
def clear_queue(s: State) -> responses.ClearedQueue:
    return {"ok": True, "removed": s.studio.clear_queue()}


@router.post("/queue/{job_id}/retry", status_code=202)
def retry_job(job_id: str, s: State) -> responses.ItemId:
    if not s.colab.has_credentials():
        raise ValueError("请先在设置中授权 Google Colab")
    return {"id": s.studio.retry_job(job_id)}


@router.get("/queue/{job_id}/memory")
def job_memory(job_id: str, s: State) -> responses.MemoryAttempts:
    attempts = s.studio.memory_attempts(job_id)
    if attempts is None:
        raise HTTPException(404, "该任务没有 H3 内存遥测")
    return {"job_id": job_id, "attempts": attempts}


@router.delete("/queue/history/{job_id}")
def delete_failed_job(job_id: str, s: State) -> responses.Ok:
    if not s.studio.delete_failed_job(job_id):
        raise HTTPException(404, "找不到这条任务记录")
    return {"ok": True}


@router.delete("/queue/{job_id}")
def unqueue(job_id: str, s: State) -> responses.Ok:
    if not s.studio.remove_queued(job_id):
        raise HTTPException(404, "队列里没有这个任务（可能已开始运行，请用 /api/stop）")
    return {"ok": True}


@router.post("/queue/{job_id}/cancel")
def cancel_job(job_id: str, s: State) -> responses.Ok:
    if not s.studio.cancel_job(job_id):
        raise HTTPException(404, "没有这个待处理任务")
    return {"ok": True}


@router.post("/stop")
def stop(s: State, body: StopInput = Body(default_factory=StopInput)) -> responses.Ok:
    s.studio.cancel_current(clear_queue=body.clear_queue)
    return {"ok": True}


@router.post("/release")
def release(s: State, body: ReleaseInput = Body(default_factory=ReleaseInput)) -> responses.ReleaseResult:
    if "endpoint" in body.model_fields_set:
        endpoint = (body.endpoint or "").strip()
        if not endpoint:
            raise ValueError("请指定要释放的算力端点")
        if not s.colab.has_credentials():
            raise ValueError("请先在设置中授权 Google Colab")
        try:
            released = s.studio.release_endpoint(endpoint)
        except (ValueError, StateConflict):
            raise
        except Exception as exc:
            raise HTTPException(502, "释放算力失败：" + redact_secrets(str(exc))[:260]) from exc
        return {"ok": True, "endpoint": endpoint, "released": released}
    s.studio.start_release_all()
    return {"ok": True}


@router.post("/comfy/parse-link")
def parse_link(body: ParseModelLinkInput) -> responses.ParsedLink:
    raw = body.model_dump(exclude_unset=True)
    label = str(raw.pop("label", None) or "模型链接")[:30]
    target = raw["url"] if "url" in raw and len(raw) == 1 else raw
    return {"ok": True, "spec": parse_model_link(target, label)}


@readable(router, "/comfy/presets")
def comfy_presets(s: State) -> responses.ComfyPresets:
    return {"presets": s.studio.comfy_presets(), "builtin_presets": COMFY_BUILTIN_PRESETS}


@router.post("/comfy/presets")
def save_comfy(body: ComfyPresetInput, s: State) -> responses.SavedComfyPreset:
    preset, items = s.studio.save_comfy_preset(body.model_dump(exclude_unset=True))
    return {"ok": True, "preset": preset, "presets": items}


@router.delete("/comfy/presets/{preset_id}")
def delete_comfy(preset_id: str, s: State) -> responses.ChangedComfyPresets:
    removed, items = s.studio.delete_comfy_preset(preset_id)
    if not removed:
        raise HTTPException(404, "未找到该 ComfyUI 组合方案")
    return {"ok": True, "presets": items}


@router.post("/offload/estimate")
def estimate_offload(body: EstimateInput, s: State) -> DiffusionEstimate:
    """Preview a diffusion repository without allocating a runtime or altering the job."""
    return estimate(
        body,
        s.colab.get_hf_token(s.secret.get("hf_token") or ""),
        transport=s.studio.proxies,
    )


@router.post("/loras/check")
def check_loras(body: LoraCheckInput, s: State) -> responses.LoraChecks:
    return {"checks": s.studio.check_loras(body.model_dump(exclude_unset=True))}


@readable(router, "/loras/recent")
def recent_loras(s: State) -> responses.RecentLoras:
    return {"recent_loras": s.studio.recent_loras()}


@router.post("/loras/recent")
def save_recent_lora(body: LoraInput, s: State) -> responses.RecentLoras:
    return {"recent_loras": s.studio.save_recent_lora(body.model_dump(exclude_unset=True))}


@router.post("/hf/list-loras")
def list_loras(body: LoraListInput, s: State) -> responses.ModelFiles:
    return {"files": s.studio.list_hf_safetensors(body.repo_id, body.revision or "main")}


@readable(router, "/colab/status")
def colab_status(s: State) -> responses.ColabStatus:
    return s.colab.status_report(force=True, blocking=True)


@router.get("/colab/resources")
def colab_resources(s: State, endpoint: str | None = None) -> ResourceReport:
    report = s.colab.resource_report(endpoint)
    if report.state == "held" and report.endpoint:
        report.job_stage = s.studio.job_stage_on(report.endpoint)
    return report


@router.post("/colab/auth/start")
def colab_auth(s: State) -> responses.AuthorizationURL:
    return {"auth_url": s.colab.start_oauth()}


@router.post("/colab/auth/complete")
def colab_complete(body: OAuthCompleteInput, s: State) -> responses.ColabStatus:
    try:
        report = s.colab.complete_oauth(body.code)
    except ColabOAuthError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        s.log(f"Google Colab 授权异常 ({type(exc).__name__})")
        raise HTTPException(400, "Colab 授权失败，请重新获取授权链接后重试") from exc
    s.studio.reset_gpu_ownership()
    s.studio.resume_queue()
    s.publish_studio()
    return report


@router.post("/colab/auth/logout")
def colab_logout(s: State) -> responses.Ok:
    s.colab.logout()
    s.studio.reset_gpu_ownership()
    s.publish_studio()
    return {"ok": True}


@router.post("/colab/grab", status_code=202)
def grab(body: GrabInput, s: State) -> responses.GrabResult:
    if not s.colab.has_credentials():
        raise ValueError("请先在「设置」里完成 Google Colab 授权")
    spec = normalize_grab(body.model_dump(exclude_unset=True))
    s.studio.grab_card(**spec)
    return {"ok": True, **spec}


@router.post("/colab/grab/cancel")
def cancel_grab(s: State) -> responses.Ok:
    s.studio.cancel_grab()
    return {"ok": True}


@router.post("/colab/hf-token")
def hf_token(body: HfTokenInput, s: State) -> responses.TokenState:
    token = body.token.strip()
    if token and not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
        raise ValueError("HF Token 格式不对（应以 hf_ 开头）")
    s.colab.set_hf_token(token)
    s.colab.invalidate_status()
    s.publish_studio()
    return {"ok": True, "set": bool(token)}
