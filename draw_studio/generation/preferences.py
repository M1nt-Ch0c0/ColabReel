"""Studio preferences: recent models/LoRAs, LoRA preflight resolution, and ComfyUI/Studio presets."""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from .catalog import (
    COMFY_PRESETS_MAX,
    DEFAULTS,
    GPUS,
    LIMITS,
    RECENT_MODELS_MAX,
    STUDIO_PRESETS_MAX,
    VIDEO_WORKFLOWS,
)
from .lora_compat import LoraMismatch, inspect_loras, list_files
from .parameters import (
    as_float,
    as_int,
    clamp,
    comfy_template_by_id,
    image_engine,
    normalize_comfy_config,
    normalize_h3_precision,
    normalize_loras,
    normalize_video_offload_mode,
    snap_size,
    validate_image_model,
    validate_video_model,
)
from .video_reference import VIDEO_TASKS


def lora_key(payload: dict) -> str:
    return json.dumps([payload.get(k) for k in ("mode", "model", "engine", "comfy", "loras")], sort_keys=True)


def check_loras(studio, payload: dict) -> list[dict]:
    if not payload.get("loras"):
        return []
    token = studio.colab.get_hf_token(studio.secret.get("hf_token") or "")
    return inspect_loras(payload, token, transport=studio.proxies)


def prefetch_lora_checks(studio, payloads) -> dict:
    """Read remote evidence outside the queue/approval lock for immutable job recipes."""
    checks = {}
    for payload in payloads:
        if payload.get("loras"):
            key = lora_key(payload)
            if key not in checks:
                checks[key] = studio.check_loras(payload)
    return checks


def resolve_loras(studio, payload: dict, prefetched=None) -> list[dict]:
    rows = normalize_loras(payload.get("loras"))
    checks = prefetched.get(lora_key(payload)) if prefetched else None
    if checks is None:
        checks = studio.check_loras(payload)
    for row, result in zip(rows, checks, strict=True):
        if result["status"] == "mismatch":
            raise LoraMismatch(f"LoRA {row['repo_id']} / {result['weight_name']} 不匹配：{result['reason']}")
        row["weight_name"] = result["weight_name"]
        if result["revision"] != "main":
            row["revision"] = result["revision"]
    return rows


def list_hf_safetensors(studio, repo_id: str, revision: str = "main") -> list[str]:
    rows = normalize_loras([{"repo_id": repo_id, "revision": revision}])
    if not rows:
        raise ValueError("仓库 ID 格式应为 owner/repo")
    token = studio.colab.get_hf_token(studio.secret.get("hf_token") or "")
    return list_files(rows[0], token, transport=studio.proxies)


def remember_loras_locked(studio, rows: list[dict]) -> None:
    def identity(row):
        return row["repo_id"], row.get("revision", "main"), row["weight_name"]

    seen = set()
    recent = []
    for row in [*rows, *studio._recent_loras]:
        key = identity(row)
        if key not in seen:
            seen.add(key)
            recent.append(row)
    studio._recent_loras = recent[:RECENT_MODELS_MAX]


def save_recent_lora(studio, raw) -> list[dict]:
    rows = normalize_loras([raw])
    if not rows:
        raise ValueError("请先填写 LoRA 仓库")
    with studio._lock:
        previous = studio._recent_loras
        remember_loras_locked(studio, rows)
        try:
            studio._save_state_locked(strict=True)
        except Exception:
            studio._recent_loras = previous
            raise
        return list(studio._recent_loras)


def add_recent_model(studio, raw_model: str) -> list[str]:
    model = validate_image_model(raw_model)
    with studio._lock:
        studio._recent_models = [m for m in studio._recent_models if m != model]
        studio._recent_models.insert(0, model)
        del studio._recent_models[RECENT_MODELS_MAX:]
        studio._save_state_locked()
        return list(studio._recent_models)


def remove_recent_model(studio, raw_model: str) -> list[str]:
    model = str(raw_model or "").strip().strip("/")
    with studio._lock:
        before = len(studio._recent_models)
        studio._recent_models = [m for m in studio._recent_models if m != model]
        if len(studio._recent_models) != before:
            studio._save_state_locked()
        return list(studio._recent_models)


def save_comfy_preset(studio, body: dict) -> tuple[dict, list[dict]]:
    name = str(body.get("name") or "").strip()
    if not name or len(name) > 60:
        raise ValueError("组合名称不能为空且不超过 60 字")
    comfy_cfg = normalize_comfy_config(body.get("comfy") if isinstance(body.get("comfy"), dict) else body, body)
    loras = normalize_loras(body.get("loras"))
    tpl_def = comfy_template_by_id(comfy_cfg["template"])["defaults"]
    try:
        width = snap_size(as_int(body.get("width"), tpl_def["width"]) or tpl_def["width"])
        height = snap_size(as_int(body.get("height"), tpl_def["height"]) or tpl_def["height"])
        steps = int(clamp(as_int(body.get("steps"), tpl_def["steps"]), LIMITS["steps_min"], LIMITS["steps_max"]))
        cfg = round(clamp(as_float(body.get("cfg"), tpl_def["cfg"]), LIMITS["cfg_min"], LIMITS["cfg_max"]), 2)
    except (TypeError, ValueError) as exc:
        raise ValueError("组合参数格式不对") from exc

    req_id = str(body.get("id") or "").strip()
    if req_id.startswith("builtin:"):
        req_id = ""
    if req_id and not re.fullmatch(r"cp_[A-Za-z0-9_-]{4,40}", req_id):
        raise ValueError("无效的组合 ID")

    now = int(time.time())
    preset_id = req_id or f"cp_{uuid.uuid4().hex[:12]}"
    entry = {
        "id": preset_id,
        "builtin": False,
        "name": name,
        "template": comfy_cfg["template"],
        "clip_type": comfy_cfg["clip_type"],
        "diffusion": comfy_cfg["diffusion"]["raw"],
        "text_encoder": comfy_cfg["text_encoder"]["raw"],
        "vae": comfy_cfg["vae"]["raw"],
        "loras": loras,
        "sampler": comfy_cfg["sampler"],
        "scheduler": comfy_cfg["scheduler"],
        "denoise": comfy_cfg["denoise"],
        "steps": steps,
        "cfg": cfg,
        "width": width,
        "height": height,
        "updated_at": now,
    }
    with studio._lock:
        studio._comfy_presets = [
            p for p in studio._comfy_presets if p.get("id") != preset_id and p.get("name") != name
        ]
        studio._comfy_presets.insert(0, entry)
        del studio._comfy_presets[COMFY_PRESETS_MAX:]
        studio._save_state_locked()
        return dict(entry), [dict(p) for p in studio._comfy_presets]


def delete_comfy_preset(studio, preset_id: str) -> tuple[bool, list[dict]]:
    pid = str(preset_id or "").strip()
    with studio._lock:
        before = len(studio._comfy_presets)
        studio._comfy_presets = [p for p in studio._comfy_presets if p.get("id") != pid]
        removed = len(studio._comfy_presets) != before
        if removed:
            studio._save_state_locked()
        return removed, [dict(p) for p in studio._comfy_presets]


def save_studio_preset(studio, body: dict) -> tuple[dict, list[dict]]:
    name = str(body.get("name") or "").strip()
    if not name or len(name) > 60:
        raise ValueError("预设名称不能为空且不超过 60 字")
    mode = "video" if body.get("mode") == "video" else "image"
    d = DEFAULTS[mode]
    valid_gpus = {g["id"] for g in GPUS}
    gpu = str(body.get("gpu") or DEFAULTS["gpu"]).upper().strip()
    if gpu not in valid_gpus:
        gpu = DEFAULTS["gpu"]
    try:
        width = snap_size(as_int(body.get("width"), d["width"]) or d["width"])
        height = snap_size(as_int(body.get("height"), d["height"]) or d["height"])
        steps = int(clamp(as_int(body.get("steps"), d["steps"]), LIMITS["steps_min"], LIMITS["steps_max"]))
        cfg = round(clamp(as_float(body.get("cfg"), d["cfg"]), LIMITS["cfg_min"], LIMITS["cfg_max"]), 2)
    except (TypeError, ValueError) as exc:
        raise ValueError("预设参数格式不对") from exc

    req_id = str(body.get("id") or "").strip()
    if req_id.startswith("builtin:"):
        req_id = ""
    if req_id and not re.fullmatch(r"sp_[A-Za-z0-9_-]{4,40}", req_id):
        raise ValueError("无效的预设 ID")

    loras = normalize_loras(body.get("loras"))
    now = int(time.time())
    preset_id = req_id or f"sp_{uuid.uuid4().hex[:12]}"
    entry: dict[str, Any] = {
        "id": preset_id,
        "builtin": False,
        "name": name,
        "mode": mode,
        "gpu": gpu,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "negative": str(body.get("negative") or "")[: LIMITS["negative_max"]],
        "loras": loras,
        "hint": str(body.get("hint") or "").strip()[:120],
        "updated_at": now,
    }
    if mode == "video":
        entry["model"] = validate_video_model(body.get("model"))
        wf = str(body.get("workflow") or "t2va")
        entry["workflow"] = wf if wf in {w["id"] for w in VIDEO_WORKFLOWS} else "t2va"
        if wf == "ref2va" and body.get("video_task"):
            task = str(body["video_task"])
            if task not in VIDEO_TASKS:
                raise ValueError("不支持的视频参考用途")
            entry["video_task"] = task
        try:
            frames = as_int(body.get("num_frames"), d["num_frames"])
        except (TypeError, ValueError) as exc:
            raise ValueError("帧数格式不对") from exc
        entry["num_frames"] = int(clamp(frames, LIMITS["frames_min"], LIMITS["frames_max"]))
        om = normalize_video_offload_mode(body.get("offload_mode"), body.get("auto_offload", True))
        entry["offload_mode"] = om
        entry["h3_precision"] = normalize_h3_precision(body.get("h3_precision"))
        entry["auto_offload"] = om != "none"
    else:
        # Honor explicit engine="comfyui" OR top-level/nested ComfyUI fields without silently
        # downgrading to diffusers.
        engine = image_engine(body)
        entry["engine"] = engine
        if engine == "comfyui":
            raw_comfy = body.get("comfy") if isinstance(body.get("comfy"), dict) else body
            cfg_c = normalize_comfy_config(raw_comfy, body)
            entry["comfy"] = {
                "template": cfg_c["template"],
                "clip_type": cfg_c["clip_type"],
                "diffusion": cfg_c["diffusion"]["raw"],
                "text_encoder": cfg_c["text_encoder"]["raw"],
                "vae": cfg_c["vae"]["raw"],
                "sampler": cfg_c["sampler"],
                "scheduler": cfg_c["scheduler"],
                "denoise": cfg_c["denoise"],
            }
        else:
            entry["model"] = validate_image_model(body.get("model"))
    with studio._lock:
        studio._studio_presets = [
            p
            for p in studio._studio_presets
            if p.get("id") != preset_id and not (p.get("name") == name and p.get("mode") == mode)
        ]
        studio._studio_presets.insert(0, entry)
        del studio._studio_presets[STUDIO_PRESETS_MAX:]
        studio._save_state_locked()
        return dict(entry), [dict(p) for p in studio._studio_presets]


def delete_studio_preset(studio, preset_id: str) -> tuple[bool, list[dict]]:
    pid = str(preset_id or "").strip()
    with studio._lock:
        before = len(studio._studio_presets)
        studio._studio_presets = [p for p in studio._studio_presets if p.get("id") != pid]
        removed = len(studio._studio_presets) != before
        if removed:
            studio._save_state_locked()
        return removed, [dict(p) for p in studio._studio_presets]
