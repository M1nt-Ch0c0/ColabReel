"""Creative only adapters for media, references, presets and generation."""
from __future__ import annotations

import re
import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, model_validator

from .. import media
from ..errors import StateConflict
from ..generation.catalog import COMFY_BUILTIN_PRESETS, LIMITS, STUDIO_BUILTIN_PRESETS
from ..generation.hub_metadata import assess_reference_support, probe_backend_loadability
from ..generation.parameters import normalize_job, normalize_loras, parse_model_link
from ..generation.prompt_guard import evaluate_image_guards
from .harness_errors import HarnessError, invalid_argument
from .operation_service import MaskId, MaskInput, round_media
from .shot_service import RoundId

Mode = Literal["image", "video"]
VideoMode = Literal["t2va", "fl2va", "ref2va"]
VideoTask = Literal["edit", "continue", "motion", "images"]
Offload = Literal["auto", "component", "group", "none"]
Link = Annotated[str, Field(max_length=500)]
JobId = Annotated[str, Field(pattern=r"^j[a-f0-9]{8,40}$")]


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreativeLora(StrictInput):
    revision: Annotated[str, Field(max_length=80)] | None = None
    repo_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", max_length=160)]
    weight_name: Annotated[str, Field(max_length=360)]
    scale: Annotated[StrictFloat, Field(ge=0, le=LIMITS["lora_scale_max"], allow_inf_nan=False)] = 1.0


class CreativeComfy(StrictInput):
    template: Annotated[str, Field(max_length=80)] | None = None
    diffusion: Link | None = None
    text_encoder: Link | None = None
    vae: Link | None = None
    sampler: Annotated[str, Field(max_length=80)] | None = None
    scheduler: Annotated[str, Field(max_length=80)] | None = None
    clip_type: Annotated[str, Field(max_length=80)] | None = None
    denoise: Annotated[StrictFloat, Field(ge=.05, le=1, allow_inf_nan=False)] | None = None


class GenerationSpec(StrictInput):
    prompt: Annotated[str, Field(max_length=LIMITS["prompt_max"])] | None = None
    idea: Annotated[str, Field(max_length=600)] | None = None
    negative: Annotated[str, Field(max_length=LIMITS["negative_max"])] | None = None
    mode: Mode | None = None
    engine: Literal["diffusers", "comfyui"] | None = None
    model: Annotated[str, Field(max_length=160)] | None = None
    comfy: CreativeComfy | None = None
    loras: Annotated[list[CreativeLora], Field(max_length=LIMITS["loras_max"])] | None = None
    custom_transformer_repo: Annotated[str, Field(pattern=r"^(?:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+)?$", max_length=160)] | None = None
    custom_transformer_file: Annotated[str, Field(max_length=200)] | None = None
    workflow: VideoMode | None = None
    video_task: VideoTask | None = None
    num_frames: Annotated[StrictInt, Field(ge=1, le=400)] | None = None
    offload_mode: Offload | None = None
    h3_precision: Literal["bf16", "int8_encoder", "int8_denoiser", "int8_both", "auto_int8"] | None = None
    width: Annotated[StrictInt, Field(ge=1, le=4096)] | None = None
    height: Annotated[StrictInt, Field(ge=1, le=4096)] | None = None
    steps: Annotated[StrictInt, Field(ge=1, le=200)] | None = None
    cfg: Annotated[StrictFloat, Field(ge=0, le=100, allow_inf_nan=False)] | None = None
    seed: Annotated[StrictInt, Field(ge=-1, le=2**31 - 1)] | None = None
    count: Annotated[StrictInt, Field(ge=1, le=LIMITS["count_max"])] | None = None
    chain: StrictBool | None = None
    has_image: StrictBool | None = None
    has_last_image: StrictBool | None = None
    reference_round_ids: Annotated[list[RoundId], Field(min_length=1, max_length=LIMITS["refs_max"])] | None = None
    last_frame_round_id: RoundId | None = None
    video_round_id: RoundId | None = None
    video_reference_id: Annotated[str, Field(pattern=r"^v[0-9a-f]{32}$")] | None = None
    mask_id: MaskId | None = None
    lint: dict[str, Any] | StrictBool | None = None
    pose_guard: dict[str, Any] | StrictBool | None = None


IMAGE_FIELDS = {"engine", "comfy", "custom_transformer_repo", "custom_transformer_file", "chain", "mask_id", "lint", "pose_guard"}
VIDEO_FIELDS = {"workflow", "video_task", "num_frames", "offload_mode", "h3_precision", "has_last_image",
                "last_frame_round_id", "video_round_id", "video_reference_id"}
REFERENCE_FIELDS = {"reference_round_ids", "last_frame_round_id", "video_round_id", "video_reference_id", "has_last_image"}


_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


class ComposerContext(GenerationSpec):
    revision: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")] | None = None

    @model_validator(mode="before")
    @classmethod
    def _sanitize_draft(cls, data):
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if isinstance(out.get("idea"), str):
            out["idea"] = out["idea"][:600]
        if isinstance(out.get("prompt"), str):
            out["prompt"] = out["prompt"][:LIMITS["prompt_max"]]
        if isinstance(out.get("negative"), str):
            out["negative"] = out["negative"][:LIMITS["negative_max"]]
        if isinstance(out.get("model"), str):
            out["model"] = out["model"].strip()[:160]
        if isinstance(out.get("custom_transformer_repo"), str):
            repo = out["custom_transformer_repo"].strip().strip("/")
            out["custom_transformer_repo"] = repo if _REPO_RE.fullmatch(repo) and len(repo) <= 160 else ""
        if isinstance(out.get("custom_transformer_file"), str):
            out["custom_transformer_file"] = out["custom_transformer_file"].strip()[:200]
        if isinstance(out.get("loras"), list):
            cleaned = []
            for item in out["loras"]:
                if len(cleaned) >= LIMITS["loras_max"]:
                    break
                try:
                    rows = normalize_loras([item])
                except ValueError:
                    continue
                if rows and len(rows[0]["repo_id"]) <= 160:
                    cleaned.append({
                        "repo_id": rows[0]["repo_id"],
                        "weight_name": rows[0]["weight_name"][:360],
                        **({"revision": rows[0]["revision"]} if rows[0].get("revision") else {}),
                        "scale": float(rows[0]["scale"]),
                    })
            out["loras"] = cleaned
        return out


class ComposerPatch(BaseModel):
    workspace: Mode
    base_revision: str | None
    changes: GenerationSpec


class MaskEditorHint(BaseModel):
    source_id: RoundId
    mask_id: MaskId | None = None


class MediaEdit(StrictInput):
    op: Literal["crop", "extract_frame", "clip_video"]
    round_id: RoundId
    x: Annotated[StrictInt, Field(ge=0)] | None = None
    y: Annotated[StrictInt, Field(ge=0)] | None = None
    width: Annotated[StrictInt, Field(gt=0)] | None = None
    height: Annotated[StrictInt, Field(gt=0)] | None = None
    position: Literal["first", "time", "last"] | None = None
    time_s: Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)] | None = None
    start_s: Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)] | None = None
    end_s: Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)] | None = None
    mute: StrictBool | None = None


def edit_media(runtime, data: MediaEdit):
    args = data.model_dump(exclude_unset=True, exclude_none=True)
    op, rid = args.pop("op"), args.pop("round_id")
    kind = "image" if op == "crop" else "video"
    with runtime.store._lock:
        source = round_media(runtime.store, rid, kind)
        try:
            if op == "crop" and set(args) == {"x", "y", "width", "height"}:
                new_id = media.image_crop(runtime.store, rid, source, **args)
            elif op == "extract_frame" and set(args) <= {"position", "time_s"}:
                position = args.get("position", "time" if "time_s" in args else "first")
                if position == "time" and "time_s" not in args:
                    raise invalid_argument("按时间取帧需要 time_s", "time_s")
                new_id = media.video_frame(runtime.store, rid, source, position, args.get("time_s", 0))
            elif op == "clip_video" and {"start_s", "end_s"} <= set(args) <= {"start_s", "end_s", "mute"}:
                new_id = media.video_clip(runtime.store, rid, source, args["start_s"], args["end_s"], args.get("mute", False))
            else:
                raise invalid_argument(f"{op} 的字段组合无效", "op", *sorted(args))
        except (ValueError, OSError) as exc:
            raise HarnessError("media_invalid") from exc
    return {"round_id": new_id}


class ReferencesAction(StrictInput):
    op: Literal["read", "use_round", "remove", "clear"]
    slot: Literal["first", "last", "video"] | None = None
    round_id: RoundId | None = None
    reference_id: Annotated[str, Field(pattern=r"^(?:legacy|r[A-Za-z0-9_-]{4,32}|v[a-f0-9]{32})$")] | None = None
    append: StrictBool | None = None


def references(runtime, data: ReferencesAction):
    studio = runtime.studio
    op, slot = data.op, data.slot
    if op == "read":
        if data.model_fields_set != {"op"}:
            raise invalid_argument("读取参考图只需 op", *sorted(data.model_fields_set - {"op"}))
        return studio.refs_report()
    if not slot:
        raise invalid_argument("修改参考素材需要指定槽位", "slot",
                               hint="首帧或有序参考图用 first，尾帧用 last，视频用 video。追加图片用 slot=first, append=true")
    with studio._lock:
        try:
            if op == "use_round" and data.round_id:
                with runtime.store._lock:
                    if data.reference_id:
                        if slot != "first" or data.append is not None:
                            raise invalid_argument("原位替换仅适用于 first 槽，需省略 append", "slot", "append")
                        path = round_media(runtime.store, data.round_id, "image")
                        studio.replace_ref(data.reference_id, path.read_bytes(), f"round:{data.round_id}")
                    else:
                        if slot != "first" and data.append is not None:
                            raise invalid_argument("只有 first 槽支持 append", "append")
                        studio.use_round(data.round_id, slot, append=bool(data.append))
            elif op in ("remove", "clear") and not data.round_id and data.append is None:
                if slot == "video":
                    entry = studio.refs_report().get("video")
                    if op == "remove" and (not data.reference_id or not entry):
                        raise HarnessError("not_found", details={"reason": "video_ref_not_found"})
                    if op == "clear" and data.reference_id:
                        raise invalid_argument("清空槽位无需 reference_id", "reference_id")
                    if entry:
                        studio.clear_video_ref(data.reference_id or entry["id"])
                elif op == "remove" and slot == "first":
                    if not data.reference_id:
                        raise invalid_argument("移除单张参考图需要 reference_id", "reference_id")
                    if not studio.remove_ref(data.reference_id):
                        raise HarnessError("not_found", details={"reason": "ref_not_found", "reference_id": data.reference_id})
                elif not data.reference_id and (op == "clear" or slot == "last"):
                    studio.clear_ref(slot)
                else:
                    raise invalid_argument(f"{slot} 槽的 {op} 操作无需 reference_id", "reference_id")
            else:
                raise invalid_argument(f"{op} 的参考素材参数无效", "op", "round_id", "slot")
        except HarnessError:
            raise
        except StateConflict as exc:
            raise HarnessError("revision_conflict") from exc
        except (RuntimeError, ValueError, OSError) as exc:
            raise HarnessError("media_invalid") from exc
        return studio.refs_report()


class LibraryAction(StrictInput):
    op: Literal["star", "trash", "list_trash", "restore"]
    round_id: RoundId | None = None
    starred: StrictBool | None = None
    offset: Annotated[StrictInt, Field(ge=0, le=10_000)] = 0
    limit: Annotated[StrictInt, Field(ge=1, le=24)] = 12


def library_action(store, data: LibraryAction):
    op, rid = data.op, data.round_id
    if op == "list_trash" and not rid and data.starred is None:
        page = store.trash_list()["items"]
        return {"rounds": [{key: item.get(key) for key in ("id", "kind", "deleted_at", "starred")}
                           for item in page[data.offset:data.offset + data.limit]], "total": len(page)}
    if not rid or data.model_fields_set & {"offset", "limit"}:
        raise invalid_argument("操作单件作品需要 round_id，分页仅用于 list_trash", "round_id", *sorted(data.model_fields_set & {"offset", "limit"}))
    if op == "star":
        starred = data.starred is not False
        if store.set_star(rid, starred):
            return {"round_id": rid, "starred": starred}
        if store.is_trashed(rid):
            raise HarnessError("not_found", details={"reason": "round_trashed", "round_id": rid})
    elif data.starred is None:
        if op == "trash":
            if store.delete([rid])["deleted"]:
                return {"round_id": rid, "state": "trashed"}
            if store.is_trashed(rid):
                raise HarnessError("not_found", details={"reason": "round_trashed", "round_id": rid})
        elif op == "restore":
            if store.restore([rid])["restored"]:
                return {"round_id": rid, "state": "restored"}
            if store.get(rid):
                raise HarnessError("not_found", details={"reason": "round_not_trashed", "round_id": rid})
    else:
        raise invalid_argument("只有 star 操作接受 starred", "starred")
    raise HarnessError("not_found", details={"reason": "round_not_found", "round_id": rid})


class PresetInput(GenerationSpec):
    id: Annotated[str, Field(pattern=r"^(?:sp|cp)_[A-Za-z0-9_-]{4,40}$")] | None = None
    name: Annotated[str, Field(min_length=1, max_length=60)]


def presets(runtime, args):
    studio = runtime.studio
    op, group = args["op"], args.get("kind", "studio")
    extra = set(args) - {"op", "kind"}
    if op == "parse_comfy_link" and extra == {"url"} and isinstance(args["url"], str):
        return {"spec": parse_model_link(args["url"])}
    if group not in ("studio", "comfy") or op not in ("list", "save", "delete"):
        raise invalid_argument("预设类型或操作无效；解析模型链接需要 url", "op", "kind")
    builtin, read, save, remove = (
        (STUDIO_BUILTIN_PRESETS, studio.studio_presets, studio.save_studio_preset, studio.delete_studio_preset)
        if group == "studio" else (COMFY_BUILTIN_PRESETS, studio.comfy_presets, studio.save_comfy_preset, studio.delete_comfy_preset)
    )
    if op == "list" and not extra:
        return {"builtin": builtin, "custom": read()}
    if op == "save" and extra == {"preset"}:
        p = PresetInput.model_validate(args["preset"]).model_dump(exclude_none=True)
        allowed = {"id", "name", "mode", "width", "height", "steps", "cfg", "loras", "negative", "engine",
                   "model", "comfy", "workflow", "video_task", "num_frames", "offload_mode", "h3_precision"}
        if p.keys() - allowed:
            raise invalid_argument("预设含有不支持的字段", *(f"preset.{key}" for key in sorted(p.keys() - allowed)))
        if "id" in p and not any(item["id"] == p["id"] for item in read()):
            raise HarnessError("not_found", details={"reason": "preset_not_found", "preset_id": p["id"]})
        return {"preset": save(p)[0]}
    if op == "delete" and extra == {"preset_id"}:
        pid = args["preset_id"]
        prefix = "sp" if group == "studio" else "cp"
        if not isinstance(pid, str) or not re.fullmatch(prefix + r"_[A-Za-z0-9_-]{4,40}", pid):
            raise invalid_argument("预设编号和预设类型不匹配", "preset_id")
        if not remove(pid)[0]:
            raise HarnessError("not_found", details={"reason": "preset_not_found", "preset_id": pid})
        return {"deleted": pid}
    raise invalid_argument(f"{op} 的预设参数无效", "op", *sorted(extra))


def merge_spec(*layers):
    merged = {}
    for layer in layers:
        if not layer:
            continue
        for key, value in layer.items():
            if key == "comfy" and isinstance(value, dict) and isinstance(merged.get("comfy"), dict):
                merged["comfy"] = {**merged["comfy"], **{k: v for k, v in value.items() if v is not None}}
            else:
                merged[key] = value
    return merged


def _agent_settings(runtime) -> dict:
    getter = getattr(runtime, "agent_settings", None)
    if callable(getter):
        return getter()
    return {"auto_confirm": False, "auto_confirm_held_only": True}


def generation(editor, args):
    op = args["op"]
    if op not in ("edit_composer", "prepare", "submit_image", "submit_video"):
        raise invalid_argument("未知生成操作", "op")
    raw_spec = args.get("spec", {})
    clear_mask = isinstance(raw_spec, dict) and "mask_id" in raw_spec and raw_spec["mask_id"] is None
    changes = GenerationSpec.model_validate(raw_spec).model_dump(exclude_none=True)
    context = editor.composer or {}
    base = {k: v for k, v in context.items() if k != "revision"}
    mode = changes.get("mode") or (editor.workspace if editor.workspace in ("image", "video") else "image")
    if op in ("submit_image", "submit_video"):
        mode = op.removeprefix("submit_")
        if changes.get("mode", mode) != mode:
            raise invalid_argument("提交操作与生成模式不一致", "op", "spec.mode")
    checked_fields = set(changes) | ({"mask_id"} if clear_mask else set())
    incompatible = checked_fields & (VIDEO_FIELDS if mode == "image" else IMAGE_FIELDS)
    if incompatible:
        raise invalid_argument(f"{mode} 模式不支持这些字段", *(f"spec.{key}" for key in sorted(incompatible)))
    service = editor.runtime.operations
    if op == "edit_composer":
        if editor.workspace not in ("image", "video") or mode != editor.workspace:
            raise invalid_argument(f"当前工作区为 {editor.workspace}，编辑创作台需要对应的图片或视频工作区",
                                   "workspace", "spec.mode", hint="从对应创作台打开此会话")
        if "idempotency_key" in args:
            raise invalid_argument("只有提交生成时需要幂等键", "idempotency_key")
        if args.get("auto_confirm") or args.get("retry_once"):
            raise invalid_argument("只有提交生成时支持 auto_confirm / retry_once", "op")
        if not (changes or clear_mask):
            raise invalid_argument("请在 spec 内填写要改的字段", "spec", hint='例如 {"op":"edit_composer","spec":{"prompt":"测试"}}')
        if refs := changes.keys() & REFERENCE_FIELDS:
            raise invalid_argument("请用 studio_references 调整参考素材", *(f"spec.{key}" for key in sorted(refs)))
        if guards := changes.keys() & {"lint", "pose_guard"}:
            raise invalid_argument(
                "lint 与 pose_guard 仅支持在 prepare / submit_image 的 spec 中传入，不支持写入创作台草稿",
                *(f"spec.{key}" for key in sorted(guards)),
            )
        if mask_id := changes.get("mask_id"):
            service.get_mask(mask_id)
        prev_changes = (editor.composer_patch or {}).get("changes") or {}
        if mode == "image" and "mask_id" not in changes and (changes.get("chain") is True or changes.get("has_image") is False):
            if prev_changes.get("mask_id") or ("mask_id" not in prev_changes and base.get("mask_id")):
                clear_mask = True
        clear_chain = (
            mode == "image" and bool(changes.get("mask_id")) and "chain" not in changes
            and (prev_changes.get("chain") is True or ("chain" not in prev_changes and base.get("chain") is True))
        )
        # Reuse the generation validator for supported enums/models. Preserve empty draft prompts.
        view = merge_spec(base, prev_changes, changes)
        if clear_mask:
            view.pop("mask_id", None)
        if clear_chain:
            view["chain"] = False
        normalized = _normalize(view | {"mode": mode, "prompt": view.get("prompt") or "Draft"}, transient=True)
        for key in ("width", "height", "steps", "cfg", "num_frames"):
            if key in changes and key in normalized:
                changes[key] = normalized[key]
        emitted = {
            **changes,
            **({"mask_id": None} if clear_mask else {}),
            **({"chain": False} if clear_chain else {}),
        }
        patch = {"workspace": mode, "base_revision": context.get("revision"), "changes": emitted}
        if editor.composer_patch:
            patch["changes"] = merge_spec(editor.composer_patch["changes"], emitted)
        editor.composer_patch = patch
        return {"composer_patch": patch}

    active = editor.composer_patch["changes"] if editor.composer_patch else {}
    draft = merge_spec(base, active) if editor.workspace == mode else {}
    raw = merge_spec(draft, changes, {"mode": mode})
    lint_cfg = raw.pop("lint", None)
    pose_guard_cfg = raw.pop("pose_guard", None)
    if (clear_mask or ("mask_id" not in changes and (
            ("mask_id" in active and active["mask_id"] is None)
            or changes.get("chain") is True
            or "reference_round_ids" in changes
            or changes.get("has_image") is False
            or (not active.get("mask_id") and (active.get("chain") is True or active.get("has_image") is False))))):
        raw.pop("mask_id", None)
    if "chain" not in changes and (changes.get("mask_id") or "reference_round_ids" in changes
                                   or (active.get("mask_id") and active.get("chain") is not True)):
        raw.pop("chain", None)
    if "video_round_id" in changes and "video_reference_id" not in changes:
        raw.pop("video_reference_id", None)
    if changes.keys() & {"video_round_id", "video_reference_id"}:
        if raw.get("workflow") != "ref2va" or changes.get("video_task") == "images":
            raise invalid_argument("参考视频需要 ref2va 工作流和视频参考任务", "spec.workflow", "spec.video_task")
        if raw.get("video_task") == "images":
            raw["video_task"] = "edit"
    implicit_video = (raw.get("video_task") in ("edit", "continue", "motion") and mode == "video"
                      and raw.get("workflow") == "ref2va" and not raw.get("video_reference_id") and not raw.get("video_round_id"))
    if implicit_video:
        # The current slot is resolved after looking up the idempotency key.
        raw["video_reference_id"] = "v" + "0" * 32
    mask_id = raw.pop("mask_id", None)
    if not (raw.get("prompt") or "").strip():
        raise invalid_argument("提示词不能为空", "spec.prompt", hint="在当前创作台填写提示词，或传入 spec.prompt")
    normalized = _normalize(raw)
    if implicit_video:
        normalized.pop("video_reference_id")

    hf_token = (getattr(editor.runtime, "secret", None) or {}).get("hf_token") or None
    if op == "prepare":
        if "idempotency_key" in args:
            raise invalid_argument("预检无需幂等键", "idempotency_key")
        p, refs, last, video = service.prepare(normalized, mask_id)
        backend_probe = probe_backend_loadability(p, hf_token)
        ref_info = assess_reference_support(p, len(refs), hf_token)
        warnings = list(ref_info["warnings"])
        if backend_probe.get("can_load") is False and backend_probe.get("reason"):
            warnings.append({"code": "backend_incompatible", "severity": "error", "message": backend_probe["reason"]})
        if mode == "image":
            guard_warns, guard_blocks = evaluate_image_guards(
                p["prompt"], p["width"], p["height"], lint=lint_cfg, pose_guard=pose_guard_cfg,
            )
            warnings.extend(guard_warns)
            warnings.extend(guard_blocks)
        return {
            "state": "validated",
            "confirmation_op": f"submit_{mode}",
            "backend_probe": backend_probe,
            "ref_applied": ref_info["ref_applied"],
            "ref_mode": ref_info["ref_mode"],
            **({"warnings": warnings} if warnings else {}),
            **({"lora_checks": editor.runtime.studio.check_loras(p)} if p.get("loras") else {}),
            "hint": "仅完成预检。用户需要确认卡时，沿用 spec 并添加本次提交的 idempotency_key，收到 operation_id 后展示卡片。",
            "parameters": {k: v for k, v in p.items() if k not in {"gpu", "gpu_pool", "auto_fallback", "poll_rounds", "poll_all_proxies", "edit_mask"}},
            "references": {"images": len(refs), "last": bool(last), "video": bool(video), "mask": bool(mask_id)},
        }

    warnings: list[dict] = []
    if mode == "image":
        guard_warns, guard_blocks = evaluate_image_guards(
            normalized["prompt"], normalized["width"], normalized["height"], lint=lint_cfg, pose_guard=pose_guard_cfg,
        )
        warnings.extend(guard_warns)
        if guard_blocks:
            reasons = "；".join(f"{item['message']}{item.get('suggestion', '')}" for item in guard_blocks)
            raise HarnessError("invalid_argument", message=reasons[:400], details={
                "reason": reasons[:400],
                "fields": ["spec.prompt"],
                "violations": guard_blocks,
            })
        if normalized.get("engine") == "comfyui" and str((normalized.get("comfy") or {}).get("diffusion", {}).get("ext") or "").lower() == ".gguf":
            probe = probe_backend_loadability(normalized, hf_token)
            if probe.get("can_load") is False:
                raise HarnessError("invalid_argument", message=probe.get("reason") or "GGUF 架构不受当前加载器支持", details={
                    "reason": probe.get("reason") or "backend_incompatible",
                    "fields": ["spec.comfy.diffusion"],
                    "backend_probe": probe,
                })
        ref_count = len(normalized.get("reference_round_ids") or ()) or (1 if (normalized.get("has_image") or mask_id) else 0)
        warnings.extend(assess_reference_support(normalized, ref_count, hf_token)["warnings"])

    operation = service.create(editor.scope, args.get("idempotency_key"), normalized, mask_id, retry_once=bool(args.get("retry_once")))
    editor.operation_ids.append(operation["operation_id"])
    result: dict[str, Any] = {"operation": operation, "operation_id": operation["operation_id"]}
    if warnings:
        result["warnings"] = warnings
    if args.get("auto_confirm"):
        policy = _agent_settings(editor.runtime)
        if policy.get("auto_confirm"):
            held_only = bool(policy.get("auto_confirm_held_only", True))
            operation = service.approve(operation["operation_id"], held_only=held_only)
            result["operation"] = operation
            result["auto_confirmed"] = True
        else:
            result["auto_confirmed"] = False
            result["auto_confirm_denied"] = True
            result["auto_confirm_reason"] = "disabled_in_assistant"
    return result


def _normalize(raw, *, transient=False):
    payload = dict(raw)
    mode = payload["mode"]
    payload.pop("mask_id", None)
    payload.pop("lint", None)
    payload.pop("pose_guard", None)
    if mode == "image":
        for field in ("video_task", "video_reference_id", "video_round_id", "last_frame_round_id", "has_last_image"):
            payload.pop(field, None)
    elif payload.get("workflow") != "ref2va" or payload.get("video_task") == "images":
        for field in ("video_task", "video_reference_id", "video_round_id"):
            payload.pop(field, None)
    if transient:
        for field in ("video_task", "video_reference_id", "video_round_id"):
            payload.pop(field, None)
        if payload.get("engine") == "comfyui" and not (payload.get("comfy") or {}).get("diffusion"):
            payload.pop("engine")
    return normalize_job(payload)


class JobAction(StrictInput):
    op: Literal["list", "read", "cancel", "retry", "watch"]
    job_id: JobId | None = None
    operation_id: Annotated[str, Field(pattern=r"^op_[a-f0-9]{24}$")] | None = None
    limit: Annotated[StrictInt, Field(ge=1, le=50)] | None = None
    offset: Annotated[StrictInt, Field(ge=0, le=10_000)] | None = None
    status: Literal[
        "awaiting_approval", "queued", "running", "partial", "done", "failed", "canceled", "unknown", "error"
    ] | None = None
    wait_until: Literal["terminal", "running", "changed"] | None = None
    timeout_ms: Annotated[StrictInt, Field(ge=0, le=60_000)] | None = None
    auto_confirm: StrictBool | None = None


def jobs(editor, args: JobAction, *, cancel=None):
    runtime = editor.runtime
    studio, operations = runtime.studio, runtime.operations

    def summary(job):
        keys = ("id", "status", "mode", "model", "round_id", "progress", "stage", "error", "created_at", "finished_at")
        return {k: job[k] for k in keys if k in job and job[k] not in (None, "")}

    op, job_id, operation_id = args.op, args.job_id, args.operation_id
    if op == "list" and not job_id and not operation_id:
        state = studio.snapshot()
        limit = args.limit or 10
        offset = args.offset or 0
        history_rows, history_total = studio.list_history(limit=limit, offset=offset, status=args.status)
        op_limit = args.limit or 12
        op_status = "failed" if args.status == "error" else args.status
        return {
            "current": summary(state["current"]) if state["current"] else None,
            "running": [summary(row) for row in state.get("running", [])],
            "queue": [summary(row) for row in state["queue"]],
            "history": [summary(row) for row in history_rows],
            "history_total": history_total,
            "operations": operations.list(editor.scope, op_limit, offset=offset, status=op_status),
        }
    if op == "cancel":
        if operation_id and not job_id:
            operations.get(operation_id, scope=editor.scope)
            canceled = operations.cancel(operation_id, reason="agent_canceled")
            return {"operation": canceled, "cancel_requested": True}
        if job_id and not operation_id:
            if not studio.cancel_job(job_id):
                existing = studio.find_job(job_id)
                if existing:
                    raise HarnessError("not_found", details={"reason": "job_already_terminal", "job_id": job_id, "status": existing["status"]})
                raise HarnessError("not_found", details={"reason": "job_not_found", "job_id": job_id})
            return {"job_id": job_id, "cancel_requested": True}
        raise invalid_argument("取消任务需指定 job_id 或 operation_id", "job_id", "operation_id")

    if op not in ("read", "retry", "watch") or bool(operation_id) == bool(job_id):
        raise invalid_argument("读取、等待或重试需指定一个 job_id 或 operation_id", "job_id", "operation_id")

    if op == "watch":
        wait_until = args.wait_until or "terminal"
        timeout_ms = 15_000 if args.timeout_ms is None else args.timeout_ms
        deadline = time.monotonic() + timeout_ms / 1000.0

        def snapshot_target():
            op_rec = operations.get(operation_id, scope=editor.scope) if operation_id else operations.for_job(job_id, scope=editor.scope)
            if op_rec:
                return "operation", op_rec, op_rec["state"]
            job_rec = studio.find_job(job_id)
            if job_rec:
                return "job", summary(job_rec), job_rec["status"]
            raise HarnessError("not_found", details={"reason": "job_not_found", "job_id": job_id})

        kind_key, initial_payload, initial_state = snapshot_target()

        def is_matched(state_val: str) -> bool:
            if wait_until == "terminal":
                return state_val in {"done", "failed", "canceled", "partial", "error"}
            if wait_until == "running":
                return state_val in {"running", "done", "failed", "canceled", "partial", "error"}
            return state_val != initial_state

        payload, cur_state = initial_payload, initial_state
        matched = is_matched(cur_state)
        while not matched and time.monotonic() < deadline:
            if (cancel is not None and cancel.is_set()) or (editor.cancel is not None and editor.cancel.is_set()):
                break
            sleep_s = min(0.25, max(0.0, deadline - time.monotonic()))
            if cancel is not None:
                cancel.wait(sleep_s)
            elif editor.cancel is not None:
                editor.cancel.wait(sleep_s)
            else:
                time.sleep(sleep_s)
            _, payload, cur_state = snapshot_target()
            matched = is_matched(cur_state)
        return {kind_key: payload, "matched": matched, "timed_out": not matched, "wait_until": wait_until}

    operation = operations.get(operation_id, scope=editor.scope) if operation_id else operations.for_job(job_id, scope=editor.scope)
    if op == "retry":
        if not operation:
            raise HarnessError("approval_required")
        retryable = [
            item for item in operation["items"]
            if item["state"] in {"failed", "canceled"} and (not job_id or item["job_id"] == job_id)
        ]
        if not retryable:
            raise invalid_argument("只有已失败或已取消的任务可以重试", "op")
        item_keys = [item["item_key"] for item in retryable] if job_id else None
        if args.auto_confirm:
            policy = _agent_settings(runtime)
            if policy.get("auto_confirm"):
                held_only = bool(policy.get("auto_confirm_held_only", True))
                operation = operations.retry(operation["operation_id"], item_keys, held_only=held_only)
                editor.operation_ids.append(operation["operation_id"])
                return {"operation": operation, "auto_confirmed": True, "retry_requires_approval": False}
        if any(item["state"] == "canceled" for item in retryable):
            operation = operations.reopen(operation["operation_id"], item_keys)
        editor.operation_ids.append(operation["operation_id"])
        return {"operation": operation, "retry_requires_approval": True}
    if operation:
        return {"operation": operation}
    if job := studio.find_job(job_id):
        return {"job": summary(job)}
    raise HarnessError("not_found", details={"reason": "job_not_found", "job_id": job_id})


def prepare_mask(editor, args):
    rid = args["source_id"]
    if not editor.runtime.store.valid_id(rid):
        raise invalid_argument("需要有效的图片作品编号", "source_id")
    if "strokes" in args:
        mask = editor.runtime.operations.create_mask(MaskInput.model_validate(args))
        editor.mask_editor = {"source_id": rid, "mask_id": mask["mask_id"]}
        return mask
    round_media(editor.runtime.store, rid, "image")
    editor.mask_editor = {"source_id": rid, "mask_id": None}
    return {"mask_editor": editor.mask_editor}
