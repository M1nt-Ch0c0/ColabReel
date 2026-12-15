"""The editor actions available to the workflow copilot during one conversation turn."""
from __future__ import annotations

from datetime import datetime
import copy
import hashlib
import json
import math
import re
import threading
import time
import uuid

from pydantic import ValidationError

from ..colab.memory_planner import PRECISIONS
from ..gallery import Store
from ..generation.catalog import (
    COMFY_CLIP_TYPES, COMFY_SAMPLERS, COMFY_SCHEDULERS, COMFY_TEMPLATES, DEFAULTS, GPUS, IMAGE_MODELS,
    LIMITS, VIDEO_MODELS, VIDEO_OFFLOAD_MODES, VIDEO_WORKFLOWS,
)
from ..generation.parameters import normalize_loras, validate_video_model
from ..generation.prompt_guard import normalize_lint_config, normalize_pose_guard_config
from ..generation.video_reference import VIDEO_TASKS
from ..logs import redact_secrets
from . import creative_service as creative
from .asset_download import download_path
from .definitions import (
    STEP_CATALOG, STEP_ID_RE, STEPS_MAX, VAR_RE, normalize_auto_chain, normalize_scene_index,
    normalize_workflow_def, step_position, without_run_assets, workflow_variables,
)
from .graph import SOURCE_TYPES, TEMPLATE_FIELDS, WorkflowGraph, disconnect_source
from .harness_errors import HarnessError, invalid_argument, validation_error
from .prompt_rules import normalize_scene_lock
from .shot_service import RewriteInput, ShotEdit, apply_shot_edits, finish_rewrite, prepare_rewrite, read_shots, rewrite_materials, undo_change
from .engine import RUN_ID_RE


def obj(properties=None, required=()):
    return {"type": "object", "properties": properties or {}, "required": list(required),
            "additionalProperties": False}


TEXT = {"type": "string"}
BOOL = {"type": "boolean"}


def enum(*options):
    return {"type": "string", "enum": list(options)}


def array(schema, limit, *, minimum=0):
    return {"type": "array", "items": schema, "minItems": minimum, "maxItems": limit}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


STEP_TYPES = {item["type"]: item for item in STEP_CATALOG}
STEP_TYPES["video_gen"] = {**STEP_TYPES["video_gen"], "default_config": {
    **STEP_TYPES["video_gen"]["default_config"], "offload_mode": "auto",
}}
INFRA_CONFIG_FIELDS = frozenset({"gpu", "gpu_pool", "poll_rounds", "poll_all_proxies", "auto_fallback"})
DRAFT_SIZE_MAX = 300_000
EDIT_OPS_MAX = 64


def _public_step_type(item: dict) -> dict:
    return {**item, "default_config": {k: v for k, v in item["default_config"].items() if k not in INFRA_CONFIG_FIELDS}}
OPERATIONS = {
    "set_topic": {"op", "text"}, "rename_workflow": {"op", "name"},
    "add_step": {"op", "step_id", "step_type", "after", "name", "config", "enabled", "pause_after", "position"},
    "update_step": {"op", "step_id", "name", "config", "enabled", "pause_after", "position"},
    "move_step": {"op", "step_id", "after"}, "remove_step": {"op", "step_id"},
    "set_variable": {"op", "name", "value"}, "remove_variable": {"op", "name"},
}
OP_SCHEMA = obj({
    "op": {"type": "string", "enum": list(OPERATIONS)},
    "step_id": {"type": "string", "pattern": f"^{STEP_ID_RE.pattern}$",
                "description": "节点操作必填。新增时取未占用的 ID，修改时用当前工作流中的 ID。"},
    "step_type": {"type": "string", "enum": list(STEP_TYPES), "description": "add_step 必填，从 studio_list_nodes 选择。"},
    "after": {"type": "string", "description": "Display position only. Empty means first, omit on add to append. Wire inputs through config."},
    "name": {**TEXT, "description": "节点显示名或变量名（放在操作顶层，不要放在 config 里）。"},
    "text": TEXT,
    "enabled": {**BOOL, "description": "步骤启用开关（放在操作顶层，不要放在 config 里）。"},
    "pause_after": {**BOOL, "description": "执行完后暂停开关（放在操作顶层，不要放在 config 里）。"},
    "config": {"type": "object", "description": "仅放该节点 config 里的字段（name/enabled/pause_after/position 放操作顶层）。输入端口填上游节点 ID（多输入端口传有序列表），空串或空列表断开连线。"},
    "position": obj({"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"]),
    "value": {"description": "Workflow variable value (text, number or boolean)."},
}, ["op"])
TOOLS = {
    "studio_read_context": ("读取当前工作区、工作流、选择与参考槽。工作流的 held_gpus 提供可选的已持有 GPU endpoint。", obj()),
    "studio_get_catalog": ("查询创作参数和节点目录。", obj({
        "section": enum("image", "video", "comfy", "limits", "nodes")}, ["section"])),
    "studio_list_templates": ("列出工作流模板。", obj()),
    "studio_manage_template": ("保存当前工作流为自定义模板，或删除自定义模板。", obj({
        "op": enum("save", "delete"), "template_id": TEXT, "name": TEXT}, ["op"])),
    "studio_list_runs": ("查看工作流运行记录和草稿。", obj({"limit": integer(1, 40)})),
    "studio_create_draft": ("从模板、工作流定义或当前草稿创建运行记录。", obj({
        "template_id": TEXT, "definition": {"type": "object"}, "topic": TEXT, "request_id": TEXT})),
    "studio_read_workflow": ("读取当前工作流的主题、变量、步骤、选择和运行状态。", obj()),
    "studio_list_nodes": ("列出可编排的节点。指定 step_type 可取得参数和默认值。", obj({"step_type": TEXT})),
    "studio_edit_workflow": ("用 operations 编辑草稿（最多 64 项）。remove_step 自动清理下游引用；name/enabled/pause_after/position 放在 operation 顶层，节点参数放在 config。", obj({
        "operations": array(OP_SCHEMA, EDIT_OPS_MAX, minimum=1)}, ["operations"])),
    "studio_validate_workflow": ("检查当前草稿的连线、素材和变量引用。", obj()),
    "studio_manage_run_assets": ("查看运行素材、向 asset_input 或 image_gen 步骤绑定作品库图片，或移除该运行的素材和引用。", obj({
        "op": enum("list", "bind_rounds", "remove"), "run_id": TEXT, "step_id": TEXT,
        "round_ids": array(TEXT, 32, minimum=1), "filename": TEXT}, ["op"])),
    "studio_read_shots": ("读取分镜或视频提示词步骤的镜头、字段版本、关联画面和片段。", obj({
        "run_id": TEXT, "step_id": TEXT})),
    "studio_rewrite_prompt": ("先传 instruction 读取当前素材和写作要求。在本轮写好各稿，再传 plan_id 和 texts 生成候选卡。", obj({
        "target": enum("shots", "composer"), "run_id": TEXT, "step_id": TEXT,
        "shot_ids": array(TEXT, 8), "field": enum("keyframe_prompt", "video_prompt", "prompt"), "instruction": TEXT,
        "reference_round_ids": array(TEXT, LIMITS["refs_max"]), "plan_id": TEXT, "texts": array(TEXT, 8, minimum=1)})),
    "studio_apply_shot_edits": ("用户明确要求写回时，按提案或镜头字段版本采用修改。", obj({
        "proposal_id": TEXT, "run_id": TEXT, "step_id": TEXT, "atomicity": enum("all", "per_shot"),
        "edits": array(obj({"shot_id": TEXT, "field": enum("keyframe_prompt", "video_prompt", "prompt", "audio_notes", "search_query"),
                            "generation": {"type": "integer"}, "expected_version": {"type": "integer"}, "value": TEXT},
                           ["shot_id", "field", "generation", "expected_version", "value"]), 32, minimum=1)})),
    "studio_undo_change": ("撤销指定的镜头改动。", obj({"undo_id": TEXT}, ["undo_id"])),
    "studio_request_run": ("用户要求执行时向编辑器提交运行操作。已有运行可指定 step_id；single_step 为 true 时仅运行该步。若用户在助手界面开启了自动确认，可传 auto_confirm=true 直接启动。", obj({
        "step_id": TEXT, "single_step": BOOL, "auto_confirm": BOOL})),
    "studio_run_status": ("查看进度和日志，或停止一个明确指定的工作流运行。watch 支持可选 wait_until 和 timeout_ms 阻塞等待状态变化。", obj({
        "op": enum("watch", "cancel"), "run_id": TEXT, "log_offset": integer(0, 2**31 - 1),
        "wait_until": enum("terminal", "paused_or_terminal", "changed"),
        "timeout_ms": integer(0, 60_000)}, ["op"])),
    "studio_find_assets": ("按关键词、精确作品编号列表、时间范围、媒体类型或收藏筛选作品库。", obj({
        "query": TEXT, "kind": enum("image", "video"), "starred": BOOL,
        "round_ids": array(TEXT, 50, minimum=1),
        "created_after": {"type": "integer", "minimum": 0, "description": "Unix 时间戳（秒），筛选不早于此时刻的作品"},
        "created_before": {"type": "integer", "minimum": 0, "description": "Unix 时间戳（秒），筛选不晚于此时刻的作品"},
        "offset": integer(0, 10000), "limit": integer(1, 50)})),
    "studio_inspect_asset": ("读取单件作品的尺寸、时长、来源和生成参数。", obj({"round_id": TEXT}, ["round_id"])),
    "studio_edit_media": ("裁剪图片、从视频取帧或保存一段视频。图片裁框用原图像素，视频用秒。", obj({
        "op": enum("crop", "extract_frame", "clip_video"), "round_id": TEXT, "x": integer(0, 20000), "y": integer(0, 20000),
        "width": integer(1, 20000), "height": integer(1, 20000), "position": enum("first", "time", "last"),
        **dict.fromkeys(("time_s", "start_s", "end_s"), {"type": "number", "minimum": 0}), "mute": BOOL,
    }, ["op", "round_id"])),
    "studio_prepare_mask": ("为图片保存归一化笔迹，或打开画笔选区。", obj({
        "source_id": TEXT, "strokes": array(obj({
            "size": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "points": array(array({"type": "number", "minimum": 0, "maximum": 1}, 2, minimum=2), 12000, minimum=1),
        }, ["size", "points"]), 256, minimum=1),
    }, ["source_id"])),
    "studio_references": ("读取或调整首帧、尾帧、视频和有序参考图。append 在末尾添加，reference_id 可原位替换。", obj({
        "op": enum("read", "use_round", "remove", "clear"), "slot": enum("first", "last", "video"),
        "round_id": TEXT, "reference_id": TEXT, "append": BOOL,
    }, ["op"])),
    "studio_library_actions": ("收藏、移入回收站、查看回收站或恢复单件作品。", obj({
        "op": enum("star", "trash", "list_trash", "restore"), "round_id": TEXT, "starred": BOOL,
        "offset": integer(0, 10000), "limit": integer(1, 24),
    }, ["op"])),
    "studio_presets": ("列出、保存、删除创作参数预设，或解析 ComfyUI 模型链接。", obj({
        "op": enum("list", "save", "delete", "parse_comfy_link"), "kind": enum("studio", "comfy"),
        "preset_id": TEXT, "url": TEXT, "preset": {"type": "object", "description": "名称和创作参数（name、mode、model、comfy、width、height、steps、cfg 等）。"},
    }, ["op"])),
    "studio_generation": ("edit_composer 修改草稿；prepare 预检并返回 backend_probe、ref_applied 和警告；submit_image/submit_video 创建确认卡（若助手开启自动确认可传 auto_confirm=true，传 retry_once=true 可在失败后自动重试一次）。", obj({
        "op": enum("edit_composer", "prepare", "submit_image", "submit_video"),
        "idempotency_key": {"type": "string", "pattern": "^[A-Za-z0-9_.:-]{1,96}$",
                            "description": "submit_image/submit_video 必填；已取消的同键允许直接重提。"},
        "auto_confirm": BOOL,
        "retry_once": BOOL,
        "spec": {"type": "object", "description": "创作参数：prompt、mode、model（图片和视频均支持）、engine、comfy、loras、width、height、steps、cfg、seed、count、workflow、video_task、num_frames、offload_mode、reference_round_ids、last_frame_round_id、video_round_id、mask_id、has_image、has_last_image、chain、lint、pose_guard。"},
    }, ["op"])),
    "studio_jobs": ("查看、分页筛选、等待、取消或重开/重试任务与操作。list 支持 limit/offset/status；retry 支持失败或已取消的 operation_id；watch 支持 wait_until 与 timeout_ms。", obj({
        "op": enum("list", "read", "cancel", "retry", "watch"), "job_id": TEXT, "operation_id": TEXT,
        "limit": integer(1, 50), "offset": integer(0, 10_000),
        "status": enum("awaiting_approval", "queued", "running", "partial", "done", "failed", "canceled", "unknown", "error"),
        "wait_until": enum("terminal", "running", "changed"),
        "timeout_ms": integer(0, 60_000),
        "auto_confirm": BOOL,
    }, ["op"])),
}
TOOL_LABELS = dict(zip(TOOLS, [
    "查看工作台", "查看模型参数", "浏览模板", "整理模板", "查看运行记录", "新建草稿",
    "读取工作流", "查看节点", "修改工作流", "检查工作流", "整理素材",
    "读取分镜", "改写提示词", "应用修改", "撤销修改", "准备运行", "查看进度", "查找作品", "查看作品信息",
    "编辑素材", "准备选区", "调整参考图", "整理作品", "管理预设", "准备生成", "查看任务",
], strict=True))
GPU_IDS = {gpu["id"] for gpu in GPUS}
CONFIG_OPTIONS = {
    "engine": {"diffusers", "comfyui"},
    "h3_precision": set(PRECISIONS),
    "workflow": {item["id"] for item in VIDEO_WORKFLOWS},
    "video_task": VIDEO_TASKS,
    "offload_mode": {item["id"] for item in VIDEO_OFFLOAD_MODES},
}
BOUNDS = {
    "seed": (-1, 2**31 - 1), "scene_count": (1, 8), "max_scenes": (1, 8), "max_images": (1, LIMITS["refs_max"]),
    "fps": (12, 60), "target_width": (256, 4096), "target_height": (256, 4096), "fade_s": (0.1, 1.5),
    **{key: (LIMITS[f"{limit}_min"], LIMITS[f"{limit}_max"]) for key, limit in (
        ("width", "size"), ("height", "size"), ("steps", "steps"), ("cfg", "cfg"),
        ("num_frames", "frames"), ("poll_rounds", "poll_rounds"),
    )},
}


def editor_value(record: dict) -> dict:
    wf = record["workflow"]
    return {"topic": record.get("topic", ""), "name": wf.get("name", ""),
            "description": wf.get("description", ""), "default_topic": wf.get("default_topic", ""),
            "variables": wf.get("variables", {}), "steps": wf["steps"]}


def editor_revision(record):
    value = {**editor_value(record), "status": record.get("status", "draft")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _text(value, label, maximum, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or not empty and not value.strip():
        raise ValueError(f"{label}无效（最多 {maximum} 字）")
    return value.strip()


def _number(value, label, *, integer=False, bounds=None):
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f"{label} 需要有限数字")
    if bounds and not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{label} 须在 {bounds[0]}–{bounds[1]} 之间")
    if integer:
        result = int(value)
        if result != value:
            raise ValueError(f"{label} 需要整数")
        return result
    return value


def _parse_timestamp(value, label):
    if value is None:
        return None
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return int(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.isdigit():
            return int(text)
        try:
            return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
        except ValueError as exc:
            raise ValueError(f"{label} 需要 Unix 时间戳或 ISO 时间") from exc
    raise ValueError(f"{label} 需要 Unix 时间戳或 ISO 时间")


def _config_value(key, value, default, *, step_type="", current=None):
    if key in SOURCE_TYPES:
        # Validate active inputs against the final graph after the whole edit batch.
        return value
    if key == "scene_index":
        return normalize_scene_index(value)
    if key == "scene_lock":
        if isinstance(value, dict) and isinstance(current, dict):
            value = {**current, **value}
        return normalize_scene_lock(value)
    if key == "auto_chain":
        if isinstance(value, dict) and isinstance(current, dict):
            value = {**current, **value}
        return normalize_auto_chain(value)
    if key == "lint":
        if isinstance(value, dict) and isinstance(current, dict):
            value = {**current, **value}
        return normalize_lint_config(value)
    if key == "pose_guard":
        if isinstance(value, dict) and isinstance(current, dict):
            value = {**current, **value}
        return normalize_pose_guard_config(value)
    if key == "model" and step_type == "video_gen":
        if not isinstance(value, str):
            raise ValueError("model 需要文本")
        return validate_video_model(value)
    if type(default) in (int, float):
        return _number(value, key, integer=type(default) is int, bounds=BOUNDS.get(key))
    if default is not None and type(value) is not type(default):
        raise ValueError(f"{key} 类型错误")
    if key in CONFIG_OPTIONS and value not in CONFIG_OPTIONS[key]:
        raise ValueError(f"{key} 取值无效")
    if key in ("video_round_id", "last_frame_round_id") and value and not Store.valid_id(value):
        raise ValueError(f"{key} 需要作品编号")
    if key in ("round_ids", "clip_round_ids") and not all(Store.valid_id(item) for item in value):
        raise ValueError(f"{key} 需要作品编号列表")
    if key in ("gpu", "gpu_pool"):
        ids = [value] if key == "gpu" else value
        if not all(isinstance(item, str) and item.strip().upper() in GPU_IDS for item in ids):
            raise ValueError(f"{key} 含无效选项")
    if key == "comfy":
        return creative.CreativeComfy.model_validate(value).model_dump(exclude_none=True)
    if key == "loras":
        if len(value) > LIMITS["loras_max"]:
            raise ValueError("LoRA 数量超出上限")
        for item in value:
            if isinstance(item, dict):
                if any(not isinstance(item[k], str) for k in ("url", "repo_id", "weight_name") if k in item):
                    raise ValueError("LoRA 地址和文件名需要文本")
                if "scale" in item:
                    _number(item["scale"], "LoRA 权重", bounds=(0, LIMITS["lora_scale_max"]))
        if len(normalize_loras(value)) != len(value):
            raise ValueError("LoRA 列表含无效项")
    return value


def _apply(editor, op):
    kind = op.get("op") if isinstance(op, dict) else None
    if not isinstance(kind, str) or kind not in OPERATIONS or op.keys() - OPERATIONS[kind]:
        raise ValueError("操作名称或参数无效")
    wf, steps = editor["workflow"], editor["workflow"]["steps"]
    if kind in ("set_variable", "remove_variable"):
        key = _text(op.get("name"), "变量名", 48)
        variables = dict(wf.get("variables", {}))
        if kind == "set_variable":
            variables[key] = op.get("value")
        elif key in variables:
            del variables[key]
        else:
            raise ValueError(f"找不到变量 {key}")
        wf["variables"] = workflow_variables(variables)
        return
    if kind == "set_topic":
        editor["topic"] = _text(op.get("text"), "主题", 2000, empty=True)
        return
    if kind == "rename_workflow":
        wf["name"] = _text(op.get("name"), "模板名称", 80)
        return
    if not op.get("step_id"):
        raise invalid_argument(f"{kind} 需要 step_id", "step_id",
                               hint="新增节点请给一个未占用的 ID，修改已有节点请从 studio_read_workflow 取 ID")
    sid = _text(op.get("step_id"), "步骤 ID", 48)
    if not STEP_ID_RE.fullmatch(sid):
        raise ValueError("步骤 ID 仅支持字母、数字、短横线和下划线")
    step = next((s for s in steps if s["id"] == sid), None)
    if kind == "add_step":
        stype = op.get("step_type")
        if step or not isinstance(stype, str) or stype not in STEP_TYPES:
            raise ValueError("新步骤需要未占用的 ID 和有效的 step_type")
        cat = STEP_TYPES[stype]
        step = {"id": sid, "type": stype, "name": cat["label"], "config": copy.deepcopy(cat["default_config"]),
                "enabled": True, "pause_after": False}
    elif step is None:
        raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
    if kind in ("move_step", "remove_step"):
        steps.remove(step)
    if kind == "remove_step":
        disconnect_source(steps, sid)
        return
    if kind in ("add_step", "move_step"):
        if kind == "move_step" and "after" not in op:
            raise ValueError("移动步骤需要指定 after，可传空字符串移到最前")
        index = len(steps)
        if "after" in op:
            after = _text(op["after"], "上一步", 48, empty=True)
            previous = next((i for i, item in enumerate(steps) if item["id"] == after), None)
            if after != "" and previous is None:
                raise ValueError(f"找不到要插入的位置 {after}")
            index = 0 if after == "" else previous + 1
        steps.insert(index, step)
    if "name" in op:
        step["name"] = _text(op["name"], "步骤名称", 80)
    if "position" in op:
        if not isinstance(op["position"], dict) or op["position"].keys() != {"x", "y"}:
            raise ValueError("position 需要 x 和 y")
        step["position"] = step_position(op["position"])
    for key in ("enabled", "pause_after"):
        if key in op:
            if type(op[key]) is not bool:
                raise ValueError(f"{key} 需要布尔值")
            step[key] = op[key]
    if "config" in op:
        cfg = op["config"]
        allowed = {k: v for k, v in (step["config"] | STEP_TYPES[step["type"]]["default_config"]).items()
                   if k not in INFRA_CONFIG_FIELDS}
        if not isinstance(cfg, dict):
            raise ValueError(f"{sid} 的 config 需要是 JSON 对象")
        unknown = sorted((cfg.keys() - allowed.keys()) | ({"asset_files"} if "asset_files" in cfg else set()))
        if unknown:
            top_level = [k for k in unknown if k in {"name", "enabled", "pause_after", "position"}]
            hint = (
                f"{', '.join(top_level)} 属于步骤顶层字段，请直接放在 operation 顶层（与 op/step_id 同级），例如 "
                f'{{"op":"update_step","step_id":"{sid}","name":"新名称"}}，不要放在 config 内。'
                if top_level
                else f'请先调用 studio_list_nodes(step_type="{step["type"]}") 查看该节点允许的 config 参数。'
            )
            raise invalid_argument(
                f"{sid} 的 config 含不支持的参数：{', '.join(unknown)}",
                *(f"config.{k}" for k in unknown),
                hint=hint,
            )
        changes = {
            key: _config_value(key, value, allowed[key], step_type=step["type"], current=step["config"].get(key))
            for key, value in cfg.items()
        }
        step["config"] = creative.merge_spec(step["config"], changes)


def _new_definition(raw):
    if not isinstance(raw, dict) or raw.keys() - {"name", "description", "default_topic", "variables", "steps"}:
        raise ValueError("工作流定义无效")
    if not isinstance(raw.get("steps"), list) or not 1 <= len(raw["steps"]) <= STEPS_MAX:
        raise ValueError("工作流步骤数无效")
    definition = {**raw, "steps": []}
    candidate = {"workflow": definition}
    for step in raw["steps"]:
        if (not isinstance(step, dict) or not {"id", "type"} <= step.keys()
                or step.keys() - {"id", "type", "name", "config", "enabled", "pause_after", "position"}):
            raise ValueError("步骤定义无效")
        _apply(candidate, dict(op="add_step", step_id=step["id"], step_type=step["type"],
                               **{key: value for key, value in step.items() if key not in ("id", "type")}))
    return normalize_workflow_def(definition)


CATALOG = {
    "image": {"models": IMAGE_MODELS, "defaults": DEFAULTS["image"]},
    "video": {"models": VIDEO_MODELS, "workflows": VIDEO_WORKFLOWS, "offload_modes": VIDEO_OFFLOAD_MODES,
              "video_tasks": list(VIDEO_TASKS), "defaults": DEFAULTS["video"]},
    "comfy": {"templates": COMFY_TEMPLATES, "samplers": COMFY_SAMPLERS, "schedulers": COMFY_SCHEDULERS,
              "clip_types": COMFY_CLIP_TYPES},
    "limits": {key: value for key, value in LIMITS.items() if not key.startswith(("idle_", "poll_rounds"))},
    "nodes": [_public_step_type(item) for item in STEP_TYPES.values()],
}


class EditorTools:
    def __init__(self, runtime, snapshot: dict, *, selected: str = "", run_id: str | None = None,
                 scope=None, revision=None, workspace="workflow", selected_shot=None, composer=None):
        self.runtime = runtime
        self.original = copy.deepcopy(snapshot)
        self.editor = copy.deepcopy(snapshot)
        self.selected = selected
        self.run_id = run_id
        self.scope = scope or run_id or "once-" + uuid.uuid4().hex
        self.revision = revision
        self.workspace = workspace
        self.selected_shot = selected_shot
        self.composer = composer
        self.composer_client = ""
        self.run_request = None
        self.calls: list[str] = []
        self.proposal_ids: list[str] = []
        self.operation_ids: list[str] = []
        self.composer_patch = None
        self.mask_editor = None
        self.run_updates: list[dict] = []
        self.refresh_run = False
        self.refresh_library = False
        self.created_run_id: str | None = None
        self._managed_lifecycle: tuple[str, dict] | None = None
        self.cancel = None
        self.writing_only = False
        self.model = ""
        self.lock = threading.RLock()

    def _rebase_managed_lifecycle(self, record: dict | None) -> None:
        if not record or not self._managed_lifecycle:
            return
        managed_rid, managed_value = self._managed_lifecycle
        if record.get("id") != managed_rid or record.get("id") != self.run_id:
            return
        if editor_value(record) != managed_value:
            # A concurrent workflow edit occurred; stop rebasing so revision_conflict still fires.
            self._managed_lifecycle = None
            return
        self.revision = editor_revision(record)
        if record.get("status") != "running":
            self._managed_lifecycle = None

    def _run(self):
        run = self.runtime.workflows.get_run(self.run_id) if self.run_id else None
        if self.run_id and not run:
            raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": self.run_id})
        return run

    def context(self):
        with self.lock:
            return self._context(self._run())

    def _view(self, run):
        return run if run is not None and self.editor == self.original else self.editor

    def _held_gpu_sessions(self) -> list[dict[str, str]]:
        colab = getattr(self.runtime, "colab", None)
        if colab is None or not callable(getattr(colab, "status_report", None)):
            return []
        try:
            sessions = colab.status_report(blocking=False).get("sessions") or []
        except Exception:
            return []
        return [
            {"endpoint": str(s["endpoint"]), "gpu": str(s["gpu"]).strip().upper()}
            for s in sessions
            if s.get("endpoint") and str(s.get("gpu") or "").strip().upper() in GPU_IDS
        ]

    def _align_held_gpus(self, steps: list[dict], touched_ids: set[str] | None = None) -> None:
        held = self._held_gpu_sessions()
        if not held:
            return
        by_endpoint = {item["endpoint"]: item["gpu"] for item in held}
        held_gpus = list(dict.fromkeys(item["gpu"] for item in held))
        for step in steps:
            if step.get("type") not in ("image_gen", "video_gen"):
                continue
            if touched_ids is not None and step.get("id") not in touched_ids:
                continue
            cfg = step.get("config")
            if not isinstance(cfg, dict):
                continue
            endpoint = str(cfg.get("runtime_endpoint") or "").strip()
            if endpoint and endpoint in by_endpoint:
                gpu = by_endpoint[endpoint]
                cfg["gpu"] = gpu
                cfg["gpu_pool"] = [gpu]
            elif not endpoint:
                cfg["gpu"] = held_gpus[0]
                cfg["gpu_pool"] = held_gpus

    def _context(self, run):
        states = (run or {}).get("step_states", {})
        stages = {key: {"status": state.get("status"), "error": str(state.get("error") or "")[:500]}
                  for key, state in states.items()}
        output = states.get(self.selected, {}).get("output")
        view = copy.deepcopy(editor_value(self._view(run)))
        for step in view["steps"]:
            if isinstance(step.get("config"), dict):
                step["config"] = {k: v for k, v in step["config"].items() if k not in INFRA_CONFIG_FIELDS}
        return {**view, "selected_step": self.selected,
                "selected_shot": self.selected_shot, "revision": editor_revision(run or self.editor),
                "selected_output": json.dumps(output, ensure_ascii=False)[:4000] if output else "",
                "status": (run or {}).get("status", "draft"),
                "pause_reason": (run or {}).get("pause_reason") or "",
                "error": (run or {}).get("error") or "",
                "step_states": stages}

    def _valid_run_request(self, request):
        steps = self.editor["workflow"]["steps"]
        enabled = any(step["enabled"] and request["step_id"] in ("", step["id"]) for step in steps)
        return enabled and not WorkflowGraph(steps).issues

    def final_run_request(self):
        with self.lock:
            if self.run_request and not self._valid_run_request(self.run_request):
                self.run_request = None
            return self.run_request

    def call(self, name: str, args: dict, *, cancel=None):
        try:
            return self._call(name, args, cancel)
        except ValidationError as exc:
            prefix = ("spec",) if name == "studio_generation" else ("preset",) if name == "studio_presets" else ()
            raise validation_error(exc.errors(include_input=False), prefix=prefix) from exc
        except ValueError as exc:
            raise HarnessError("invalid_argument", details={"reason": str(exc)}) from exc

    def _format_run_status(self, rid: str, current: dict, offset: int) -> dict:
        summary = self.runtime.workflows._run_summary(current)
        logs = current.get("logs", [])
        latest = current.get("log_count", len(logs))
        first = latest - len(logs)
        start = max(first, min(offset, latest))
        end = min(latest, start + 30)
        return {
            "run_id": rid,
            "status": current["status"],
            "pause_reason": current.get("pause_reason") or "",
            "error": current.get("error") or "",
            "done_steps": summary.get("done_steps"),
            "final_round_id": summary.get("final_round_id"),
            "current_step_id": current["current_step_id"],
            "logs": [redact_secrets(line)[:400] for line in logs[start - first:end - first]],
            "next_log_offset": end,
        }

    def _watch_run(self, rid: str, offset: int, wait_until: str, timeout_ms: int, *, cancel=None) -> dict:
        engine = self.runtime.workflows
        current = engine.get_run(rid)
        if not current:
            raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
        initial_status = current["status"]
        initial_log_count = current.get("log_count", len(current.get("logs", [])))

        def is_matched(rec: dict) -> bool:
            st = rec["status"]
            if wait_until == "terminal":
                return st in {"done", "error", "canceled"}
            if wait_until == "paused_or_terminal":
                return st in {"paused", "done", "error", "canceled"}
            return st != initial_status or rec.get("log_count", len(rec.get("logs", []))) != initial_log_count

        deadline = time.monotonic() + timeout_ms / 1000.0
        matched = is_matched(current)
        while not matched and time.monotonic() < deadline:
            if (cancel is not None and cancel.is_set()) or (self.cancel is not None and self.cancel.is_set()):
                break
            sleep_s = min(0.25, max(0.0, deadline - time.monotonic()))
            if cancel is not None:
                cancel.wait(sleep_s)
            elif self.cancel is not None:
                self.cancel.wait(sleep_s)
            else:
                time.sleep(sleep_s)
            latest_rec = engine.get_run(rid)
            if not latest_rec:
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
            current = latest_rec
            matched = is_matched(current)
        with self.lock:
            self._rebase_managed_lifecycle(current)
        return {**self._format_run_status(rid, current, offset), "matched": matched, "timed_out": not matched}

    def _call(self, name: str, args: dict, cancel):
        watch_job = None
        watch_run = None
        with self.lock:
            if (cancel is not None and cancel.is_set()) or (self.cancel is not None and self.cancel.is_set()):
                raise HarnessError("turn_stopped")
            if self.writing_only:
                raise HarnessError("invalid_argument", message="请直接在本轮回复中写成稿。", details={"reason": "当前回合仅用于撰写候选稿"})
            if name not in TOOLS:
                raise ValueError("未知工具")
            if len(self.calls) >= 32:
                raise HarnessError("tool_limit_reached")
            self.calls.append(name)
            spec = TOOLS[name][1]
            if not isinstance(args, dict):
                raise invalid_argument("工具参数需要 JSON 对象", "args")
            unexpected = args.keys() - spec["properties"].keys()
            missing = set(spec["required"]) - args.keys()
            if unexpected or missing:
                hint = "创作参数请放在 spec 对象内" if name == "studio_generation" and unexpected else ""
                raise invalid_argument("有未识别或缺少的工具字段", *sorted(unexpected | missing), hint=hint)
            if name == "studio_jobs" and args.get("op") == "watch":
                watch_job = creative.JobAction.model_validate(args)
            elif name == "studio_run_status" and args.get("op") == "watch" and "wait_until" in args:
                rid = self._target_run(args)
                offset = _number(args.get("log_offset", 0), "日志偏移", integer=True, bounds=(0, 2**31 - 1))
                wait_until = args["wait_until"]
                if wait_until not in ("terminal", "paused_or_terminal", "changed"):
                    raise ValueError("wait_until 取值无效")
                timeout_ms = _number(args.get("timeout_ms", 15_000), "等待超时", integer=True, bounds=(0, 60_000))
                watch_run = (rid, offset, wait_until, timeout_ms)
            else:
                run = self._run()
                self._rebase_managed_lifecycle(run)
                if name not in ("studio_read_workflow", "studio_list_nodes", "studio_edit_workflow", "studio_request_run"):
                    return self._creative(name, args, run)
                if name == "studio_read_workflow":
                    self._require_workflow()
                    return self._context(run)
                if name == "studio_list_nodes":
                    if "step_type" in args:
                        kind = args["step_type"]
                        if not isinstance(kind, str) or kind not in STEP_TYPES:
                            raise ValueError("节点类型不存在")
                        return _public_step_type(STEP_TYPES[kind])
                    return [{"type": s["type"], "name": s["label"]} for s in STEP_CATALOG]
                self._require_workflow()
                if run and run["status"] == "running":
                    raise HarnessError("running_locked")
                if name == "studio_request_run":
                    sid = _text(args.get("step_id", ""), "步骤", 48, empty=True)
                    if sid and not self.run_id:
                        raise ValueError("指定步骤需要已保存的运行")
                    if "single_step" in args and (not sid or type(args["single_step"]) is not bool):
                        raise ValueError("single_step 需要指定步骤")
                    if "auto_confirm" in args and type(args["auto_confirm"]) is not bool:
                        raise ValueError("auto_confirm 需要布尔值")
                    request = {"step_id": sid, "single_step": args.get("single_step", False)}
                    if not self._valid_run_request(request):
                        raise ValueError("没有可运行的目标步骤")
                    if args.get("auto_confirm"):
                        policy = creative._agent_settings(self.runtime)
                        if policy.get("auto_confirm"):
                            engine = self.runtime.workflows
                            target_rid = self.run_id
                            revision_matches = True
                            if target_rid:
                                if self.editor != self.original:
                                    patch = {"topic": self.editor["topic"], "workflow": self.editor["workflow"]}
                                    if self.revision is not None:
                                        patch["if_revision"] = self.revision
                                    saved = engine.update_run_config(target_rid, patch)
                                    self.original = copy.deepcopy(self.editor)
                                    self.revision = editor_revision(saved)
                                else:
                                    revision_matches = self.revision is None or (
                                        run is not None and editor_revision(run) == self.revision
                                    )
                            else:
                                saved = engine.create_run({
                                    "workflow": without_run_assets(self.editor["workflow"]),
                                    "topic": self.editor["topic"],
                                })
                                target_rid = saved["id"]
                                self.run_id = target_rid
                                self.created_run_id = target_rid
                                self.editor = {"topic": saved["topic"], "workflow": copy.deepcopy(saved["workflow"])}
                                self.original = copy.deepcopy(self.editor)
                                self.revision = editor_revision(saved)
                            started = engine.start_run(target_rid, from_step_id=sid or None, single_step=request["single_step"])
                            started_rec = (
                                started if isinstance(started, dict) and "workflow" in started else engine.get_run(target_rid)
                            )
                            if revision_matches and isinstance(started_rec, dict) and "workflow" in started_rec:
                                self.revision = editor_revision(started_rec)
                                self._managed_lifecycle = (
                                    (target_rid, editor_value(started_rec)) if started_rec.get("status") == "running" else None
                                )
                            self.run_request = None
                            self.refresh_run = True
                            self.refresh_library = True
                            return {
                                "requested": True,
                                "started": True,
                                "auto_confirmed": True,
                                "state": "running",
                                "run_id": target_rid,
                            }
                        self.run_request = request
                        return {
                            "requested": True,
                            "state": "awaiting_editor",
                            "auto_confirmed": False,
                            "auto_confirm_denied": True,
                            "auto_confirm_reason": "disabled_in_assistant",
                        }
                    self.run_request = request
                    return {"requested": True, "state": "awaiting_editor"}
                ops = args.get("operations")
                if not isinstance(ops, list) or not 1 <= len(ops) <= EDIT_OPS_MAX:
                    raise ValueError(f"请提供 1–{EDIT_OPS_MAX} 个编辑操作")
                candidate = copy.deepcopy(self.editor)
                for op in ops:
                    _apply(candidate, op)
                wf = candidate["workflow"]
                if len(wf["steps"]) > STEPS_MAX or len(json.dumps(candidate, ensure_ascii=False, allow_nan=False)) > DRAFT_SIZE_MAX:
                    raise ValueError("草稿超过工作流大小限制")
                if wf["steps"]:
                    normalized = normalize_workflow_def({**wf, "id": ""}, validate_graph=False)
                    wf["steps"] = normalized["steps"]
                    touched_gpu_steps = {
                        op["step_id"].strip()
                        for op in ops
                        if op.get("op") in ("add_step", "update_step") and isinstance(op.get("step_id"), str)
                    }
                    self._align_held_gpus(wf["steps"], touched_ids=touched_gpu_steps)
                    # An old draft can be repaired in stages. Never introduce a broken wire
                    # or explicitly write one back, even if it was already present.
                    old_issues = WorkflowGraph(self.editor["workflow"]["steps"]).issues
                    explicit = {(op["step_id"].strip(), field) for op in ops if "config" in op for field in op["config"]}
                    for issue in WorkflowGraph(wf["steps"]).issues:
                        if issue not in old_issues or (issue["step_id"], issue["field"]) in explicit:
                            raise ValueError(issue["message"])
                elif self.run_id:
                    raise ValueError("已保存的运行需要至少一个步骤")
                self.editor = candidate
                invalidated = self.run_request is not None and self.final_run_request() is None
                return {"staged": len(ops), "step_ids": [s["id"] for s in wf["steps"]], "state": "awaiting_editor",
                        **({"run_request_invalidated": True} if invalidated else {})}
        if watch_job is not None:
            return creative.jobs(self, watch_job, cancel=cancel)
        return self._watch_run(*watch_run, cancel=cancel)

    def _target_run(self, args):
        rid = args.get("run_id", self.run_id)
        if not isinstance(rid, str) or not RUN_ID_RE.fullmatch(rid):
            raise ValueError("需要有效的运行记录")
        return rid

    def _target_step(self, args, *, required=False):
        step = args.get("step_id", self.selected)
        if not step and not required and "step_id" not in args:
            return None
        if not isinstance(step, str) or not STEP_ID_RE.fullmatch(step):
            raise ValueError("需要有效的步骤")
        return step

    def _require_workflow(self):
        if self.workspace != "workflow":
            raise invalid_argument(f"此工具需要 workflow 工作区，当前为 {self.workspace}", "workspace",
                                   hint="用 studio_read_context 读取当前创作台的完整 prompt 和 negative")

    def _creative(self, name, args, run):
        runtime, engine = self.runtime, self.runtime.workflows
        if name == "studio_read_context":
            refs = runtime.studio.refs_report()
            compute = {}
            if self.workspace == "workflow":
                compute["held_gpus"] = self._held_gpu_sessions()
            view = self._view(run)
            selected = next((step for step in view["workflow"]["steps"] if step["id"] == self.selected), None)
            return {**compute, "workspace": self.workspace, "run_id": self.run_id,
                    "draft_id": self.scope.removeprefix("wr_") if not self.run_id and RUN_ID_RE.fullmatch(self.scope) else None,
                    "selected_step": self.selected or None, "selected_shot": self.selected_shot,
                    "selected_node": {k: selected.get(k) for k in ("id", "name", "type")} if selected else None,
                    "revision": editor_revision(run or self.editor),
                    "agent_settings": creative._agent_settings(runtime),
                    "workflow": {"name": view["workflow"]["name"], "topic": view["topic"],
                                 "status": run["status"] if run else "draft",
                                 "pause_reason": (run or {}).get("pause_reason") or ""},
                    "composer": (creative.merge_spec(self.composer, (self.composer_patch or {}).get("changes"))
                                 if self.composer or self.composer_patch else None),
                    "references": {
                        "image_count": len(refs.get("items", ())), "first": bool(refs.get("first", {}).get("set")),
                        "last": bool(refs.get("last", {}).get("set")), "video": bool(refs.get("video")),
                    }}
        if name == "studio_get_catalog":
            section = args["section"]
            if not isinstance(section, str) or section not in CATALOG:
                raise ValueError("目录分区无效")
            return CATALOG[section]
        if name == "studio_list_templates":
            data = engine.list_workflows()
            return [{key: item[key] for key in ("id", "name", "description", "builtin") if key in item}
                    | {"step_count": len(item["steps"])} for item in [*data["builtin"], *data["custom"]]]
        if name == "studio_manage_template":
            op = args["op"]
            identifier = _text(args["template_id"], "模板", 80) if "template_id" in args else None
            if identifier and not re.fullmatch(r"wf_[A-Za-z0-9_-]{4,48}", identifier):
                raise ValueError("仅可修改自定义模板")
            if identifier and not engine.get_workflow(identifier):
                raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": identifier})
            if op == "delete" and identifier and "name" not in args:
                if not engine.delete_workflow(identifier)[0]:
                    raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": identifier})
                self.refresh_library = True
                return {"deleted": identifier}
            if op != "save":
                raise ValueError("模板操作无效")
            wf = {**self.editor["workflow"]}
            if "name" in args:
                wf["name"] = _text(args["name"], "模板名", 80)
            saved, _ = engine.save_workflow({**wf, "id": identifier or ""})
            self.refresh_library = True
            return {"template_id": saved["id"], "name": saved["name"], "step_count": len(saved["steps"])}
        if name == "studio_list_runs":
            limit = _number(args.get("limit", 20), "数量", integer=True, bounds=(1, 40))
            return [{key: item[key] for key in (
                "id", "workflow_name", "topic", "status", "pause_reason", "error",
                "current_step_id", "done_steps", "total_steps", "final_round_id", "updated_at",
            ) if key in item} for item in engine.list_runs()[:limit]]
        if name == "studio_create_draft":
            if "template_id" in args and "definition" in args:
                raise ValueError("请选择一个草稿来源")
            request_id = args.get("request_id", uuid.uuid4().hex)
            if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id):
                raise ValueError("草稿请求编号无效")
            if "template_id" in args:
                wid = _text(args["template_id"], "模板", 80)
                if not (definition := engine.get_workflow(wid)):
                    raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": wid})
                self._align_held_gpus(definition["steps"])
            elif "definition" in args:
                definition = _new_definition(args["definition"])
                self._align_held_gpus(definition["steps"])
            else:
                definition = self.editor["workflow"]
            if not definition.get("steps"):
                raise ValueError("草稿至少需要一个步骤")
            topic = _text(args.get("topic", self.editor["topic"] if set(args).isdisjoint({"template_id", "definition"})
                                   else definition.get("default_topic", "")), "主题", 2000, empty=True)
            saved = engine.create_run({"workflow": without_run_assets(definition), "topic": topic, "request_id": request_id})
            self.refresh_library = True
            self.created_run_id = saved["id"]
            return {
                "run_id": saved["id"],
                "created_run_id": saved["id"],
                "open_run_id": saved["id"],
                "name": saved["workflow"]["name"],
                "status": saved["status"],
            }
        if name == "studio_validate_workflow":
            self._require_workflow()
            return self._validate(self._view(run)["workflow"])
        if name == "studio_manage_run_assets":
            return self._assets(args)
        if name == "studio_read_shots":
            step = self._target_step(args) if "step_id" in args else None
            return {"shots": read_shots(runtime, self._target_run(args), step)}
        if name == "studio_rewrite_prompt":
            return self._rewrite(args)
        if name == "studio_apply_shot_edits":
            return self._apply_shots(args)
        if name == "studio_undo_change":
            undo_id = _text(args["undo_id"], "撤销", 48)
            if not re.fullmatch(r"un_[a-f0-9]{24}", undo_id):
                raise ValueError("撤销记录无效")
            return self._track_write(undo_change(runtime, undo_id, scope=self.scope))
        if name == "studio_run_status":
            op, rid = args["op"], self._target_run(args)
            if op not in ("watch", "cancel") or (op == "cancel" and "run_id" not in args):
                raise ValueError("停止需要指定运行")
            if op == "cancel" and ({"log_offset", "wait_until", "timeout_ms"} & args.keys()):
                raise ValueError("停止运行无需填写日志偏移或等待参数")
            offset = _number(args.get("log_offset", 0), "日志偏移", integer=True, bounds=(0, 2**31 - 1))
            if not (current := engine.get_run(rid)):
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
            if rid == self.run_id:
                self._rebase_managed_lifecycle(current)
            if op == "cancel":
                revision_matches = rid == self.run_id and (
                    self.revision is None or editor_revision(current) == self.revision
                )
                current = engine.cancel_run(rid)
                if revision_matches and isinstance(current, dict) and "workflow" in current:
                    self.revision = editor_revision(current)
                    self._managed_lifecycle = (
                        (rid, editor_value(current)) if current.get("status") == "running" else None
                    )
                self.refresh_run |= rid == self.run_id
                self.refresh_library = True
            return self._format_run_status(rid, current, offset)
        if name == "studio_find_assets":
            kind, starred = args.get("kind", ""), args.get("starred")
            if kind not in ("", "image", "video") or ("starred" in args and type(starred) is not bool):
                raise ValueError("作品筛选参数无效")
            limit = _number(args.get("limit", 8), "数量", integer=True, bounds=(1, 50))
            offset = _number(args.get("offset", 0), "偏移", integer=True, bounds=(0, 10000))
            query = _text(args.get("query", ""), "检索词", 200, empty=True)
            round_ids = args.get("round_ids")
            if round_ids is not None:
                if not isinstance(round_ids, list) or not 1 <= len(round_ids) <= 50 or not all(Store.valid_id(r) for r in round_ids):
                    raise ValueError("round_ids 需要 1–50 个有效作品编号")
            created_after = _parse_timestamp(args.get("created_after"), "created_after") if "created_after" in args else None
            created_before = _parse_timestamp(args.get("created_before"), "created_before") if "created_before" in args else None
            if created_after is not None and created_before is not None and created_after > created_before:
                raise ValueError("created_after 不能晚于 created_before")
            page = runtime.store.list(
                kind=kind, q=query, starred=starred, offset=offset, limit=limit,
                round_ids=round_ids, created_after=created_after, created_before=created_before,
            )
            rows = [{
                "id": item["id"],
                "kind": item["kind"],
                "starred": bool(item.get("starred")),
                **({"created_at": item["created_at"]} if item.get("created_at") is not None else {}),
                "prompt": str(item.get("prompt") or "")[:180],
                "prompt_truncated": len(str(item.get("prompt") or "")) > 180,
            } for item in page["rounds"]]
            return rows
        if name == "studio_edit_media":
            result = creative.edit_media(runtime, creative.MediaEdit.model_validate(args))
            self.refresh_library = True
            return result
        if name == "studio_prepare_mask":
            return creative.prepare_mask(self, args)
        if name == "studio_references":
            data = creative.ReferencesAction.model_validate(args)
            result = creative.references(runtime, data)
            for entry in [*result["items"], result["first"], result["last"], result.get("video")]:
                source = entry.get("source") if entry else None
                if isinstance(source, str) and source.startswith("round:"):
                    rid = source.removeprefix("round:")
                    if Store.valid_id(rid):
                        entry["round_id"] = rid
            self.refresh_library |= data.op != "read"
            return result
        if name == "studio_library_actions":
            result = creative.library_action(runtime.store, creative.LibraryAction.model_validate(args))
            self.refresh_library |= args["op"] != "list_trash"
            return result
        if name == "studio_presets":
            result = creative.presets(runtime, args)
            self.refresh_library |= args.get("op") in ("save", "delete")
            return result
        if name == "studio_generation":
            return creative.generation(self, args)
        if name == "studio_jobs":
            return creative.jobs(self, creative.JobAction.model_validate(args))
        rid = args["round_id"]
        if not Store.valid_id(rid):
            raise invalid_argument("作品编号无效", "round_id",
                                   hint="使用 studio_find_assets 返回的 id 或参考槽返回的 round_id，保留前导零")
        asset = runtime.store.get(rid)
        if not asset:
            reason = "round_trashed" if runtime.store.is_trashed(rid) else "round_not_found"
            raise HarnessError("not_found", details={"reason": reason, "round_id": rid})
        fields = ("id", "kind", "model", "engine", "width", "height", "duration_s", "media_duration_s", "workflow",
                  "video_task", "steps", "cfg", "seed", "num_frames", "offload_mode", "starred", "created_at", "media_operation")
        result = {key: value[:160] if isinstance(value, str) else value for key in fields if
                  (value := asset.get(key)) is not None and type(value) in (str, bool, int, float)
                  and (type(value) is not float or math.isfinite(value))}
        result["prompt"] = str(asset.get("prompt") or "")[:LIMITS["prompt_max"]]
        result["negative"] = str(asset.get("negative") or "")[:LIMITS["negative_max"]]
        result["download_path"] = download_path(runtime.dsh.bridge_token, rid)
        result["source_rounds"] = [value for value in (asset.get("source_rounds") or []) if Store.valid_id(value)][:16]
        for key in ("chain_from", "edit_source_id"):
            if Store.valid_id(asset.get(key)):
                result[key] = asset[key]
        return result

    def _validate(self, workflow):
        steps = workflow["steps"]
        variables = workflow.get("variables", {})
        graph = WorkflowGraph(steps)
        issues = [{k: v for k, v in issue.items() if k != "message"} for issue in graph.issues]
        disabled = {step["id"] for step in steps if not step["enabled"]}
        for step in steps:
            if not step["enabled"]:
                continue
            issues.extend({"code": "upstream_disabled", "step_id": step["id"], "source": source}
                          for source in sorted(graph.parents[step["id"]] & disabled))
            config = step["config"]
            referenced = {match.group(1).removeprefix("vars.") for field in TEMPLATE_FIELDS.get(step["type"], ())
                          for match in VAR_RE.finditer(str(config.get(field) or ""))
                          if "vars" not in graph.parents and match.group(1).startswith("vars.")}
            issues.extend({"code": "variable_missing", "step_id": step["id"], "variable": key}
                          for key in sorted(referenced - variables.keys()))
            for field, kind in (("round_ids", "image"), ("last_frame_round_id", "image"),
                                ("video_round_id", "video"), ("clip_round_ids", "video")):
                if (field == "video_round_id" and config.get("workflow") != "ref2va"
                        or field == "last_frame_round_id" and config.get("workflow") != "fl2va"):
                    continue
                values = config.get(field)
                if not values:
                    continue
                for rid in values if isinstance(values, list) else [values]:
                    media = self.runtime.store.media_path(rid) if Store.valid_id(rid) else None
                    if not media or media[0] != kind:
                        issues.append({"code": "media_invalid", "step_id": step["id"], "field": field, "round_id": rid})
            for filename in config.get("asset_files") or ():
                if not isinstance(filename, str) or not self.run_id or not self.runtime.workflows.asset_path(self.run_id, filename):
                    issues.append({"code": "media_invalid", "step_id": step["id"], "field": "asset_files"})
        if not any(step["enabled"] for step in steps):
            issues.append({"code": "no_enabled_steps"})
        affected = graph.descendants({issue["step_id"] for issue in issues if "step_id" in issue})
        return {"valid": not issues, "issues": issues,
                "affected_steps": [step["id"] for step in steps if step["id"] in affected]}

    def _assets(self, args):
        engine = self.runtime.workflows
        op, rid = args["op"], self._target_run(args)
        if op not in ("list", "bind_rounds", "remove"):
            raise ValueError("素材操作无效")
        ids = args.get("round_ids")
        filename = args.get("filename")
        if op == "list":
            if "round_ids" in args or "filename" in args:
                raise ValueError("读取素材无需填写作品或文件")
            current = engine.get_run(rid)
            if not current:
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
            step_id = self._target_step(args) if "step_id" in args else None
            states = current.get("step_states") or {}
            bindings = []
            matched_step = None
            for step in current["workflow"]["steps"]:
                if step_id and step["id"] != step_id:
                    continue
                matched_step = step
                if step["type"] == "asset_input":
                    bindings.append({
                        "step_id": step["id"],
                        "step_type": "asset_input",
                        "round_ids": step["config"].get("round_ids", [])[:32],
                        "asset_files": step["config"].get("asset_files", [])[:32],
                    })
                elif step["type"] == "image_gen":
                    out = (states.get(step["id"]) or {}).get("output") or {}
                    bindings.append({
                        "step_id": step["id"],
                        "step_type": "image_gen",
                        "round_ids": list(out.get("round_ids") or [])[:32],
                        "asset_files": [],
                    })
            if step_id and not bindings:
                if matched_step is not None:
                    raise HarnessError("not_found", details={
                        "reason": "wrong_step_type",
                        "step_id": step_id,
                        "step_type": matched_step["type"],
                        "expected_types": ["asset_input", "image_gen"],
                    })
                raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
            return {"assets": current["assets"][:32], "bindings": bindings}
        if "filename" in args:
            if op != "remove" or "round_ids" in args or "step_id" in args:
                raise ValueError("移除运行文件需单独指定文件")
            filename = _text(filename, "素材文件", 120)
            def change(cfg):
                return {**cfg, "asset_files": [f for f in cfg.get("asset_files", []) if f != filename]}
            with engine.shot_run(rid, write=True) as record:
                if not engine.asset_path(rid, filename):
                    raise HarnessError("not_found", details={"reason": "asset_file_not_found", "filename": filename})
                assets = engine.delete_asset(rid, filename)
                self._asset_snapshot(record, engine.get_run(rid), change)
            return {"assets": assets[:32]}
        if not isinstance(ids, list) or not 1 <= len(ids) <= 32 or not all(Store.valid_id(value) for value in ids):
            raise ValueError("需要有效的作品编号")
        sid = self._target_step(args, required=True)
        if op == "bind_rounds":
            for identifier in ids:
                media = self.runtime.store.media_path(identifier)
                if not media or media[0] != "image":
                    reason = "round_trashed" if self.runtime.store.is_trashed(identifier) else "media_invalid"
                    raise HarnessError("media_invalid", details={"reason": reason, "round_id": identifier})

        def merge_ids(prior: list[str]) -> list[str]:
            values = list(dict.fromkeys([*prior, *ids])) if op == "bind_rounds" else [v for v in prior if v not in ids]
            if len(values) > 32:
                raise ValueError("绑定作品数量超出上限")
            return values

        def change(cfg):
            return {**cfg, "round_ids": merge_ids(list(cfg.get("round_ids") or []))}

        staged = None
        if rid == self.run_id:
            staged = next((item for item in self.editor["workflow"]["steps"] if item["id"] == sid), None)
            if not staged:
                raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
            if staged["type"] not in ("asset_input", "image_gen"):
                raise HarnessError("not_found", details={
                    "reason": "wrong_step_type",
                    "step_id": sid,
                    "step_type": staged["type"],
                    "expected_types": ["asset_input", "image_gen"],
                })
            if staged["type"] == "asset_input":
                change(staged["config"])
        with engine.shot_run(rid, write=True) as record:
            step = next((item for item in record["workflow"]["steps"] if item["id"] == sid), None)
            if not step:
                # Same-turn staged step that hasn't been flushed to disk yet.
                if staged is not None and rid == self.run_id:
                    if staged["type"] == "asset_input":
                        staged["config"] = change(staged["config"])
                        return {"step_id": sid, "step_type": "asset_input", "round_ids": staged["config"]["round_ids"], "staged": True}
                    patch = {"topic": self.editor["topic"], "workflow": self.editor["workflow"]}
                    if self.revision is not None:
                        patch["if_revision"] = self.revision
                    flushed = engine.update_run_config(rid, patch)
                    self.original = copy.deepcopy(self.editor)
                    self.revision = editor_revision(flushed)
                    record = flushed
                    step = next((item for item in record["workflow"]["steps"] if item["id"] == sid), None)
            if not step:
                raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
            if step["type"] not in ("asset_input", "image_gen"):
                raise HarnessError("not_found", details={
                    "reason": "wrong_step_type",
                    "step_id": sid,
                    "step_type": step["type"],
                    "expected_types": ["asset_input", "image_gen"],
                })
            if step["type"] == "asset_input":
                new_ids = merge_ids(list(step["config"].get("round_ids") or []))
                saved = engine.bind_step_rounds(rid, sid, new_ids)
                self._asset_snapshot(record, saved, change, sid)
                return {"step_id": sid, "step_type": "asset_input", "round_ids": new_ids}
            out = (record.get("step_states") or {}).get(sid, {}).get("output") or {}
            prior_ids = list(out.get("round_ids") or [])
            new_ids = merge_ids(prior_ids)
            engine.bind_step_rounds(rid, sid, new_ids)
            self.refresh_run = True
            return {"step_id": sid, "step_type": "image_gen", "round_ids": new_ids}

    def _asset_snapshot(self, before, saved, change, step_id=None):
        if before["id"] != self.run_id:
            return
        # Only rebase a staged graph over the asset edit made by this turn.
        if self.revision is None or editor_revision(before) == self.revision:
            self.revision = editor_revision(saved)
        for snapshot in (self.original, self.editor):
            for step in snapshot["workflow"]["steps"]:
                if step["type"] == "asset_input" and (not step_id or step_id == step["id"]):
                    step["config"] = change(step["config"])
        self.refresh_run = True

    def _rewrite(self, args):
        if "plan_id" in args or "texts" in args:
            extra = args.keys() - {"plan_id", "texts", "target"}
            if extra:
                raise invalid_argument("计划已包含创作要求，提交候选稿时请省略这些字段", *sorted(extra))
            if not isinstance(args.get("plan_id"), str) or "texts" not in args:
                raise invalid_argument("提交候选稿需要 plan_id 和 texts", "plan_id", "texts")
            plan = self.runtime.harness_store.get_proposal(args["plan_id"])
            if not plan or plan["scope_key"] != self.scope or plan["status"] != "writing":
                raise HarnessError("not_found", details={"reason": "proposal_not_found", "plan_id": args["plan_id"]})
            if args.get("target", plan["kind"]) != plan["kind"]:
                raise invalid_argument("目标与原改写计划不符", "target", hint="沿用本次 plan_id 和 texts，省略 target")
            result = finish_rewrite(self.runtime, plan, args["texts"], self.model or plan["model"])
            self.proposal_ids.append(result["proposal_id"])
            return result
        target = args.get("target", "shots" if self.workspace == "workflow" else "composer")
        data = {key: value for key, value in args.items() if key not in ("target", "run_id", "step_id")}
        if target == "composer":
            if self.workspace not in ("image", "video") or self.composer is None or {"run_id", "step_id"} & args.keys():
                raise invalid_argument("改写创作台提示词需要图片或视频草稿，并省略工作流编号", "target", hint="用 studio_read_context 查看当前草稿")
            staged = self.composer_patch["changes"] if self.composer_patch and self.composer_patch.get("workspace") == self.workspace else {}
            merged = creative.merge_spec(self.composer, staged, {"mode": self.workspace})
            if "mask_id" in staged and staged["mask_id"] is None:
                merged.pop("mask_id", None)
            kwargs = {"composer": merged}
        elif target == "shots":
            kwargs = {"run_id": self._target_run(args), "step_id": self._target_step(args, required=True)}
            if self.selected_shot and "shot_ids" not in data and kwargs["step_id"] == self.selected and kwargs["run_id"] == self.run_id:
                data["shot_ids"] = [self.selected_shot]
        else:
            raise invalid_argument("改写目标应为 shots 或 composer", "target")
        plan, jobs = prepare_rewrite(self.runtime, RewriteInput.model_validate(data), scope=self.scope, cancel=self.cancel, **kwargs)
        materials = rewrite_materials(jobs)
        plan.update(status="writing", after=[], writeset=[], model=self.model)
        self.runtime.harness_store.save_proposal(plan)
        return {"plan_id": plan["proposal_id"], **materials, "required_text_count": len(jobs),
                "next": f"按 tasks 顺序每项写一段完整候选稿，以本 plan_id 和恰好 {len(jobs)} 项的 texts 提交。"}

    def _apply_shots(self, args):
        atomicity = args.get("atomicity", "all")
        if "proposal_id" in args:
            proposal_id = args["proposal_id"]
            if (not isinstance(proposal_id, str) or not re.fullmatch(r"pr_[a-f0-9]{24}", proposal_id)
                    or {"edits", "run_id", "step_id"} & args.keys()):
                raise invalid_argument("采用提案需要有效的 proposal_id，并省略手动编辑字段", "proposal_id")
            kwargs = {"proposal_id": proposal_id}
        else:
            values = args.get("edits")
            if not isinstance(values, list) or not 1 <= len(values) <= 32:
                raise invalid_argument("需要 1–32 条镜头修改", "edits")
            kwargs = {"run_id": self._target_run(args), "step_id": self._target_step(args, required=True),
                      "patches": [ShotEdit.model_validate(value).model_dump() for value in values]}
        return self._track_write(apply_shot_edits(self.runtime, scope=self.scope, atomicity=atomicity, **kwargs))

    def _track_write(self, result):
        if result["run_updated"]["changes"]:
            self.run_updates.append(result["run_updated"])
            self.refresh_run |= result["run_updated"]["run_id"] == self.run_id
        if result["proposal"]:
            self.proposal_ids.append(result["proposal"]["proposal_id"])
        return {key: result[key] for key in ("applied", "conflicts", "undo_id")}
