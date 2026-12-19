"""JSON schemas, catalog definitions, and parameter bounds for workflow agent tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..colab.memory_planner import PRECISIONS
from ..generation.catalog import (
    COMFY_CLIP_TYPES, COMFY_SAMPLERS, COMFY_SCHEDULERS, COMFY_TEMPLATES, DEFAULTS, GPUS,
    IMAGE_MODELS, IMAGE_SIZES, LIMITS, VIDEO_ALIGNED_FRAMES, VIDEO_FPS, VIDEO_FRAME_ALIGN_OFFSET,
    VIDEO_FRAME_ALIGN_STEP, VIDEO_FRAME_PRESETS, VIDEO_H3_PRECISIONS, VIDEO_MODELS,
    VIDEO_OFFLOAD_MODES, VIDEO_WORKFLOWS,
)
from ..generation.video_reference import VIDEO_TASKS
from .definitions import STEP_CATALOG, STEP_ID_RE, STEPS_MAX
from .graph import INFRA_CONFIG_FIELDS
from .video import TRANSITIONS


def obj(properties=None, required=()):
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


TEXT = {"type": "string"}
BOOL = {"type": "boolean"}
ROUND_ID = {"type": "string", "pattern": r"^[0-9]{3,7}$"}
SHOT_ID = {"type": "string", "pattern": r"^sh_[a-f0-9]{12}$"}
JOB_ID = {"type": "string", "pattern": r"^j[a-f0-9]{8,40}$"}
OPERATION_ID = {"type": "string", "pattern": r"^op_[a-f0-9]{24}$"}
REFERENCE_ID = {"type": "string", "pattern": r"^(?:legacy|r[A-Za-z0-9_-]{4,32}|v[a-f0-9]{32})$"}


def enum(*options):
    return {"type": "string", "enum": list(options)}


def array(schema, limit, *, minimum=0):
    return {"type": "array", "items": schema, "minItems": minimum, "maxItems": limit}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


STEP_TYPES = {item["type"]: item for item in STEP_CATALOG}
DRAFT_SIZE_MAX = 300_000
EDIT_OPS_MAX = 64


_ORDERED_CONFIG_OPTIONS = {
    "engine": ["diffusers", "comfyui"],
    "h3_precision": [item["id"] for item in VIDEO_H3_PRECISIONS],
    "workflow": [item["id"] for item in VIDEO_WORKFLOWS],
    "video_task": list(VIDEO_TASKS),
    "offload_mode": [item["id"] for item in VIDEO_OFFLOAD_MODES],
    "transition": ["cut", "fade", "none"],
}
_STEP_CONFIG_NOTES = {
    "h3_precision": "bf16=默认原精度（界面「允许量化」关）；auto_int8=显存紧张时按需 INT8（界面「允许量化」开，推荐）；int8_encoder/int8_denoiser/int8_both=手动量化（退出自动规划开关）。",
    "num_frames": "固定 24 fps，须对齐 MiniMax-H3 的 17*n + 5（124–345 帧）；常用预设：124(5.2s)、175(7.3s)、243(10.1s)、345(14.4s)。",
    "max_scenes": "批量生图镜头数上限（1–8，默认 8）；连接 llm_script 且未指定 scene_index 时应 >= 上游 scene_count，避免静默截断后续镜头。",
}


def _public_step_type(item: dict) -> dict:
    default_config = {k: v for k, v in item["default_config"].items() if k not in INFRA_CONFIG_FIELDS}
    options = {k: list(_ORDERED_CONFIG_OPTIONS[k]) for k in default_config if k in _ORDERED_CONFIG_OPTIONS}
    notes = {k: _STEP_CONFIG_NOTES[k] for k in default_config if k in _STEP_CONFIG_NOTES}
    return {
        **item,
        "name": item["label"],
        "default_config": default_config,
        **({"config_options": options} if options else {}),
        **({"config_notes": notes} if notes else {}),
    }


POSITION_SCHEMA = obj({"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"])
LORA_SCHEMA = obj(
    {
        "revision": {"type": "string", "maxLength": 80},
        "repo_id": {"type": "string", "pattern": r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", "maxLength": 160},
        "weight_name": {"type": "string", "maxLength": 360},
        "scale": {"type": "number", "minimum": 0, "maximum": LIMITS["lora_scale_max"]},
    },
    ["repo_id", "weight_name"],
)
COMFY_SPEC_SCHEMA = obj(
    {
        "template": {"type": "string", "maxLength": 80},
        "diffusion": {"type": "string", "maxLength": 500},
        "text_encoder": {"type": "string", "maxLength": 500},
        "vae": {"type": "string", "maxLength": 500},
        "sampler": {"type": "string", "maxLength": 80},
        "scheduler": {"type": "string", "maxLength": 80},
        "clip_type": {"type": "string", "maxLength": 80},
        "denoise": {"type": "number", "minimum": 0.05, "maximum": 1.0},
    }
)
MASK_ID = {"type": "string", "pattern": r"^mk_[a-f0-9]{24}$"}
VIDEO_REF_ID = {"type": "string", "pattern": r"^v[0-9a-f]{32}$"}
REPO_ID_OPT = {"type": "string", "pattern": r"^(?:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+)?$", "maxLength": 160}
STEP_ID_OR_EMPTY = {"type": "string", "pattern": f"^(?:{STEP_ID_RE.pattern})?$"}

STEP_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "仅放该节点 config 里的字段（name/enabled/pause_after/position 放操作顶层）。输入端口填上游节点 ID（多输入端口传有序列表），空串或空列表断开连线。",
    "additionalProperties": False,
    "properties": {
        "role": TEXT,
        "asset_files": array(TEXT, 64),
        "round_ids": array(ROUND_ID, 64),
        "note": TEXT,
        "scene_count": integer(1, 8),
        "output_format": enum("storyboard", "text"),
        "instruction": TEXT,
        "url": TEXT,
        "search_query": TEXT,
        "scenes_from": STEP_ID_OR_EMPTY,
        "max_images": integer(1, LIMITS["refs_max"]),
        "ref_sources": array({"type": "string", "pattern": f"^{STEP_ID_RE.pattern}$"}, 32),
        "extra_ref_sources": array({"type": "string", "pattern": f"^{STEP_ID_RE.pattern}$"}, 32),
        "keyframe_from": STEP_ID_OR_EMPTY,
        "prompts_from": STEP_ID_OR_EMPTY,
        "video_from": STEP_ID_OR_EMPTY,
        "clips_from": array({"type": "string", "pattern": f"^{STEP_ID_RE.pattern}$"}, 32),
        "clip_round_ids": array(ROUND_ID, 32),
        "scene_index": {"type": ["integer", "null"], "minimum": 1, "maximum": 8},
        "prompt_template": TEXT,
        "prompt_prefix": TEXT,
        "engine": enum("diffusers", "comfyui"),
        "model": TEXT,
        "comfy": COMFY_SPEC_SCHEMA,
        "custom_transformer_repo": REPO_ID_OPT,
        "custom_transformer_file": {"type": "string", "maxLength": 200},
        "runtime_endpoint": TEXT,
        "negative": {"type": "string", "maxLength": LIMITS["negative_max"]},
        "seed": integer(-1, 2**31 - 1),
        "width": integer(LIMITS["size_min"], LIMITS["size_max"]),
        "height": integer(LIMITS["size_min"], LIMITS["size_max"]),
        "steps": integer(LIMITS["steps_min"], LIMITS["steps_max"]),
        "cfg": {"type": "number", "minimum": LIMITS["cfg_min"], "maximum": LIMITS["cfg_max"]},
        "max_scenes": integer(1, 8),
        "loras": array(LORA_SCHEMA, LIMITS["loras_max"]),
        "workflow": enum(*_ORDERED_CONFIG_OPTIONS["workflow"]),
        "video_round_id": {"type": "string", "pattern": r"^(?:[0-9]{3,7})?$"},
        "video_task": enum(*VIDEO_TASKS),
        "auto_chain": {
            "oneOf": [
                BOOL,
                obj({"enabled": BOOL, "from": enum("previous_segment")}),
            ]
        },
        "last_frame_round_id": {"type": "string", "pattern": r"^(?:[0-9]{3,7})?$"},
        "num_frames": integer(LIMITS["frames_min"], LIMITS["frames_max"]),
        "h3_precision": enum(*_ORDERED_CONFIG_OPTIONS["h3_precision"]),
        "offload_mode": enum(*_ORDERED_CONFIG_OPTIONS["offload_mode"]),
        "auto_offload": BOOL,
        "transition": enum(*_ORDERED_CONFIG_OPTIONS["transition"]),
        "fade_s": {"type": "number", "minimum": 0.1, "maximum": 1.5},
        "target_width": integer(256, 4096),
        "target_height": integer(256, 4096),
        "fps": integer(12, 60),
    },
}

WORKFLOW_STEP_DEF_SCHEMA = obj(
    {
        "id": {"type": "string", "pattern": f"^{STEP_ID_RE.pattern}$"},
        "type": enum(*STEP_TYPES),
        "name": TEXT,
        "config": STEP_CONFIG_SCHEMA,
        "enabled": BOOL,
        "pause_after": BOOL,
        "position": POSITION_SCHEMA,
    },
    ["id", "type"],
)

WORKFLOW_DEF_SCHEMA: dict[str, Any] = {
    **obj(
        {
            "name": TEXT,
            "description": TEXT,
            "default_topic": TEXT,
            "variables": {
                "type": "object",
                "additionalProperties": {"type": ["string", "number", "boolean"]},
            },
            "steps": array(WORKFLOW_STEP_DEF_SCHEMA, STEPS_MAX, minimum=1),
        },
        ["steps"],
    ),
    "description": "完整工作流定义对象（与 template_id 二选一）：{name?, description?, default_topic?, variables?, steps: [{id, type, name?, config?, enabled?, pause_after?, position?}]}。",
}

_GENERATION_SPEC_PROPERTIES: dict[str, Any] = {
    "prompt": {"type": "string", "maxLength": LIMITS["prompt_max"]},
    "idea": {"type": "string", "maxLength": 600},
    "negative": {"type": "string", "maxLength": LIMITS["negative_max"]},
    "mode": enum("image", "video"),
    "engine": enum("diffusers", "comfyui"),
    "model": {"type": "string", "maxLength": 160},
    "comfy": COMFY_SPEC_SCHEMA,
    "loras": array(LORA_SCHEMA, LIMITS["loras_max"]),
    "custom_transformer_repo": REPO_ID_OPT,
    "custom_transformer_file": {"type": "string", "maxLength": 200},
    "workflow": enum(*_ORDERED_CONFIG_OPTIONS["workflow"]),
    "video_task": enum(*VIDEO_TASKS, "images"),
    "num_frames": integer(1, 400),
    "offload_mode": enum(*_ORDERED_CONFIG_OPTIONS["offload_mode"]),
    "h3_precision": enum(*_ORDERED_CONFIG_OPTIONS["h3_precision"]),
    "width": integer(1, 4096),
    "height": integer(1, 4096),
    "steps": integer(1, 200),
    "cfg": {"type": "number", "minimum": 0, "maximum": 100},
    "seed": integer(-1, 2**31 - 1),
    "count": integer(1, LIMITS["count_max"]),
    "chain": BOOL,
    "has_image": BOOL,
    "has_last_image": BOOL,
    "reference_round_ids": array(ROUND_ID, LIMITS["refs_max"], minimum=1),
    "last_frame_round_id": ROUND_ID,
    "video_round_id": ROUND_ID,
    "video_reference_id": VIDEO_REF_ID,
    "mask_id": {"type": ["string", "null"], "pattern": r"^mk_[a-f0-9]{24}$"},
}

GENERATION_SPEC_SCHEMA: dict[str, Any] = {
    **obj(_GENERATION_SPEC_PROPERTIES),
    "description": "创作参数：prompt、idea、negative、mode、model（图片和视频均支持；生图设 model 或 custom_transformer_* 自动切至 diffusers）、engine（diffusers/comfyui，不可与另一引擎专属字段混传）、comfy（生图设 comfy 自动切至 comfyui）、loras、custom_transformer_repo、custom_transformer_file、width、height、steps、cfg、seed、count、workflow、video_task（edit/continue/motion/images）、num_frames（24fps 且对齐 17*n+5：124/175/243/345）、offload_mode、h3_precision（bf16/auto_int8/int8_encoder/int8_denoiser/int8_both，auto_int8 对应界面「允许量化」开启）、reference_round_ids、last_frame_round_id、video_round_id、video_reference_id、mask_id、has_image、has_last_image、chain。",
}

PRESET_SPEC_SCHEMA: dict[str, Any] = {
    **obj(
        {
            **_GENERATION_SPEC_PROPERTIES,
            "id": {"type": "string", "pattern": r"^(?:sp|cp)_[A-Za-z0-9_-]{4,40}$"},
            "name": {"type": "string", "minLength": 1, "maxLength": 60},
            "template": {"type": "string", "maxLength": 80},
            "clip_type": {"type": "string", "maxLength": 80},
            "diffusion": {"type": "string", "maxLength": 500},
            "text_encoder": {"type": "string", "maxLength": 500},
            "vae": {"type": "string", "maxLength": 500},
            "sampler": {"type": "string", "maxLength": 80},
            "scheduler": {"type": "string", "maxLength": 80},
            "denoise": {"type": "number", "minimum": 0.05, "maximum": 1.0},
        },
        ["name"],
    ),
    "description": "名称和创作参数（name、mode、model、comfy、width、height、steps、cfg 等；ComfyUI 预设传 template、diffusion、text_encoder、vae、sampler、scheduler、steps、cfg、width、height）。",
}

OPERATIONS = {
    "set_topic": {"op", "text"},
    "set_description": {"op", "text", "description"},
    "rename_workflow": {"op", "name", "description"},
    "add_step": {"op", "step_id", "step_type", "after", "name", "config", "enabled", "pause_after", "position"},
    "update_step": {"op", "step_id", "name", "config", "enabled", "pause_after", "position"},
    "move_step": {"op", "step_id", "after"},
    "remove_step": {"op", "step_id"},
    "set_variable": {"op", "name", "value"},
    "remove_variable": {"op", "name"},
}

OP_SCHEMA = obj(
    {
        "op": {"type": "string", "enum": list(OPERATIONS)},
        "step_id": {
            "type": "string",
            "pattern": f"^{STEP_ID_RE.pattern}$",
            "description": "节点操作必填。新增时取未占用的 ID，修改时用当前工作流中的 ID。",
        },
        "step_type": {
            "type": "string",
            "enum": list(STEP_TYPES),
            "description": "add_step 必填，可一次调用 studio_list_nodes({}) 获取全部节点类型与参数。",
        },
        "after": {
            "type": "string",
            "description": "Display position only. Empty means first, omit on add to append. Wire inputs through config.",
        },
        "name": {**TEXT, "description": "工作流名（rename_workflow）、节点显示名（add_step/update_step）或变量名（set_variable/remove_variable），放在操作顶层，不要放在 config 里。"},
        "text": {**TEXT, "description": "工作流主题（set_topic）或工作流简介（set_description）；rename_workflow 请改用 name。"},
        "description": {**TEXT, "description": "工作流副标题/流程简介（最多 400 字，传空串清空），可用于 set_description 或 rename_workflow。"},
        "enabled": {**BOOL, "description": "步骤启用开关（放在操作顶层，不要放在 config 里）。"},
        "pause_after": {**BOOL, "description": "执行完后暂停开关（放在操作顶层，不要放在 config 里）。"},
        "config": STEP_CONFIG_SCHEMA,
        "position": POSITION_SCHEMA,
        "value": {"description": "Workflow variable value (text, number or boolean)."},
    },
    ["op"],
)

TOOLS = {
    "studio_read_context": (
        "读取当前工作区、工作目标（target）、已持有 GPU（held_gpus）、工作流概要（含步骤列表与变量名）、创作台草稿、选择与参考槽。",
        obj(),
    ),
    "studio_get_catalog": (
        "查询创作参数、上下界、H3 精度/帧数规则与节点目录。可传 section（含 all）或 sections 列表一次获取多个分区，省略参数默认返回全部分区。",
        obj({
            "section": enum("image", "video", "comfy", "limits", "nodes", "all"),
            "sections": array(enum("image", "video", "comfy", "limits", "nodes"), 5, minimum=1),
        }),
    ),
    "studio_list_templates": ("列出内置与自定义工作流模板（含步骤拓扑摘要）。", obj()),
    "studio_manage_template": (
        "保存当前工作流为自定义模板（可选覆盖 name 与 description），或删除自定义模板。",
        obj({"op": enum("save", "delete"), "template_id": TEXT, "name": TEXT, "description": TEXT}, ["op"]),
    ),
    "studio_list_runs": ("查看工作流运行记录和草稿。", obj({"limit": integer(1, 40)})),
    "studio_create_draft": (
        "从模板、工作流定义或当前草稿创建持久运行记录（未保存草稿页调用时自动承接当前会话并切换活动草稿）。仅修改当前工作流时优先用 studio_edit_workflow。",
        obj({
            "template_id": {**TEXT, "description": "模板 ID（与 definition 二选一），见 studio_list_templates。"},
            "definition": WORKFLOW_DEF_SCHEMA,
            "topic": {**TEXT, "description": "本次运行的创作主题（最多 2000 字）。"},
            "request_id": {**TEXT, "description": "可选 32 位十六进制幂等键；未保存草稿省略时自动复用当前 draft_id。"},
        }),
    ),
    "studio_read_workflow": (
        "读取当前工作流（或指定 run_id 已保存运行）的主题、变量、步骤、选择和运行状态；传 run_id 时可跨工作区只读查看。",
        obj({"run_id": TEXT}),
    ),
    "studio_list_nodes": (
        "列出可编排节点的默认配置、输入端口与合法选项。空参数 {} 一次返回全部节点完整定义；可传 step_type 或 step_types 筛选，传 detail='summary' 仅看摘要。",
        obj({
            "step_type": enum(*STEP_TYPES),
            "step_types": array(enum(*STEP_TYPES), len(STEP_TYPES), minimum=1),
            "detail": enum("full", "summary"),
        }),
    ),
    "studio_edit_workflow": (
        "用 operations 编辑草稿（最多 64 项；已保存运行立即落盘）。支持 set_description/rename_workflow 同步副标题；remove_step 自动清理下游引用；name/enabled/pause_after/position 放在 operation 顶层，节点参数放在 config。",
        obj({"operations": array(OP_SCHEMA, EDIT_OPS_MAX, minimum=1)}, ["operations"]),
    ),
    "studio_validate_workflow": (
        "检查当前草稿（或指定 run_id 已保存运行）的连线、素材、变量引用与 MiniMax-H3 帧数对齐（17*n+5）；传 run_id 时可跨工作区只读预检。",
        obj({"run_id": TEXT}),
    ),
    "studio_manage_run_assets": (
        "查看和绑定运行素材。先 list 读取镜头身份和 output_version，再用 adopt 选定一件同类作品或 clear_adoption 取消采用。仅在用户明确要求保留旧分镜时用 accept_review 和 list 返回的 review_version。",
        obj(
            {
                "op": enum("list", "bind_rounds", "remove", "adopt", "clear_adoption", "accept_review"),
                "shot_id": SHOT_ID,
                "round_id": ROUND_ID,
                "if_review_version": {"type": "string", "pattern": r"^[a-f0-9]{32}$"},
                "if_output_version": {"type": "string", "pattern": r"^[a-f0-9]{32}$"},
                "run_id": TEXT,
                "step_id": TEXT,
                "round_ids": array(TEXT, 32, minimum=1),
                "filename": TEXT,
            },
            ["op"],
        ),
    ),
    "studio_read_shots": (
        "读取分镜或视频提示词步骤的镜头、字段版本、关联画面和片段。",
        obj({"run_id": TEXT, "step_id": TEXT}),
    ),
    "studio_rewrite_prompt": (
        "先传 instruction 读取当前素材和写作要求。在本轮写好各稿，再传 plan_id 和 texts 生成候选卡。",
        obj(
            {
                "target": enum("shots", "composer"),
                "run_id": TEXT,
                "step_id": TEXT,
                "shot_ids": array(SHOT_ID, 8),
                "field": enum("keyframe_prompt", "video_prompt", "prompt"),
                "instruction": {"type": "string", "minLength": 1, "maxLength": 3000},
                "reference_round_ids": array(ROUND_ID, LIMITS["refs_max"]),
                "plan_id": TEXT,
                "texts": array(TEXT, 8, minimum=1),
            }
        ),
    ),
    "studio_apply_shot_edits": (
        "用户明确要求写回时，按提案或镜头字段版本采用修改。",
        obj(
            {
                "proposal_id": TEXT,
                "run_id": TEXT,
                "step_id": TEXT,
                "atomicity": enum("all", "per_shot"),
                "edits": array(
                    obj(
                        {
                            "shot_id": SHOT_ID,
                            "field": enum("keyframe_prompt", "video_prompt", "prompt", "audio_notes", "search_query"),
                            "generation": {"type": "integer", "minimum": 1},
                            "expected_version": {"type": "integer", "minimum": 1},
                            "value": {"type": "string", "maxLength": LIMITS["prompt_max"]},
                        },
                        ["shot_id", "field", "generation", "expected_version", "value"],
                    ),
                    32,
                    minimum=1,
                ),
            }
        ),
    ),
    "studio_undo_change": ("撤销指定的镜头改动。", obj({"undo_id": TEXT}, ["undo_id"])),
    "studio_request_run": (
        "用户要求执行时向编辑器提交运行操作。已有运行可指定 step_id；single_step 为 true 时仅运行该步。若用户在助手界面开启了自动确认，可传 auto_confirm=true 直接启动。",
        obj({"step_id": TEXT, "single_step": BOOL, "auto_confirm": BOOL}),
    ),
    "studio_run_status": (
        "查看进度和日志，或停止一个明确指定的工作流运行。watch 支持可选 wait_until 和 timeout_ms 阻塞等待状态变化。",
        obj(
            {
                "op": enum("watch", "cancel"),
                "run_id": TEXT,
                "log_offset": integer(0, 2**31 - 1),
                "wait_until": enum("terminal", "paused_or_terminal", "changed"),
                "timeout_ms": integer(0, 60_000),
            },
            ["op"],
        ),
    ),
    "studio_find_assets": (
        "按关键词（空格分隔多关键词按 AND 匹配提示词、想法、模型或作品编号）、精确作品编号列表、时间范围、媒体类型或收藏筛选作品库。",
        obj(
            {
                "query": {**TEXT, "description": "空格分隔多关键词（忽略大小写，全部命中），可匹配 prompt、idea、model 或作品编号（如 #001）"},
                "kind": enum("image", "video"),
                "starred": BOOL,
                "round_ids": array(TEXT, 50, minimum=1),
                "created_after": {"type": "integer", "minimum": 0, "description": "Unix 时间戳（秒），筛选不早于此时刻的作品"},
                "created_before": {"type": "integer", "minimum": 0, "description": "Unix 时间戳（秒），筛选不晚于此时刻的作品"},
                "offset": integer(0, 10000),
                "limit": integer(1, 50),
            }
        ),
    ),
    "studio_inspect_asset": ("读取单件作品的尺寸、时长、来源和生成参数。", obj({"round_id": TEXT}, ["round_id"])),
    "studio_edit_media": (
        "裁剪图片、从视频取帧或保存一段视频。图片裁框用原图像素，视频用秒。",
        obj(
            {
                "op": enum("crop", "extract_frame", "clip_video"),
                "round_id": ROUND_ID,
                "x": integer(0, 20000),
                "y": integer(0, 20000),
                "width": integer(1, 20000),
                "height": integer(1, 20000),
                "position": enum("first", "time", "last"),
                "time_s": {"type": "number", "minimum": 0},
                "start_s": {"type": "number", "minimum": 0},
                "end_s": {"type": "number", "exclusiveMinimum": 0},
                "mute": BOOL,
            },
            ["op", "round_id"],
        ),
    ),
    "studio_prepare_mask": (
        "为图片保存归一化笔迹，或打开画笔选区。",
        obj(
            {
                "source_id": TEXT,
                "strokes": array(
                    obj(
                        {
                            "size": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                            "points": array(array({"type": "number", "minimum": 0, "maximum": 1}, 2, minimum=2), 12000, minimum=1),
                        },
                        ["size", "points"],
                    ),
                    256,
                    minimum=1,
                ),
            },
            ["source_id"],
        ),
    ),
    "studio_references": (
        "读取或调整首帧、尾帧、视频和有序参考图。append 在末尾添加，reference_id 可原位替换；在图片或视频创作台修改首槽参考图时自动同步启用/关闭「用参考图改图」（composer.has_image）。",
        obj(
            {
                "op": enum("read", "use_round", "remove", "clear"),
                "slot": enum("first", "last", "video"),
                "round_id": ROUND_ID,
                "reference_id": REFERENCE_ID,
                "append": BOOL,
            },
            ["op"],
        ),
    ),
    "studio_library_actions": (
        "收藏、移入回收站、查看回收站或恢复单件作品。",
        obj(
            {
                "op": enum("star", "trash", "list_trash", "restore"),
                "round_id": ROUND_ID,
                "starred": BOOL,
                "offset": integer(0, 10000),
                "limit": integer(1, 24),
            },
            ["op"],
        ),
    ),
    "studio_presets": (
        "列出、保存、删除创作参数预设，或解析 ComfyUI 模型链接。",
        obj(
            {
                "op": enum("list", "save", "delete", "parse_comfy_link"),
                "kind": enum("studio", "comfy"),
                "preset_id": TEXT,
                "url": TEXT,
                "preset": PRESET_SPEC_SCHEMA,
            },
            ["op"],
        ),
    ),
    "studio_generation": (
        "edit_composer 修改草稿；prepare 预检参数与参考槽；submit_image/submit_video 创建确认卡（若助手开启自动确认可传 auto_confirm=true，传 retry_once=true 可在失败后自动重试一次）。",
        obj(
            {
                "op": enum("edit_composer", "prepare", "submit_image", "submit_video"),
                "idempotency_key": {
                    "type": "string",
                    "pattern": "^[A-Za-z0-9_.:-]{1,96}$",
                    "description": "submit_image/submit_video 必填；已取消的同键允许直接重提。",
                },
                "auto_confirm": BOOL,
                "retry_once": BOOL,
                "spec": GENERATION_SPEC_SCHEMA,
            },
            ["op"],
        ),
    ),
    "studio_jobs": (
        "查看、分页筛选、等待、取消或重开/重试任务与操作。list 支持 limit/offset/status；retry 支持失败或已取消的 operation_id（助手开启自动确认时可传 auto_confirm=true 直接重试）；watch 支持 wait_until 与 timeout_ms。",
        obj(
            {
                "op": enum("list", "read", "cancel", "retry", "watch"),
                "job_id": JOB_ID,
                "operation_id": OPERATION_ID,
                "limit": integer(1, 50),
                "offset": integer(0, 10_000),
                "status": enum("awaiting_approval", "queued", "running", "partial", "done", "failed", "canceled", "unknown", "error"),
                "wait_until": enum("terminal", "running", "changed"),
                "timeout_ms": integer(0, 60_000),
                "auto_confirm": BOOL,
            },
            ["op"],
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class ToolMeta:
    """Single source of truth for per-tool capabilities, locking, staging, and bridge metadata."""

    label: str
    mutates_editor: bool = False
    needs_mutation_lock: bool = False
    mutation_lock_ops: frozenset[str] | None = None
    flush_workflow_edits: bool = False
    flush_workflow_ops: frozenset[str] | None = None
    stage_composer: bool = False
    stage_composer_ops: frozenset[str] | None = None
    operation_ops: frozenset[str] = frozenset()
    produces_proposal: bool = False
    requires_prompt_chat: bool = False
    inject_media_url: bool = False
    refresh_run: bool = False
    validation_prefix: tuple[str, ...] = ()
    timeout_ms: int | None = None
    image_blocks: bool = False
    watch_timeout_arg: str | None = None

    def bridge_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.timeout_ms is not None:
            out["timeout_ms"] = self.timeout_ms
        if self.image_blocks:
            out["image_blocks"] = True
        if self.watch_timeout_arg:
            out["watch_timeout_arg"] = self.watch_timeout_arg
        return out


TOOL_META: dict[str, ToolMeta] = {
    "studio_read_context": ToolMeta("查看工作台"),
    "studio_get_catalog": ToolMeta("查看模型参数"),
    "studio_list_templates": ToolMeta("浏览模板"),
    "studio_manage_template": ToolMeta("整理模板"),
    "studio_list_runs": ToolMeta("查看运行记录"),
    "studio_create_draft": ToolMeta(
        "新建草稿",
        mutates_editor=True,
        needs_mutation_lock=True,
        refresh_run=True,
    ),
    "studio_read_workflow": ToolMeta("读取工作流"),
    "studio_list_nodes": ToolMeta("查看节点"),
    "studio_edit_workflow": ToolMeta(
        "修改工作流",
        mutates_editor=True,
        needs_mutation_lock=True,
        flush_workflow_edits=True,
        refresh_run=True,
    ),
    "studio_validate_workflow": ToolMeta("检查工作流"),
    "studio_manage_run_assets": ToolMeta(
        "整理素材",
        mutates_editor=True,
        needs_mutation_lock=True,
        mutation_lock_ops=frozenset({"bind_rounds", "remove", "adopt", "clear_adoption", "accept_review"}),
        flush_workflow_edits=True,
        flush_workflow_ops=frozenset({"bind_rounds", "remove", "adopt", "clear_adoption", "accept_review"}),
        refresh_run=True,
    ),
    "studio_read_shots": ToolMeta("读取分镜"),
    "studio_rewrite_prompt": ToolMeta(
        "改写提示词",
        produces_proposal=True,
        requires_prompt_chat=True,
        timeout_ms=180_000,
        image_blocks=True,
    ),
    "studio_apply_shot_edits": ToolMeta("应用修改", refresh_run=True),
    "studio_undo_change": ToolMeta("撤销修改", refresh_run=True),
    "studio_request_run": ToolMeta(
        "准备运行",
        mutates_editor=True,
        needs_mutation_lock=True,
        refresh_run=True,
    ),
    "studio_run_status": ToolMeta(
        "查看进度",
        needs_mutation_lock=True,
        mutation_lock_ops=frozenset({"cancel"}),
        watch_timeout_arg="timeout_ms",
    ),
    "studio_find_assets": ToolMeta("查找作品"),
    "studio_inspect_asset": ToolMeta("查看作品信息", inject_media_url=True),
    "studio_edit_media": ToolMeta("编辑素材"),
    "studio_prepare_mask": ToolMeta("准备选区", mutates_editor=True),
    "studio_references": ToolMeta(
        "调整参考图",
        mutates_editor=True,
        needs_mutation_lock=True,
        mutation_lock_ops=frozenset({"use_round", "remove", "clear"}),
        stage_composer=True,
        stage_composer_ops=frozenset({"use_round", "remove", "clear"}),
    ),
    "studio_library_actions": ToolMeta("整理作品"),
    "studio_presets": ToolMeta("管理预设", validation_prefix=("preset",)),
    "studio_generation": ToolMeta(
        "准备生成",
        mutates_editor=True,
        needs_mutation_lock=True,
        mutation_lock_ops=frozenset({"edit_composer"}),
        stage_composer=True,
        stage_composer_ops=frozenset({"edit_composer"}),
        operation_ops=frozenset({"submit_image", "submit_video"}),
        validation_prefix=("spec",),
    ),
    "studio_jobs": ToolMeta(
        "查看任务",
        operation_ops=frozenset({"retry"}),
        watch_timeout_arg="timeout_ms",
    ),
}

assert tuple(TOOL_META.keys()) == tuple(TOOLS.keys()), "TOOL_META must stay 1:1 with TOOLS"

TOOL_LABELS: dict[str, str] = {name: meta.label for name, meta in TOOL_META.items()}


def tool_meta(name: str) -> ToolMeta | None:
    return TOOL_META.get(name)


def _op_matches(enabled: bool, allowed_ops: frozenset[str] | None, args: Any) -> bool:
    if not enabled:
        return False
    if allowed_ops is None:
        return True
    op = args.get("op") if isinstance(args, dict) else None
    return isinstance(op, str) and op in allowed_ops


def tool_needs_mutation_lock(name: str, args: Any = None) -> bool:
    meta = TOOL_META.get(name)
    return bool(meta and _op_matches(meta.needs_mutation_lock, meta.mutation_lock_ops, args))


def tool_flushes_workflow_edits(name: str, args: Any = None) -> bool:
    meta = TOOL_META.get(name)
    return bool(meta and _op_matches(meta.flush_workflow_edits, meta.flush_workflow_ops, args))


def tool_stages_composer(name: str, args: Any = None) -> bool:
    meta = TOOL_META.get(name)
    return bool(meta and _op_matches(meta.stage_composer, meta.stage_composer_ops, args))


def tool_produces_operation(name: str, args: Any = None) -> bool:
    meta = TOOL_META.get(name)
    if not meta or not meta.operation_ops:
        return False
    op = args.get("op") if isinstance(args, dict) else None
    return isinstance(op, str) and op in meta.operation_ops

GPU_IDS = {gpu["id"] for gpu in GPUS}

CONFIG_OPTIONS = {
    "engine": {"diffusers", "comfyui"},
    "h3_precision": set(PRECISIONS),
    "workflow": {item["id"] for item in VIDEO_WORKFLOWS},
    "video_task": set(VIDEO_TASKS),
    "offload_mode": {item["id"] for item in VIDEO_OFFLOAD_MODES},
    "transition": set(TRANSITIONS),
}

BOUNDS = {
    "seed": (-1, 2**31 - 1),
    "scene_count": (1, 8),
    "max_scenes": (1, 8),
    "max_images": (1, LIMITS["refs_max"]),
    "fps": (12, 60),
    "target_width": (256, 4096),
    "target_height": (256, 4096),
    "fade_s": (0.1, 1.5),
    **{
        key: (LIMITS[f"{limit}_min"], LIMITS[f"{limit}_max"])
        for key, limit in (
            ("width", "size"),
            ("height", "size"),
            ("steps", "steps"),
            ("cfg", "cfg"),
            ("num_frames", "frames"),
            ("poll_rounds", "poll_rounds"),
        )
    },
}

CATALOG = {
    "image": {"models": IMAGE_MODELS, "size_presets": IMAGE_SIZES, "defaults": DEFAULTS["image"]},
    "video": {
        "models": VIDEO_MODELS,
        "workflows": VIDEO_WORKFLOWS,
        "offload_modes": VIDEO_OFFLOAD_MODES,
        "h3_precisions": VIDEO_H3_PRECISIONS,
        "video_tasks": [*VIDEO_TASKS, "images"],
        "workflow_video_tasks": list(VIDEO_TASKS),
        "fps": VIDEO_FPS,
        "frame_alignment": {
            "formula": "17*n + 5", "step": VIDEO_FRAME_ALIGN_STEP, "offset": VIDEO_FRAME_ALIGN_OFFSET,
            "fps": VIDEO_FPS, "min": VIDEO_ALIGNED_FRAMES[0], "max": VIDEO_ALIGNED_FRAMES[-1],
            "valid_values": list(VIDEO_ALIGNED_FRAMES),
        },
        "frame_presets": VIDEO_FRAME_PRESETS,
        "defaults": DEFAULTS["video"],
    },
    "comfy": {
        "templates": COMFY_TEMPLATES,
        "samplers": COMFY_SAMPLERS,
        "schedulers": COMFY_SCHEDULERS,
        "clip_types": COMFY_CLIP_TYPES,
    },
    "limits": {
        **{key: value for key, value in LIMITS.items() if not key.startswith(("idle_", "poll_rounds"))},
        "scene_count_min": BOUNDS["scene_count"][0], "scene_count_max": BOUNDS["scene_count"][1],
        "max_scenes_min": BOUNDS["max_scenes"][0], "max_scenes_max": BOUNDS["max_scenes"][1],
        "workflow_steps_max": STEPS_MAX, "edit_ops_max": EDIT_OPS_MAX,
        "video_fps": VIDEO_FPS, "frames_align_step": VIDEO_FRAME_ALIGN_STEP,
        "frames_align_offset": VIDEO_FRAME_ALIGN_OFFSET,
        "frames_aligned_min": VIDEO_ALIGNED_FRAMES[0], "frames_aligned_max": VIDEO_ALIGNED_FRAMES[-1],
    },
    "nodes": [_public_step_type(item) for item in STEP_TYPES.values()],
}
