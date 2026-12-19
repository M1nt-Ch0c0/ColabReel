"""Workflow editor revisions, mutation operations, validation, and run-asset helpers."""
from __future__ import annotations

from contextlib import nullcontext
import copy
from datetime import datetime
import hashlib
import json
import math
import re
from typing import Any
import uuid

from pydantic import ValidationError

from ..gallery import Store
from ..colab.model_registry import video_timing
from ..generation.catalog import LIMITS
from ..generation.parameters import normalize_loras, validate_video_model
from ..logs import redact_secrets
from . import creative_service as creative
from .command_outcomes import ToolEffects
from .asset_download import download_path
from .definitions import (
    STEP_ID_RE,
    STEPS_MAX,
    VAR_RE,
    normalize_auto_chain,
    normalize_scene_index,
    normalize_workflow_def,
    step_position,
    without_run_assets,
    workflow_variables,
)
from .graph import INFRA_CONFIG_FIELDS, SOURCE_TYPES, TEMPLATE_FIELDS, WorkflowGraph, disconnect_source
from .harness_errors import HarnessError, invalid_argument, validation_error
from .tool_schema import BOUNDS, CONFIG_OPTIONS, GPU_IDS, OPERATIONS, STEP_TYPES

_STUDIO_SESSION_KEY_RE = re.compile(r"(?:wr_[A-Za-z0-9_-]{4,48}|(?:cr|as)_[a-f0-9]{32})")


def _is_studio_session_key(key: str | None, store: Any) -> bool:
    if not isinstance(key, str) or not key or key.startswith("once-"):
        return False
    if _STUDIO_SESSION_KEY_RE.fullmatch(key):
        return True
    get_session = getattr(store, "get_session", None)
    return callable(get_session) and get_session(key) is not None


def editor_value(record: dict) -> dict:
    wf = record["workflow"]
    return {
        "topic": record.get("topic", ""),
        "name": wf.get("name", ""),
        "description": wf.get("description", ""),
        "default_topic": wf.get("default_topic", ""),
        "variables": wf.get("variables", {}),
        "steps": wf["steps"],
    }


def editor_revision(record: dict) -> str:
    value = {**editor_value(record), "status": record.get("status", "draft")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _text(value: Any, label: str, maximum: int, *, empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value.strip()):
        raise ValueError(f"{label}无效（最多 {maximum} 字）")
    return value.strip()


def _number(value: Any, label: str, *, integer: bool = False, bounds=None):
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


def _parse_timestamp(value: Any, label: str) -> int | None:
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


def _config_value(key: str, value: Any, default: Any, *, step_type: str = "", current: Any = None, model: str | None = None):
    if key in SOURCE_TYPES:
        return value
    if key == "scene_index":
        return normalize_scene_index(value)
    if key == "auto_chain":
        if isinstance(value, dict) and isinstance(current, dict):
            value = {**current, **value}
        return normalize_auto_chain(value)
    if key == "model" and step_type == "video_gen":
        if not isinstance(value, str):
            raise ValueError("model 需要文本")
        return validate_video_model(value)
    if key == "num_frames":
        return creative.validate_video_frames(_number(value, key, integer=True), "config.num_frames", model=model)
    if type(default) in (int, float):
        return _number(value, key, integer=type(default) is int, bounds=BOUNDS.get(key))
    if default is not None and type(value) is not type(default):
        raise ValueError(f"{key} 类型错误")
    if key in CONFIG_OPTIONS and value not in CONFIG_OPTIONS[key]:
        choices = ", ".join(sorted(CONFIG_OPTIONS[key]))
        extra = "（界面「允许量化」开启对应 auto_int8，关闭对应 bf16）" if key == "h3_precision" else ""
        raise invalid_argument(
            f"{key} 取值无效，可选：{choices}{extra}",
            f"config.{key}",
            hint=f"请从合法取值中选择：{choices}{extra}",
        )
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


def apply_operation(editor: dict, op: dict) -> None:
    if not isinstance(op, dict):
        raise invalid_argument(
            "操作项需要 JSON 对象",
            "op",
            hint="operations 的每一项必须是包含 op 字段的 JSON 对象",
        )
    kind = op.get("op")
    if not isinstance(kind, str) or kind not in OPERATIONS:
        raise invalid_argument(
            f"不支持的操作名称：{kind!r}",
            "op",
            hint=f"允许的 op：{', '.join(OPERATIONS)}",
        )
    extra = sorted(op.keys() - OPERATIONS[kind])
    if extra:
        allowed_keys = ", ".join(sorted(OPERATIONS[kind] - {"op"}))
        raise invalid_argument(
            f"op={kind} 不支持字段：{', '.join(extra)}",
            *extra,
            hint=f"{kind} 允许的字段：{allowed_keys}",
        )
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
    if kind == "set_description":
        if ("description" in op) == ("text" in op):
            raise invalid_argument("set_description 需要提供 description 或 text 字段（二选一）", "description")
        wf["description"] = _text(op["description"] if "description" in op else op["text"], "工作流简介", 400, empty=True)
        return
    if kind == "rename_workflow":
        wf["name"] = _text(op.get("name"), "模板名称", 80)
        if "description" in op:
            wf["description"] = _text(op["description"], "工作流简介", 400, empty=True)
        return
    if not op.get("step_id"):
        raise invalid_argument(
            f"{kind} 需要 step_id",
            "step_id",
            hint="新增节点请给一个未占用的 ID，修改已有节点请从 studio_read_workflow 取 ID",
        )
    sid = _text(op.get("step_id"), "步骤 ID", 48)
    if not STEP_ID_RE.fullmatch(sid):
        raise ValueError("步骤 ID 仅支持字母、数字、短横线和下划线")
    step = next((s for s in steps if s["id"] == sid), None)
    if kind == "add_step":
        stype = op.get("step_type")
        if step or not isinstance(stype, str) or stype not in STEP_TYPES:
            raise ValueError("新步骤需要未占用的 ID 和有效的 step_type")
        cat = STEP_TYPES[stype]
        step = {
            "id": sid,
            "type": stype,
            "name": cat["label"],
            "config": copy.deepcopy(cat["default_config"]),
            "enabled": True,
            "pause_after": False,
        }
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
        allowed = {
            k: v
            for k, v in (step["config"] | STEP_TYPES[step["type"]]["default_config"]).items()
            if k not in INFRA_CONFIG_FIELDS
        }
        if not isinstance(cfg, dict):
            raise ValueError(f"{sid} 的 config 需要是 JSON 对象")
        unknown = sorted((cfg.keys() - allowed.keys()) | ({"asset_files"} if "asset_files" in cfg else set()))
        if unknown:
            top_level = [k for k in unknown if k in {"name", "enabled", "pause_after", "position"}]
            hint = (
                f"{', '.join(top_level)} 属于步骤顶层字段，请直接放在 operation 顶层（与 op/step_id 同级），例如 "
                f'{{"op":"update_step","step_id":"{sid}","name":"新名称"}}，不要放在 config 内。'
                if top_level
                else f'请调用 studio_list_nodes({{"step_type": "{step["type"]}"}}) 或 studio_list_nodes({{}}) 查看允许的 config 参数。'
            )
            raise invalid_argument(
                f"{sid} 的 config 含不支持的参数：{', '.join(unknown)}",
                *(f"config.{k}" for k in unknown),
                hint=hint,
            )
        selected = cfg.get("model", step["config"].get("model")) if step["type"] == "video_gen" else None
        changes = {
            key: _config_value(key, value, allowed[key], step_type=step["type"], current=step["config"].get(key), model=selected)
            for key, value in cfg.items()
        }
        step["config"] = creative.merge_spec(step["config"], changes)


_apply = apply_operation


def new_definition(raw: Any) -> dict:
    if not isinstance(raw, dict) or raw.keys() - {"name", "description", "default_topic", "variables", "steps"}:
        raise ValueError("工作流定义无效")
    if not isinstance(raw.get("steps"), list) or not 1 <= len(raw["steps"]) <= STEPS_MAX:
        raise ValueError("工作流步骤数无效")
    definition = {**raw, "steps": []}
    candidate = {"workflow": definition}
    for step in raw["steps"]:
        if (
            not isinstance(step, dict)
            or not {"id", "type"} <= step.keys()
            or step.keys() - {"id", "type", "name", "config", "enabled", "pause_after", "position"}
        ):
            raise ValueError("步骤定义无效")
        apply_operation(
            candidate,
            dict(
                op="add_step",
                step_id=step["id"],
                step_type=step["type"],
                **{key: value for key, value in step.items() if key not in ("id", "type")},
            ),
        )
    return normalize_workflow_def(definition)


_new_definition = new_definition


def validate_workflow(runtime: Any, run_id: str | None, workflow: dict) -> dict:
    steps = workflow["steps"]
    step_by_id = {step["id"]: step for step in steps}
    variables = workflow.get("variables", {})
    graph = WorkflowGraph(steps)
    issues = [{k: v for k, v in issue.items() if k != "message"} for issue in graph.issues]
    warnings: list[dict[str, Any]] = []
    disabled = {step["id"] for step in steps if not step["enabled"]}
    for step in steps:
        if not step["enabled"]:
            continue
        issues.extend(
            {"code": "upstream_disabled", "step_id": step["id"], "source": source}
            for source in sorted(graph.parents[step["id"]] & disabled)
        )
        config = step["config"]
        referenced = {
            match.group(1).removeprefix("vars.")
            for field in TEMPLATE_FIELDS.get(step["type"], ())
            for match in VAR_RE.finditer(str(config.get(field) or ""))
            if "vars" not in graph.parents and match.group(1).startswith("vars.")
        }
        issues.extend(
            {"code": "variable_missing", "step_id": step["id"], "variable": key}
            for key in sorted(referenced - variables.keys())
        )
        for field, kind in (
            ("round_ids", "image"),
            ("last_frame_round_id", "image"),
            ("video_round_id", "video"),
            ("clip_round_ids", "video"),
        ):
            if (
                (field == "video_round_id" and config.get("workflow") != "ref2va")
                or (field == "last_frame_round_id" and config.get("workflow") != "fl2va")
            ):
                continue
            values = config.get(field)
            if not values:
                continue
            for rid in values if isinstance(values, list) else [values]:
                media_info = runtime.store.media_path(rid) if Store.valid_id(rid) else None
                if not media_info or media_info[0] != kind:
                    issues.append({"code": "media_invalid", "step_id": step["id"], "field": field, "round_id": rid})
        for filename in config.get("asset_files") or ():
            if not isinstance(filename, str) or not run_id or not runtime.workflows.asset_path(run_id, filename):
                issues.append({"code": "media_invalid", "step_id": step["id"], "field": "asset_files"})
        if step["type"] in ("h3_prompt", "video_gen") and "num_frames" in config:
            nf = config.get("num_frames")
            timing = video_timing(config.get("model") if step["type"] == "video_gen" else None)
            if not timing.accepts(nf):
                aligned = timing.align(nf) if type(nf) is int else timing.default
                issues.append({
                    "code": "num_frames_unaligned", "step_id": step["id"], "field": "num_frames",
                    "num_frames": nf, "aligned_frames": aligned, "aligned_duration_s": round(aligned / timing.fps, 2),
                })
        if step["type"] == "image_gen" and config.get("scene_index") is None:
            scenes_src = str(config.get("scenes_from") or "").strip()
            upstream = step_by_id.get(scenes_src)
            if (
                upstream
                and upstream.get("enabled", True)
                and upstream.get("type") == "llm_script"
                and (upstream["config"].get("output_format") or "storyboard") != "text"
            ):
                sc_count = upstream["config"].get("scene_count")
                max_sc = config.get("max_scenes", 8)
                if isinstance(sc_count, int) and not isinstance(sc_count, bool) and isinstance(max_sc, int) and not isinstance(max_sc, bool) and max_sc < sc_count:
                    warnings.append({
                        "code": "max_scenes_truncates_script",
                        "step_id": step["id"],
                        "source": scenes_src,
                        "max_scenes": max_sc,
                        "scene_count": sc_count,
                    })
        if step["type"] == "video_gen":
            prompts_src = str(config.get("prompts_from") or "").strip()
            upstream = step_by_id.get(prompts_src)
            if upstream and upstream.get("enabled", True) and upstream.get("type") == "h3_prompt":
                p_nf, v_nf = upstream["config"].get("num_frames"), config.get("num_frames")
                if p_nf is not None and v_nf is not None and p_nf != v_nf:
                    warnings.append({
                        "code": "num_frames_mismatch", "step_id": step["id"], "source": prompts_src,
                        "video_num_frames": v_nf, "prompt_num_frames": p_nf,
                    })
    if not any(step["enabled"] for step in steps):
        issues.append({"code": "no_enabled_steps"})
    affected = graph.descendants({issue["step_id"] for issue in issues if "step_id" in issue})
    return {
        "valid": not issues,
        "issues": issues,
        **({"warnings": warnings} if warnings else {}),
        "affected_steps": [step["id"] for step in steps if step["id"] in affected],
    }


def format_run_status(engine: Any, rid: str, current: dict, offset: int) -> dict:
    summary = engine._run_summary(current)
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
        "logs": [redact_secrets(line)[:400] for line in logs[start - first : end - first]],
        "next_log_offset": end,
    }


def inspect_asset(runtime: Any, rid: Any) -> dict:
    if not Store.valid_id(rid):
        raise invalid_argument(
            "作品编号无效",
            "round_id",
            hint="使用 studio_find_assets 返回的 id 或参考槽返回的 round_id，保留前导零",
        )
    asset = runtime.store.get(rid)
    if not asset:
        reason = "round_trashed" if runtime.store.is_trashed(rid) else "round_not_found"
        raise HarnessError("not_found", details={"reason": reason, "round_id": rid})
    fields = (
        "id",
        "kind",
        "model",
        "engine",
        "width",
        "height",
        "duration_s",
        "media_duration_s",
        "workflow",
        "video_task",
        "steps",
        "cfg",
        "seed",
        "num_frames",
        "offload_mode",
        "starred",
        "created_at",
        "media_operation",
    )
    result = {
        key: value[:160] if isinstance(value, str) else value
        for key in fields
        if (value := asset.get(key)) is not None
        and type(value) in (str, bool, int, float)
        and (type(value) is not float or math.isfinite(value))
    }
    result["prompt"] = str(asset.get("prompt") or "")[: LIMITS["prompt_max"]]
    result["negative"] = str(asset.get("negative") or "")[: LIMITS["negative_max"]]
    result["download_path"] = download_path(runtime.dsh.bridge_token, rid)
    result["source_rounds"] = [value for value in (asset.get("source_rounds") or []) if Store.valid_id(value)][:16]
    for key in ("chain_from", "edit_source_id"):
        if Store.valid_id(asset.get(key)):
            result[key] = asset[key]
    return result


def manage_run_assets(editor_tools: Any, args: dict, effects: ToolEffects) -> dict:
    engine = editor_tools.runtime.workflows
    op, rid = args["op"], editor_tools._target_run(args)
    if op == "accept_review":
        from .shot_service import ReviewChoice

        if args.keys() - {"op", "step_id", "run_id", "if_review_version"}:
            raise invalid_argument("采用分镜只需指定步骤和审核版本", "op")
        sid = editor_tools._target_step(args, required=True)
        choice = ReviewChoice.model_validate({"if_review_version": args.get("if_review_version")})
        with editor_tools.lock:
            revision = editor_tools.revision
        saved = engine.accept_review(rid, sid, **choice.model_dump())
        with editor_tools.lock:
            if rid == editor_tools.run_id and revision == editor_tools.revision:
                editor_tools.revision = editor_revision(saved)
            effects.refresh_run = True
        state = saved["step_states"][sid]
        return {"step_id": sid, "output_version": state["output_version"], "status": state["status"]}
    if "if_review_version" in args:
        raise invalid_argument("审核版本只能用于采用分镜", "if_review_version")
    if op in {"adopt", "clear_adoption"}:
        from .shot_service import SceneChoice

        if "filename" in args or "round_ids" in args or (("round_id" in args) != (op == "adopt")):
            raise invalid_argument("采用单镜作品需指定一件作品，取消采用无需指定作品", "round_id")
        sid = editor_tools._target_step(args, required=True)
        with editor_tools.lock:
            revision = editor_tools.revision if rid == editor_tools.run_id else None
        command = SceneChoice.model_validate({
            "shot_id": args.get("shot_id"), "round_id": args.get("round_id"),
            "if_output_version": args.get("if_output_version"), "if_revision": revision,
        })
        if op == "adopt" and not command.round_id:
            raise invalid_argument("请指定作品", "round_id")
        saved = engine.adopt_scene(rid, sid, **command.model_dump())
        with editor_tools.lock:
            if rid == editor_tools.run_id and revision == editor_tools.revision:
                editor_tools.revision = editor_revision(saved)
            effects.refresh_run = True
        state = saved["step_states"][sid]
        return {"step_id": sid, "shot_id": command.shot_id, "round_id": command.round_id,
                "output_version": state["output_version"], "status": state["status"]}
    if {"shot_id", "round_id", "if_output_version"} & args.keys():
        raise invalid_argument("逐镜选片参数只用于采用或取消采用", "op")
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
        step_id = editor_tools._target_step(args) if "step_id" in args else None
        states = current.get("step_states") or {}
        with editor_tools.lock:
            is_current_run = rid == editor_tools.run_id
        view_steps = (
            editor_tools._view(current)["workflow"]["steps"]
            if is_current_run
            else current["workflow"]["steps"]
        )
        bindings = []
        matched_step = None
        for step in view_steps:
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
            elif (token := (states.get(step["id"]) or {}).get("review_version")):
                bindings.append({"step_id": step["id"], "step_type": step["type"], "review_version": token})
            elif step["type"] in {"image_gen", "video_gen"}:
                state = states.get(step["id"]) or {}
                out = state.get("output") or {}
                bindings.append({
                    "step_id": step["id"],
                    "step_type": step["type"],
                    "output_version": state.get("output_version"),
                    "shots": [
                        {**choice, "adopted": True, "pending": True}
                        for choice in state.get("pending_adoptions") or []
                    ] + [
                        {"shot_id": row["source_shot_id"], "scene_index": row.get("scene_index"),
                         "round_id": row.get("round_id"), "adopted": bool(row.get("adopted"))}
                        for row in (out.get("items") or [])[:32] if isinstance(row, dict) and row.get("source_shot_id")
                    ],
                    "round_ids": list(out.get("round_ids") or [])[:32],
                    "asset_files": [],
                })
        if step_id and not bindings:
            if matched_step is not None:
                raise HarnessError("not_found", details={
                    "reason": "wrong_step_type",
                    "step_id": step_id,
                    "step_type": matched_step["type"],
                    "expected_types": ["asset_input", "image_gen", "video_gen"],
                })
            raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
        return {"assets": current["assets"][:32], "bindings": bindings}

    if "filename" in args:
        if op != "remove" or "round_ids" in args or "step_id" in args:
            raise ValueError("移除运行文件需单独指定文件")
        filename = _text(filename, "素材文件", 120)

        def change_file(cfg):
            return {**cfg, "asset_files": [f for f in cfg.get("asset_files", []) if f != filename]}

        with engine.shot_run(rid, write=True) as record:
            if not engine.asset_path(rid, filename):
                raise HarnessError("not_found", details={"reason": "asset_file_not_found", "filename": filename})
            assets = engine.delete_asset(rid, filename)
            editor_tools._asset_snapshot(record, engine.get_run(rid), change_file, effects)
        return {"assets": assets[:32]}

    if not isinstance(ids, list) or not 1 <= len(ids) <= 32 or not all(Store.valid_id(value) for value in ids):
        raise ValueError("需要有效的作品编号")
    sid = editor_tools._target_step(args, required=True)
    if op == "bind_rounds":
        for identifier in ids:
            media_info = editor_tools.runtime.store.media_path(identifier)
            if not media_info or media_info[0] != "image":
                reason = "round_trashed" if editor_tools.runtime.store.is_trashed(identifier) else "media_invalid"
                raise HarnessError("media_invalid", details={"reason": reason, "round_id": identifier})

    def merge_ids(prior: list[str]) -> list[str]:
        values = list(dict.fromkeys([*prior, *ids])) if op == "bind_rounds" else [v for v in prior if v not in ids]
        if len(values) > 32:
            raise ValueError("绑定作品数量超出上限")
        return values

    def change_rounds(cfg):
        return {**cfg, "round_ids": merge_ids(list(cfg.get("round_ids") or []))}

    staged = None
    with editor_tools.lock:
        is_current_run = rid == editor_tools.run_id
        if is_current_run:
            staged = copy.deepcopy(next((item for item in editor_tools.editor["workflow"]["steps"] if item["id"] == sid), None))
    if is_current_run:
        if not staged:
            raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
        if staged["type"] not in ("asset_input", "image_gen"):
            raise HarnessError("not_found", details={
                "reason": "wrong_step_type", "step_id": sid, "step_type": staged["type"],
                "expected_types": ["asset_input", "image_gen"],
            })
        if staged["type"] == "asset_input":
            change_rounds(staged["config"])

    with engine.shot_run(rid, write=True) as record:
        step = next((item for item in record["workflow"]["steps"] if item["id"] == sid), None)
        if not step and staged is not None and is_current_run:
            if staged["type"] == "asset_input":
                with editor_tools.lock:
                    live = next((item for item in editor_tools.editor["workflow"]["steps"] if item["id"] == sid), None)
                    if live is None or live["type"] != "asset_input":
                        raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
                    live["config"] = change_rounds(live["config"])
                    editor_tools._editor_gen += 1
                    new_staged = list(live["config"]["round_ids"])
                return {"step_id": sid, "step_type": "asset_input", "round_ids": new_staged, "staged": True}
            flushed, _ = editor_tools.flush_saved_edits(raise_on_error=True)
            record = flushed or engine.get_run(rid)
            if not record:
                raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
            step = next((item for item in record["workflow"]["steps"] if item["id"] == sid), None)
        if not step:
            raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": sid})
        if step["type"] not in ("asset_input", "image_gen"):
            raise HarnessError("not_found", details={
                "reason": "wrong_step_type", "step_id": sid, "step_type": step["type"],
                "expected_types": ["asset_input", "image_gen"],
            })
        if step["type"] == "asset_input":
            new_ids = merge_ids(list(step["config"].get("round_ids") or []))
            saved = engine.bind_step_rounds(rid, sid, new_ids)
            editor_tools._asset_snapshot(record, saved, change_rounds, effects, sid)
            return {"step_id": sid, "step_type": "asset_input", "round_ids": new_ids}
        out = (record.get("step_states") or {}).get(sid, {}).get("output") or {}
        new_ids = merge_ids(list(out.get("round_ids") or []))
        engine.bind_step_rounds(rid, sid, new_ids)
        with editor_tools.lock:
            effects.refresh_run = True
        return {"step_id": sid, "step_type": "image_gen", "round_ids": new_ids}


def read_context_payload(editor_tools: Any, run: dict | None) -> dict:
    runtime = editor_tools.runtime
    with editor_tools.lock:
        workspace, run_id = editor_tools.workspace, editor_tools.run_id
        selected_id, selected_shot = editor_tools.selected, editor_tools.selected_shot
        composer = copy.deepcopy(editor_tools.composer)
        composer_patch = copy.deepcopy(editor_tools.composer_patch)
        editor_snap = copy.deepcopy(editor_tools.editor)
        deleted_run_id = getattr(editor_tools, "deleted_run_id", None)
    refs = runtime.studio.refs_report()
    held_gpus = editor_tools.held_gpu_sessions()
    target = editor_tools.current_target() if hasattr(editor_tools, "current_target") else {"kind": "none"}
    view = editor_tools._view(run)
    steps = view["workflow"]["steps"]
    selected = next((step for step in steps if step["id"] == selected_id), None)
    composer_changes = (composer_patch or {}).get("changes") or {}
    merged_composer = creative.merge_spec(composer, composer_changes) if composer or composer_patch else None
    if merged_composer is not None:
        if merged_composer.get("engine") == "diffusers":
            merged_composer.pop("comfy", None)
        if "mask_id" in composer_changes and composer_changes["mask_id"] is None:
            merged_composer.pop("has_local_mask", None)
    workflow_summary = (
        None
        if workspace in ("image", "video") or (deleted_run_id and not steps)
        else {
            "name": view["workflow"]["name"],
            "description": view["workflow"].get("description", ""),
            "topic": view["topic"],
            "status": run["status"] if run else "draft",
            "pause_reason": (run or {}).get("pause_reason") or "",
            "step_count": len(steps),
            "steps": [{"id": s["id"], "type": s["type"], "name": s.get("name", ""), "enabled": bool(s.get("enabled", True))} for s in steps],
            "variable_names": sorted((view["workflow"].get("variables") or {}).keys()),
        }
    )
    payload: dict[str, Any] = {
        "held_gpus": held_gpus,
        "target": target,
        "workspace": workspace,
        "run_id": run_id,
        "draft_id": editor_tools._resolve_draft_id(),
        "selected_step": selected_id or None,
        "selected_shot": selected_shot,
        "selected_node": {k: selected.get(k) for k in ("id", "name", "type")} if selected else None,
        "revision": editor_revision(run or editor_snap),
        "agent_settings": creative._agent_settings(runtime),
        "workflow": workflow_summary,
        "composer": merged_composer,
        "references": {
            "image_count": len(refs.get("items", ())),
            "first": bool(refs.get("first", {}).get("set")),
            "last": bool(refs.get("last", {}).get("set")),
            "video": bool(refs.get("video")),
        },
    }
    if deleted_run_id:
        payload["deleted_run_id"] = deleted_run_id
        payload["hint"] = f"原绑定的工作流运行 {deleted_run_id} 已删除，当前会话已解绑目标；可调用 studio_list_runs 查看其他运行或用 studio_create_draft 新建草稿。"
    return payload


def manage_template(editor_tools: Any, args: dict, effects: ToolEffects) -> dict:
    engine = editor_tools.runtime.workflows
    op = args["op"]
    identifier = _text(args["template_id"], "模板", 80) if "template_id" in args else None
    if identifier and not re.fullmatch(r"wf_[A-Za-z0-9_-]{4,48}", identifier):
        raise ValueError("仅可修改自定义模板")
    if identifier and not engine.get_workflow(identifier):
        raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": identifier})
    if op == "delete" and identifier and "name" not in args and "description" not in args:
        if not engine.delete_workflow(identifier)[0]:
            raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": identifier})
        with editor_tools.lock:
            effects.refresh_library = True
        return {"deleted": identifier}
    if op != "save":
        raise ValueError("模板操作无效")
    editor_tools._require_workflow()
    with editor_tools.lock:
        wf = copy.deepcopy(editor_tools.editor["workflow"])
    if "name" in args:
        wf["name"] = _text(args["name"], "模板名", 80)
    if "description" in args:
        wf["description"] = _text(args["description"], "模板简介", 400, empty=True)
    saved, _ = engine.save_workflow({**wf, "id": identifier or ""})
    with editor_tools.lock:
        effects.refresh_library = True
    return {
        "template_id": saved["id"],
        "name": saved["name"],
        "description": saved.get("description", ""),
        "step_count": len(saved["steps"]),
    }


def _canonical_run_payload(workflow: dict, topic: str) -> dict:
    raw_wf = copy.deepcopy(without_run_assets(workflow))
    raw_wf.setdefault("name", "自定义工作流")
    norm_wf = normalize_workflow_def({**raw_wf, "id": ""}, validate_graph=False)
    return editor_value({"topic": str(topic or "").strip(), "workflow": norm_wf})


def _validate_existing_run_match(saved: dict, expected_payload: dict, *, explicit_request_id: bool) -> None:
    existing_payload = _canonical_run_payload(saved["workflow"], saved.get("topic", ""))
    if explicit_request_id:
        if existing_payload != expected_payload:
            raise HarnessError(
                "revision_conflict",
                details={"reason": "request_id_conflict", "run_id": saved["id"], "current_revision": editor_revision(saved)},
            )
        return
    if existing_payload != expected_payload or saved.get("status") != "draft":
        raise HarnessError("draft_already_saved", details={"run_id": saved["id"]})


def _promote_draft_run(
    editor_tools: Any, engine: Any, create_body: dict[str, Any],
    *, effects: ToolEffects, expected_payload: dict[str, Any], old_draft_id: str | None, explicit_request_id: bool,
) -> dict[str, Any]:
    with editor_tools.lock:
        lease, scope = getattr(editor_tools, "lease", None), editor_tools.scope
        target_id = getattr(editor_tools, "target_id", None)
        target_kind = getattr(editor_tools, "target_kind", None)
    sessions = getattr(editor_tools.runtime, "harness_sessions", None)
    can_persist = getattr(sessions, "can_persist", None)
    is_deleting = getattr(sessions, "is_deleting", None)
    is_deleted_key = getattr(sessions, "is_deleted_key", None)
    is_rebinding = getattr(sessions, "is_rebinding", None)
    if lease is not None and callable(can_persist) and not can_persist(lease):
        raise HarnessError("session_busy")
    saved = engine.create_run(create_body)
    _validate_existing_run_match(saved, expected_payload, explicit_request_id=explicit_request_id)
    rid = saved["id"]
    raw_key = scope if isinstance(scope, str) and not scope.startswith("once-") else None
    store = getattr(editor_tools.runtime, "harness_store", None)
    active_key = raw_key if _is_studio_session_key(raw_key, store) else None
    gate_fn = getattr(sessions, "finalization_gate", None) if active_key else None
    reserve_run_fn = getattr(sessions, "reserve_run", None)
    bind_run_fn = getattr(sessions, "bind_lease_target_run", None)
    bind_active_key_fn = getattr(sessions, "bind_active_lease_target_run", None)
    clear_draft_fn = getattr(sessions, "clear_draft_context", None)
    updated_sessions: list[dict[str, Any]] = []
    try:
        with (reserve_run_fn(rid) if callable(reserve_run_fn) else nullcontext()), (
            gate_fn(active_key) if callable(gate_fn) else nullcontext()
        ):
            if engine.get_run(rid) is None:
                raise HarnessError("session_busy")
            if lease is not None and callable(can_persist) and not can_persist(lease):
                raise HarnessError("session_busy")
            if lease is None and active_key:
                if (
                    (callable(is_deleting) and is_deleting(active_key))
                    or (callable(is_deleted_key) and is_deleted_key(active_key))
                    or (callable(is_rebinding) and is_rebinding(active_key))
                    or (store is not None and store.is_pending_dsh_forget(active_key))
                ):
                    raise HarnessError("session_busy")
            if lease is not None and callable(bind_run_fn):
                if not bind_run_fn(lease, rid):
                    raise HarnessError("session_busy")
            if store is not None:
                draft_candidates = [
                    cand
                    for cand in (
                        f"wr_{old_draft_id}" if old_draft_id else None,
                        target_id if target_kind == "workflow_draft" else None,
                        rid,
                    )
                    if isinstance(cand, str) and cand
                ]
                if draft_candidates and callable(getattr(store, "promote_draft_targets", None)):
                    promoted = store.promote_draft_targets(draft_candidates, rid)
                    updated_sessions.extend(promoted)
                    for psess in promoted:
                        if callable(bind_active_key_fn) and psess["key"] != active_key:
                            bind_active_key_fn(psess["key"], rid)
                        if callable(clear_draft_fn):
                            clear_draft_fn(psess["key"])
                if active_key:
                    existing_sess = store.get_session(active_key)
                    if existing_sess is not None:
                        upd = store.update_session_target(active_key, "workflow_run", rid)
                    else:
                        if lease is None and (
                            (callable(is_deleting) and is_deleting(active_key))
                            or (callable(is_deleted_key) and is_deleted_key(active_key))
                            or store.is_pending_dsh_forget(active_key)
                        ):
                            raise HarnessError("session_busy")
                        wf_title = str((saved.get("workflow") or {}).get("name") or "")[:48]
                        upd = store.ensure_session(
                            key=active_key,
                            scope=active_key,
                            workspace="workflow",
                            run_id=rid,
                            title=wf_title,
                            target_kind="workflow_run",
                            target_id=rid,
                        )
                    if upd is not None:
                        updated_sessions = [s for s in updated_sessions if s["key"] != active_key]
                        updated_sessions.append(upd)
                    if callable(clear_draft_fn):
                        clear_draft_fn(active_key)
    except HarnessError as exc:
        if exc.code == "not_found":
            raise HarnessError("session_busy") from exc
        raise
    new_rev = editor_revision(saved)
    snap = {"topic": saved["topic"], "workflow": copy.deepcopy(saved["workflow"])}
    with editor_tools.lock:
        editor_tools.created_run_id = rid
        promote = editor_tools.run_id is None and editor_tools.promoted_run_id is None
        effects.created(rid, editor_tools.initial_run_id, promoted=promote)
        if promote:
            editor_tools.run_id = editor_tools.promoted_run_id = rid
            editor_tools.target_kind = "workflow_run"
            editor_tools.target_id = rid
            editor_tools.deleted_run_id = None
            editor_tools.editor, editor_tools.original, editor_tools.revision = snap, copy.deepcopy(snap), new_rev
            editor_tools._editor_gen += 1
            editor_tools._persisted_gen = editor_tools._editor_gen
    # Emit SSE session_updated strictly outside all locks.
    if updated_sessions:
        from .copilot import _publish_session_updated

        wf_name = str((saved.get("workflow") or {}).get("name") or "").strip() or None
        run_names = {rid: wf_name}
        for sess in updated_sessions:
            _publish_session_updated(editor_tools.runtime, sess["key"], sess, run_names=run_names)
    return saved


def create_draft_run(editor_tools: Any, args: dict, effects: ToolEffects) -> dict:
    engine = editor_tools.runtime.workflows
    if "template_id" in args and "definition" in args:
        raise ValueError("请选择一个草稿来源")
    with editor_tools.lock:
        promoting_draft = editor_tools.run_id is None and editor_tools.promoted_run_id is None and editor_tools.workspace == "workflow"
        editor_snap = copy.deepcopy(editor_tools.editor)
    draft_id = editor_tools._resolve_draft_id() if promoting_draft else None
    explicit_request_id = "request_id" in args
    if explicit_request_id:
        request_id = args["request_id"]
    elif draft_id and engine.get_run("wr_" + draft_id) is None:
        request_id = draft_id
    else:
        request_id = uuid.uuid4().hex
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id):
        raise ValueError("草稿请求编号无效")
    if "template_id" in args:
        wid = _text(args["template_id"], "模板", 80)
        if not (definition := engine.get_workflow(wid)):
            raise HarnessError("not_found", details={"reason": "template_not_found", "template_id": wid})
        editor_tools._align_held_gpus(definition["steps"])
    elif "definition" in args:
        definition = new_definition(args["definition"])
        editor_tools._align_held_gpus(definition["steps"])
    else:
        definition = editor_snap["workflow"]
    if not definition.get("steps"):
        raise ValueError("草稿至少需要一个步骤")
    default_topic = editor_snap["topic"] if set(args).isdisjoint({"template_id", "definition"}) else definition.get("default_topic", "")
    topic = _text(args.get("topic", default_topic), "主题", 2000, empty=True)
    clean_wf = without_run_assets(definition)
    expected_payload = _canonical_run_payload(clean_wf, topic)
    create_body = {"workflow": clean_wf, "topic": topic, "request_id": request_id}
    if promoting_draft:
        saved = _promote_draft_run(
            editor_tools, engine, create_body,
            effects=effects, expected_payload=expected_payload, old_draft_id=draft_id, explicit_request_id=explicit_request_id,
        )
    else:
        saved = engine.create_run(create_body)
        _validate_existing_run_match(saved, expected_payload, explicit_request_id=True)
        with editor_tools.lock:
            effects.created(saved["id"], editor_tools.initial_run_id)
            editor_tools.created_run_id = saved["id"]
    return {
        "run_id": saved["id"], "created_run_id": saved["id"], "open_run_id": saved["id"],
        "name": saved["workflow"]["name"], "status": saved["status"],
    }


def find_assets_page(runtime: Any, args: dict) -> list[dict]:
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
        kind=kind,
        q=query,
        starred=starred,
        offset=offset,
        limit=limit,
        round_ids=round_ids,
        created_after=created_after,
        created_before=created_before,
    )
    return [
        {
            "id": item["id"],
            "kind": item["kind"],
            "starred": bool(item.get("starred")),
            **({"created_at": item["created_at"]} if item.get("created_at") is not None else {}),
            "prompt": str(item.get("prompt") or "")[:180],
            "prompt_truncated": len(str(item.get("prompt") or "")) > 180,
        }
        for item in page["rounds"]
    ]


def handle_run_status(editor_tools: Any, args: dict, effects: ToolEffects) -> dict:
    engine = editor_tools.runtime.workflows
    op, rid = args["op"], editor_tools._target_run(args)
    if op not in ("watch", "cancel") or (op == "cancel" and "run_id" not in args):
        raise ValueError("停止需要指定运行")
    if op == "cancel" and ({"log_offset", "wait_until", "timeout_ms"} & args.keys()):
        raise ValueError("停止运行无需填写日志偏移或等待参数")
    offset = _number(args.get("log_offset", 0), "日志偏移", integer=True, bounds=(0, 2**31 - 1))
    if not (current := engine.get_run(rid)):
        raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
    with editor_tools.lock:
        is_current = rid == editor_tools.run_id
    if is_current:
        editor_tools._rebase_managed_lifecycle(current)
    if op == "cancel":
        with editor_tools.lock:
            revision_matches = rid == editor_tools.run_id and (
                editor_tools.revision is None or editor_revision(current) == editor_tools.revision
            )
        current = engine.cancel_run(rid)
        with editor_tools.lock:
            if revision_matches and isinstance(current, dict) and "workflow" in current:
                editor_tools.revision = editor_revision(current)
                if isinstance(editor_tools.edit_save_outcome, dict) and editor_tools.edit_save_outcome.get("editor_saved") is True:
                    editor_tools.edit_save_outcome = {**editor_tools.edit_save_outcome, "editor_revision": editor_tools.revision}
                editor_tools._managed_lifecycle = (rid, editor_value(current)) if current.get("status") == "running" else None
            if rid == editor_tools.run_id:
                effects.refresh_run = True
            effects.refresh_library = True
    return editor_tools._format_run_status(rid, current, offset)


def _held_gpu_check_failed(editor_tools: Any, run: dict | None, sid: str, single_step: bool, *, steps: list[dict]) -> bool:
    gpu_steps = editor_tools._auto_confirm_needs_gpu(run, sid, single_step, steps=steps)
    if not gpu_steps:
        return False
    held_endpoints = {item["endpoint"] for item in editor_tools.held_gpu_sessions()}
    return not held_endpoints or any(
        (ep := str((st.get("config") or {}).get("runtime_endpoint") or "").strip()) and ep not in held_endpoints
        for st in gpu_steps
    )


def request_run_tool(editor_tools: Any, args: dict, run: dict | None, effects: ToolEffects) -> dict:
    sid = _text(args.get("step_id", ""), "步骤", 48, empty=True)
    with editor_tools.lock:
        target_rid, editor_snap = editor_tools.run_id, copy.deepcopy(editor_tools.editor)
    if sid and not target_rid:
        raise ValueError("指定步骤需要已保存的运行")
    if "single_step" in args and (not sid or type(args["single_step"]) is not bool):
        raise ValueError("single_step 需要指定步骤")
    if "auto_confirm" in args and type(args["auto_confirm"]) is not bool:
        raise ValueError("auto_confirm 需要布尔值")
    request = {"step_id": sid, "single_step": args.get("single_step", False)}
    if not editor_tools._valid_run_request(request, steps=editor_snap["workflow"]["steps"]):
        raise ValueError("没有可运行的目标步骤")

    def deny(reason: str | None = None) -> dict:
        with editor_tools.lock:
            editor_tools.run_request = request
            effects.run_request = dict(request)
        if reason is None:
            return {"requested": True, "state": "awaiting_editor"}
        return {"requested": True, "state": "awaiting_editor", "auto_confirmed": False, "auto_confirm_denied": True, "auto_confirm_reason": reason}

    if not args.get("auto_confirm"):
        return deny()
    policy = creative._agent_settings(editor_tools.runtime)
    if not policy.get("auto_confirm"):
        return deny("disabled_in_assistant")
    held_only = bool(policy.get("auto_confirm_held_only", True))
    if held_only and _held_gpu_check_failed(editor_tools, run, sid, request["single_step"], steps=editor_snap["workflow"]["steps"]):
        return deny("held_gpu_required")
    engine, saved_for_check = editor_tools.runtime.workflows, run
    if target_rid:
        flushed, _ = editor_tools.flush_saved_edits(raise_on_error=True)
        saved_for_check = flushed or saved_for_check
    else:
        draft_id = editor_tools._resolve_draft_id()
        clean_wf, topic = without_run_assets(editor_snap["workflow"]), editor_snap["topic"]
        request_id = draft_id if (draft_id and engine.get_run("wr_" + draft_id) is None) else uuid.uuid4().hex
        saved = _promote_draft_run(
            editor_tools, engine, {"workflow": clean_wf, "topic": topic, "request_id": request_id},
            effects=effects, expected_payload=_canonical_run_payload(clean_wf, topic), old_draft_id=draft_id, explicit_request_id=False,
        )
        target_rid, saved_for_check = saved["id"], saved
    actual_steps = saved_for_check["workflow"]["steps"] if isinstance(saved_for_check, dict) and isinstance(saved_for_check.get("workflow"), dict) else editor_snap["workflow"]["steps"]
    if not editor_tools._valid_run_request(request, steps=actual_steps):
        raise ValueError("没有可运行的目标步骤")
    if held_only and _held_gpu_check_failed(editor_tools, saved_for_check, sid, request["single_step"], steps=actual_steps):
        return deny("held_gpu_required")
    with editor_tools.lock:
        start_rev = editor_tools.revision
    start_kwargs = {"from_step_id": sid or None, "single_step": request["single_step"], **({"if_revision": start_rev} if start_rev is not None else {})}
    started = engine.start_run(target_rid, **start_kwargs)
    started_rec = started if isinstance(started, dict) and "workflow" in started else engine.get_run(target_rid)
    with editor_tools.lock:
        if isinstance(started_rec, dict) and "workflow" in started_rec:
            editor_tools.revision = editor_revision(started_rec)
            if isinstance(editor_tools.edit_save_outcome, dict) and editor_tools.edit_save_outcome.get("editor_saved") is True:
                editor_tools.edit_save_outcome = {**editor_tools.edit_save_outcome, "editor_revision": editor_tools.revision}
            editor_tools._managed_lifecycle = (target_rid, editor_value(started_rec)) if started_rec.get("status") == "running" else None
        editor_tools.run_request = None
        effects.refresh_run = True
        effects.refresh_library = True
    return {"requested": True, "started": True, "auto_confirmed": True, "state": "running", "run_id": target_rid}


def _operation_error(idx: int, op: Any, exc: HarnessError | ValueError) -> HarnessError:
    op_name = op.get("op") if isinstance(op, dict) and isinstance(op.get("op"), str) else None
    raw_sid = op.get("step_id") if isinstance(op, dict) and isinstance(op.get("step_id"), str) else ""
    step_id = raw_sid.strip() or None
    base = exc if isinstance(exc, HarnessError) else invalid_argument(str(exc))
    details = dict(base.details)
    details["operation_index"] = idx
    if op_name:
        details.setdefault("op", op_name)
    if step_id:
        details.setdefault("step_id", step_id)
    if base.code == "invalid_argument":
        reason = str(details.get("reason") or "")
        prefix = f"operations[{idx}]" if (not op_name or reason.startswith(f"op={op_name} ")) else f"operations[{idx}] (op={op_name})"
        details["reason"] = f"{prefix}：{reason}" if reason else prefix
        fields = list(details.get("fields") or ())
        if not fields:
            fields = [f"operations[{idx}]"]
        details["fields"] = fields
    return HarnessError(base.code, status=base.status, message=base.message, details=details)


def edit_workflow_tool(editor_tools: Any, args: dict) -> dict:
    from .tool_schema import DRAFT_SIZE_MAX, EDIT_OPS_MAX

    ops = args.get("operations")
    if not isinstance(ops, list) or not 1 <= len(ops) <= EDIT_OPS_MAX:
        raise ValueError(f"请提供 1–{EDIT_OPS_MAX} 个编辑操作")
    with editor_tools.lock:
        candidate = copy.deepcopy(editor_tools.editor)
        old_steps = copy.deepcopy(editor_tools.editor["workflow"]["steps"])
        has_run_id = bool(editor_tools.run_id)
    for idx, op in enumerate(ops):
        try:
            apply_operation(candidate, op)
        except ValidationError as exc:
            raise _operation_error(idx, op, validation_error(exc.errors(include_input=False), prefix=("config", "comfy"))) from exc
        except (HarnessError, ValueError) as exc:
            raise _operation_error(idx, op, exc) from exc
    wf = candidate["workflow"]
    if len(wf["steps"]) > STEPS_MAX or len(json.dumps(candidate, ensure_ascii=False, allow_nan=False)) > DRAFT_SIZE_MAX:
        raise ValueError("草稿超过工作流大小限制")
    if wf["steps"]:
        wf["steps"] = normalize_workflow_def({**wf, "id": ""}, validate_graph=False)["steps"]
        touched_gpu_steps = {
            op["step_id"].strip()
            for op in ops
            if isinstance(op.get("step_id"), str)
            and (op.get("op") == "add_step" or (op.get("op") == "update_step" and isinstance(op.get("config"), dict) and "runtime_endpoint" in op["config"]))
        }
        if touched_gpu_steps:
            editor_tools._align_held_gpus(wf["steps"], touched_ids=touched_gpu_steps)
        old_issues = WorkflowGraph(old_steps).issues
        explicit = {(op["step_id"].strip(), field) for op in ops if "config" in op for field in op["config"]}
        for issue in WorkflowGraph(wf["steps"]).issues:
            if issue not in old_issues or (issue["step_id"], issue["field"]) in explicit:
                raise ValueError(issue["message"])
    elif has_run_id:
        raise ValueError("已保存的运行需要至少一个步骤")
    with editor_tools.lock:
        editor_tools.editor = candidate
        editor_tools._editor_gen += 1
        invalidated = editor_tools.run_request is not None and editor_tools.final_run_request() is None
    return {
        "staged": len(ops),
        "step_ids": [s["id"] for s in wf["steps"]],
        "state": "awaiting_editor",
        **({"run_request_invalidated": True} if invalidated else {}),
    }


def rewrite_prompt_tool(editor_tools: Any, args: dict) -> dict:
    from .shot_service import RewriteInput, finish_rewrite, prepare_rewrite, rewrite_materials

    with editor_tools.lock:
        scope, model, workspace = editor_tools.scope, editor_tools.model, editor_tools.workspace
        composer, composer_patch = copy.deepcopy(editor_tools.composer), copy.deepcopy(editor_tools.composer_patch)
        selected_shot, selected, run_id, cancel = editor_tools.selected_shot, editor_tools.selected, editor_tools.run_id, editor_tools.cancel
    if "plan_id" in args or "texts" in args:
        extra = args.keys() - {"plan_id", "texts", "target"}
        if extra:
            raise invalid_argument("计划已包含创作要求，提交候选稿时请省略这些字段", *sorted(extra))
        if not isinstance(args.get("plan_id"), str) or "texts" not in args:
            raise invalid_argument("提交候选稿需要 plan_id 和 texts", "plan_id", "texts")
        plan = editor_tools.runtime.harness_store.get_proposal(args["plan_id"])
        if not plan or plan["scope_key"] != scope or plan["status"] != "writing":
            raise HarnessError("not_found", details={"reason": "proposal_not_found", "plan_id": args["plan_id"]})
        if args.get("target", plan["kind"]) != plan["kind"]:
            raise invalid_argument("目标与原改写计划不符", "target", hint="沿用本次 plan_id 和 texts，省略 target")
        result = finish_rewrite(editor_tools.runtime, plan, args["texts"], model or plan["model"])
        with editor_tools.lock:
            editor_tools.proposal_ids.append(result["proposal_id"])
        return result
    target = args.get("target", "shots" if workspace == "workflow" else "composer")
    data = {key: value for key, value in args.items() if key not in ("target", "run_id", "step_id")}
    if target == "composer":
        if composer is None and workspace in ("image", "video"):
            from .composer_sessions import composer_stage_key, read_composer

            store = getattr(editor_tools.runtime, "harness_store", None)
            if store is not None:
                stage_snap = read_composer(store, composer_stage_key(workspace))
                if isinstance(stage_snap, dict) and stage_snap.get("mode") == workspace:
                    composer = copy.deepcopy(stage_snap)
        if workspace not in ("image", "video") or composer is None or {"run_id", "step_id"} & args.keys():
            raise invalid_argument("改写创作台提示词需要图片或视频草稿，并省略工作流编号", "target", hint="用 studio_read_context 查看当前草稿")
        staged = composer_patch["changes"] if composer_patch and composer_patch.get("workspace") == workspace else {}
        merged = creative.merge_spec(composer, staged, {"mode": workspace})
        if "mask_id" in staged and staged["mask_id"] is None:
            merged.pop("mask_id", None)
        kwargs = {"composer": merged}
    elif target == "shots":
        kwargs = {
            "run_id": editor_tools._target_run(args),
            "step_id": editor_tools._target_step(args, required=True),
        }
        if selected_shot and "shot_ids" not in data and kwargs["step_id"] == selected and kwargs["run_id"] == run_id:
            data["shot_ids"] = [selected_shot]
    else:
        raise invalid_argument("改写目标应为 shots 或 composer", "target")
    plan, jobs = prepare_rewrite(
        editor_tools.runtime, RewriteInput.model_validate(data), scope=scope, cancel=cancel, **kwargs
    )
    materials = rewrite_materials(jobs)
    plan.update(status="writing", after=[], writeset=[], model=model)
    editor_tools.runtime.harness_store.save_proposal(plan)
    return {
        "plan_id": plan["proposal_id"],
        **materials,
        "required_text_count": len(jobs),
        "next": f"按 tasks 顺序每项写一段完整候选稿，以本 plan_id 和恰好 {len(jobs)} 项的 texts 提交。",
    }


def apply_shots_tool(editor_tools: Any, args: dict, effects: ToolEffects) -> dict:
    from .shot_service import ShotEdit, apply_shot_edits

    with editor_tools.lock:
        scope = editor_tools.scope
    atomicity = args.get("atomicity", "all")
    if "proposal_id" in args:
        proposal_id = args["proposal_id"]
        if (
            not isinstance(proposal_id, str)
            or not re.fullmatch(r"pr_[a-f0-9]{24}", proposal_id)
            or {"edits", "run_id", "step_id"} & args.keys()
        ):
            raise invalid_argument("采用提案需要有效的 proposal_id，并省略手动编辑字段", "proposal_id")
        kwargs = {"proposal_id": proposal_id}
    else:
        values = args.get("edits")
        if not isinstance(values, list) or not 1 <= len(values) <= 32:
            raise invalid_argument("需要 1–32 条镜头修改", "edits")
        kwargs = {
            "run_id": editor_tools._target_run(args),
            "step_id": editor_tools._target_step(args, required=True),
            "patches": [ShotEdit.model_validate(value).model_dump() for value in values],
        }
    return editor_tools._track_write(apply_shot_edits(editor_tools.runtime, scope=scope, atomicity=atomicity, **kwargs), effects)


def watch_run_tool(editor_tools: Any, rid: str, offset: int, wait_until: str, timeout_ms: int, *, cancel=None) -> dict:
    from .watch import watch_until

    engine = editor_tools.runtime.workflows
    initial = engine.get_run(rid)
    if not initial:
        raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
    initial_status = initial["status"]
    initial_log_count = initial.get("log_count", len(initial.get("logs", [])))

    def read_latest() -> dict:
        latest = engine.get_run(rid)
        if not latest:
            raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
        return latest

    def is_matched(rec: dict) -> bool:
        st = rec["status"]
        if wait_until == "terminal":
            return st in {"done", "error", "canceled"}
        if wait_until == "paused_or_terminal":
            return st in {"paused", "done", "error", "canceled"}
        return st != initial_status or rec.get("log_count", len(rec.get("logs", []))) != initial_log_count

    current, matched = watch_until(
        read_latest, is_matched, timeout_ms=timeout_ms, cancels=(cancel, editor_tools.cancel), initial=initial
    )
    with editor_tools.lock:
        editor_tools._rebase_managed_lifecycle(current)
    return {**editor_tools._format_run_status(rid, current, offset), "matched": matched, "timed_out": not matched}
