"""Content and dependency versions for the DAG. No device or persistence access."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..generation.parameters import image_engine
from .definitions import LEGACY_ROLLBACK_CONFIG_KEYS, render_template
from .graph import INFRA_CONFIG_FIELDS, TEMPLATE_FIELDS, VAR_RE, WorkflowGraph, active_port

# A new option affects the product by default. Only genuinely operational
# settings and editor annotations can change without invalidating a result.
RUNTIME_FIELDS = INFRA_CONFIG_FIELDS | {"runtime_endpoint", "held_only", "idea"}
MEMORY_FIELDS = frozenset({"auto_offload", "offload_mode", "h3_precision"})
SCRIPT_DEFAULT = "请围绕 {{topic}} 编写分镜。"
IMAGE_DEFAULT = "{{scene.keyframe_prompt}}"


def version(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:32]


def _active(kind: str, key: str, cfg: dict) -> bool:
    if key in RUNTIME_FIELDS or key in MEMORY_FIELDS or key in LEGACY_ROLLBACK_CONFIG_KEYS.get(kind, ()):
        return False
    if kind == "asset_input" and key == "note":
        return False
    if kind == "image_gen" and key == "comfy":
        return image_engine(cfg) == "comfyui"
    if kind == "web_asset_fetch" and key == "search_query":
        return active_port("scenes_from", cfg, kind)
    if key in ("video_round_id", "video_task"):
        return active_port("video_from", cfg, kind)
    if key == "last_frame_round_id":
        return cfg.get("workflow") == "fl2va"
    return active_port(key, cfg, kind)


def _globals(run: dict) -> dict:
    # Match template_ctx precedence. A step called topic shadows the topic,
    # and a step called vars is legal only if there are no global variables.
    ctx = {}
    if "topic" not in run["step_states"]:
        ctx["topic"] = run.get("topic") or ""
    if variables := run["workflow"].get("variables"):
        ctx["vars"] = variables
    return ctx


def _uses_fallback(kind: str, cfg: dict, run: dict) -> bool:
    """Unquoted topic inputs the executor can use outside a template."""
    if kind == "web_asset_fetch":
        return True  # candidate selection and search fallback
    if kind not in {"image_gen", "h3_prompt", "video_gen"}:
        return False

    def rows(port, field):
        state = run["step_states"].get(cfg.get(port) or "") or {}
        return (state.get("output") or {}).get(field) or []

    scenes = rows("scenes_from", "scenes")
    if kind == "image_gen":
        template = cfg.get("prompt_template") or IMAGE_DEFAULT
        if not scenes:
            return any(token in {"scene", "scene.keyframe_prompt"} for token in VAR_RE.findall(str(template)))
        return any(not sc.get("keyframe_prompt") for sc in scenes if isinstance(sc, dict)) and bool(VAR_RE.search(str(template)))
    prompts = rows("prompts_from", "items")
    if prompts and all(isinstance(p, dict) and p.get("video_prompt") for p in prompts) and len(prompts) >= len(scenes):
        return False
    return not scenes or any(not (sc.get("video_prompt") or sc.get("keyframe_prompt")) for sc in scenes if isinstance(sc, dict))


def effective_inputs(run: dict, step: dict) -> dict:
    """Comparable values, including referenced global substitutions only."""
    kind, cfg = step["type"], step["config"]
    config = {k: v for k, v in cfg.items() if _active(kind, k, cfg)}
    if kind == "llm_script" and not config.get("instruction"):
        config["instruction"] = SCRIPT_DEFAULT
    if kind == "image_gen" and not config.get("prompt_template"):
        config["prompt_template"] = IMAGE_DEFAULT
    result = {"type": kind, "enabled": step.get("enabled", True), "config": config}
    ctx = _globals(run)
    for field in TEMPLATE_FIELDS.get(kind, ()):
        template = str(config.get(field) or "")
        if VAR_RE.search(template):
            result[field] = render_template(template, ctx)
    if _uses_fallback(kind, cfg, run):
        result["topic"] = run.get("topic") or ""
    return result


def content_version(output: dict) -> str:
    """Exclude revision counters from semantic equality, retain stable row ids."""
    product = dict(output)
    for field in ("scenes", "items"):
        if isinstance(product.get(field), list):
            product[field] = [
                {k: v for k, v in item.items() if k not in ("generation", "field_versions")}
                if isinstance(item, dict) else item
                for item in product[field]
            ]
    return version(product)


def input_version(run: dict, step: dict, graph: WorkflowGraph) -> str:
    parents = graph.parents[step["id"]]
    upstream = {sid: content_version(run["step_states"][sid].get("output") or {}) for sid in parents}
    return version({"inputs": effective_inputs(run, step), "upstream": upstream})


def stamp_result(run: dict, step: dict, source: str, graph: WorkflowGraph) -> None:
    state = run["step_states"][step["id"]]
    state.update(
        input_version=input_version(run, step, graph),
        output_version=content_version(state.get("output") or {}),
        output_source=source,
    )
    state.pop("stale", None)
    state.pop("invalidated_by", None)
