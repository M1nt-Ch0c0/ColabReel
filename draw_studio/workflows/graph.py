"""Data dependencies shared by the workflow catalog, editor and executor."""
from __future__ import annotations

import re
from graphlib import CycleError, TopologicalSorter


STEP_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,48}")
VAR_RE = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")

IMAGE_SOURCES = ("asset_input", "web_asset_fetch", "image_gen")
REF_LISTS = ("ref_sources", "extra_ref_sources")
MULTI_PORTS = ("ref_sources", "extra_ref_sources", "clips_from")
INFRA_CONFIG_FIELDS = frozenset({"gpu", "gpu_pool", "poll_rounds", "poll_all_proxies", "auto_fallback"})
SOURCE_TYPES = {
    "scenes_from": ("llm_script",),
    "keyframe_from": ("image_gen", "asset_input"),
    "prompts_from": ("h3_prompt",),
    "clips_from": ("video_gen",),
    "video_from": ("video_gen", "video_stitch"),
    "ref_sources": IMAGE_SOURCES,
    "extra_ref_sources": IMAGE_SOURCES,
}
INPUT_FIELDS = {
    "web_asset_fetch": ("scenes_from",),
    "image_gen": ("scenes_from", "ref_sources"),
    "h3_prompt": ("scenes_from", "keyframe_from", "extra_ref_sources", "video_from"),
    "video_gen": ("scenes_from", "keyframe_from", "prompts_from", "extra_ref_sources", "video_from"),
    "video_stitch": ("clips_from",),
}
_VIDEO_REFERENCE_SOURCE = {"field": "workflow", "equals": "ref2va"}
_PORT_CONDITIONS = {
    "video_from": _VIDEO_REFERENCE_SOURCE,
    "extra_ref_sources": _VIDEO_REFERENCE_SOURCE,
    "clips_from": {"field": "clip_round_ids", "empty": True},
}
_STEP_PORT_CONDITIONS = {
    ("web_asset_fetch", "scenes_from"): {"field": "url", "empty": True},
}
# These are the fields actually passed to render_template in the step executors.
TEMPLATE_FIELDS = {
    "llm_script": ("instruction",),
    "web_asset_fetch": ("url", "search_query", "instruction"),
    "image_gen": ("prompt_template",),
    "h3_prompt": ("instruction",),
}


def auto_chain_enabled(config: dict) -> bool:
    raw = config.get("auto_chain")
    if isinstance(raw, bool):
        return raw
    return isinstance(raw, dict) and bool(raw.get("enabled"))


def _port_condition(kind: str | None, field: str) -> dict | None:
    if kind and (kind, field) in _STEP_PORT_CONDITIONS:
        return _STEP_PORT_CONDITIONS[(kind, field)]
    return _PORT_CONDITIONS.get(field)


def input_ports(kind: str) -> dict:
    return {
        field: {
            "source_types": list(SOURCE_TYPES[field]),
            "multiple": field in MULTI_PORTS,
            "active_when": cond.copy() if (cond := _port_condition(kind, field)) else None,
        }
        for field in INPUT_FIELDS.get(kind, ())
    }


def active_port(field: str, config: dict, kind: str | None = None) -> bool:
    if field == "video_from" and auto_chain_enabled(config):
        return True
    condition = _port_condition(kind, field)
    if condition is None:
        return True
    value = config.get(condition["field"])
    if "empty" in condition:
        if isinstance(value, str):
            trimmed = value.strip()
            return not trimmed or bool(VAR_RE.search(trimmed))
        return not value
    return value == condition["equals"]


def template_source(kind: str, token: str) -> str:
    root = token.split(".", 1)[0]
    if (kind == "image_gen" and root == "scene") or (kind == "llm_script" and root == "scene_count"):
        return ""  # Local context overrides a same-named output in these executors.
    return root


def input_values(step: dict) -> dict:
    kind, cfg = step["type"], step["config"]
    fields = (*INPUT_FIELDS.get(kind, ()), *TEMPLATE_FIELDS.get(kind, ()))
    return {f: cfg[f] for f in fields if cfg.get(f) and active_port(f, cfg, kind)}


def clips_from_list(value) -> list[str]:
    """Project canonical list or legacy scalar `clips_from` into an ordered list of step IDs."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str) and item]
    if isinstance(value, str) and value:
        return [value]
    return []


def disconnect_source(steps: list[dict], source: str) -> None:
    for step in steps:
        kind, cfg = step["type"], step["config"]
        for field in SOURCE_TYPES:
            if field not in cfg:
                continue
            value = cfg.get(field)
            if isinstance(value, list) and source in value:
                cfg[field] = [ref for ref in value if ref != source]
            elif value == source:
                cfg[field] = [] if field in MULTI_PORTS else ""
        for field in TEMPLATE_FIELDS.get(kind, ()):
            if isinstance(cfg.get(field), str):
                cfg[field] = VAR_RE.sub(
                    lambda match: "" if template_source(kind, match[1]) == source else match[0], cfg[field],
                )


class WorkflowGraph:
    def __init__(self, steps: list[dict]):
        types = {step["id"]: step["type"] for step in steps}
        self.parents: dict[str, set[str]] = {sid: set() for sid in types}
        self.issues: list[dict[str, str]] = []
        for step in steps:
            sid, kind = step["id"], step["type"]
            cfg = step.get("config") or {}
            fields = INPUT_FIELDS.get(kind, ())
            for field in (SOURCE_TYPES.keys() & cfg.keys()) - set(fields):
                if cfg[field]:
                    self._issue(sid, field, "", f"{sid}（{kind}）没有输入端口 {field}")
            for field in fields:
                if field not in cfg or not active_port(field, cfg, kind):
                    continue
                value = cfg[field]
                if field == "clips_from":
                    if value == "" or value == []:
                        continue
                    sources = value if isinstance(value, list) else ([value] if isinstance(value, str) else None)
                    if sources is None:
                        self._issue(sid, field, "", f"{sid}.{field} 需要上游步骤 ID 或步骤 ID 列表")
                        continue
                else:
                    many = field in REF_LISTS
                    if not many and value == "":
                        continue
                    if many and not isinstance(value, list):
                        self._issue(sid, field, "", f"{sid}.{field} 需要上游步骤 ID 列表")
                        continue
                    sources = value if many else [value]
                for source in sources:
                    if not isinstance(source, str) or not STEP_ID_RE.fullmatch(source):
                        self._issue(sid, field, "", f"{sid}.{field} 需要有效的上游步骤 ID")
                    elif types.get(source) not in SOURCE_TYPES[field]:
                        label = "上游视频步骤" if field == "video_from" else "上游步骤"
                        self._issue(sid, field, source, f"{sid}.{field} 引用的{label} {source} 不存在或类型不符")
                    else:
                        self.parents[sid].add(source)
            for field in TEMPLATE_FIELDS.get(kind, ()):
                for token in VAR_RE.findall(str(cfg.get(field) or "")):
                    root = template_source(kind, token)
                    if not root:
                        continue
                    if root in types:
                        self.parents[sid].add(root)
                    elif root not in ("topic", "vars", "scene", "scene_count"):
                        self._issue(sid, field, root, f"{sid}.{field} 引用的步骤 {root} 不存在")
        try:
            TopologicalSorter(self.parents).prepare()
        except CycleError as exc:
            cycle = exc.args[1]
            self._issue(cycle[-1], "", cycle[-2], "工作流存在循环依赖：" + " → ".join(cycle), "dependency_cycle")

    def _issue(self, sid: str, field: str, source: str, message: str, code="upstream_invalid") -> None:
        self.issues.append({"code": code, "step_id": sid, "field": field, "source": source, "message": message})

    def validate(self) -> None:
        if self.issues:
            raise ValueError("。".join(dict.fromkeys(issue["message"] for issue in self.issues)))

    def descendants(self, roots: set[str]) -> set[str]:
        """Include the roots and every consumer reachable through a port or template."""
        found = set(roots)
        while new := {sid for sid, parents in self.parents.items() if parents & found} - found:
            found.update(new)
        return found
