"""Persistent storage and state-transition helpers for workflow definitions, runs, and assets."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..errors import StateConflict
from ..gallery import Store, probe_image_dimensions
from . import web_assets
from .definitions import (
    BUILTIN_WORKFLOWS,
    LEGACY_ROLLBACK_CONFIG_KEYS,
    normalize_workflow_def,
    upgrade_stored_workflow,
    without_run_assets,
)
from .execution_inputs import content_version, effective_inputs, input_version, stamp_result, version
from .graph import WorkflowGraph
from .harness_errors import HarnessError
from .scene_identity import SHOT_LISTS, stamp_shots

WORKFLOWS_MAX = 40
RUNS_MAX = 40
ASSET_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,120}")
RUN_ID_RE = re.compile(r"wr_[A-Za-z0-9_-]{4,48}")


def pending_step(previous: dict[str, Any] | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "status": "pending",
        "started_at": None,
        "finished_at": None,
        "progress": "",
        "output": {},
        "error": "",
    }
    if previous and "shot_generation" in previous:
        state["shot_generation"] = previous["shot_generation"]
    return state


def resume_step(previous: dict[str, Any], *, clear_checkpoint: bool = False) -> dict[str, Any]:
    """Rebuild execution state while keeping human choices outside the retry policy."""
    state = pending_step(previous)
    for key in ("adoptions", "replaces_output_version"):
        if previous.get(key):
            state[key] = previous[key]
    if previous.get("stale") and previous.get("output"):
        for key in ("output", "output_version", "input_version", "output_source", "input_reads", "invalidated_by", "stale"):
            if key in previous:
                state[key] = previous[key]
    if not clear_checkpoint and previous.get("status") in {"pending", "running", "error", "canceled"}:
        if isinstance(previous.get("scene_jobs"), dict) and previous["scene_jobs"]:
            state["scene_jobs"] = copy.deepcopy(previous["scene_jobs"])
        if isinstance(previous.get("output"), dict) and previous["output"].get("partial"):
            state["output"] = copy.deepcopy(previous["output"])
    return state


def run_summary(run: dict[str, Any]) -> dict[str, Any]:
    steps = run.get("workflow", {}).get("steps") or []
    states = run.get("step_states") or {}
    done_n = sum(1 for s in steps if (states.get(s["id"]) or {}).get("status") in {"done", "skipped"})
    cuts = [
        (st.get("finished_at") or 0, int(rid), rid)
        for st in states.values()
        if st.get("status") == "done" and Store.valid_id(rid := (st.get("output") or {}).get("final_round_id"))
    ]
    final_rid = max(cuts)[2] if cuts else None
    return {
        "id": run["id"],
        "workflow_id": run.get("workflow", {}).get("id", ""),
        "workflow_name": run.get("workflow", {}).get("name", ""),
        "topic": str(run.get("topic") or "")[:120],
        "status": run.get("status", "draft"),
        "current_step_id": run.get("current_step_id"),
        "done_steps": done_n,
        "total_steps": len(steps),
        "final_round_id": final_rid,
        "created_at": run.get("created_at", 0),
        "updated_at": run.get("updated_at", 0),
        "pause_reason": run.get("pause_reason", ""),
        "error": run.get("error", ""),
    }


def build_new_run(raw_wf: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    wf_obj = normalize_workflow_def({**raw_wf, "id": ""})
    wf_obj["id"] = str(raw_wf.get("id") or wf_obj["id"])
    wf_obj["builtin"] = any(w["id"] == wf_obj["id"] for w in BUILTIN_WORKFLOWS)

    topic = str(body.get("topic") if body.get("topic") is not None else wf_obj.get("default_topic") or "").strip()
    if len(topic) > 2000:
        raise ValueError("主题描述不超过 2000 字")

    now = int(time.time())
    request_id = body.get("request_id")
    if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id)):
        raise ValueError("无效的草稿请求 ID")
    run_id = "wr_" + (request_id or uuid.uuid4().hex)
    return {
        "id": run_id,
        "topic": topic,
        "workflow": wf_obj,
        "status": "draft",
        "current_step_id": None,
        "paused_step_id": "",
        "paused_step_ids": [],
        "pause_reason": "",
        "error": "",
        "step_states": {st["id"]: pending_step() for st in wf_obj["steps"]},
        "logs": [f"{time.strftime('%H:%M:%S')}  已创建工作流实例「{wf_obj['name']}」"],
        "created_at": now,
        "updated_at": now,
    }


def _normalized_patch(run: dict, body: dict) -> dict:
    if not isinstance(body.get("workflow"), dict) or "steps" not in body["workflow"]:
        return run["workflow"]
    old_steps = {s["id"]: s for s in run["workflow"]["steps"]}
    raw_wf = dict(body["workflow"])
    raw_wf.setdefault("name", run["workflow"].get("name") or "工作流")
    if "variables" not in raw_wf and run["workflow"].get("variables"):
        raw_wf["variables"] = run["workflow"]["variables"]
    norm = normalize_workflow_def({**raw_wf, "id": ""})
    norm["id"] = str(raw_wf.get("id") or run["workflow"].get("id") or norm["id"])
    norm["builtin"] = bool(run["workflow"].get("builtin"))
    # Preserve harmless legacy v0.10.0 rollback fields (lint/pose_guard/scene_lock) already present on disk.
    raw_steps_by_id = {
        s.get("id"): s for s in raw_wf.get("steps", ()) if isinstance(s, dict) and isinstance(s.get("id"), str)
    }
    for st in norm["steps"]:
        compat_keys = LEGACY_ROLLBACK_CONFIG_KEYS.get(st["type"], ())
        if not compat_keys:
            continue
        old = old_steps.get(st["id"])
        if not old or old.get("type") != st["type"]:
            continue
        old_cfg = old.get("config") if isinstance(old.get("config"), dict) else {}
        raw_step = raw_steps_by_id.get(st["id"])
        raw_cfg = raw_step.get("config") if isinstance(raw_step, dict) and isinstance(raw_step.get("config"), dict) else {}
        for key in compat_keys:
            if key in raw_cfg:
                st["config"][key] = copy.deepcopy(raw_cfg[key])
            elif key in old_cfg:
                st["config"][key] = copy.deepcopy(old_cfg[key])
    return norm


def apply_run_config_patch(run: dict[str, Any], body: dict[str, Any]) -> set[str]:
    """Compare effective inputs before committing the validated revision."""
    topic = str(body.get("topic", run.get("topic")) or "").strip()
    if len(topic) > 2000:
        raise ValueError("主题描述不超过 2000 字")
    norm = _normalized_patch(run, body)
    old_steps = {s["id"]: s for s in run["workflow"]["steps"]}
    old_states = run.get("step_states") or {}
    new_states: dict[str, Any] = {}
    changed, removed = set(), set()
    for st in norm["steps"]:
        sid = st["id"]
        old = old_steps.get(sid)
        state = old_states.get(sid) or pending_step()
        if old is None or old["type"] != st["type"]:
            state = pending_step(state)
            changed.add(sid)
            if old is not None:
                removed.add(sid)
        new_states[sid] = state
    removed.update(old_states.keys() - new_states.keys())
    next_run = {**run, "workflow": norm, "topic": topic, "step_states": new_states}
    graph = WorkflowGraph(norm["steps"])
    old_graph = WorkflowGraph(run["workflow"]["steps"])
    for st in norm["steps"]:
        sid = st["id"]
        if sid in changed:
            continue
        if (graph.parents[sid] != old_graph.parents[sid]
                or version(effective_inputs(run, old_steps[sid])) != version(effective_inputs(next_run, st))):
            changed.add(sid)
    run.update(workflow=norm, topic=topic, step_states=new_states)
    invalidate(run, graph, changed, removed=removed)
    return removed


def invalidate(run: dict, graph: WorkflowGraph, roots: set[str], *, consumers_only=False, removed=()) -> set[str]:
    """Reopen the affected subgraph, preserving old work and unmodified checkpoints."""
    norm = run["workflow"]
    new_states = run["step_states"]
    old_states = dict(new_states)
    causes: dict[str, set[str]] = {}
    for root in roots:
        for sid in graph.descendants({root}):
            causes.setdefault(sid, set()).add(root)
    affected = set(causes)
    if consumers_only:
        affected -= roots
    for sid in affected:
        state = old_states[sid]
        prev_output = state.get("output") or {}
        # Keep partial provenance even when a stale checkpoint no longer
        # contributes progress. A fragment cannot be accepted as a complete review.
        next_state = {**pending_step(state), "output": prev_output}
        for key in ("scene_jobs", "input_version", "output_version", "output_source", "input_reads"):
            if key in state:
                next_state[key] = state[key]
        # Completed products are available for incremental recomputation only
        # when invalidated, never for an explicit fresh execution of a done step.
        if not next_state.get("scene_jobs") and state.get("scene_products"):
            next_state["scene_jobs"] = state["scene_products"]
        if state.get("adoptions"):
            next_state["adoptions"] = state["adoptions"]
        if prev_output and (state.get("status") != "pending" or state.get("stale")):
            next_state["stale"] = True
            prior = state.get("invalidated_by") or []
            still_upstream = {root for root in prior if root in graph.parents and sid in graph.descendants({root})}
            next_state["invalidated_by"] = sorted(causes[sid] | still_upstream)
        new_states[sid] = next_state
    if affected or removed:
        if not consumers_only:
            run.pop("execution_scope", None)
        rerun_names = [
            str(st.get("name") or st["id"])
            for st in norm["steps"]
            if st.get("enabled", True)
            and (
                (new_states.get(st["id"]) or {}).get("stale")
                or (st["id"] in affected and (old_states.get(st["id"]) or {}).get("status") == "done")
            )
        ]

        def _reset_reason(names: list[str]) -> str:
            if not names:
                return "工作流连接已更新，继续可执行受影响的步骤"
            targets = "、".join(f"「{n}」" for n in names[:3]) + (" 等步骤" if len(names) > 3 else "")
            return f"步骤配置已更新，继续将重新执行{targets}（旧产出将被覆盖）"

        if run["status"] != "draft" and all(st["status"] in {"done", "skipped"} for st in new_states.values()):
            run.update(status="done", error="", pause_reason="", paused_step_id="", paused_step_ids=[])
        elif run["status"] in {"done", "error"} and not any(st["status"] == "error" for st in new_states.values()):
            run.update(status="paused", error="", pause_reason=_reset_reason(rerun_names), paused_step_id="", paused_step_ids=[])
        elif run["status"] == "paused":
            prev_ids = run.get("paused_step_ids") or ([run["paused_step_id"]] if run.get("paused_step_id") else [])
            valid_ids = normalize_paused_step_ids(norm["steps"], prev_ids, states=new_states)
            prev_list = list(prev_ids) if isinstance(prev_ids, list) else []
            checkpoints_changed = valid_ids != prev_list or str(run.get("paused_step_id") or "") != (valid_ids[0] if valid_ids else "")
            if checkpoints_changed or rerun_names or removed or (affected and not valid_ids):
                run["paused_step_ids"] = valid_ids
                run["paused_step_id"] = valid_ids[0] if valid_ids else ""
                if valid_ids:
                    base_reason = format_pause_reason(norm["steps"], valid_ids)
                    if rerun_names:
                        targets = "、".join(f"「{n}」" for n in rerun_names[:3]) + (" 等步骤" if len(rerun_names) > 3 else "")
                        run["pause_reason"] = f"{base_reason}；配置已更新，继续将重新执行{targets}（旧产出将被覆盖）"
                    else:
                        run["pause_reason"] = base_reason
                else:
                    run["pause_reason"] = _reset_reason(rerun_names)
    return affected


def commit_manual_output(run: dict, step: dict, previous_version: str, *, source="edited") -> None:
    graph = WorkflowGraph(run["workflow"]["steps"])
    state = run["step_states"][step["id"]]
    if state.get("status") == "done":
        stamp_result(run, step, source, graph)
    else:
        # Editing a previously invalidated shot must not implicitly accept
        # the old checkpoint for a new configuration.
        state["output_version"] = content_version(state.get("output") or {})
        state["output_source"] = source
    if previous_version != state["output_version"]:
        invalidate(run, graph, {step["id"]}, consumers_only=True)


def apply_bind_rounds(run: dict[str, Any], step_id: str, round_ids: list[str], store: Store) -> None:
    step = next((s for s in run["workflow"]["steps"] if s["id"] == step_id), None)
    if not step:
        raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
    previous = run["step_states"].get(step_id) or {}
    previous_version = content_version(previous.get("output") or {})
    stype = step["type"]
    if stype == "asset_input":
        step["config"]["round_ids"] = list(round_ids)
        state = (run.get("step_states") or {}).get(step_id)
        if state and state.get("status") == "done":
            out = dict(state.get("output") or {})
            out["round_ids"] = list(round_ids)
            out["count"] = len(out.get("asset_files") or ()) + len(round_ids)
            state["output"] = out
    elif stype == "image_gen":
        if not round_ids:
            run.setdefault("step_states", {})[step_id] = pending_step(run.get("step_states", {}).get(step_id))
        else:
            now = int(time.time())
            items = []
            for idx, rid in enumerate(round_ids, start=1):
                asset = store.get(rid) or {}
                items.append({
                    "scene_index": idx,
                    "title": f"镜头 {idx}",
                    "prompt": str(asset.get("prompt") or "")[:400],
                    "round_id": rid,
                    "ref_count": 0,
                    "seed": asset.get("seed"),
                })
            run.setdefault("step_states", {})[step_id] = {
                "status": "done",
                "started_at": now,
                "finished_at": now,
                "progress": f"已绑定 {len(items)} 张画廊作品",
                "error": "",
                "output": {"items": items, "round_ids": list(round_ids), "count": len(items)},
            }
    else:
        raise HarnessError("not_found", details={
            "reason": "wrong_step_type",
            "step_id": step_id,
            "step_type": stype,
            "expected_types": ["asset_input", "image_gen"],
        })
    if run["step_states"][step_id]["status"] == "done":
        commit_manual_output(run, step, previous_version, source="bound")
    elif previous.get("output"):
        invalidate(run, WorkflowGraph(run["workflow"]["steps"]), {step_id})


def review_version(run: dict, step: dict, graph: WorkflowGraph) -> str | None:
    """A review refers to both the visible product and the inputs it will replace."""
    sid = step["id"]
    states = run["step_states"]
    state = states.get(sid, {})
    field = SHOT_LISTS.get(step["type"])
    if not field or not step.get("enabled", True) or not state.get("stale"):
        return None
    output = state.get("output") or {}
    if (not isinstance(output.get(field), list) or not output[field] or output.get("partial")
            or state.get("status") not in {"pending", "error", "canceled"}
            or (step["type"] == "llm_script" and step["config"].get("output_format") == "text")):
        return None
    if any(states.get(pid, {}).get("status") != "done" or states[pid].get("stale") for pid in graph.parents[sid]):
        return None
    return version({"run": run["id"], "step": sid, "input": input_version(run, step, graph),
                    "output": content_version(output)})


def refresh_adoptions(state: dict) -> None:
    """Keep every active choice reachable even before its product can be displayed."""
    state.pop("pending_adoptions", None)
    if not (choices := state.get("adoptions")):
        return
    output = state.get("output") or {}
    visible = {
        row.get("source_shot_id"): row.get("round_id")
        for row in output.get("items") or [] if isinstance(row, dict) and row.get("adopted")
    }
    missing = [
        {"shot_id": sid, "round_id": entry["round_id"]} for sid, entry in sorted(choices.items())
        if entry.get("round_id") != visible.get(sid)
    ]
    if missing:
        state["pending_adoptions"] = missing
        state["output_version"] = version({"output": content_version(output), "adoptions": missing})
    else:
        state["output_version"] = content_version(output)


def refresh_reviews(run: dict) -> None:
    """Refresh the available human choices, including recovery from interrupted work."""
    graph = None
    for step in run["workflow"]["steps"]:
        state = run["step_states"].get(step["id"])
        if not state:
            continue
        refresh_adoptions(state)
        state.pop("review_version", None)
        if state.get("stale") and step["type"] in SHOT_LISTS and run.get("status") != "running":
            if graph is None:
                graph = WorkflowGraph(run["workflow"]["steps"])
            token = review_version(run, step, graph)
            if token:
                state["review_version"] = token


def apply_review_choice(run: dict, step_id: str, *, if_review_version: str) -> None:
    step = next((s for s in run["workflow"]["steps"] if s["id"] == step_id), None)
    if step is None:
        raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
    graph = WorkflowGraph(run["workflow"]["steps"])
    expected = review_version(run, step, graph)
    if not expected or expected != if_review_version:
        raise HarnessError("revision_conflict", details={"current_review_version": expected})
    state = run["step_states"][step_id]
    state.update(status="done", finished_at=int(time.time()), error="", progress="已采用")
    for key in ("error_code", "scene_jobs", "review_version", "replaces_output_version"):
        state.pop(key, None)
    stamp_result(run, step, "adopted", graph)
    states = run["step_states"]
    if all(s["status"] in {"done", "skipped"} for s in states.values()):
        run.update(status="done", error="", pause_reason="", paused_step_id="", paused_step_ids=[])
    elif not any(s["status"] == "error" for s in states.values()):
        paused = normalize_paused_step_ids(run["workflow"]["steps"], run.get("paused_step_ids") or [], states=states)
        reason = format_pause_reason(run["workflow"]["steps"], paused) if paused else "已采用当前分镜，继续执行后续步骤"
        run.update(status="paused", paused_step_ids=paused, paused_step_id=paused[0] if paused else "",
                   error="", pause_reason=reason)


def _check_output_version(state: dict, expected: str) -> str:
    current = state.get("output_version")
    if not current or current != expected:
        raise HarnessError("revision_conflict", details={"current_output_version": current})
    return current


def apply_scene_choice(
    run: dict, step_id: str, shot_id: str, asset: dict | None, *, if_output_version: str,
) -> None:
    """Adopt one historical product or request the generated one on resume."""
    step = next((s for s in run["workflow"]["steps"] if s["id"] == step_id), None)
    if not step or step["type"] not in {"image_gen", "video_gen"}:
        raise HarnessError("not_found", details={"reason": "step_not_found", "step_id": step_id})
    state = run["step_states"][step_id]
    previous_version = _check_output_version(state, if_output_version)
    out = state.get("output") or {}
    items = out.get("items") or []
    matched = [row for row in items if isinstance(row, dict) and row.get("source_shot_id") == shot_id]
    choices = state.setdefault("adoptions", {})
    if asset is None and shot_id in choices:
        del choices[shot_id]
        for item in matched:
            item.pop("adopted", None)
        state["output_version"] = content_version(out)
        invalidate(run, WorkflowGraph(run["workflow"]["steps"]), {step_id})
        return
    if len(matched) != 1:
        raise HarnessError("revision_conflict", details={"reason": "shot_changed", "shot_id": shot_id})
    if asset is None:
        return
    row = matched[0]
    if state.get("status") != "done" or state.get("stale"):
        raise HarnessError("revision_conflict", details={"reason": "output_changed", "step_id": step_id})
    expected = "image" if step["type"] == "image_gen" else "video"
    if asset["kind"] != expected:
        raise HarnessError("media_invalid", details={"reason": "wrong_type", "expected_kind": expected})
    choice = {
        "round_id": asset["id"], "prompt": str(asset.get("prompt") or "")[:400],
        "seed": asset.get("seed"), "adopted": True,
    }
    choices[shot_id] = choice
    # A different work has different provenance. Do not copy the superseded
    # item's prompt, frame links or execution details into the adopted item.
    title, index = row.get("title", ""), row["scene_index"]
    row.clear()
    row.update(**choice, title=title, scene_index=index, source_shot_id=shot_id)
    out["round_ids"] = [item["round_id"] for item in items]
    commit_manual_output(run, step, previous_version, source="adopted")


def apply_step_output_patch(
    run: dict[str, Any],
    step_id: str,
    output_patch: dict[str, Any],
    *, if_output_version: str | None = None,
) -> bool:
    if step_id not in run.get("step_states", {}):
        raise ValueError(f"未找到步骤：{step_id}")
    ss = run["step_states"][step_id]
    if if_output_version is not None:
        _check_output_version(ss, if_output_version)
    cur_out = dict(ss.get("output") or {})
    step = next(step for step in run["workflow"]["steps"] if step["id"] == step_id)
    previous_version = content_version(cur_out)
    step_type = step["type"]
    shot_list = SHOT_LISTS.get(step_type)
    previous = cur_out.get(shot_list) if shot_list else None
    cur_out.update(output_patch)
    if "partial" not in output_patch:
        for key in ("partial", "completed", "total"):
            cur_out.pop(key, None)
    ss["output"] = cur_out
    stamped = bool(shot_list and shot_list in output_patch)
    if stamped:
        stamp_shots(ss, step_type, previous=previous if isinstance(previous, list) else [])
    if ss.get("status") in {"pending", "error", "canceled"}:
        ss["status"] = "done"
        ss["error"] = ""
    if ss.get("status") == "done":
        ss.pop("scene_jobs", None)
    commit_manual_output(run, step, previous_version)
    return stamped


def reconcile_saved_results(run: dict, graph: WorkflowGraph | None = None) -> bool:
    """An older writer can edit either side of a versioned result during rollback."""
    states = run.get("step_states") or {}
    completed = {
        step["id"]: step for step in (run.get("workflow") or {}).get("steps") or ()
        if (state := states.get(step["id"], {})).get("status") == "done"
        and (state.get("input_version") or state.get("output_version"))
    }
    if not completed:
        return False
    graph = graph or WorkflowGraph(run["workflow"]["steps"])
    edited = set()
    for sid in completed:
        state = states[sid]
        if state.get("output_version") and not state.get("pending_adoptions"):
            actual = content_version(state.get("output") or {})
            if state["output_version"] != actual:
                state.update(output_version=actual, output_source="edited")
                edited.add(sid)
    if edited:
        invalidate(run, graph, edited, consumers_only=True)
    # Absence of a version means a legacy record. Preserve its original state.
    drifted = {
        sid for sid, step in completed.items()
        if states[sid].get("status") == "done" and states[sid].get("input_version")
        and states[sid]["input_version"] != input_version(run, step, graph)
    }
    if drifted:
        invalidate(run, graph, drifted)
    return bool(edited or drifted)


def plan_run_start(
    run: dict[str, Any],
    *,
    from_step_id: str | None = None,
    single_step: bool = False,
    draft_only: bool = False,
    clear_checkpoint: bool = False,
) -> tuple[WorkflowGraph, set[str], str]:
    """Validate and mutate `run` into `running` state; return `(graph, scope, action_log)`."""
    if draft_only and run["status"] != "draft":
        raise StateConflict("这份草稿已经启动，请查看运行记录")
    steps = {s["id"]: s for s in run["workflow"]["steps"]}
    graph = WorkflowGraph(list(steps.values()))
    graph.validate()
    states = run["step_states"]
    reconcile_saved_results(run, graph)
    finished = {
        sid
        for sid, step in steps.items()
        if states[sid]["status"] == ("done" if step["enabled"] else "skipped")
    }
    if from_step_id is not None and not isinstance(from_step_id, str):
        raise ValueError("步骤 ID 需要字符串")
    saved_scope = run.get("execution_scope") or {}
    target = from_step_id or saved_scope.get("from_step_id")
    single = single_step if from_step_id else single_step or saved_scope.get("single_step", False)
    if single and not target:
        enabled_ids = [sid for sid, step in steps.items() if step.get("enabled", True)]
        pending = (set(enabled_ids) - finished) or set(enabled_ids)
        target = next(
            (
                sid
                for sid in enabled_ids
                if sid in pending and all(states[src]["status"] == "done" for src in graph.parents[sid])
            ),
            None,
        )
        if target is None:
            raise StateConflict("需要先完成上游步骤才能单步执行")
        from_step_id = target
    if target and target not in steps:
        raise ValueError(f"未找到步骤：{target}")
    scope = set(steps)
    if target:
        scope = {target} if single else graph.descendants({target})
    reset = scope if from_step_id or finished == steps.keys() else scope - finished
    for sid in steps:
        if sid in reset and steps[sid]["enabled"]:
            missing = {src for src in graph.parents[sid] - scope if src not in finished or not steps[src]["enabled"]}
            if missing:
                raise StateConflict(f"步骤 {sid} 需要先完成上游步骤：{'、'.join(sorted(missing))}")
    for sid in reset:
        prev = states[sid]
        next_state = resume_step(prev, clear_checkpoint=clear_checkpoint)
        if single and prev.get("status") == "done":
            next_state["replaces_output_version"] = content_version(prev.get("output") or {})
        states[sid] = next_state
    if target:
        run["execution_scope"] = {"from_step_id": target, "single_step": single}
    run.update(status="running", current_step_id=None, error="", pause_reason="", paused_step_id="", paused_step_ids=[])
    action = "执行工作流"
    if target:
        action = f"单步执行 {target}" if single else f"执行 {target} 及下游步骤"
    return graph, scope, action


def attach_asset_to_step(run: dict[str, Any], step_id: str, fname: str, size: int, width: int, height: int) -> None:
    for st in run["workflow"]["steps"]:
        if st["id"] != step_id:
            continue
        if st["type"] == "asset_input":
            files = list(st["config"].get("asset_files") or [])
            if fname not in files:
                st["config"]["asset_files"] = [*files, fname]
                invalidate(run, WorkflowGraph(run["workflow"]["steps"]), {step_id})
        elif st["type"] == "web_asset_fetch":
            ss = run["step_states"].setdefault(step_id, {"status": "done", "output": {}})
            out = ss.setdefault("output", {})
            previous = content_version(out)
            imgs = [img for img in out.get("images") or [] if img.get("filename") != fname]
            imgs.append({
                "filename": fname,
                "source_url": "",
                "page_url": "",
                "title": "手动上传参考图",
                "bytes": size,
                "width": width,
                "height": height,
            })
            out["images"] = imgs
            out["count"] = len(imgs)
            ss["status"] = "done"
            ss["error"] = ""
            commit_manual_output(run, st, previous, source="bound")


def detach_asset_from_run(run: dict[str, Any], filename: str) -> None:
    changed = set()
    for st in run["workflow"]["steps"]:
        if st["type"] == "asset_input" and filename in (st["config"].get("asset_files") or []):
            st["config"]["asset_files"] = [f for f in st["config"]["asset_files"] if f != filename]
            changed.add(st["id"])
        ss = run["step_states"].get(st["id"])
        if ss and isinstance(ss.get("output"), dict) and isinstance(ss["output"].get("images"), list):
            kept = [img for img in ss["output"]["images"] if img.get("filename") != filename]
            if len(kept) != len(ss["output"]["images"]):
                previous = content_version(ss["output"])
                ss["output"].update(images=kept, count=len(kept))
                commit_manual_output(run, st, previous, source="bound")
    if changed:
        invalidate(run, WorkflowGraph(run["workflow"]["steps"]), changed)


class RunRepository:
    """Owns on-disk JSON persistence and asset storage under `<root>/workflows`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / "workflows"
        self.defs_path = self.dir / "definitions.json"
        self.runs_dir = self.dir / "runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def load_definitions(self) -> list[dict[str, Any]]:
        if not self.defs_path.exists():
            return []
        try:
            data = json.loads(self.defs_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                saved = [d for d in data if isinstance(d, dict) and d.get("id") and d.get("steps")][:WORKFLOWS_MAX]
                return [without_run_assets(upgrade_stored_workflow(d)) for d in saved]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def save_definitions(self, definitions: list[dict[str, Any]]) -> None:
        self.defs_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".definitions.", suffix=".json.tmp", dir=self.defs_path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(definitions, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.defs_path)
        finally:
            tmp.unlink(missing_ok=True)

    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.fullmatch(run_id or ""):
            raise ValueError("无效的运行 ID")
        return self.runs_dir / run_id

    def run_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "run.json"

    def create_run_dir(self, run_id: str) -> Path:
        d = self.run_dir(run_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "assets").mkdir(exist_ok=True)
        return d

    def assets_dir(self, run_id: str) -> Path:
        parent = self.run_dir(run_id)
        if not parent.is_dir():
            raise FileNotFoundError(f"Workflow run directory does not exist: {run_id}")
        d = parent / "assets"
        d.mkdir(exist_ok=True)
        return d

    def read_run(self, run_id: str) -> dict[str, Any] | None:
        try:
            p = self.run_file(run_id)
        except ValueError:
            return None
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("workflow"), dict):
            workflow = upgrade_stored_workflow(data["workflow"])
            states = data.setdefault("step_states", {})
            for step in workflow.get("steps", ()):
                if step["id"] not in states:
                    states[step["id"]] = pending_step()
        legacy_checkpoint = data.setdefault("paused_step_id", "")
        if not isinstance(data.get("paused_step_ids"), list):
            data["paused_step_ids"] = [legacy_checkpoint] if isinstance(legacy_checkpoint, str) and legacy_checkpoint else []
        return data

    def write_run(self, run: dict[str, Any], *, touch: bool = True, create: bool = False) -> Path:
        """Atomically persist `run.json` via unique temp file. Never recreates a deleted run directory unless `create=True`."""
        if touch:
            run["updated_at"] = int(time.time())
        p = self.run_file(run["id"])
        if create:
            p.parent.mkdir(parents=True, exist_ok=True)
        elif not p.parent.is_dir():
            raise FileNotFoundError(f"Workflow run directory was deleted: {run['id']}")
        fd, tmp_name = tempfile.mkstemp(prefix=".run.", suffix=".json.tmp", dir=p.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(run, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
        return p

    def delete_run_dir(self, run_id: str) -> bool:
        d = self.run_dir(run_id)
        if not d.exists():
            return False
        shutil.rmtree(d)
        return True

    def list_assets(self, run_id: str) -> list[dict[str, Any]]:
        parent = self.run_dir(run_id)
        if not parent.is_dir():
            return []
        adir = parent / "assets"
        if not adir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(adir.iterdir(), key=lambda x: x.stat().st_mtime):
            if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            w, h = probe_image_dimensions(p)
            items.append({
                "filename": p.name,
                "bytes": p.stat().st_size,
                "width": w,
                "height": h,
                "updated_at": int(p.stat().st_mtime),
            })
        return items

    def asset_path(self, run_id: str, filename: str) -> Path | None:
        if not ASSET_NAME_RE.fullmatch(filename or "") or ".." in filename or "/" in filename or "\\" in filename:
            return None
        try:
            p = self.run_dir(run_id) / "assets" / filename
        except ValueError:
            return None
        return p if p.is_file() and not p.is_symlink() else None

    def build_asset_thumbnail(self, run_id: str, filename: str) -> Path | None:
        from PIL import Image, ImageOps

        src = self.asset_path(run_id, filename)
        if src is None:
            return None
        dest = self.run_dir(run_id) / "thumbs" / (filename + ".jpg")
        if dest.is_file() and dest.stat().st_mtime_ns >= src.stat().st_mtime_ns:
            return dest
        dest.parent.mkdir(exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            with Image.open(src) as original:
                original.thumbnail((480, 480), Image.Resampling.LANCZOS)
                thumb = ImageOps.exif_transpose(original).convert("RGBA")
                background = Image.new("RGB", thumb.size, "white")
                background.paste(thumb, mask=thumb.getchannel("A"))
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            tmp.unlink(missing_ok=True)
            raise ValueError("素材无法解码为缩略图") from exc
        try:
            background.save(tmp, "JPEG", quality=82, optimize=True)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        return dest

    def probe_upload_image(self, data: bytes, *, step_id: str, label: str) -> tuple[str, str, int, int]:
        if len(data) < 32 or len(data) > web_assets.MAX_WEB_IMAGE_BYTES:
            raise ValueError(f"图片为空或超过 {web_assets.MAX_WEB_IMAGE_BYTES // 1048576}MB")
        ext = web_assets.image_extension(data)
        if not ext:
            raise ValueError("只接受 PNG、JPEG 或 WebP 图片")
        from PIL import Image, UnidentifiedImageError

        max_pixels = (
            min(50_000_000, Image.MAX_IMAGE_PIXELS)
            if isinstance(Image.MAX_IMAGE_PIXELS, int) and Image.MAX_IMAGE_PIXELS > 0
            else 50_000_000
        )
        try:
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                w, h = image.size
                if w <= 0 or h <= 0 or w * h > max_pixels:
                    raise ValueError("pixels")
                image.verify()
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                w, h = image.size
                if w <= 0 or h <= 0 or w * h > max_pixels:
                    raise ValueError("pixels")
                image.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("图片数据损坏或尺寸过大") from exc
        safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "", label or "asset")[:24] or "asset"
        digest = hashlib.sha256(step_id.encode() + b"\0" + data).hexdigest()
        return f"{safe_prefix}_{digest}{ext}", ext, int(w), int(h)

    def validate_upload_image(self, data: bytes, *, step_id: str, label: str) -> tuple[str, str]:
        fname, ext, _w, _h = self.probe_upload_image(data, step_id=step_id, label=label)
        return fname, ext


def normalize_paused_step_ids(
    steps: list[dict[str, Any]],
    raw_ids: Any,
    *,
    states: dict[str, Any] | None = None,
) -> list[str]:
    """Deduplicate checkpoint step IDs and order them by workflow step order."""
    wanted = {sid for sid in (raw_ids if isinstance(raw_ids, list) else []) if isinstance(sid, str) and sid}
    return [
        step["id"]
        for step in steps
        if step["id"] in wanted
        and (states is None or (states.get(step["id"]) or {}).get("status") == "done")
    ]


def format_pause_reason(steps: list[dict[str, Any]], checkpoint_ids: list[str]) -> str:
    names = {step["id"]: str(step.get("name") or step["id"]) for step in steps}
    targets = "、".join(f"「{names[sid]}」" for sid in checkpoint_ids if sid in names)
    if targets:
        return f"已在{targets}后暂停，请检查或编辑结果后继续"
    return "所选步骤已完成，可继续执行剩余步骤"


def finish_execution_state(
    run: dict[str, Any],
    scope: set[str],
    graph: WorkflowGraph,
    *,
    canceled: bool,
    paused_step_ids: list[str] | None = None,
) -> str:
    """Compute terminal/paused status & message for `run`, mutating `run` in place."""
    from ..logs import redact_secrets

    steps = run["workflow"]["steps"]
    states = run["step_states"]
    raw_checkpoints = run.get("paused_step_ids", []) if paused_step_ids is None else paused_step_ids
    ordered_checkpoints = normalize_paused_step_ids(steps, raw_checkpoints, states=states)
    pending = [sid for sid, state in states.items() if sid in scope and state["status"] == "pending"]
    failures = [
        f"步骤「{step['name']}」失败：{states[step['id']]['error']}"
        for step in steps
        if states[step["id"]]["status"] == "error"
    ]
    skipped = {sid for sid, state in states.items() if state["status"] == "skipped"}
    blocked = [
        f"{sid} ← {'、'.join(sorted(sources))}"
        for sid in pending
        if (sources := graph.parents[sid] & skipped)
    ]
    if not pending and all(states[sid]["status"] in {"done", "skipped"} for sid in scope):
        run.pop("execution_scope", None)
    if canceled:
        status, message = "canceled", "工作流已终止"
    elif failures:
        status, message = "error", "。".join(failures)
    elif blocked:
        status, message = "error", f"以下步骤依赖已禁用的上游：{'；'.join(blocked)}"
    elif pending and not ordered_checkpoints:
        status, message = "error", f"以下步骤无法继续执行：{'、'.join(sorted(pending))}"
    elif all(s["status"] in {"done", "skipped"} for s in states.values()):
        status, message = "done", "工作流全部步骤执行完成！"
    else:
        status = "paused"
        message = format_pause_reason(steps, ordered_checkpoints)
    checkpoint_ids = ordered_checkpoints if status == "paused" else []
    message = redact_secrets(message)
    run.update(
        status=status,
        error=message if status == "error" else "",
        pause_reason=message if status == "paused" else "",
        paused_step_id=checkpoint_ids[0] if checkpoint_ids else "",
        paused_step_ids=checkpoint_ids,
        current_step_id=None,
    )
    return message


def stage_uploaded_asset(
    repo: RunRepository,
    run_id: str,
    data: bytes,
    fname: str,
) -> Path:
    """Write and fsync validated upload bytes into a temp file inside the run's assets dir (call UNLOCKED)."""
    dest = repo.assets_dir(run_id) / fname
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def publish_uploaded_asset(
    repo: RunRepository,
    run: dict[str, Any],
    run_id: str,
    staged_tmp: Path | None,
    fname: str,
    size: int,
    width: int,
    height: int,
    step_id: str,
) -> tuple[dict[str, Any], bool]:
    """Atomically install a pre-staged upload file and attach to `step_id` if provided (no write/fsync under lock)."""
    if step_id and not any(
        s["id"] == step_id and s["type"] in {"asset_input", "web_asset_fetch"}
        for s in run["workflow"]["steps"]
    ):
        raise ValueError("请选择可接收素材的步骤")
    dest = repo.assets_dir(run_id) / fname
    if staged_tmp is not None:
        if not dest.exists():
            os.replace(staged_tmp, dest)
        else:
            staged_tmp.unlink(missing_ok=True)
    entry = {"filename": fname, "bytes": size, "width": width, "height": height, "source": "upload"}
    if step_id:
        attach_asset_to_step(run, step_id, fname, size, width, height)
        return entry, True
    return entry, False


def save_uploaded_asset(
    repo: RunRepository,
    run: dict[str, Any],
    run_id: str,
    data: bytes,
    fname: str,
    ext: str,
    step_id: str,
) -> tuple[dict[str, Any], bool]:
    """Convenience helper for standalone callers; WorkflowEngine stages outside its state lock."""
    if step_id and not any(
        s["id"] == step_id and s["type"] in {"asset_input", "web_asset_fetch"}
        for s in run["workflow"]["steps"]
    ):
        raise ValueError("请选择可接收素材的步骤")
    staged_tmp = stage_uploaded_asset(repo, run_id, data, fname)
    try:
        w, h = probe_image_dimensions(staged_tmp)
        entry, dirty = publish_uploaded_asset(repo, run, run_id, staged_tmp, fname, len(data), w, h, step_id)
        staged_tmp = None
        return entry, dirty
    finally:
        if staged_tmp is not None:
            staged_tmp.unlink(missing_ok=True)


def recover_interrupted_runs(repo: RunRepository, write_fn: Callable[[dict[str, Any]], None]) -> dict[str, tuple[int, dict[str, Any]]]:
    """Pause any runs left in `running` state at startup and index paused runs."""
    paused: dict[str, tuple[int, dict[str, Any]]] = {}
    for d in repo.runs_dir.iterdir():
        if not d.is_dir() or not RUN_ID_RE.fullmatch(d.name):
            continue
        run = repo.read_run(d.name)
        if not run:
            continue
        interrupted = run.get("status") == "running"
        if interrupted:
            run["status"] = "paused"
            run["current_step_id"] = None
            run["paused_step_id"] = ""
            run["paused_step_ids"] = []
            run["pause_reason"] = "服务重启，工作流已暂停，可点击「继续」恢复执行"
            for sid, state in run.get("step_states", {}).items():
                if state.get("status") == "running":
                    run["step_states"][sid] = resume_step(state)
        if reconcile_saved_results(run) or interrupted:
            write_fn(run)
        elif run.get("status") == "paused":
            paused[run["id"]] = (repo.run_file(run["id"]).stat().st_mtime_ns, run_summary(run))
    return paused


def list_run_summaries(repo: RunRepository) -> list[dict[str, Any]]:
    """Return the newest `RUNS_MAX` persisted run summaries."""
    out: list[dict[str, Any]] = []
    for d in repo.runs_dir.iterdir():
        if not d.is_dir() or not RUN_ID_RE.fullmatch(d.name):
            continue
        run = repo.read_run(d.name)
        if run:
            out.append(run_summary(run))
    out.sort(key=lambda r: r.get("updated_at") or 0, reverse=True)
    return out[:RUNS_MAX]
