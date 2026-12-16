"""The editor actions available to the workflow copilot during one conversation turn."""
from __future__ import annotations

import copy
import json
import re
import threading
import uuid

from pydantic import ValidationError

from ..errors import LlmError, StateConflict
from ..gallery import Store
from . import creative_service as creative
from .definitions import STEP_CATALOG, STEP_ID_RE
from .editor_mutations import (
    _apply,
    _config_value,
    _new_definition,
    _number,
    _parse_timestamp,
    _text,
    apply_shots_tool,
    create_draft_run,
    edit_workflow_tool,
    editor_revision,
    editor_value,
    find_assets_page,
    format_run_status,
    handle_run_status,
    inspect_asset,
    manage_run_assets,
    manage_template,
    read_context_payload,
    request_run_tool,
    rewrite_prompt_tool,
    validate_workflow,
    watch_run_tool,
)
from .engine import RUN_ID_RE
from .graph import INFRA_CONFIG_FIELDS, WorkflowGraph
from .harness_errors import HarnessError, invalid_argument, validation_error
from .shot_service import read_shots, undo_change
from .tool_schema import (
    BOOL, BOUNDS, CATALOG, CONFIG_OPTIONS, DRAFT_SIZE_MAX, EDIT_OPS_MAX, GPU_IDS,
    OP_SCHEMA, OPERATIONS, STEP_TYPES, TEXT, TOOL_LABELS, TOOLS,
    _public_step_type, array, enum, integer, obj,
)
from .watch import is_canceled

__all__ = [
    "BOOL", "BOUNDS", "CATALOG", "CONFIG_OPTIONS", "DRAFT_SIZE_MAX", "EDIT_OPS_MAX",
    "EditorTools", "GPU_IDS", "INFRA_CONFIG_FIELDS", "OP_SCHEMA", "OPERATIONS",
    "STEP_TYPES", "TEXT", "TOOL_LABELS", "TOOLS", "_apply", "_config_value",
    "_new_definition", "_number", "_parse_timestamp", "_public_step_type", "_text",
    "array", "editor_revision", "editor_value", "enum", "integer", "obj",
]


class EditorTools:
    """Thin façade executing agent tool calls against the active workflow/creative editor."""

    def __init__(
        self,
        runtime,
        snapshot: dict,
        *,
        selected: str = "",
        run_id: str | None = None,
        scope=None,
        revision=None,
        workspace="workflow",
        selected_shot=None,
        composer=None,
    ):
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
        stages = {
            key: {"status": state.get("status"), "error": str(state.get("error") or "")[:500]}
            for key, state in states.items()
        }
        output = states.get(self.selected, {}).get("output")
        view = copy.deepcopy(editor_value(self._view(run)))
        for step in view["steps"]:
            if isinstance(step.get("config"), dict):
                step["config"] = {k: v for k, v in step["config"].items() if k not in INFRA_CONFIG_FIELDS}
        return {
            **view,
            "selected_step": self.selected,
            "selected_shot": self.selected_shot,
            "revision": editor_revision(run or self.editor),
            "selected_output": json.dumps(output, ensure_ascii=False)[:4000] if output else "",
            "status": (run or {}).get("status", "draft"),
            "pause_reason": (run or {}).get("pause_reason") or "",
            "error": (run or {}).get("error") or "",
            "step_states": stages,
        }

    def _valid_run_request(self, request):
        steps = self.editor["workflow"]["steps"]
        enabled = any(step["enabled"] and request["step_id"] in ("", step["id"]) for step in steps)
        return enabled and not WorkflowGraph(steps).issues

    def _auto_confirm_needs_gpu(self, run: dict | None, sid: str, single_step: bool) -> list[dict]:
        steps = self.editor["workflow"]["steps"]
        scope = ({sid} if single_step else WorkflowGraph(steps).descendants({sid})) if sid else {s["id"] for s in steps}
        if run and not sid:
            states = run.get("step_states") or {}
            finished = {
                s["id"]
                for s in steps
                if states.get(s["id"], {}).get("status") == ("done" if s.get("enabled", True) else "skipped")
            }
            if finished != scope:
                scope = scope - finished
        return [
            step
            for step in steps
            if step["id"] in scope and step.get("enabled", True) and step.get("type") in ("image_gen", "video_gen")
        ]

    def _resolve_draft_id(self) -> str | None:
        if self.run_id:
            return None
        scope_key = self.scope
        if isinstance(scope_key, str) and scope_key.startswith("as_"):
            store = getattr(self.runtime, "harness_store", None)
            if store is not None:
                sess = store.get_session(scope_key)
                if sess and isinstance(sess.get("scope"), str):
                    scope_key = sess["scope"]
        if isinstance(scope_key, str) and RUN_ID_RE.fullmatch(scope_key):
            return scope_key.removeprefix("wr_")
        return None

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
        except StateConflict as exc:
            is_running_this = bool(self.run_id and getattr(self.runtime.workflows, "_active_run_id", None) == self.run_id)
            raise HarnessError("running_locked" if is_running_this else "busy", message=str(exc) or None) from exc
        except LlmError as exc:
            raise HarnessError("model_error", message=str(exc) or None) from exc
        except ValueError as exc:
            raise HarnessError("invalid_argument", details={"reason": str(exc)}) from exc

    def _format_run_status(self, rid: str, current: dict, offset: int) -> dict:
        return format_run_status(self.runtime.workflows, rid, current, offset)

    def _watch_run(self, rid: str, offset: int, wait_until: str, timeout_ms: int, *, cancel=None) -> dict:
        return watch_run_tool(self, rid, offset, wait_until, timeout_ms, cancel=cancel)

    def _call(self, name: str, args: dict, cancel):
        watch_job = None
        watch_run = None
        with self.lock:
            if is_canceled(cancel, self.cancel):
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
                    return self._request_run(args, run)
                return self._edit_workflow(args)
        if watch_job is not None:
            return creative.jobs(self, watch_job, cancel=cancel)
        return self._watch_run(*watch_run, cancel=cancel)

    def _request_run(self, args: dict, run: dict | None) -> dict:
        return request_run_tool(self, args, run)

    def _edit_workflow(self, args: dict) -> dict:
        return edit_workflow_tool(self, args)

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
            raise invalid_argument(
                f"此工具需要 workflow 工作区，当前为 {self.workspace}",
                "workspace",
                hint="用 studio_read_context 读取当前创作台的完整 prompt 和 negative",
            )

    def _creative(self, name: str, args: dict, run: dict | None):
        runtime, engine = self.runtime, self.runtime.workflows
        if name == "studio_read_context":
            return read_context_payload(self, run)
        if name == "studio_get_catalog":
            section = args["section"]
            if not isinstance(section, str) or section not in CATALOG:
                raise ValueError("目录分区无效")
            return CATALOG[section]
        if name == "studio_list_templates":
            data = engine.list_workflows()
            return [
                {key: item[key] for key in ("id", "name", "description", "builtin") if key in item}
                | {"step_count": len(item["steps"])}
                for item in [*data["builtin"], *data["custom"]]
            ]
        if name == "studio_manage_template":
            return manage_template(self, args)
        if name == "studio_list_runs":
            limit = _number(args.get("limit", 20), "数量", integer=True, bounds=(1, 40))
            keys = ("id", "workflow_name", "topic", "status", "pause_reason", "error",
                    "current_step_id", "done_steps", "total_steps", "final_round_id", "updated_at")
            return [{k: item[k] for k in keys if k in item} for item in engine.list_runs()[:limit]]
        if name == "studio_create_draft":
            return create_draft_run(self, args)
        if name == "studio_validate_workflow":
            self._require_workflow()
            return self._validate(self._view(run)["workflow"])
        if name == "studio_manage_run_assets":
            return self._assets(args)
        if name == "studio_read_shots":
            return {"shots": read_shots(runtime, self._target_run(args), self._target_step(args) if "step_id" in args else None)}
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
            return handle_run_status(self, args)
        if name == "studio_find_assets":
            return find_assets_page(runtime, args)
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
        if name == "studio_inspect_asset":
            return inspect_asset(runtime, args["round_id"])
        raise ValueError(f"未知工具：{name}")

    def _validate(self, workflow):
        return validate_workflow(self.runtime, self.run_id, workflow)

    def _assets(self, args):
        return manage_run_assets(self, args)

    def _asset_snapshot(self, before, saved, change, step_id=None):
        if before["id"] != self.run_id:
            return
        if self.revision is None or editor_revision(before) == self.revision:
            self.revision = editor_revision(saved)
        for snapshot in (self.original, self.editor):
            for step in snapshot["workflow"]["steps"]:
                if step["type"] == "asset_input" and (not step_id or step_id == step["id"]):
                    step["config"] = change(step["config"])
        self.refresh_run = True

    def _rewrite(self, args):
        return rewrite_prompt_tool(self, args)

    def _apply_shots(self, args):
        return apply_shots_tool(self, args)

    def _track_write(self, result):
        if result["run_updated"]["changes"]:
            self.run_updates.append(result["run_updated"])
            self.refresh_run |= result["run_updated"]["run_id"] == self.run_id
        if result["proposal"]:
            self.proposal_ids.append(result["proposal"]["proposal_id"])
        return {key: result[key] for key in ("applied", "conflicts", "undo_id")}
