"""The editor actions available to the workflow copilot during one conversation turn."""
from __future__ import annotations

from contextlib import nullcontext
import copy
import json
import re
import threading
import uuid

from pydantic import ValidationError

from ..errors import LlmError, StateConflict
from ..gallery import Store
from . import creative_service as creative
from .command_outcomes import ToolEffects, ToolOutcome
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
    OP_SCHEMA, OPERATIONS, STEP_TYPES, TEXT, TOOL_LABELS, TOOL_META, TOOLS, ToolMeta,
    _public_step_type, array, enum, integer, obj, tool_flushes_workflow_edits, tool_meta,
    tool_needs_mutation_lock, tool_produces_operation, tool_stages_composer,
)
from .watch import is_canceled

__all__ = [
    "BOOL", "BOUNDS", "CATALOG", "CONFIG_OPTIONS", "DRAFT_SIZE_MAX", "EDIT_OPS_MAX",
    "EditorTools", "GPU_IDS", "INFRA_CONFIG_FIELDS", "OP_SCHEMA", "OPERATIONS",
    "STEP_TYPES", "TEXT", "TOOL_LABELS", "TOOL_META", "TOOLS", "ToolMeta", "_apply", "_config_value",
    "_new_definition", "_number", "_parse_timestamp", "_public_step_type", "_text",
    "array", "editor_revision", "editor_value", "enum", "integer", "obj",
    "tool_flushes_workflow_edits", "tool_meta", "tool_needs_mutation_lock",
    "tool_produces_operation", "tool_stages_composer",
]


TOOL_CALL_LIMIT = 32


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
        self.initial_run_id, self.promoted_run_id = run_id, None
        self.run_id = run_id
        self.scope = scope or run_id or "once-" + uuid.uuid4().hex
        self.revision, self.workspace, self.selected_shot = revision, workspace, selected_shot
        self.composer, self.composer_client, self.run_request = composer, "", None
        self.lease, self.session_scope, self.edit_save_outcome = None, None, None
        self.target_kind: str | None = None
        self.target_id: str | None = None
        self.deleted_run_id: str | None = None
        self._editor_gen = self._persisted_gen = 0
        self.calls: list[str] = []
        self.proposal_ids: list[str] = []
        self.operation_ids: list[str] = []
        self.composer_patch = self.mask_editor = None
        self.run_updates: list[dict] = []
        self.refresh_run = self.refresh_library = False
        self.created_run_id: str | None = None
        self._managed_lifecycle: tuple[str, dict] | None = None
        self.cancel, self.writing_only, self.model = None, False, ""
        self.lock, self._mutation_lock = threading.RLock(), threading.RLock()

    def current_target(self) -> dict[str, str]:
        from .session_targets import session_target_dict

        with self.lock:
            workspace = self.workspace
            run_id = self.run_id
            target_kind = self.target_kind
            target_id = self.target_id
            deleted_run_id = self.deleted_run_id
        if workspace in ("image", "video"):
            return {"kind": workspace}
        if run_id and RUN_ID_RE.fullmatch(run_id):
            return {"kind": "workflow_run", "run_id": run_id}
        if deleted_run_id or target_kind == "none":
            return {"kind": "none"}
        if target_kind == "workflow_draft" and target_id:
            return session_target_dict("workflow_draft", target_id)
        draft_hex = self._resolve_draft_id()
        if draft_hex:
            return session_target_dict("workflow_draft", f"wr_{draft_hex}")
        return {"kind": "none"}

    def _rebase_managed_lifecycle(self, record: dict | None) -> None:
        with self.lock:
            if not record or not self._managed_lifecycle:
                return
            managed_rid, managed_value = self._managed_lifecycle
            if record.get("id") != managed_rid or record.get("id") != self.run_id:
                return
            if editor_value(record) != managed_value:
                self._managed_lifecycle = None
                return
            self.revision = editor_revision(record)
            if isinstance(self.edit_save_outcome, dict) and self.edit_save_outcome.get("editor_saved") is True:
                self.edit_save_outcome = {**self.edit_save_outcome, "editor_revision": self.revision}
            if record.get("status") != "running":
                self._managed_lifecycle = None

    def _run(self):
        with self.lock:
            rid = self.run_id
        run = self.runtime.workflows.get_run(rid) if rid else None
        if rid and not run:
            raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
        return run

    def context(self):
        return self._context(self._run())

    def _view(self, run):
        with self.lock:
            return run if run is not None and self.editor == self.original else copy.deepcopy(self.editor)

    def held_gpu_sessions(self) -> list[dict[str, str]]:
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
        held = self.held_gpu_sessions()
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

    def _context(self, run, *, explicit_run: bool = False):
        states = (run or {}).get("step_states", {})
        stages = {
            key: {"status": state.get("status"), "error": str(state.get("error") or "")[:500]}
            for key, state in states.items()
        }
        with self.lock:
            is_other = explicit_run and run is not None and run.get("id") != self.run_id
            selected = "" if is_other else self.selected
            selected_shot = None if is_other else self.selected_shot
            editor_snap = copy.deepcopy(self.editor)
            view_src = run if (is_other or (run is not None and self.editor == self.original)) else editor_snap
        output = states.get(selected, {}).get("output")
        view = copy.deepcopy(editor_value(view_src))
        for step in view["steps"]:
            if isinstance(step.get("config"), dict):
                step["config"] = {k: v for k, v in step["config"].items() if k not in INFRA_CONFIG_FIELDS}
        return {
            **view,
            "selected_step": selected,
            "selected_shot": selected_shot,
            "revision": editor_revision(run or editor_snap),
            "selected_output": json.dumps(output, ensure_ascii=False)[:4000] if output else "",
            "status": (run or {}).get("status", "draft"),
            "pause_reason": (run or {}).get("pause_reason") or "",
            "error": (run or {}).get("error") or "",
            "step_states": stages,
        }

    def _valid_run_request(self, request, *, steps: list[dict] | None = None):
        if steps is None:
            with self.lock:
                steps = copy.deepcopy(self.editor["workflow"]["steps"])
        enabled = any(step["enabled"] and request["step_id"] in ("", step["id"]) for step in steps)
        return enabled and not WorkflowGraph(steps).issues

    def _auto_confirm_needs_gpu(self, run: dict | None, sid: str, single_step: bool, *, steps: list[dict] | None = None) -> list[dict]:
        if steps is None:
            with self.lock:
                steps = copy.deepcopy(self.editor["workflow"]["steps"])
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
        with self.lock:
            if self.run_id or self.deleted_run_id or self.target_kind == "none":
                return None
            if (
                self.target_kind == "workflow_draft"
                and isinstance(self.target_id, str)
                and RUN_ID_RE.fullmatch(self.target_id)
            ):
                return self.target_id.removeprefix("wr_")
            scope_key = self.scope
        if isinstance(scope_key, str) and scope_key.startswith("as_"):
            store = getattr(self.runtime, "harness_store", None)
            if store is not None:
                sess = store.get_session(scope_key)
                if sess:
                    tgt = sess.get("target")
                    if (
                        isinstance(tgt, dict)
                        and tgt.get("kind") == "workflow_draft"
                        and isinstance(tgt.get("draft_id"), str)
                        and RUN_ID_RE.fullmatch(tgt["draft_id"])
                    ):
                        return tgt["draft_id"].removeprefix("wr_")
                    if isinstance(sess.get("scope"), str):
                        scope_key = sess["scope"]
        if isinstance(scope_key, str) and RUN_ID_RE.fullmatch(scope_key):
            return scope_key.removeprefix("wr_")
        return None

    def final_run_request(self):
        with self.lock:
            if self.run_request and not self._valid_run_request(self.run_request, steps=self.editor["workflow"]["steps"]):
                self.run_request = None
            return copy.deepcopy(self.run_request)

    def flush_saved_edits(
        self, *, runtime=None, ephemeral: bool = False, raise_on_error: bool = False,
        require_revision: bool = False, snapshot_revision: str | None = None, can_persist=None,
    ) -> tuple[dict | None, dict | None]:
        """Persist staged saved-run edits outside `self.lock` with CAS revision guard."""
        workflows = getattr(runtime if runtime is not None else self.runtime, "workflows", None)
        if workflows is None or not callable(getattr(workflows, "update_run_config", None)):
            with self.lock:
                return None, (dict(self.edit_save_outcome) if isinstance(self.edit_save_outcome, dict) else None)
        with self._mutation_lock:
            with self.lock:
                run_id = self.run_id
                if not run_id:
                    return None, None
                if self.editor == self.original:
                    if isinstance(self.edit_save_outcome, dict) and self.edit_save_outcome.get("editor_saved") is False:
                        self.edit_save_outcome = (
                            {"editor_saved": True, "editor_conflict": False, "editor_revision": self.revision, "editor_error_code": None}
                            if self._persisted_gen > 0 and self.revision is not None else None
                        )
                    return None, (dict(self.edit_save_outcome) if isinstance(self.edit_save_outcome, dict) else None)
                if self._editor_gen <= self._persisted_gen:
                    self._editor_gen = self._persisted_gen + 1
                gen = self._editor_gen
                expected_snapshot = copy.deepcopy(self.editor)
                rev = self.revision if self.revision is not None else snapshot_revision
            if (ephemeral or require_revision) and rev is None:
                raise HarnessError("revision_conflict")
            if can_persist is not None and not can_persist():
                with self.lock:
                    return None, (dict(self.edit_save_outcome) if isinstance(self.edit_save_outcome, dict) else None)
            patch = {"topic": expected_snapshot["topic"], "workflow": copy.deepcopy(expected_snapshot["workflow"])}
            if rev is not None:
                patch["if_revision"] = rev
            try:
                saved_run = workflows.update_run_config(run_id, patch)
            except (HarnessError, Exception) as exc:
                if ephemeral or raise_on_error:
                    raise
                err_code = exc.code if isinstance(exc, HarnessError) else "internal_error"
                with self.lock:
                    if self.run_id == run_id and self._editor_gen == gen and gen > self._persisted_gen:
                        self.edit_save_outcome = {"editor_saved": False, "editor_conflict": err_code == "revision_conflict", "editor_revision": None, "editor_error_code": err_code}
                    return None, (dict(self.edit_save_outcome) if isinstance(self.edit_save_outcome, dict) else None)
            new_rev = editor_revision(saved_run)
            with self.lock:
                if self.run_id == run_id and gen > self._persisted_gen:
                    self._persisted_gen, self.original, self.revision = gen, expected_snapshot, new_rev
                    self.refresh_run = self.refresh_library = True
                    self.edit_save_outcome = {"editor_saved": True, "editor_conflict": False, "editor_revision": new_rev, "editor_error_code": None}
                return saved_run, (dict(self.edit_save_outcome) if isinstance(self.edit_save_outcome, dict) else None)

    def call(self, name: str, args: dict, *, cancel=None):
        return self.execute(name, args, cancel=cancel).value

    def execute(
        self, name: str, args: dict, *, cancel=None, commit=False, ephemeral=False,
        snapshot_revision: str | None = None,
    ) -> ToolOutcome:
        """A command owns its effects, even when a read and a write overlap."""
        effects = ToolEffects()
        with (self._mutation_lock if tool_needs_mutation_lock(name, args) else nullcontext()):
            try:
                value = self._validated_call(name, args, cancel, effects)
                effects.apply_declared_outputs(name, args, value)
                result = ToolOutcome(value, effects)
                if commit and tool_flushes_workflow_edits(name, args):
                    saved, receipt = self.flush_saved_edits(
                        ephemeral=ephemeral, raise_on_error=ephemeral,
                        require_revision=ephemeral, snapshot_revision=snapshot_revision,
                    )
                    result.apply_commit(saved, receipt, workflow_edit=name == "studio_edit_workflow")
                return result
            finally:
                with self.lock:
                    self.refresh_run |= effects.refresh_run
                    self.refresh_library |= effects.refresh_library
                    self.run_updates.extend(copy.deepcopy(effects.run_updated))

    def _validated_call(self, name: str, args: dict, cancel, effects: ToolEffects):
        try:
            return self._call(name, args, cancel, effects)
        except ValidationError as exc:
            meta = tool_meta(name)
            prefix = meta.validation_prefix if meta else ()
            raise validation_error(
                exc.errors(include_input=False),
                prefix=prefix,
                next_step="修正工具参数后重新调用，可先查 studio_get_catalog 或 studio_list_nodes 确认枚举与边界",
            ) from exc
        except StateConflict as exc:
            is_running_this = bool(self.run_id and getattr(self.runtime.workflows, "_active_run_id", None) == self.run_id)
            code = exc.code if exc.code in ("running_locked", "busy", "revision_conflict", "session_busy") else (
                "running_locked" if is_running_this else "busy"
            )
            raise HarnessError(code, message=str(exc) or None, details=exc.details or None) from exc
        except LlmError as exc:
            code = exc.code if exc.code in ("host_disconnected", "model_unconfigured", "model_error", "invalid_argument") else "model_error"
            raise HarnessError(code, status=exc.status, message=str(exc) or None, details=exc.details or None) from exc
        except ValueError as exc:
            raise HarnessError("invalid_argument", details={"reason": str(exc)}) from exc

    def _format_run_status(self, rid: str, current: dict, offset: int) -> dict:
        return format_run_status(self.runtime.workflows, rid, current, offset)

    def _watch_run(self, rid: str, offset: int, wait_until: str, timeout_ms: int, *, cancel=None) -> dict:
        return watch_run_tool(self, rid, offset, wait_until, timeout_ms, cancel=cancel)

    def _call(self, name: str, args: dict, cancel, effects: ToolEffects):
        with self.lock:
            if is_canceled(cancel, self.cancel):
                raise HarnessError("turn_stopped")
            if self.writing_only:
                raise HarnessError("invalid_argument", message="请直接在本轮回复中写成稿。", details={"reason": "当前回合仅用于撰写候选稿"})
            if name not in TOOLS:
                raise ValueError("未知工具")
            if len(self.calls) >= TOOL_CALL_LIMIT:
                raise HarnessError("tool_limit_reached")
            self.calls.append(name)
            spec = TOOLS[name][1]
            if not isinstance(args, dict):
                raise invalid_argument("工具参数需要 JSON 对象", "args", next_step="传入合法 JSON 对象参数")
            unexpected = args.keys() - spec["properties"].keys()
            missing = set(spec["required"]) - args.keys()
            if unexpected or missing:
                hint = "创作参数请放在 spec 对象内" if name == "studio_generation" and unexpected else ""
                next_step = (
                    "把创作字段移入 spec 对象并保留 op 顶层字段"
                    if name == "studio_generation" and unexpected
                    else "按该工具 schema 补全必填字段并移除未声明字段"
                )
                raise invalid_argument("有未识别或缺少的工具字段", *sorted(unexpected | missing), hint=hint, next_step=next_step)

        # Execute all engine/storage/service operations outside leaf `self.lock`.
        if name == "studio_jobs" and args.get("op") == "watch":
            return creative.jobs(self, creative.JobAction.model_validate(args), cancel=cancel)
        if name == "studio_run_status" and args.get("op") == "watch" and "wait_until" in args:
            rid = self._target_run(args)
            offset = _number(args.get("log_offset", 0), "日志偏移", integer=True, bounds=(0, 2**31 - 1))
            wait_until = args["wait_until"]
            if wait_until not in ("terminal", "paused_or_terminal", "changed"):
                raise ValueError("wait_until 取值无效")
            timeout_ms = _number(args.get("timeout_ms", 15_000), "等待超时", integer=True, bounds=(0, 60_000))
            return self._watch_run(rid, offset, wait_until, timeout_ms, cancel=cancel)
        if name == "studio_list_nodes":
            if "step_type" in args and "step_types" in args:
                raise invalid_argument("step_type 与 step_types 请二选一", "step_type", "step_types")
            detail = args.get("detail", "full")
            if detail not in ("full", "summary"):
                raise invalid_argument("detail 仅支持 full 或 summary", "detail")
            fmt = (lambda s: {"type": s["type"], "name": s["label"], "label": s["label"], "hint": s["hint"]}) if detail == "summary" else _public_step_type
            if "step_type" in args:
                kind = args["step_type"]
                if not isinstance(kind, str) or kind not in STEP_TYPES:
                    raise invalid_argument(f"节点类型不存在，可选：{', '.join(STEP_TYPES)}", "step_type")
                return fmt(STEP_TYPES[kind])
            if "step_types" in args:
                kinds = args["step_types"]
                if not isinstance(kinds, list) or not 1 <= len(kinds) <= len(STEP_TYPES) or not all(isinstance(k, str) and k in STEP_TYPES for k in kinds):
                    raise invalid_argument(f"step_types 需为 1–{len(STEP_TYPES)} 个有效节点类型（可选：{', '.join(STEP_TYPES)}）", "step_types")
                return [fmt(STEP_TYPES[k]) for k in dict.fromkeys(kinds)]
            return [fmt(s) for s in STEP_CATALOG]

        run = self._run()
        self._rebase_managed_lifecycle(run)
        if name not in ("studio_read_workflow", "studio_edit_workflow", "studio_request_run"):
            return self._creative(name, args, run, effects)
        if name == "studio_read_workflow":
            if "run_id" in args:
                rid = self._target_run(args)
                target_run = self.runtime.workflows.get_run(rid)
                if not target_run:
                    raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
                return self._context(target_run, explicit_run=True)
            self._require_workflow()
            return self._context(run)
        self._require_workflow()
        if run and run["status"] == "running":
            raise HarnessError("running_locked")
        if name == "studio_request_run":
            return request_run_tool(self, args, run, effects)
        return self._edit_workflow(args)

    def _edit_workflow(self, args: dict) -> dict:
        return edit_workflow_tool(self, args)

    def _target_run(self, args):
        with self.lock:
            default_rid = self.run_id
        rid = args.get("run_id", default_rid)
        if not isinstance(rid, str) or not RUN_ID_RE.fullmatch(rid):
            raise ValueError("需要有效的运行记录")
        return rid

    def _target_step(self, args, *, required=False):
        with self.lock:
            default_step = self.selected
        step = args.get("step_id", default_step)
        if not step and not required and "step_id" not in args:
            return None
        if not isinstance(step, str) or not STEP_ID_RE.fullmatch(step):
            raise ValueError("需要有效的步骤")
        return step

    def _require_workflow(self):
        with self.lock:
            workspace = self.workspace
        if workspace != "workflow":
            raise invalid_argument(
                f"此工具需要 workflow 工作区，当前为 {workspace}",
                "workspace",
                hint="用 studio_read_context 读取当前创作台的完整 prompt 和 negative",
                next_step="调用 studio_read_context({}) 或使用 studio_generation / studio_references 操作当前创作台",
            )

    def _creative(self, name: str, args: dict, run: dict | None, effects: ToolEffects):
        runtime, engine = self.runtime, self.runtime.workflows
        if name == "studio_read_context":
            return read_context_payload(self, run)
        if name == "studio_get_catalog":
            if "section" in args and "sections" in args:
                raise invalid_argument("section 与 sections 请二选一", "section", "sections")
            if "sections" in args:
                secs = args["sections"]
                if not isinstance(secs, list) or not 1 <= len(secs) <= len(CATALOG) or not all(isinstance(s, str) and s in CATALOG for s in secs):
                    raise invalid_argument(f"sections 需为 1–{len(CATALOG)} 个有效分区（可选：{', '.join(CATALOG)}）", "sections")
                return {s: CATALOG[s] for s in dict.fromkeys(secs)}
            section = args.get("section", "all")
            if section == "all":
                return dict(CATALOG)
            if not isinstance(section, str) or section not in CATALOG:
                raise ValueError("目录分区无效")
            return CATALOG[section]
        if name == "studio_list_templates":
            data = engine.list_workflows()
            return [
                {key: item[key] for key in ("id", "name", "description", "builtin") if key in item}
                | {
                    "step_count": len(item["steps"]),
                    "steps": [{"id": s["id"], "type": s["type"], "name": s.get("name", "")} for s in item["steps"]],
                }
                for item in [*data["builtin"], *data["custom"]]
            ]
        if name == "studio_manage_template":
            return manage_template(self, args, effects)
        if name == "studio_list_runs":
            limit = _number(args.get("limit", 20), "数量", integer=True, bounds=(1, 40))
            keys = ("id", "workflow_name", "topic", "status", "pause_reason", "error",
                    "current_step_id", "done_steps", "total_steps", "final_round_id", "updated_at")
            return [{k: item[k] for k in keys if k in item} for item in engine.list_runs()[:limit]]
        if name == "studio_create_draft":
            return create_draft_run(self, args, effects)
        if name == "studio_validate_workflow":
            if "run_id" in args:
                rid = self._target_run(args)
                target_run = engine.get_run(rid)
                if not target_run:
                    raise HarnessError("not_found", details={"reason": "run_not_found", "run_id": rid})
                return validate_workflow(runtime, rid, target_run["workflow"])
            self._require_workflow()
            return self._validate(self._view(run)["workflow"])
        if name == "studio_manage_run_assets":
            return manage_run_assets(self, args, effects)
        if name == "studio_read_shots":
            return {"shots": read_shots(runtime, self._target_run(args), self._target_step(args) if "step_id" in args else None)}
        if name == "studio_rewrite_prompt":
            return self._rewrite(args)
        if name == "studio_apply_shot_edits":
            return apply_shots_tool(self, args, effects)
        if name == "studio_undo_change":
            undo_id = _text(args["undo_id"], "撤销", 48)
            if not re.fullmatch(r"un_[a-f0-9]{24}", undo_id):
                raise ValueError("撤销记录无效")
            return self._track_write(undo_change(runtime, undo_id, scope=self.scope), effects)
        if name == "studio_run_status":
            return handle_run_status(self, args, effects)
        if name == "studio_find_assets":
            return find_assets_page(runtime, args)
        if name == "studio_edit_media":
            result = creative.edit_media(runtime, creative.MediaEdit.model_validate(args))
            effects.refresh_library = True
            return result
        if name == "studio_prepare_mask":
            return creative.prepare_mask(self, args, effects)
        if name == "studio_references":
            data = creative.ReferencesAction.model_validate(args)
            result = creative.references(runtime, data)
            for entry in [*result["items"], result["first"], result["last"], result.get("video")]:
                source = entry.get("source") if entry else None
                if isinstance(source, str) and source.startswith("round:"):
                    rid = source.removeprefix("round:")
                    if Store.valid_id(rid):
                        entry["round_id"] = rid
            if data.op != "read":
                effects.refresh_library = True
                if patch := creative.sync_references_composer(self, data, result):
                    result["composer_patch"] = patch
            return result
        if name == "studio_library_actions":
            result = creative.library_action(runtime.store, creative.LibraryAction.model_validate(args))
            if args["op"] != "list_trash":
                effects.refresh_library = True
            return result
        if name == "studio_presets":
            result = creative.presets(runtime, args)
            if args.get("op") in ("save", "delete"):
                effects.refresh_library = True
            return result
        if name == "studio_generation":
            return creative.generation(self, args)
        if name == "studio_jobs":
            return creative.jobs(self, creative.JobAction.model_validate(args))
        if name == "studio_inspect_asset":
            return inspect_asset(runtime, args["round_id"])
        raise ValueError(f"未知工具：{name}")

    def _validate(self, workflow):
        with self.lock:
            rid = self.run_id
        return validate_workflow(self.runtime, rid, workflow)

    def _asset_snapshot(self, before, saved, change, effects: ToolEffects, step_id=None):
        with self.lock:
            if before["id"] != self.run_id:
                return
            if self.revision is None or editor_revision(before) == self.revision:
                self.revision = editor_revision(saved)
                if isinstance(self.edit_save_outcome, dict) and self.edit_save_outcome.get("editor_saved") is True:
                    self.edit_save_outcome = {**self.edit_save_outcome, "editor_revision": self.revision}
            for snapshot in (self.original, self.editor):
                for step in snapshot["workflow"]["steps"]:
                    if step["type"] == "asset_input" and (not step_id or step_id == step["id"]):
                        step["config"] = change(step["config"])
            effects.refresh_run = True

    def _rewrite(self, args):
        return rewrite_prompt_tool(self, args)

    def _track_write(self, result, effects: ToolEffects):
        with self.lock:
            if result["run_updated"]["changes"]:
                effects.run_updated.append(copy.deepcopy(result["run_updated"]))
                if result["run_updated"]["run_id"] == self.run_id:
                    effects.refresh_run = True
            if result["proposal"]:
                self.proposal_ids.append(result["proposal"]["proposal_id"])
        return {key: result[key] for key in ("applied", "conflicts", "undo_id")}
