"""Per-invocation effects. Turn history is a consumer, never an event source."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .tool_schema import tool_meta, tool_produces_operation, tool_stages_composer


@dataclass(slots=True)
class ToolEffects:
    refresh_run: bool = False
    refresh_library: bool = False
    run_updated: list[dict] = field(default_factory=list)
    created_run_id: str | None = None
    open_run_id: str | None = None
    promoted_run_id: str | None = None
    run_request: dict | None = None
    mask_editor: dict | None = None
    proposal_id: str | None = None
    operation: dict | None = None
    composer_patch: dict | None = None

    def created(self, run_id: str, initial_id: str | None, *, promoted=False) -> None:
        self.created_run_id = run_id
        self.refresh_library = True
        if run_id != initial_id:
            self.open_run_id = run_id
        if promoted:
            self.promoted_run_id = run_id
            self.refresh_run = True

    def apply_declared_outputs(self, name: str, args: dict, value: Any) -> None:
        """Only project fields the tool registry declares as deliverable."""
        if not isinstance(value, dict):
            return
        meta = tool_meta(name)
        if meta and meta.produces_proposal:
            self.proposal_id = value.get("proposal_id")
        if tool_produces_operation(name, args):
            self.operation = deepcopy(value.get("operation"))
        if tool_stages_composer(name, args):
            self.composer_patch = deepcopy(value.get("composer_patch"))

    def updates(self) -> dict:
        return {
            **({"run_updated": self.run_updated} if self.run_updated else {}),
            **({"refresh_run": True} if self.refresh_run else {}),
            **({"refresh_library": True} if self.refresh_library else {}),
            **({"created_run_id": self.created_run_id} if self.created_run_id else {}),
            **({"open_run_id": self.open_run_id} if self.open_run_id else {}),
            **({"promoted_run_id": self.promoted_run_id} if self.promoted_run_id else {}),
        }

    def stream_event(self) -> dict:
        return {
            **self.updates(),
            **({"operations": [self.operation]} if self.operation is not None else {}),
            **({"composer_patch": self.composer_patch} if self.composer_patch is not None else {}),
            **({"_proposal_id": self.proposal_id} if self.proposal_id else {}),
        }


@dataclass(slots=True)
class ToolOutcome:
    value: Any
    effects: ToolEffects
    error_code: str | None = None

    def direct_reply(self) -> Any:
        """Host-only invocations have no foreground Studio turn to relay the effects."""
        if not isinstance(self.value, dict):
            return self.value
        return {
            **self.effects.updates(),
            **({"run_request": self.effects.run_request} if self.effects.run_request is not None else {}),
            **({"mask_editor": self.effects.mask_editor} if self.effects.mask_editor is not None else {}),
            **self.value,
        }

    def apply_commit(self, saved: dict | None, receipt: dict | None, *, workflow_edit: bool) -> None:
        if saved:
            self.effects.refresh_run = self.effects.refresh_library = True
        if not workflow_edit or not receipt:
            return
        if receipt.get("editor_saved"):
            self.value.update(state="saved", saved=True, revision=receipt["editor_revision"])
            if saved:
                stale = [s["id"] for s in saved["workflow"]["steps"]
                         if saved["step_states"].get(s["id"], {}).get("stale")]
                if stale:
                    self.value["invalidated_steps"] = stale
        elif receipt.get("editor_saved") is False:
            self.error_code = receipt.get("editor_error_code") or "internal_error"
            self.value.update(saved=False, error_code=self.error_code)
            if receipt.get("editor_conflict"):
                self.value.update(state="conflict", conflict=True)
