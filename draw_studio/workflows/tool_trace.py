"""Canonical, ordered tool projections shared by live turns and persisted replay."""
from __future__ import annotations

import hashlib

TOOL_FIELDS = ("name", "op", "ok", "call_id", "code", "summary", "error")
RESULT_FIELDS = ("name", "op", "ok", "call_id", "code")


def call_identity(value: str) -> str:
    """Retain native ids. Oversized values must not collide on a common prefix."""
    value = value.strip()
    if len(value) <= 512:
        return value
    return "digest:" + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()


def merge_tool(base: dict, update: dict) -> dict:
    result = {**{k: v for k, v in base.items() if k in TOOL_FIELDS}, **update}
    if base.get("ok") is False and base.get("code") not in (None, "internal_error"):
        # Transport success may have delivered a structured command conflict.
        result.update(ok=False, code=base["code"])
    elif base.get("ok") is not None and update.get("ok") is None:
        result["ok"] = base["ok"]
    if result.get("ok") is True:
        result.pop("code", None)
        result.pop("error", None)
    return result


def append_or_update(items: list[dict], tool: dict) -> dict:
    """One position per call. Legacy id-less calls can repeat with identical names."""
    cid = tool.get("call_id")
    if cid:
        for index, prior in enumerate(items):
            if prior.get("call_id") == cid and prior.get("type") == tool.get("type"):
                items[index] = merge_tool(prior, tool)
                return items[index]
    items.append(tool)
    return tool
