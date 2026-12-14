"""Error contract shared by the workflow agent's HTTP, tool and stream adapters."""
from __future__ import annotations

import re
from typing import Literal, get_args

from pydantic import BaseModel

HarnessErrorCode = Literal[
    "invalid_argument", "not_found", "revision_conflict", "shot_conflict", "busy",
    "running_locked", "draft_already_saved", "model_unconfigured", "model_error",
    "turn_stopped", "turn_timeout", "plugin_unavailable", "approval_required",
    "queue_full", "colab_unauthed", "media_invalid", "tool_limit_reached", "internal_error",
]
AgentErrorCode = Literal[
    "invalid_argument", "not_found", "revision_conflict", "shot_conflict", "busy",
    "running_locked", "draft_already_saved", "model_unconfigured", "model_error",
    "host_disconnected", "session_busy",
    "turn_stopped", "turn_timeout", "plugin_unavailable", "approval_required",
    "queue_full", "colab_unauthed", "media_invalid", "tool_limit_reached", "internal_error",
]

ERROR_DEFAULTS: dict[AgentErrorCode, tuple[int, str]] = {
    "invalid_argument": (400, "参数有误"),
    "not_found": (404, "内容已不存在"),
    "revision_conflict": (409, "原内容已变"),
    "shot_conflict": (409, "镜头已被改动"),
    "busy": (409, "助手正忙"),
    "running_locked": (409, "工作流正在运行"),
    "draft_already_saved": (409, "草稿已存为运行记录"),
    "model_unconfigured": (400, "还没选对话模型"),
    "model_error": (502, "模型这次没有回应"),
    "host_disconnected": (409, "助手端没连上"),
    "session_busy": (409, "这段对话还在回复"),
    "turn_stopped": (200, "已停止"),
    "turn_timeout": (504, "响应超时"),
    "plugin_unavailable": (409, "插件暂不可用"),
    "approval_required": (409, "等你确认后再执行"),
    "queue_full": (409, "队列已满"),
    "colab_unauthed": (400, "还没连接算力"),
    "media_invalid": (400, "素材不可用"),
    "tool_limit_reached": (400, "工具已达上限"),
    "internal_error": (500, "出了点问题"),
}

HARNESS_ERROR_CODES = get_args(HarnessErrorCode)
AGENT_ERROR_CODES = get_args(AgentErrorCode)


class HarnessErrorBody(BaseModel):
    error: str
    code: HarnessErrorCode
    details: dict[str, object]


class AgentErrorBody(BaseModel):
    error: str
    code: AgentErrorCode
    details: dict[str, object]


class HarnessError(Exception):
    def __init__(self, code: AgentErrorCode, status: int | None = None,
                 message: str | None = None, details: dict | None = None):
        default_status, default_message = ERROR_DEFAULTS[code]
        self.code = code
        self.status = default_status if status is None else status
        self.message = default_message if message is None else message
        self.details = {} if details is None else details
        super().__init__(self.message)

    def body(self) -> dict:
        return {"error": self.message, "code": self.code, "details": self.details}

    def event(self) -> dict:
        event = {"type": "error", "code": self.code, "message": self.message}
        if self.details.get("reason") in ("session_archived", "session_blocked"):
            event["reason"] = self.details["reason"]
        return event


def invalid_argument(reason: str, *fields: str, hint: str = "") -> HarnessError:
    details = {"reason": reason}
    if fields:
        details["fields"] = list(fields)
    if hint:
        details["hint"] = hint
    return HarnessError("invalid_argument", details=details)


def validation_error(errors, *, prefix=(), strip_source=False):
    fields = []
    reasons = []
    for error in errors:
        location = error["loc"][1:] if strip_source else error["loc"]
        field = ".".join(str(part) for part in (*prefix, *location)) or "body"
        if field not in fields:
            fields.append(field)
        reasons.append(f"{field} {error['msg']}")
    return invalid_argument("，".join(reasons), *fields)


def host_disconnected_error() -> HarnessError:
    return HarnessError("plugin_unavailable", message="助手端还没连上", details={"reason": "host_disconnected"})


def model_error(message: str | None = None, *, reason: str | None = None, status: int | None = None) -> HarnessError:
    clean = str(message or "").strip() or None
    details = {"reason": reason} if reason else {}
    return HarnessError("model_error", status=status, message=clean, details=details)


def is_agent_path(path: str) -> bool:
    return path.startswith("/api/workflows/agent/") or bool(re.fullmatch(
        r"/api/workflows/runs/[^/]+/(?:shots|steps/[^/]+/shots/rewrite)", path.rstrip("/"),
    ))
