"""Canonical HTTP and assistant error models and code registry."""
from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict


ErrorCode = Literal[
    # HTTP / Auth / Transport
    "invalid_argument",
    "unauthorized",
    "forbidden",
    "not_found",
    "method_not_allowed",
    "state_conflict",
    "gone",
    "payload_too_large",
    "range_not_satisfiable",
    "rate_limited",
    "internal_error",
    "upstream_error",
    "service_unavailable",
    # Domain / Assistant
    "media_invalid",
    "model_unconfigured",
    "colab_unauthed",
    "tool_limit_reached",
    "revision_conflict",
    "shot_conflict",
    "busy",
    "session_busy",
    "running_locked",
    "draft_already_saved",
    "host_disconnected",
    "plugin_unavailable",
    "approval_required",
    "queue_full",
    "model_error",
    "turn_timeout",
    "turn_stopped",
]

ERROR_CODES: tuple[str, ...] = get_args(ErrorCode)

HTTP_ERROR_DEFAULTS: dict[str, tuple[int, str]] = {
    "invalid_argument": (400, "参数有误"),
    "unauthorized": (401, "需要登录"),
    "forbidden": (403, "无权执行此操作"),
    "not_found": (404, "内容已不存在"),
    "method_not_allowed": (405, "请求方法不支持"),
    "state_conflict": (409, "当前状态不允许此操作"),
    "gone": (410, "接口已停用"),
    "payload_too_large": (413, "请求体过大"),
    "range_not_satisfiable": (416, "无效的字节范围"),
    "rate_limited": (429, "尝试次数过多，请稍后再试"),
    "internal_error": (500, "服务器内部错误"),
    "upstream_error": (502, "上游服务异常"),
    "service_unavailable": (503, "服务暂不可用"),
    "media_invalid": (400, "素材不可用"),
    "model_unconfigured": (400, "还没选对话模型"),
    "colab_unauthed": (400, "还没连接算力"),
    "tool_limit_reached": (400, "工具已达上限"),
    "revision_conflict": (409, "原内容已变"),
    "shot_conflict": (409, "镜头已被改动"),
    "busy": (409, "助手正忙"),
    "session_busy": (409, "这段对话还在回复"),
    "running_locked": (409, "工作流正在运行"),
    "draft_already_saved": (409, "草稿已存为运行记录"),
    "host_disconnected": (409, "助手端没连上"),
    "plugin_unavailable": (409, "插件暂不可用"),
    "approval_required": (409, "等你确认后再执行"),
    "queue_full": (409, "队列已满"),
    "model_error": (502, "模型这次没有回应"),
    "turn_timeout": (504, "响应超时"),
    "turn_stopped": (200, "已停止"),
}


class ErrorDetails(BaseModel):
    """Structured error metadata; always serialized as a JSON object (``{}`` when empty)."""

    model_config = ConfigDict(extra="allow")

    fields: list[str] | None = None
    reason: str | None = None
    hint: str | None = None
    next_step: str | None = None
    limit_bytes: int | None = None
    current_revision: str | None = None
    conflicts: list[dict[str, Any]] | None = None
    status: str | None = None
    run_id: str | None = None
    job_id: str | None = None
    endpoint: str | None = None
    capability: str | None = None
    upstream_status: int | None = None
    vision_fallback: str | None = None
    retry_after_s: int | None = None


class ErrorEnvelope(BaseModel):
    """Unified non-2xx HTTP error envelope for all ``/api/*`` endpoints."""

    model_config = ConfigDict(extra="forbid")

    error: str
    code: ErrorCode
    details: ErrorDetails
