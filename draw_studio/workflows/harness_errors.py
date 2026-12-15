"""Error contract shared by the workflow agent's HTTP, tool and stream adapters."""
from __future__ import annotations

from typing import Literal, get_args

from ..api.error_models import ERROR_CODES, ErrorCode, HTTP_ERROR_DEFAULTS

HarnessErrorCode = Literal[
    "invalid_argument",
    "not_found",
    "revision_conflict",
    "shot_conflict",
    "busy",
    "running_locked",
    "draft_already_saved",
    "model_unconfigured",
    "model_error",
    "turn_stopped",
    "turn_timeout",
    "plugin_unavailable",
    "approval_required",
    "queue_full",
    "colab_unauthed",
    "media_invalid",
    "tool_limit_reached",
    "internal_error",
]
AgentErrorCode = Literal[
    "invalid_argument",
    "not_found",
    "revision_conflict",
    "shot_conflict",
    "busy",
    "running_locked",
    "draft_already_saved",
    "model_unconfigured",
    "model_error",
    "host_disconnected",
    "session_busy",
    "turn_stopped",
    "turn_timeout",
    "plugin_unavailable",
    "approval_required",
    "queue_full",
    "colab_unauthed",
    "media_invalid",
    "tool_limit_reached",
    "internal_error",
]

HARNESS_ERROR_CODES: tuple[str, ...] = get_args(HarnessErrorCode)
AGENT_ERROR_CODES: tuple[str, ...] = get_args(AgentErrorCode)
ERROR_DEFAULTS: dict[str, tuple[int, str]] = {
    code: HTTP_ERROR_DEFAULTS[code] for code in ERROR_CODES
}


class HarnessError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        status: int | None = None,
        message: str | None = None,
        details: dict | None = None,
    ):
        default_status, default_message = HTTP_ERROR_DEFAULTS[code]
        self.code: ErrorCode = code
        self.status = default_status if status is None else status
        self.message = default_message if message is None else message
        self.details = {} if details is None else details
        super().__init__(self.message)

    def body(self) -> dict:
        return {"error": self.message, "code": self.code, "details": self.details}

    def event(self) -> dict:
        event = {"type": "error", "code": self.code, "message": self.message}
        if self.details.get("reason") in ("session_archived", "session_blocked", "turn_blocked", "question_expired"):
            event["reason"] = self.details["reason"]
        return event


def invalid_argument(reason: str, *fields: str, hint: str = "") -> HarnessError:
    details: dict[str, object] = {"reason": reason}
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
    return HarnessError("host_disconnected", message="助手端还没连上", details={"reason": "host_disconnected"})


def model_error(message: str | None = None, *, reason: str | None = None, status: int | None = None) -> HarnessError:
    clean = str(message or "").strip() or None
    details = {"reason": reason} if reason else {}
    return HarnessError("model_error", status=status, message=clean, details=details)
