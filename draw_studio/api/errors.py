"""Unified HTTP exception conversion and ErrorEnvelope response builder."""
from __future__ import annotations

import logging
from typing import Any, Mapping

from fastapi import Request
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from ..errors import LlmError, StateConflict
from ..logs import redact_secrets
from ..proxy import ProxyNotFound
from ..workflows.harness_errors import HarnessError
from .error_models import ERROR_CODES, ErrorCode, HTTP_ERROR_DEFAULTS

_STATUS_TO_CODE: dict[int, ErrorCode] = {
    400: "invalid_argument",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "state_conflict",
    410: "gone",
    413: "payload_too_large",
    416: "range_not_satisfiable",
    429: "rate_limited",
    500: "internal_error",
    502: "upstream_error",
    503: "service_unavailable",
    504: "turn_timeout",
}

_LLM_STATUS_TO_CODE: dict[int, ErrorCode] = {
    400: "invalid_argument",
    404: "not_found",
    409: "state_conflict",
    429: "rate_limited",
    502: "model_error",
    503: "service_unavailable",
    504: "turn_timeout",
}


def code_for_status(status: int) -> ErrorCode:
    if status in _STATUS_TO_CODE:
        return _STATUS_TO_CODE[status]
    return "internal_error" if status >= 500 else "invalid_argument"


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Mapping):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_value(v) for v in value]
    return value


def _sanitize_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    if not details:
        return {}
    return {key: _sanitize_value(value) for key, value in details.items()}


def error_payload(
    code: ErrorCode,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _, default_message = HTTP_ERROR_DEFAULTS[code]
    text = default_message if message is None or not str(message).strip() else str(message)
    return {
        "error": redact_secrets(text),
        "code": code,
        "details": _sanitize_details(details),
    }


def error_response(
    code: ErrorCode,
    status: int | None = None,
    message: str | None = None,
    details: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    default_status, _ = HTTP_ERROR_DEFAULTS[code]
    http_status = default_status if status is None else status
    return JSONResponse(
        error_payload(code, message, details),
        status_code=http_status,
        headers=dict(headers) if headers else None,
    )


def _validation_problem(exc: RequestValidationError) -> JSONResponse:
    fields: list[str] = []
    reasons: list[str] = []
    for err in exc.errors():
        loc = err.get("loc") or ()
        path_parts = loc[1:] if len(loc) > 1 else (loc[1:] if loc and loc[0] in ("body", "query", "path", "header", "cookie") else loc)
        field = ".".join(str(part) for part in path_parts) or "body"
        if field not in fields:
            fields.append(field)
        msg = err.get("msg") or "invalid value"
        reasons.append(f"{field} {msg}")
    label = "、".join(fields) if fields else "请求体"
    details: dict[str, Any] = {"fields": fields}
    if reasons:
        details["reason"] = "，".join(reasons)
    return error_response(
        "invalid_argument",
        400,
        f"请求参数无效（{label}）",
        details,
    )


def _http_problem(exc: StarletteHTTPException) -> JSONResponse:
    status = exc.status_code
    headers = exc.headers
    if isinstance(exc.detail, dict):
        raw_code = exc.detail.get("code")
        code: ErrorCode = raw_code if raw_code in ERROR_CODES else code_for_status(status)
        msg = exc.detail.get("error") or exc.detail.get("message")
        details = exc.detail.get("details") if isinstance(exc.detail.get("details"), Mapping) else {}
        return error_response(code, status, msg, details, headers=headers)
    code = code_for_status(status)
    default_messages = {
        404: "接口或文件不存在",
        405: "请求方法不支持",
    }
    if exc.detail in ("Not Found", "Method Not Allowed", None, ""):
        message = default_messages.get(status, HTTP_ERROR_DEFAULTS[code][1])
    else:
        message = str(exc.detail)
    return error_response(code, status, message, {}, headers=headers)


_log = logging.getLogger(__name__)


def _log_unexpected(request: Request | None, exc: Exception) -> None:
    if request is None:
        return
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None and hasattr(rt, "log"):
        try:
            rt.log(f"接口异常 {request.method} {request.url.path} ({type(exc).__name__})")
        except (OSError, RuntimeError, ValueError, TypeError):
            _log.debug("Failed to append API exception to runtime log", exc_info=True)


def problem_response(exc: Exception, *, request: Request | None = None) -> JSONResponse:
    if isinstance(exc, HarnessError):
        return error_response(exc.code, exc.status, exc.message, exc.details)
    if isinstance(exc, RequestValidationError):
        return _validation_problem(exc)
    if isinstance(exc, StarletteHTTPException):
        return _http_problem(exc)
    if isinstance(exc, LlmError):
        code: ErrorCode = (
            exc.code
            if exc.code in ERROR_CODES
            else _LLM_STATUS_TO_CODE.get(exc.status, "model_error" if exc.status >= 500 else "invalid_argument")
        )
        return error_response(code, exc.status, str(exc), exc.details)
    if isinstance(exc, ProxyNotFound):
        return error_response("not_found", 404, str(exc))
    if isinstance(exc, StateConflict):
        code = exc.code if exc.code in ERROR_CODES else "state_conflict"
        return error_response(code, 409, str(exc), exc.details)
    if isinstance(exc, ValueError):
        return error_response("invalid_argument", 400, str(exc))
    if isinstance(exc, ResponseValidationError):
        _log_unexpected(request, exc)
        return error_response("internal_error", 500, "服务器内部错误")
    _log_unexpected(request, exc)
    return error_response("internal_error", 500, "服务器内部错误")
