"""Errors exposed by the ColabReel services."""
from __future__ import annotations

from typing import Any


class StateConflict(RuntimeError):
    """The current queue or workflow state prevents this operation."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.details = dict(details) if details else {}


class LlmError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = dict(details) if details else {}


class JobCanceled(RuntimeError):
    """Raised when a studio generation job is canceled."""

    def __init__(self, message: str = "任务已取消", *, error_code: str = "canceled"):
        super().__init__(message)
        self.error_code = error_code


class StepCanceled(RuntimeError):
    """Raised when a workflow step is canceled."""

    def __init__(self, message: str = "步骤已终止", *, error_code: str = "canceled"):
        super().__init__(message)
        self.error_code = error_code
