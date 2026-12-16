"""Typed Pydantic v2 request models shared across /api/* routers."""
from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _reject_bool_int(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("must be an integer, not boolean")
    return value


def _reject_bool_float(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("must be a number, not boolean")
    return value


StrictInt = Annotated[int, BeforeValidator(_reject_bool_int)]
StrictFloat = Annotated[float, BeforeValidator(_reject_bool_float)]
RoundIdStr = Annotated[str, Field(pattern=r"^\d{3,7}$")]


class StrictRequest(BaseModel):
    """Base model for public HTTP request bodies: forbid unknown keys and reject NaN/Inf."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


__all__ = ["RoundIdStr", "StrictFloat", "StrictInt", "StrictRequest"]
