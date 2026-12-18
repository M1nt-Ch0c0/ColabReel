"""Unified heavyweight Server-Sent Events endpoint (`GET /api/events`)."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from ..events import SSE_TOPICS
from .core import State

router = APIRouter(prefix="/api", tags=["实时事件"])


def _parse_since(request: Request, query_since: int | None) -> int | None:
    raw = (request.headers.get("last-event-id") or "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            val = -1
        if val >= 0:
            return val
    return query_since


def _parse_topics(raw: str | None) -> frozenset[str] | None:
    if not raw or not raw.strip():
        return None
    requested = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = sorted(requested - SSE_TOPICS)
    if unknown:
        raise ValueError(f"不支持的事件主题：{', '.join(unknown)}")
    return frozenset(requested)


@router.get(
    "/events",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "统一实时事件流（text/event-stream）：支持 Last-Event-ID / ?since 断点补发与越界 reset，"
                "覆盖 ready、reset、run、operation、proposal、question、exchange、composer、host、studio、round 主题。"
            ),
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "x-sse-event": {"$ref": "#/components/schemas/StudioSseEvent"},
                }
            },
        }
    },
)
async def studio_events(
    request: Request,
    s: State,
    since: Annotated[int | None, Query(ge=0)] = None,
    topics: Annotated[str | None, Query(max_length=200)] = None,
):
    parsed_since = _parse_since(request, since)
    parsed_topics = _parse_topics(topics)
    return StreamingResponse(
        s.events.stream(
            since=parsed_since,
            topics=parsed_topics,
            is_disconnected=request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
