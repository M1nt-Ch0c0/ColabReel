"""Prompt rewrite endpoint backed exclusively by the paired DSH host."""
from __future__ import annotations

from contextlib import ExitStack
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..errors import LlmError, StateConflict
from ..generation.catalog import DEFAULTS
from ..generation.masked_edit import source_image
from ..workflows.harness_errors import HarnessError
from ..workflows.prompt_rules import PromptConversation
from .core import State

router = APIRouter(prefix="/api", tags=["提示词改写"])


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    composer_scope: str | None = Field(default=None, pattern=r"^cr_[a-f0-9]{32}$")
    conversation_key: str | None = Field(default=None, pattern=r"^(?:as|cr)_[a-f0-9]{32}$")
    text: str = Field(min_length=1, max_length=3000)
    mode: Literal["image", "video"] = "image"
    editing: bool = False
    ref_count: int = 0
    workflow: Literal["t2va", "fl2va", "ref2va"] = "t2va"
    num_frames: int = DEFAULTS["video"]["num_frames"]
    chain: bool = False
    has_image: bool = True
    has_last_image: bool = False
    video_task: Literal["edit", "continue", "motion"] | None = None
    edit_source_id: str | None = Field(default=None, pattern=r"^\d{3,7}$")


class RewriteResult(BaseModel):
    prompt: str
    model: str
    format: str
    images_used: int


@router.post("/prompt", response_model=RewriteResult)
def rewrite(body: Rewrite, s: State):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "请描述想生成的内容（不超过 3000 字）")
    try:
        options = body.model_dump(exclude={"text", "edit_source_id", "composer_scope", "conversation_key"})
        conversation = PromptConversation.composer(body.mode, body.composer_scope)
        with ExitStack() as stack:
            sessions = getattr(s, "harness_sessions", None)
            if sessions is not None:
                stack.enter_context(sessions.reserve_scope(conversation.scope, body.conversation_key))
            selected_key = s.harness_store.prompt_session(
                conversation.scope, body.mode, None, body.conversation_key
            )
            if sessions is not None and selected_key not in {conversation.scope, body.conversation_key}:
                stack.enter_context(sessions.reserve_scope(selected_key))
                current = s.harness_store.get_session(selected_key)
                if current is None or current["scope"] != conversation.scope:
                    raise HarnessError("session_busy")
            conversation.key = selected_key
            options["conversation"] = conversation
            if body.edit_source_id and body.mode == "image":
                options.update(editing=True, override_images=[("局部改图原图", source_image(s.store, body.edit_source_id))])
            return s.studio.write_prompt_rich(text, **options)
    except (HarnessError, LlmError, StateConflict, ValueError):
        raise
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
