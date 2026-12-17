from contextlib import ExitStack
from typing import Literal

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..errors import StateConflict
from ..generation.catalog import DEFAULTS
from ..generation.masked_edit import source_image
from ..workflows.harness_errors import HarnessError
from ..workflows.prompt_rules import PromptConversation
from .core import State, readable

router = APIRouter(prefix="/api", tags=["改写模型"])
Kind = Literal["openai", "anthropic", "gemini"]


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    provider_id: str
    model: str


class ProviderInfo(BaseModel):
    id: str
    kind: Kind
    name: str
    base_url: str
    key_set: bool
    key_masked: str
    models: list[str]
    models_fetched_at: int | None
    enhanced_rewrite: bool
    legacy_template: bool


class LlmState(BaseModel):
    providers: list[ProviderInfo]
    active: Selection | None


class ProviderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str | None = None
    kind: Kind
    name: str
    base_url: str
    api_key: SecretStr | None = None
    models: list[str] | None = None
    enhanced_rewrite: bool | None = None


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: str | None = None


class ProbeResult(BaseModel):
    ok: bool
    ms: int
    model: str
    error: str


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
    provider_id: str | None = None
    model: str | None = None


class RewriteResult(BaseModel):
    prompt: str
    model: str
    format: str
    images_used: int


@readable(router, "/llm", response_model=LlmState)
def list_providers(s: State):
    return s.studio.llm.state()


@router.post("/llm/providers", response_model=LlmState)
def save_provider(body: ProviderInput, s: State):
    state = s.studio.llm.save(kind=body.kind, name=body.name, base_url_value=body.base_url,
                               api_key=body.api_key.get_secret_value() if body.api_key else "",
                               models=body.models, provider_id=body.id, enhanced_rewrite=body.enhanced_rewrite)
    if getattr(s, "dsh", None) is not None:
        s.dsh.notify_providers_changed()
    return state


@router.delete("/llm/providers/{provider_id}", response_model=LlmState)
def delete_provider(provider_id: str, s: State):
    state = s.studio.llm.delete(provider_id)
    if getattr(s, "dsh", None) is not None:
        s.dsh.notify_providers_changed()
    return state


@router.post("/llm/providers/{provider_id}/models", response_model=LlmState)
def fetch_models(provider_id: str, s: State):
    state = s.studio.llm.refresh(provider_id)
    if getattr(s, "dsh", None) is not None:
        s.dsh.notify_providers_changed()
    return state


@router.post("/llm/providers/{provider_id}/test", response_model=ProbeResult)
def test_provider(provider_id: str, s: State, body: Probe = Body(default_factory=Probe)):
    return s.studio.llm.test(provider_id, body.model)


@router.post("/llm/active", response_model=LlmState)
def select_provider(body: Selection, s: State):
    state = s.studio.llm.active(body.provider_id, body.model)
    if getattr(s, "dsh", None) is not None:
        s.dsh.notify_providers_changed()
    return state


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
    except StateConflict:
        raise
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
