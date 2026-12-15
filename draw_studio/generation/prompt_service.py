"""Multimodal prompt rewriting, LLM routing, and H3 alignment normalization."""
from __future__ import annotations

import base64
import io
import re
import sys
from typing import Any

from ..errors import LlmError
from ..llm import _DEFAULT_CHAT
from ..logs import redact_secrets
from ..workflows.prompt_rules import PromptConversation, build_rewrite_prompt, load_h3_guide
from . import references
from .catalog import LIMITS

_MINOR_MARKERS = (
    "未成年", "未满18", "未满 18", "未满十八", "幼女", "幼童", "幼男",
    "萝莉", "正太", "小学生", "初中生", "儿童", "小孩", "女童", "男童",
    "loli", "lolita", "shota", "underage", "preteen", "child porn",
)
_SEXUAL_MARKERS = (
    "裸", "色情", "性爱", "性交", "强奸", "口交", "自慰", "精液",
    "nsfw", "nude", "naked", "porn", "erotic", "sex",
)
_REFUSAL_PREFIXES = (
    "抱歉", "对不起", "我不能", "我无法", "无法为", "无法协助", "不能协助",
    "不能提供", "无法提供", "作为ai", "作为 ai", "i can't", "i cannot",
    "i'm sorry", "i am sorry", "sorry,", "i must refuse", "i won't",
)


def _find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    found = []
    start = 0
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return found
        found.append(at)
        start = at + len(needle)


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def minor_sexual_request(text: str) -> bool:
    """True when one request clearly pairs a minor with sexual content."""
    raw = str(text or "")
    if not raw.strip():
        return False
    if not _has_marker(raw, _MINOR_MARKERS) or not _has_marker(raw, _SEXUAL_MARKERS):
        return False
    window = 24
    lowered = raw.lower()
    minor_at = [i for marker in _MINOR_MARKERS for i in _find_all(lowered, marker.lower())]
    sexual_at = [i for marker in _SEXUAL_MARKERS for i in _find_all(lowered, marker.lower())]
    return any(abs(a - b) <= window for a in minor_at for b in sexual_at)


def rewrite_refused(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return True
    if stripped.startswith("REFUSED_MINOR"):
        return False
    first = stripped.splitlines()[0].strip()[:160].lower().replace("’", "'").replace("‘", "'")
    return any(first.startswith(prefix) for prefix in _REFUSAL_PREFIXES)


def encode_vision_image(raw: bytes, max_side: int = 1024) -> str:
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(raw))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        mime = (
            "image/png"
            if raw.startswith(b"\x89PNG")
            else "image/webp"
            if raw.startswith(b"RIFF")
            else "image/jpeg"
        )
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"


def clean_prompt_output(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and "\n" not in s:
        s = s[1:-1].strip()
    return s


def validate_rewrite_request(text: str) -> None:
    if minor_sexual_request(text):
        raise RuntimeError("不能改写涉及未成年人的性内容")


def clean_rewrite(raw: str) -> str:
    content = clean_prompt_output(raw)
    if content.startswith("REFUSED_MINOR"):
        raise RuntimeError("不能改写涉及未成年人的性内容")
    if not content or rewrite_refused(content):
        raise RuntimeError("模型没有返回可用的提示词")
    # Guard required English MiniMax-H3 alignment headers and normalize localized I2VA headers if emitted.
    if "integrated_multimodal_description:" in content and not content.startswith(
        ("For the target video,", "How the reference pictures align with the target video")
    ):
        content = re.sub(
            r"^[^\n]*对于目标视频[，,]\s*在视频的\s*0(?:\.00)?\s*秒处[，,]\s*<Picture 1>[^\n]*(?:完全参考|被参考)[。.]?\s*",
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n",
            content,
            count=1,
        )
    return content[: LIMITS["prompt_max"]]


def _invoke_chat(studio, provider, model: str, messages: list[dict], *, temperature: float, max_tokens: int, timeout: int) -> str:
    # Late-bound lookup preserves test monkeypatches on draw_studio.generation.studio.chat.
    studio_mod = sys.modules.get("draw_studio.generation.studio")
    chat_fn = getattr(studio_mod, "chat", _DEFAULT_CHAT) if studio_mod is not None else _DEFAULT_CHAT
    if chat_fn is _DEFAULT_CHAT:
        return chat_fn(
            provider,
            model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            route=studio.proxies.snapshot(),
        )
    return chat_fn(provider, model, messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout)


def collect_prompt_images(
    studio,
    mode: str,
    workflow: str,
    editing: bool,
    chain: bool,
    has_last_image: bool,
    has_image: bool = True,
) -> list[tuple[str, bytes]]:
    images: list[tuple[str, bytes]] = []
    if mode == "video":
        if workflow == "ref2va":
            for idx, blob in enumerate(studio.ref_blobs()[: LIMITS["refs_max"]], start=1):
                images.append((f"<Picture {idx}>", blob))
        elif workflow == "fl2va":
            blobs = studio.ref_blobs() if has_image else []
            if blobs:
                images.append(("<Picture 1> (First Frame at 0.00s)", blobs[0]))
            if has_last_image:
                last_bytes = references.read_last_ref_bytes(studio)
                if last_bytes is None:
                    raise ValueError("已选择的尾帧不存在，请重新设置尾帧")
                images.append((f"<Picture {len(images) + 1}> (Last Frame at end)", last_bytes))
    else:
        if chain:
            latest = studio.store.latest("image")
            if latest:
                p = studio.store.rounds / f"{latest['id']}.png"
                try:
                    images.append(("图1（最新生成作品）", p.read_bytes()))
                except FileNotFoundError:
                    pass
        elif editing:
            for idx, blob in enumerate(studio.ref_blobs()[: LIMITS["refs_max"]], start=1):
                images.append((f"图{idx}", blob))
    return images


def dsh_routable_model(studio) -> tuple[str, str] | None:
    if studio.dsh is None:
        return None
    st = studio.dsh.status(wait=False)
    dm = st.get("default_model") or {}
    if st.get("routable") and dm.get("provider") and dm.get("model"):
        return str(dm["provider"]), str(dm["model"])
    return None


def resolve_dsh_selection(studio, dsh_sel: tuple[str, str]) -> tuple[Any | None, str, bool]:
    dsh_provider, dsh_model = dsh_sel
    if dsh_provider.startswith("studio-"):
        try:
            provider, resolved = studio.llm.resolve(dsh_provider[len("studio-"):], dsh_model)
            return provider, resolved, False
        except ValueError:
            return None, dsh_model, True
    return None, dsh_model, True


def resolve_llm_target(
    studio,
    provider_id: str | None = None,
    model: str | None = None,
    *,
    ensure_dsh_on_fallback: bool = True,
) -> tuple[Any | None, str, bool]:
    """Resolve (legacy_provider, model, use_dsh) honoring explicit overrides, dsh default, then active."""
    if provider_id is not None or model is not None:
        provider, resolved = studio.llm.resolve(provider_id, model)
        return provider, resolved, False
    dsh_sel = dsh_routable_model(studio)
    if dsh_sel:
        return resolve_dsh_selection(studio, dsh_sel)
    try:
        provider, resolved = studio.llm.resolve()
        return provider, resolved, False
    except ValueError:
        if studio.dsh is not None:
            if not ensure_dsh_on_fallback:
                return None, "", True
            try:
                studio.dsh.ensure_started(timeout=15.0)
                res_sel = dsh_routable_model(studio)
            except Exception:
                res_sel = None
            if res_sel:
                return resolve_dsh_selection(studio, res_sel)
        raise


def vision_fallback_error(
    exc: Exception,
    *,
    fallback_provider: Any = None,
    fallback_model: str = "",
    fallback_exc: Exception | None = None,
) -> Exception:
    safe_exc = redact_secrets(str(exc))
    if fallback_exc is not None:
        pname = getattr(fallback_provider, "name", "") or "本地改写模型"
        safe_fb = redact_secrets(str(fallback_exc))
        msg = f"DSH 视觉模型失败（{safe_exc}），回退模型 {pname} / {fallback_model} 也失败（{safe_fb}）"
        if isinstance(fallback_exc, LlmError):
            return LlmError(fallback_exc.status, msg)
        if hasattr(fallback_exc, "code") and hasattr(fallback_exc, "status"):
            return type(fallback_exc)(
                fallback_exc.code,
                status=fallback_exc.status,
                message=msg,
                details=getattr(fallback_exc, "details", {}),
            )
        return RuntimeError(msg)
    msg = f"DSH 视觉模型无法处理附带图片的请求（{safe_exc}），且未配置可用的本地改写模型作为回退"
    if hasattr(exc, "code") and hasattr(exc, "status"):
        return type(exc)(
            exc.code,
            status=exc.status,
            message=msg,
            details={**getattr(exc, "details", {}), "vision_fallback": "unconfigured"},
        )
    if isinstance(exc, LlmError):
        return LlmError(exc.status, msg)
    return RuntimeError(msg)


def build_vision_messages(messages: list[dict], images: list[tuple[str, bytes]]) -> list[dict]:
    if not images or not messages:
        return messages
    copied = [dict(m) for m in messages]
    last = copied[-1]
    if isinstance(last.get("content"), str):
        parts: list[dict[str, Any]] = [{"type": "text", "text": last["content"]}]
        for label, blob in images:
            parts.extend([
                {"type": "text", "text": f"{label}:"},
                {"type": "image_url", "image_url": {"url": encode_vision_image(blob)}},
            ])
        last["content"] = parts
    return copied


def write_in_chat(
    studio,
    conversation,
    guide: str,
    user: str,
    images: list[tuple[str, bytes]],
    provider,
    model: str,
    use_dsh: bool,
    *,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, str]:
    def make_direct(target_provider, target_model: str):
        def direct(history):
            content: Any = user
            if images:
                content = [{"type": "text", "text": user}]
                for label, blob in images:
                    content.extend([
                        {"type": "text", "text": f"{label}:"},
                        {"type": "image_url", "image_url": {"url": encode_vision_image(blob)}},
                    ])
            messages = [
                {"role": "system", "content": guide},
                *({"role": m["role"], "content": m["text"]} for m in history),
                {"role": "user", "content": content},
            ]
            return _invoke_chat(
                studio, target_provider, target_model, messages,
                temperature=temperature, max_tokens=max_tokens, timeout=timeout,
            )

        return direct

    if studio.prompt_turn is None:
        if provider is None:
            provider, model = studio.llm.resolve()
        return make_direct(provider, model)([]), model

    native_provider = None
    if provider is not None and studio.dsh is not None and studio.dsh.connected:
        status = studio.dsh.status(wait=False)
        route = f"studio-{provider.id}"
        if route in status.get("routable_providers", ()):
            native_provider = route
    direct_fn = None if (use_dsh or native_provider) else make_direct(provider, model)
    try:
        return studio.prompt_turn(
            conversation,
            guide,
            user,
            images,
            model,
            timeout=timeout,
            direct=direct_fn,
            native_provider=native_provider,
        )
    except Exception as exc:
        cancelled = (
            (conversation.cancel is not None and conversation.cancel.is_set())
            or getattr(exc, "code", None) == "turn_stopped"
        )
        if not images or direct_fn is not None or cancelled or getattr(exc, "code", None) == "busy":
            raise
        fb_provider, fb_model = provider, model
        if fb_provider is None:
            try:
                fb_provider, fb_model = studio.llm.resolve()
            except ValueError as cfg_exc:
                raise vision_fallback_error(exc) from cfg_exc
        studio.log(f"DSH 多模态改写失败（{exc}），自动回退到改写模型 {fb_provider.name} / {fb_model}")
        try:
            return studio.prompt_turn(
                conversation,
                guide,
                user,
                images,
                fb_model,
                timeout=timeout,
                direct=make_direct(fb_provider, fb_model),
                native_provider=None,
            )
        except Exception as fb_exc:
            if (
                (conversation.cancel is not None and conversation.cancel.is_set())
                or getattr(fb_exc, "code", None) == "turn_stopped"
            ):
                raise
            raise vision_fallback_error(
                exc, fallback_provider=fb_provider, fallback_model=fb_model, fallback_exc=fb_exc
            ) from fb_exc


def call_llm(
    studio,
    messages: list[dict],
    *,
    temperature: float = 0.4,
    max_tokens: int = 8192,
    timeout: int = 180,
    conversation: PromptConversation | None = None,
    images: list[tuple[str, bytes]] = (),
) -> tuple[str, str]:
    provider, model, use_dsh = resolve_llm_target(studio, ensure_dsh_on_fallback=False)
    img_list = list(images or ())
    if conversation is not None:
        sys_txt = messages[0]["content"] if messages else ""
        user_txt = messages[1]["content"] if len(messages) > 1 else ""
        return write_in_chat(
            studio,
            conversation,
            sys_txt,
            user_txt,
            img_list,
            provider,
            model,
            use_dsh,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    has_images = bool(img_list) or any(
        isinstance(m.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") == "image_url" for part in m["content"])
        for m in messages
    )
    if use_dsh:
        try:
            kw: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, "timeout": timeout}
            if img_list:
                kw["images"] = img_list
            res = studio.dsh.complete_llm(messages, **kw)
            return res["text"], res["model"]
        except Exception as exc:
            if not has_images or getattr(exc, "code", None) in {"turn_stopped", "busy"}:
                raise
            try:
                fb_provider, fb_model = studio.llm.resolve()
            except ValueError as cfg_exc:
                raise vision_fallback_error(exc) from cfg_exc
            studio.log(f"DSH 多模态调用失败（{exc}），自动回退到改写模型 {fb_provider.name} / {fb_model}")
            fb_messages = build_vision_messages(messages, img_list)
            try:
                return (
                    _invoke_chat(
                        studio, fb_provider, fb_model, fb_messages,
                        temperature=temperature, max_tokens=max_tokens, timeout=timeout,
                    ),
                    fb_model,
                )
            except Exception as fb_exc:
                raise vision_fallback_error(
                    exc, fallback_provider=fb_provider, fallback_model=fb_model, fallback_exc=fb_exc
                ) from fb_exc
    return (
        _invoke_chat(
            studio, provider, model, build_vision_messages(messages, img_list),
            temperature=temperature, max_tokens=max_tokens, timeout=timeout,
        ),
        model,
    )


def write_prompt_rich(
    studio,
    text: str,
    mode: str = "image",
    editing: bool = False,
    ref_count: int = 0,
    workflow: str = "t2va",
    num_frames: int = 124,
    chain: bool = False,
    has_last_image: bool = False,
    override_images: list[tuple[str, bytes]] | None = None,
    *,
    provider_id: str | None = None,
    model: str | None = None,
    video_task: str | None = None,
    has_image: bool = True,
    conversation: PromptConversation | None = None,
) -> dict[str, Any]:
    validate_rewrite_request(text)
    provider, model, use_dsh = resolve_llm_target(studio, provider_id, model, ensure_dsh_on_fallback=True)

    wf = workflow if workflow in {"t2va", "fl2va", "ref2va"} else "t2va"
    if override_images is not None:
        attached = list(override_images[: LIMITS["refs_max"]])
    elif mode == "video" and wf == "ref2va" and video_task in ("edit", "continue") and not ref_count:
        attached = []
    else:
        attached = collect_prompt_images(studio, mode, wf, editing, chain, has_last_image, has_image)
    eff_refs = len(attached) if attached else max(0, int(ref_count or 0))

    system_prompt, user_text, fmt_label = build_rewrite_prompt(
        text,
        mode=mode,
        editing=editing,
        workflow=wf,
        num_frames=num_frames,
        attached=attached,
        eff_refs=eff_refs,
        has_last_image=has_last_image,
        video_task=video_task,
        enhanced_rewrite=bool(provider and provider.enhanced_rewrite),
    )

    raw, model = write_in_chat(
        studio,
        conversation or PromptConversation.composer(mode),
        system_prompt,
        user_text,
        attached,
        provider,
        model,
        use_dsh,
        temperature=0.4,
        max_tokens=8192,
        timeout=180,
    )
    content = clean_rewrite(raw)
    studio.log(f"已通过 {model} 改写提示词（{fmt_label}，{len(content)} 字）")
    return {
        "prompt": content,
        "model": model,
        "format": fmt_label,
        "images_used": len(attached),
    }


__all__ = [
    "build_vision_messages",
    "call_llm",
    "clean_prompt_output",
    "clean_rewrite",
    "collect_prompt_images",
    "dsh_routable_model",
    "encode_vision_image",
    "load_h3_guide",
    "minor_sexual_request",
    "resolve_dsh_selection",
    "resolve_llm_target",
    "rewrite_refused",
    "validate_rewrite_request",
    "vision_fallback_error",
    "write_in_chat",
    "write_prompt_rich",
]
