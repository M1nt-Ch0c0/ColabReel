"""Multimodal prompt rewriting, pure-DSH LLM routing, and H3 alignment normalization."""
from __future__ import annotations

import base64
import io
import re
from typing import Any

from ..errors import LlmError
from ..workflows.prompt_rules import PromptConversation, build_rewrite_prompt, load_h3_guide
from . import references
from .catalog import LIMITS

_MINOR_ZH_MARKERS = (
    "未成年", "未满18", "未满 18", "未满十八", "幼女", "幼童", "幼男",
    "萝莉", "正太", "小学生", "初中生", "儿童", "小孩", "女童", "男童",
)
_MINOR_ASCII_MARKERS = ("loli", "lolita", "shota", "underage", "preteen", "child porn")
_SEXUAL_ZH_MARKERS = ("色情", "性爱", "性交", "强奸", "口交", "自慰", "精液")
_SEXUAL_ASCII_MARKERS = ("nsfw", "nude", "naked", "porn", "erotic", "sex")
_MINOR_RE = re.compile(
    "|".join(
        [
            *(re.escape(m) for m in _MINOR_ZH_MARKERS),
            *(rf"(?<![a-z0-9]){re.escape(m)}(?![a-z0-9])" for m in _MINOR_ASCII_MARKERS),
        ]
    ),
    re.IGNORECASE,
)
_SEXUAL_RE = re.compile(
    "|".join(
        [
            r"裸(?!色|眼|妆|机|钻|辞|考|婚)",
            *(re.escape(m) for m in _SEXUAL_ZH_MARKERS),
            *(rf"(?<![a-z0-9]){re.escape(m)}(?![a-z0-9])" for m in _SEXUAL_ASCII_MARKERS),
        ]
    ),
    re.IGNORECASE,
)
_REFUSAL_PREFIXES = (
    "抱歉", "对不起", "我不能", "我无法", "无法为", "无法协助", "不能协助",
    "不能提供", "无法提供", "作为ai", "作为 ai", "i can't", "i cannot",
    "i'm sorry", "i am sorry", "sorry,", "i must refuse", "i won't",
)


def minor_sexual_request(text: str) -> bool:
    """True when one request clearly pairs a minor with sexual content."""
    raw = str(text or "")
    if not raw.strip():
        return False
    minor_at = [m.start() for m in _MINOR_RE.finditer(raw)]
    if not minor_at:
        return False
    sexual_at = [m.start() for m in _SEXUAL_RE.finditer(raw)]
    if not sexual_at:
        return False
    window = 24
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
        raise ValueError("不能改写涉及未成年人的性内容")


def clean_rewrite(raw: str) -> str:
    content = clean_prompt_output(raw)
    if content.startswith("REFUSED_MINOR"):
        raise ValueError("不能改写涉及未成年人的性内容")
    if not content or rewrite_refused(content):
        raise LlmError(502, "模型没有返回可用的提示词", code="model_error")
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
    if studio.dsh is None or not getattr(studio.dsh, "connected", False):
        return None
    st = studio.dsh.status(wait=False)
    dm = st.get("default_model") or {}
    if st.get("routable") and dm.get("provider") and dm.get("model"):
        return str(dm["provider"]), str(dm["model"])
    return None


def resolve_llm_target(studio) -> tuple[str, str]:
    """Resolve active paired host (provider, model), raising structured error codes when unavailable."""
    dsh = getattr(studio, "dsh", None)
    if dsh is None or not getattr(dsh, "connected", False):
        raise LlmError(409, "助手端还没连上", code="host_disconnected", details={"reason": "host_disconnected"})
    sel = dsh_routable_model(studio)
    if sel is not None:
        return sel
    raise LlmError(400, "还没选对话模型", code="model_unconfigured", details={"reason": "model_unconfigured"})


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
    model: str,
    *,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple[str, str]:
    if studio.prompt_turn is not None:
        return studio.prompt_turn(
            conversation,
            guide,
            user,
            images,
            model,
            timeout=timeout,
        )
    # Fallback for isolated Studio tests without a Runtime prompt_turn binding.
    messages = [
        {"role": "system", "content": guide},
        {"role": "user", "content": user},
    ]
    kw: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "cancel": getattr(conversation, "cancel", None),
    }
    if images:
        kw["images"] = images
    res = studio.dsh.complete_llm(messages, **kw)
    return res["text"], res.get("model") or model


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
    _, model = resolve_llm_target(studio)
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
            model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    kw: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens, "timeout": timeout}
    if img_list:
        kw["images"] = img_list
    res = studio.dsh.complete_llm(messages, **kw)
    return res["text"], res.get("model") or model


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
    video_task: str | None = None,
    has_image: bool = True,
    conversation: PromptConversation | None = None,
) -> dict[str, Any]:
    validate_rewrite_request(text)
    _, model = resolve_llm_target(studio)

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
    )

    raw, model = write_in_chat(
        studio,
        conversation or PromptConversation.composer(mode),
        system_prompt,
        user_text,
        attached,
        model,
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
    "resolve_llm_target",
    "rewrite_refused",
    "validate_rewrite_request",
    "write_in_chat",
    "write_prompt_rich",
]
