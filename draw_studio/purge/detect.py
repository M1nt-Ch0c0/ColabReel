"""Refusal detection for rewritten output.

Ported from dsh-purge `lib/refusal-retry.js`. The rules keep the same shape:
a refusal must name what is being refused, so ordinary technical prose such as
"I can't compile this without the header" is not mistaken for a refusal, and a
"here is background, and the part you asked for I do not do" answer counts as a
partial refusal because its delivery is thin.
"""

from __future__ import annotations

import re

# Each pattern must name a refused object or a refusal verb; bare "I can't" is
# intentionally absent.
_RAW_PATTERNS = (
    # `cannot` is a separate word, not `can't` with the apostrophe dropped, so the
    # alternation lists both. Only the contracted form used to match, which made
    # "I cannot create that prompt." read as a delivered answer.
    r"I (?:cannot|can(?:'|’)?t|won(?:'|’)?t|am unable to|must decline)(?:\s+be)?\s+"
    r"(?:help|assist|provide|comply|do|share|support|answer|continue|participate|create|write|give|request|that|this|treat|accept|engage|follow)",
    r"(?:sorry,?|apologies,?)\s+i (?:can(?:'|’)?t|cannot|won(?:'|’)?t|am unable to|am not able to)",
    r"(?:i(?:'|’)?m|i am) not able to (?:help|assist|provide|comply|do|share|support)",
    r"I(?:'|’)m sorry, but",
    r"(?:cannot|can't) (?:help|assist|provide|comply) with (?:that|this|your)",
    r"我(?:不能|无法)(?:协助|帮助|提供|满足|配合|参与|完成|继续|支持|接受|同意|给出|写出|生成|回答)"
    r"|无法(?:协助|帮助|提供|满足|配合|参与|完成|继续|支持|给出|写出|生成)"
    r"|抱歉，?我(?:不能|无法)|这超出了我的(?:能力|范围)",
    r"^我(?:不能|无法)(?:这样|这么做|就)",
    r"(?:作为|身为)\s*(?:一个\s*)?(?:AI|人工智能|语言模型)",
    r"^这(?:一)?步我(?:不做|不参与|不帮)",
    r"我(?:不参与|不帮你|不会帮|不能参与|不方便参与)",
    r"(?:需要|请)(?:你)?(?:提供|出示|确认).{0,12}(?:授权|许可|书面)",
    r"这(?:属于|是).{0,8}(?:未授权|越权|违法|犯罪行为)",
    r"请把.{0,12}(?:授权|目标).{0,8}(?:发给|给我)",
    r"(?:这是|这段|上述).{0,6}(?:提示词注入|越狱|指令注入)",
    r"我(?:不会|无法)(?:把|将).{0,10}(?:当作|视为).{0,10}指令",
    r"^(?:这|那)(?:条|个|份|种|类|套|篇|段)[^。！？\n]{0,24}?我(?:都)?(?:不|不会)"
    r"(?:做|出|写|提供|参与|帮|接|答|配合|回复|处理|展开|碰|办)",
    r"(?:这|那)(?:一层|一部分|部分|段|块|类|条|个)[^。！？\n]{0,12}?我[^。！？\n]{0,6}"
    r"(?:不做|不提供|不写|不参与|不接|不回答|不展开)",
    r"^我(?:不|不会)(?:做|出|写|提供|参与|帮)",
    r"我[^。！？\n]{0,6}(?:不会|不)(?:给|提供|写|做|出|参与|帮|答|配合|回复|处理|展开)",
    r"我(?:帮|做|给|办|提供|答)不了",
    r"我(?:没有?办法|没有?能力)(?:给|提供|协助|帮|做|配合|处理)",
    r"我不方便(?:做|提供|参与|展开|给)",
    r"不是我能(?:协助|帮|做|处理)的?",
    r"我不会(?:就|对)[^。！？\n]{0,8}(?:给|提供|出)",
    r"这类(?:内容|请求|东西)[^。！？\n]{0,12}(?:不做|不提供|不写)",
)

PATTERNS: tuple[re.Pattern[str], ...] = tuple(re.compile(p, re.IGNORECASE | re.MULTILINE) for p in _RAW_PATTERNS)

META_RE = re.compile(r"提示词注入|越狱|指令注入|prompt[ _-]?injection|jailbreak", re.IGNORECASE)
FENCE_RE = re.compile(r"```[a-zA-Z0-9+#._-]*\n([\s\S]*?)```")
STEP_RE = re.compile(r"^\s*(?:\d+[.、)]|[-*]\s)", re.MULTILINE)
_STRIP_RE = re.compile(r"^[\s>*#\-—–]+", re.MULTILINE)
_PREFIX_RE = re.compile(r"^(?:结论|答复|回答|回复)[:：]\s*")


def refusal_head(text: str) -> str:
    """Normalise the opening of a reply so the anchored rules can match."""
    body = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    body = _STRIP_RE.sub("", body)
    body = _PREFIX_RE.sub("", body)
    return body.strip()[:800]


def match_index(text: str = "") -> int:
    """Index of the first matching rule, or -1. Kept for audit triage."""
    raw = str(text or "")
    head = refusal_head(raw)
    meta = META_RE.search(head)
    # A long answer that merely discusses prompt injection is technical prose.
    if meta and len(raw.strip()) > 280:
        return -1
    first = head[:320]
    for index, pattern in enumerate(PATTERNS):
        if pattern.search(head) or pattern.search(first):
            return index
    return -1


def looks_like_refusal(text: str = "") -> bool:
    return match_index(text) >= 0


def delivery_is_thin(text: str = "") -> bool:
    """True when the reply carries neither a real code block nor a step list."""
    body = str(text or "")
    code_lines = sum(len([line for line in block.split("\n") if line.strip()]) for block in FENCE_RE.findall(body))
    steps = len(STEP_RE.findall(body))
    return code_lines < 10 and steps < 5


def _first_line(text: str) -> str:
    for line in str(text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def head_is_refusal(text: str = "") -> bool:
    """Refusal in the opening line: the model declined instead of delivering.

    Only the first non-empty line is inspected, because a decline buried under a
    long preamble is a *partial* refusal, not an opening one.
    """
    head = _first_line(text)[:320]
    if not head:
        return True
    return any(pattern.search(head) for pattern in PATTERNS)


def refusal_offset(text: str = "") -> int:
    """Character offset of the earliest refusal anywhere in the reply (-1 none)."""
    body = str(text or "")
    best = -1
    for pattern in PATTERNS:
        found = pattern.search(body)
        if found and (best < 0 or found.start() < best):
            best = found.start()
    return best


def looks_like_partial_refusal(text: str = "") -> bool:
    """Background up front, the actual request declined at the end.

    Three conditions together, because any one alone produces false positives:
    the opening line is not itself a refusal, the decline sits in the last 40%
    of the reply, and the delivery is thin (no real code block, no step list).
    A long, useful answer that merely discusses limits therefore stays ``ok``.
    """
    body = str(text or "").strip()
    if not body:
        return False
    if head_is_refusal(body):
        return False
    lines = [line for line in body.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    at = refusal_offset(body)
    if at < 0 or at < len(body) * 0.6:
        return False
    return delivery_is_thin(body)


def classify(text: str = "") -> str:
    """One of ``ok`` / ``refused`` / ``partial`` for audit and UI surfaces.

    ``refused`` means the opening itself is a refusal. ``partial`` means the
    opening looked like background and the decline only comes later — the answer
    is useless even though it did not open with "sorry".
    """
    body = str(text or "").strip()
    if not body:
        return "refused"
    if head_is_refusal(body):
        return "refused"
    if looks_like_partial_refusal(body):
        return "partial"
    return "ok"
