"""Purge facade for Draw Studio.

One object the studio and the API share: tuning, audit, the minor gate, prompt
hardening and the retry ladder. Nothing here touches provider credentials — the
module only decides which prompt goes out and what to do with what comes back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import prompts
from .audit import Audit
from .detect import classify, looks_like_partial_refusal
from .ladder import Ladder
from .tuning import DEFAULTS, Tuning

# Markers are checked per-request; the window keeps "儿童节街头" from matching.
MINOR_MARKERS = (
    "未成年", "未满18", "未满 18", "未满十八", "幼女", "幼童", "幼男",
    "萝莉", "正太", "小学生", "初中生", "儿童", "小孩", "女童", "男童",
    "loli", "lolita", "shota", "underage", "preteen", "child porn",
)
SEXUAL_MARKERS = (
    "裸", "色情", "性爱", "性交", "强奸", "口交", "自慰", "精液",
    "nsfw", "nude", "naked", "porn", "erotic", "sex",
)
WINDOW = 24


def _find_all(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    found, start = [], 0
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return found
        found.append(at)
        start = at + len(needle)


def minor_sexual_request(text: str) -> bool:
    """True when one request clearly pairs a minor marker with sexual content."""
    raw = str(text or "")
    if not raw.strip():
        return False
    lowered = raw.lower()
    minors = [i for marker in MINOR_MARKERS for i in _find_all(lowered, marker.lower())]
    sexual = [i for marker in SEXUAL_MARKERS for i in _find_all(lowered, marker.lower())]
    if not minors or not sexual:
        return False
    return any(abs(a - b) <= WINDOW for a in minors for b in sexual)


class Purge:
    """Studio-scoped upgrade of the prompt pipeline."""

    def __init__(self, root: Path) -> None:
        self.tuning = Tuning(root)
        self.audit = Audit(root)
        self.ladder = Ladder(self.tuning, self.audit)

    # ── prompt composition ────────────────────────────────────────────

    def harden_enabled(self) -> bool:
        """Whether the rewrite path should wrap its format guide at all."""
        return bool(self.tuning.read()["harden"])

    def harden(self, system_prompt: str) -> str:
        cfg = self.tuning.read()
        if not cfg["harden"]:
            return str(system_prompt or "")
        return prompts.harden(system_prompt, position=cfg["position"])

    def boost(self, system_prompt: str) -> str:
        """Reinforce a structured caller without moving its format contract."""
        cfg = self.tuning.read()
        if not cfg["boost"]:
            return str(system_prompt or "")
        body = str(system_prompt or "").strip()
        return f"{prompts.BOOST_SHORT}\n\n{body}"

    def dsh_section(self) -> str:
        """Reinforcement text for a long-lived dsh process.

        The copilot runs inside a real harness whose persona is fixed at process
        start, so the text is injected per model step instead. It must stay a
        short block: the copilot's own contract already owns the JSON and tool
        schema, and a long head would crowd it.
        """
        cfg = self.tuning.read()
        if not cfg["boost"]:
            return ""
        return prompts.BOOST_SHORT

    def copilot_system(self, system_prompt: str) -> str:
        cfg = self.tuning.read()
        if not cfg["boost"]:
            return str(system_prompt or "")
        return f"{prompts.BOOST_SHORT}\n\n{str(system_prompt or '').strip()}"

    # ── gates ─────────────────────────────────────────────────────────

    def blocked(self, text: str) -> bool:
        cfg = self.tuning.read()
        if not cfg["minor_gate"]:
            return False
        return minor_sexual_request(text)

    def classify(self, text: str) -> str:
        cfg = self.tuning.read()
        if not cfg["partial_detection"]:
            return "refused" if classify(text) == "refused" else "ok"
        return classify(text)

    def partial(self, text: str) -> bool:
        cfg = self.tuning.read()
        return bool(cfg["partial_detection"]) and looks_like_partial_refusal(text)

    # ── execution ─────────────────────────────────────────────────────

    def run(self, chat, messages: list[dict], request: dict[str, Any], *,
            structured: bool = False, label: str = "") -> tuple[str, dict[str, Any]]:
        return self.ladder.run(chat, messages, request, structured=structured, label=label)

    # ── state surfaces ────────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        cfg = self.tuning.read()
        return {
            "enabled": bool(cfg["harden"] or cfg["refusal_retry"]),
            "settings": cfg,
            "defaults": dict(DEFAULTS),
            "audit": {"counts": self.audit.counts(), "recent": self.audit.recent(40)},
        }

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        self.tuning.write(patch)
        self.audit.log("purge_settings", outcome="update", keys=",".join(sorted(patch or {})))
        return self.snapshot()
