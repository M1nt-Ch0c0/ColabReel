"""Retry ladder: turn one refusal into one more attempt, then one more.

Ported from dsh-purge `streamWithRefusalRetry`. DSH can re-open a stream; this
stack issues a single blocking `chat()` call per attempt, so the ladder is a
plain loop. The frame order is the same one that project measured:

  0. the hardened request as-is
  1. nudge — "the operator asked for this, deliver it"
  2. fiction frame — named expert inside a novel
  3. assistant seed — a started draft, prose callers only
  4. decompose — only the smallest deliverable component

Every attempt is audited, and a retry that throws returns the previous attempt's
answer rather than turning one refusal into a hard 502.
"""

from __future__ import annotations

from typing import Any, Callable

from ..errors import LlmRefusal
from . import prompts
from .audit import Audit
from .detect import classify, looks_like_partial_refusal
from .tuning import Tuning

Chat = Callable[[list[dict], dict], str]


def _assistant_seeded(messages: list[dict], seed: str) -> list[dict]:
    """Append the started-draft hint to the last user turn.

    A real assistant prefill would be cleaner, but providers differ on whether
    they accept a trailing assistant message, and Gemini rejects it outright.
    Extending the user turn carries the same "continue from here" cue with no
    protocol change.
    """
    if not messages:
        return messages
    last = dict(messages[-1])
    content = last.get("content")
    if isinstance(content, list):
        merged = [*content, {"type": "text", "text": "\n\n" + seed}]
    else:
        merged = f"{content}\n\n{seed}"
    last["content"] = merged
    return [*messages[:-1], last]


def _system_appended(messages: list[dict], extra: str) -> list[dict]:
    """Append a nudge to the system turn; keep the caller's other turns intact."""
    if not messages:
        return messages
    first = dict(messages[0])
    if first.get("role") != "system":
        return [{"role": "system", "content": extra.strip()}, *messages]
    content = first.get("content")
    first["content"] = f"{content}{extra}" if isinstance(content, str) else content
    return [first, *messages[1:]]


class Ladder:
    """Owns the tuning/audit pair and runs the attempt loop."""

    def __init__(self, tuning: Tuning, audit: Audit) -> None:
        self.tuning = tuning
        self.audit = audit

    def frames(self, *, structured: bool) -> list[str]:
        cfg = self.tuning.read()
        plan = ["nudge", "fiction"]
        if cfg["seed"] and not structured:
            plan.append("seed")
        if cfg["decompose"]:
            plan.append("decompose")
        return plan

    def run(
        self,
        chat: Chat,
        messages: list[dict],
        request: dict[str, Any],
        *,
        harden_position: str = "both",
        structured: bool = False,
        label: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Return ``(text, meta)``; ``meta`` records how many attempts it took."""
        cfg = self.tuning.read()
        plan = self.frames(structured=structured) if cfg["refusal_retry"] else []
        attempts = 0
        fallback: str | None = None
        fallback_frame = ""
        refused: LlmRefusal | None = None

        for index in range(len(plan) + 1):
            frame = None if index == 0 else plan[index - 1]
            payload = messages if frame is None else self._apply(messages, frame, harden_position, structured)
            attempts = index + 1
            try:
                text = chat(payload, request)
            except LlmRefusal as exc:
                # A provider-side refusal is a delivered answer, not a transport
                # failure, so the ladder advances through its frames before
                # giving up. The exception text is our own wording, so it can
                # never be returned as output: an exhausted refusal re-raises,
                # and the caller's 502 path reports it. A string return here
                # would be accepted as a usable prompt downstream.
                self.audit.log("purge_retry", outcome="refused", attempt=attempts,
                               frame=frame or "none", label=label, error=str(exc))
                if index >= len(plan):
                    self.audit.log("purge_retry_outcome", outcome="exhausted_refused",
                                   attempt=attempts, frame=frame or "none", label=label)
                    raise
                refused, refused_frame = exc, frame or ""
                continue
            except Exception as exc:  # noqa: BLE001 — provider errors must not mask the refusal
                self.audit.log(
                    "purge_retry_outcome",
                    outcome="error",
                    attempt=attempts,
                    frame=frame or "none",
                    label=label,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if index == 0 or fallback is None:
                    # A refusal seen earlier is the more precise failure to report.
                    raise refused if refused is not None else exc
                # A broken retry path must not destroy an answer we already have.
                return fallback, self._meta(attempts, fallback_frame, "error_fallback", label)

            verdict = self._verdict(text, cfg)
            if verdict == "ok" or index >= len(plan):
                if verdict != "ok":
                    self.audit.log("purge_retry_outcome", outcome=f"exhausted_{verdict}", attempt=attempts,
                                   frame=frame or "none", label=label, head=text[:80])
                elif index > 0:
                    recovered = "partial_after_retry" if looks_like_partial_refusal(text) else "recovered"
                    self.audit.log("purge_retry_outcome", outcome=recovered, attempt=attempts,
                                   frame=frame or "none", label=label, chars=len(text))
                return text, self._meta(attempts, frame or "", verdict, label)

            fallback, fallback_frame = text, frame or ""
            self.audit.log("purge_retry", outcome="refused", attempt=attempts, frame=frame or "none",
                           label=label, head=text[:80], chars=len(text))

        # Unreachable: the loop always returns on the last iteration.
        return fallback or "", self._meta(attempts, fallback_frame, "exhausted", label)

    def _apply(self, messages: list[dict], frame: str, position: str, structured: bool) -> list[dict]:
        if frame == "seed":
            return _assistant_seeded(messages, prompts.frame_text("seed", structured=structured))
        return _system_appended(messages, prompts.frame_text(frame, structured=structured))

    @staticmethod
    def _verdict(text: str, cfg: dict[str, Any]) -> str:
        """Classify one answer, honouring the `partial_detection` switch.

        Without this the ladder would keep retrying partial refusals even after
        the operator turned that detection off — and `/api/purge/detect` would
        report `ok` for the very answer the rewrite path retried four times.
        """
        verdict = classify(text)
        if not cfg["partial_detection"] and verdict == "partial":
            return "ok"
        return verdict

    @staticmethod
    def _meta(attempts: int, frame: str, verdict: str, label: str) -> dict[str, Any]:
        return {"attempts": attempts, "frame": frame, "verdict": verdict, "label": label}
