"""MiniMax-H3 source clip validation and reference roles."""
from __future__ import annotations

import re
from pathlib import Path

from ..media import probe_media

VIDEO_TASKS = {
    "edit": (
        "video editing",
        "The target video is an edited version of <Video 1>. "
        "Retain its subjects, timing and camera work except for the requested changes.",
    ),
    "continue": (
        "video continuation",
        "Generate the next segment starting where <Video 1> ends, "
        "carrying its action and camera motion forward.",
    ),
    "motion": (
        "reference generation",
        "Follow the blocking, timing and camera movement of <Video 1>. "
        "Use <Picture 1> for the character's face, costume and materials.",
    ),
}


def _required_labels(task: str, image_count: int) -> list[str]:
    label, _ = VIDEO_TASKS[task]
    labels = [label]
    if image_count > 0 and task != "motion":
        labels.append("reference generation")
    return labels


def _required_pictures(task: str, image_count: int) -> list[str]:
    count = max(int(image_count or 0), 1 if task == "motion" else 0)
    return [f"<Picture {i}>" for i in range(1, count + 1)]


def _picture_sentence(pictures: list[str], *, additional: bool = False) -> str:
    if not pictures:
        return ""
    joined = ", ".join(pictures)
    if additional:
        return f"Use {joined} as additional visual references."
    return f"Use {joined} as visual references for the request."


def reference_prompt(prompt: str, task: str, image_count: int = 0) -> str:
    """Idempotently enrich plain or six-section ``summary:`` prompts with <Video 1> and <Picture 1..N>."""
    label, role = VIDEO_TASKS[task]
    req_labels = _required_labels(task, image_count)
    req_pics = _required_pictures(task, image_count)

    # Keep the official six-section structure for rewritten or hand-authored prompts.
    summary = re.search(r"(?im)^summary:\s*", prompt)
    if summary:
        rest = prompt[summary.end():]
        prefix = re.match(r"\[([^\]\n]*)\]", rest)
        labels = [s.strip() for s in prefix[1].split("+")] if prefix else []
        has_all_labels = all(req in labels for req in req_labels)
        has_all_refs = "<Video 1>" in prompt and all(pic in prompt for pic in req_pics)
        if has_all_labels and has_all_refs:
            return prompt

        extra = [
            s
            for s in labels
            if s and s not in (label, "video editing", "video continuation", "reference generation")
        ]
        tag = " + ".join(dict.fromkeys([*req_labels, *extra]))
        body = rest[prefix.end() if prefix else 0:].lstrip()

        additions: list[str] = []
        if "<Video 1>" not in prompt:
            additions.append(role)
        added_text = " ".join(additions)
        missing_pics = [pic for pic in req_pics if pic not in prompt and pic not in added_text]
        if missing_pics:
            additions.append(_picture_sentence(missing_pics, additional=(task == "motion" and "<Picture 1>" in (prompt + added_text))))
        inserted = (" ".join(additions) + " ") if additions else ""
        return f"{prompt[:summary.end()]}[{tag}] {inserted}{body}"

    # Plain prompt path: recognize an already-prefixed header line so f(f(p)) == f(p).
    first_line, sep, tail = prompt.partition("\n")
    head_match = re.match(r"^\[([^\]\n]*)\]\s*", first_line)
    if head_match:
        labels = [s.strip() for s in head_match[1].split("+")]
        has_all_labels = all(req in labels for req in req_labels)
        has_all_refs = "<Video 1>" in prompt and all(pic in prompt for pic in req_pics)
        if has_all_labels and has_all_refs:
            return prompt

    tag = " + ".join(req_labels)
    header_parts = [role]
    missing_pics = [pic for pic in req_pics if pic not in role]
    if missing_pics:
        header_parts.append(_picture_sentence(missing_pics, additional=(task == "motion")))
    return f"[{tag}] {' '.join(header_parts)}\n{prompt}"


def probe_reference_video(path: Path) -> float:
    duration = probe_media(path).duration_s
    if not 2 <= duration <= 15:
        raise ValueError(f"参考视频时长为 {duration:.2f} 秒，请截取 2–15 秒的片段")
    return duration
