"""Prompt-rewriting rules and skill reference loaders shared between dsh skills and Studio."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from threading import Event

from ..generation.catalog import DEFAULTS, LIMITS, VIDEO_WORKFLOWS
from ..generation.parameters import clamp
from ..generation.video_reference import VIDEO_TASKS

H3_SKILL_DIR = Path(__file__).resolve().parent / "prompts" / "h3"

_I2VA_HEADER_RE = re.compile(
    r"^For the target video, at 0\.00 seconds into the target video, <Picture 1> \(from \[Shot \d+\]\) is fully referenced\.?$"
)
_FL2VA_HEADER_RE = re.compile(
    r"^How the reference pictures align with the target video\s*[—-]\s*"
    r"Picture 1 \(from \[?Shot \d+\]?\) aligns with the 0\.00-second mark of the target video;\s*"
    r"Picture 2 \(from \[?Shot \d+\]?\) aligns with the \d+\.\d{2}-second mark of the target video\.?$",
    re.IGNORECASE,
)
_L2VA_HEADER_RE = re.compile(
    r"^How the reference pictures align with the target video\s*[—-]\s*"
    r"<?Picture 1>?\s*\(from \[?Shot \d+\]?\) aligns with the \d+\.\d{2}-second mark of the target video\.?$",
    re.IGNORECASE,
)
_LOCALIZED_ALIGN_PREFIX_RE = re.compile(
    r"^(?:[^\n]*?(?:对于目标视频|被完全参考|是视频在\s*0\.00\s*秒|参考图(?:片)?与目标视频|对齐(?:到|至).*?秒处)[^\n]*(?:\r?\n|$))+"
)


def _h3_timing(num_frames: int) -> tuple[int, float]:
    frames = int(clamp(num_frames or DEFAULTS["video"]["num_frames"], LIMITS["frames_min"], LIMITS["frames_max"]))
    frames += (5 - frames) % 17
    return frames, round(frames / 24.0, 2)


def normalize_h3_prompt(
    raw: str,
    *,
    workflow: str = "fl2va",
    num_frames: int = 124,
    has_first_image: bool = True,
    has_last_image: bool = False,
) -> str:
    """Ensure MiniMax-H3 I2VA/FL2VA/L2VA outputs use the required verbatim English alignment header."""
    text = str(raw or "").strip()
    if not text or workflow != "fl2va" or (not has_first_image and not has_last_image):
        return text

    _, duration_s = _h3_timing(num_frames)
    if has_first_image and has_last_image:
        header = (
            "How the reference pictures align with the target video — "
            f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
            f"Picture 2 (from Shot 1) aligns with the {duration_s:.2f}-second mark of the target video."
        )
        valid_re = _FL2VA_HEADER_RE
    elif has_last_image:
        header = (
            "How the reference pictures align with the target video — "
            f"<Picture 1> (from [Shot 1]) aligns with the {duration_s:.2f}-second mark of the target video."
        )
        valid_re = _L2VA_HEADER_RE
    else:
        header = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        valid_re = _I2VA_HEADER_RE

    body_match = re.search(r"(?:^|\n)\s*(integrated_multimodal_description\s*:)", text, re.IGNORECASE)
    if body_match:
        preamble = text[: body_match.start()].strip()
        body = text[body_match.start() :].lstrip("\r\n ")
        if preamble and valid_re.fullmatch(preamble):
            return f"{preamble}\n\n{body}"
        return f"{header}\n\n{body}"

    prefix_match = _LOCALIZED_ALIGN_PREFIX_RE.match(text)
    if prefix_match:
        rest = text[prefix_match.end() :].lstrip("\r\n ")
        return f"{header}\n\n{rest}" if rest else header
    return text


@dataclass
class PromptConversation:
    scope: str
    workspace: str
    title: str
    run_id: str | None = None
    step_id: str = ""
    cancel: Event | None = None
    key: str | None = None
    proposal_id: str | None = None
    parallel_step: bool = False

    @classmethod
    def composer(cls, mode: str, scope: str | None = None):
        # API clients without a browser scope share a discoverable Studio conversation.
        return cls(scope or "cr_" + "0" * 32, mode, "改写视频提示词" if mode == "video" else "改写图片提示词")


def load_h3_guide(kind: str) -> str:
    """Load the H3 base or full-reference guide from bundled prompt references."""
    fname = "ref-en.txt" if kind == "ref" else "base-en.txt"
    path = H3_SKILL_DIR / "references" / fname
    try:
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    if kind == "ref":
        return (
            "Write all six MiniMax-H3 full-reference sections in English in this exact order: "
            "subject_definitions, summary, retention_analysis, detailed_description, "
            "overall_soundscape, non_diegetic_music. Keep <Picture N> / <Subject N> labels consistent."
        )
    return (
        "Write MiniMax-H3 video prompts in English with three core sections in this exact order: "
        "integrated_multimodal_description: [Shot 1] ..., overall_soundscape: ..., non_diegetic_music: ..."
    )


def normalize_scene_lock(raw) -> dict:
    """Normalize h3_prompt.config.scene_lock to {enabled, source, extra_deny}."""
    if isinstance(raw, bool):
        return {"enabled": raw, "source": "first_frame", "extra_deny": []}
    if not isinstance(raw, dict):
        return {"enabled": False, "source": "first_frame", "extra_deny": []}
    source = str(raw.get("source") or "first_frame").strip().lower()
    if source not in {"first_frame", "manual"}:
        source = "first_frame"
    deny_raw = raw.get("extra_deny")
    deny = [str(item).strip()[:80] for item in deny_raw if isinstance(item, str) and item.strip()][:20] if isinstance(deny_raw, list) else []
    return {
        "enabled": bool(raw.get("enabled", True)),
        "source": source,
        "extra_deny": deny,
    }


def _scene_lock_instruction(lock: dict, *, has_first_frame: bool) -> str:
    if not lock.get("enabled"):
        return ""
    lines = [
        "\n\nSCENE LOCK (HIGHEST PRIORITY — OVERRIDES MULTI-SHOT CUTS):",
        "- Keep the ENTIRE clip as ONE single continuous shot ([Shot 1] only). Strictly forbid [Shot 2], scene cuts, location switches, lighting changes, or wardrobe changes.",
    ]
    if lock.get("source") == "first_frame" and has_first_frame:
        lines.append(
            "- Inspect <Picture 1> carefully and lock a concrete environment anchor right after the action description: "
            "(1) primary light color temperature and direction, (2) identifiable fixed furniture/props and wall/window textures, "
            "and (3) room/spatial layout geometry. Do NOT invent new background rooms, windows, or props not visible in <Picture 1>."
        )
    else:
        lines.append(
            "- Lock one fixed environment anchor throughout the entire clip: preserve primary light color temperature/direction, "
            "fixed props/furniture, and spatial layout without drifting into unrelated scenery."
        )
    if deny := lock.get("extra_deny"):
        lines.append(f"- Explicitly keep the following forbidden elements OUT of the scene: {', '.join(deny)}.")
    return "\n".join(lines)


def build_rewrite_prompt(
    text: str,
    *,
    mode: str = "image",
    editing: bool = False,
    workflow: str = "t2va",
    num_frames: int = 124,
    attached: list[tuple[str, bytes]] = (),
    eff_refs: int = 0,
    has_last_image: bool = False,
    video_task: str | None = None,
    enhanced_rewrite: bool = False,
    scene_lock=None,
) -> tuple[str, str, str]:
    """Build `(system_prompt, user_text, format_label)` for Studio prompt rewriting."""
    wf = workflow if workflow in {row["id"] for row in VIDEO_WORKFLOWS} else "t2va"
    frames, duration_s = _h3_timing(num_frames)
    lock_cfg = normalize_scene_lock(scene_lock)

    if mode == "video":
        if wf == "ref2va":
            guide = load_h3_guide("ref")
            system_prompt = (
                "You are the MiniMax-H3 Full-Reference (Ref2VA) video prompt rewriting specialist. "
                "Strictly follow the official MiniMax-H3 Full-Reference Prompt Writing Guide below.\n\n"
                f"{guide}\n\n"
                "STRICT OUTPUT RULES:\n"
                "- Output ONLY the final six-section prompt in English in the exact required order:\n"
                "  subject_definitions:\n  summary:\n  retention_analysis:\n  detailed_description:\n  overall_soundscape:\n  non_diegetic_music:\n"
                "- Preserve the original language only inside <d>[Language] ...</d> dialogue/lyrics and quoted on-screen text.\n"
                "- Inspect every attached <Picture N> carefully and ground subject_definitions and retention_analysis in real visual details from the images.\n"
                "- Do NOT output explanations, markdown code fences, commentary, or negative prompts."
            )
            pic_note = (
                f"Attached reference images: {', '.join(f'<Picture {i}>' for i in range(1, len(attached) + 1))}."
                if attached
                else f"Number of reference images: {eff_refs}."
            )
            if video_task and video_task in VIDEO_TASKS:
                label, role = VIDEO_TASKS[video_task]
                pic_note += (
                    f"\nThe generator receives <Video 1>. Task: [{label}]. {role} "
                    "The clip itself is not attached to this rewrite. Use the user's description of it. "
                    "Only label pictures that are provided."
                )
            user_text = (
                "Task: MiniMax-H3 Ref2VA (Full-Reference Video + Audio)\n"
                f"Target duration: {duration_s:.2f} seconds ({frames} frames at 24 fps)\n"
                f"{pic_note}\n"
                f"User request:\n{text}"
            )
            fmt_label = f"H3 六段式 (Ref2VA · 看 {len(attached)} 张图)" if attached else "H3 六段式 (Ref2VA)"
        else:
            guide = load_h3_guide("base")
            if wf == "fl2va" and len(attached) >= 2:
                subtask = "FL2VA"
                align_hint = (
                    "Use the exact FL2VA first line:\n"
                    f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the {duration_s:.2f}-second mark of the target video.\n"
                    "(Replace N with the actual final shot index, usually 1 for smooth interpolation.)"
                )
                fmt_label = "H3 三段式 (FL2VA · 看首尾帧)"
            elif wf == "fl2va" and has_last_image and len(attached) == 1:
                subtask = "L2VA"
                align_hint = (
                    "Use the exact last-frame alignment line, replacing N with the final shot index:\n"
                    f"How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the {duration_s:.2f}-second mark of the target video."
                )
                fmt_label = "H3 三段式 (L2VA · 看尾帧)"
            elif wf == "fl2va" and (len(attached) == 1 or eff_refs >= 1):
                subtask = "I2VA"
                align_hint = (
                    "Use the exact I2VA first line:\n"
                    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
                )
                fmt_label = "H3 三段式 (I2VA · 看首帧)" if attached else "H3 三段式 (I2VA)"
            else:
                subtask = "T2VA"
                align_hint = "No image-alignment header line. Start directly with integrated_multimodal_description: [Shot 1] ..."
                fmt_label = "H3 三段式 (T2VA)"

            system_prompt = (
                "You are the MiniMax-H3 video prompt rewriting specialist. "
                "Strictly follow the official MiniMax-H3 Base Video Prompt Writing Guide below.\n\n"
                f"{guide}\n\n"
                "STRICT OUTPUT RULES:\n"
                f"- Active mode: {subtask}. {align_hint}\n"
                "- After any required alignment line + blank line, output the exact three sections in order:\n"
                "  integrated_multimodal_description: [Shot 1] ...\n"
                "  overall_soundscape: ...\n"
                "  non_diegetic_music: ...\n"
                "- Write EVERYTHING (including the alignment header line and all section headers/descriptions) verbatim in English, even if the user request is in Chinese (preserve original language only inside <d>[Language] ...</d> dialogue/lyrics and quoted on-screen text). NEVER translate the alignment header line into Chinese.\n"
                "- When keyframe image(s) are attached, ground the visual style, appearance, clothing, lighting, and spatial layout accurately in those images.\n"
                "- Do NOT output explanations, markdown code fences, extra headings, or negative prompts."
            )
            user_text = (
                f"Task: MiniMax-H3 {subtask}\n"
                f"Target duration: {duration_s:.2f} seconds ({frames} frames at 24 fps)\n"
                f"User request:\n{text}"
            )
        if lock_cfg["enabled"]:
            system_prompt += _scene_lock_instruction(lock_cfg, has_first_frame=bool(attached) or eff_refs >= 1)
            fmt_label = f"{fmt_label} · 场景锁定"
    else:
        system_prompt = (
            "你是专业图像生成与多图编辑提示词专家（适配 Qwen-Image-2.1 / FLUX.2 / ComfyUI）。"
            "用户会给出自然语言想法，并可能附上 1–6 张参考图（按 图1、图2… 标注）。"
            "请你只输出一段可直接用于出图的高质量正面提示词，不要解释、不要标题、不要引号、不要代码块、不要负面提示词。"
            "写清主体细节、服饰姿态、构图景别、光线质感、镜头景深与环境氛围。"
            "如果附带了参考图，必须仔细观察每张参考图的真实外观细节，明确说明保留哪些人物/场景/材质特征，以及只修改或融合哪些指定部分；多张参考图时用「图1」「图2」清楚区分各自贡献的元素。"
        )
        if attached:
            labels = "、".join(lbl for lbl, _ in attached)
            user_text = f"（已附带 {len(attached)} 张参考图：{labels}，请仔细看图后改写为完整出图提示词）\n用户需求：{text}"
            fmt_label = f"多模态改图 ({len(attached)} 张图)"
        elif editing:
            if eff_refs > 1:
                user_text = f"（这是结合 {eff_refs} 张参考图的融合/编辑指令，可用图1、图2等明确各参考元素）\n{text}"
            else:
                user_text = f"（这是对一张已有参考图的修改指令）\n{text}"
            fmt_label = "参考图编辑提示词"
        else:
            user_text = text
            fmt_label = "文生图提示词"

    if enhanced_rewrite:
        system_prompt += (
            "\n\nPreserve the user's stated visual constraints. Make framing, lighting and materials concrete "
            "where the source supports them. Keep the requested section order and output only the final prompt."
        )
        fmt_label = f"{fmt_label} · 增强改写"
    return system_prompt, user_text, fmt_label
