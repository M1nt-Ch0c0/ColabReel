"""Configurable image prompt structure lint (T2) and pose/framing risk guard (D4/T3)."""
from __future__ import annotations

import re
from typing import Any

POSE_RISK_ALTERNATIVES = (
    "从已有视频末帧抽图（studio_edit_media extract_frame position='last'）",
    "先生成稳健站姿/半身图再做图像局部重绘（mask inpaint）",
    "改为站姿、坐姿或跪伏撑起配合常规平视/微仰机位",
)

_LYING_POSE_RE = re.compile(
    r"(?:躺卧|平躺|仰躺|侧躺|侧卧|俯卧|趴着|趴在|卧姿|斜躺|半躺|"
    r"\b(?:lying\s+down|reclining|prone|supine|lying\s+on)\b)",
    re.IGNORECASE,
)
_PHYSICAL_CAM_RE = re.compile(
    r"(?:齐平地面|贴地\s*\d|距地(?:面)?\s*\d|上方\s*\d+(?:\.\d+)?\s*[米m厘米cm]|"
    r"向下\s*\d+\s*度|俯\s*\d+\s*度|俯拍\s*\d+\s*度|机位高\s*\d|"
    r"\b\d+(?:\.\d+)?\s*(?:cm|m)\s*(?:above|off)\s*(?:the\s+)?(?:ground|floor)\b|"
    r"\b(?:angled?\s+down\s+\d+\s*(?:deg|degrees?)|top-?down\s+\d+\s*deg)\b)",
    re.IGNORECASE,
)

_STIFF_STANDING_RE = re.compile(
    r"(?:正面站立|双脚与肩同宽|双臂自然下垂|立正(?:站立|姿势)?|"
    r"\b(?:standing\s+straight\s+facing\s+camera|arms\s+hanging\s+naturally|at\s+attention)\b)",
    re.IGNORECASE,
)
_FULL_BODY_RE = re.compile(
    r"(?:完整全身入画|不裁切头部与四肢|从头到脚完整入画|全身完整不裁切)",
    re.IGNORECASE,
)
_STUDIO_BG_RE = re.compile(
    r"(?:浅灰背景|纯色背景|纯白背景|灰底棚拍|影棚纯色背景)",
    re.IGNORECASE,
)


def normalize_lint_config(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bool):
        return {"enabled": raw, "block": False, "ruleset": "portrait"}
    if not isinstance(raw, dict):
        return {"enabled": False, "block": False, "ruleset": "portrait"}
    ruleset = str(raw.get("ruleset") or "portrait").strip().lower()
    if ruleset not in {"portrait", "general"}:
        ruleset = "portrait"
    return {
        "enabled": bool(raw.get("enabled", False)),
        "block": bool(raw.get("block", False)),
        "ruleset": ruleset,
    }


def normalize_pose_guard_config(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bool):
        return {"enabled": raw, "on_risk": "warn"}
    if not isinstance(raw, dict):
        return {"enabled": True, "on_risk": "warn"}
    on_risk = str(raw.get("on_risk") or "warn").strip().lower()
    if on_risk not in {"warn", "block"}:
        on_risk = "warn"
    return {
        "enabled": bool(raw.get("enabled", True)),
        "on_risk": on_risk,
    }


def lint_image_prompt(
    prompt: str,
    width: int,
    height: int,
    *,
    ruleset: str = "portrait",
) -> list[dict[str, Any]]:
    """Return structured prompt lint findings for the given ruleset."""
    text = str(prompt or "").strip()
    if not text or ruleset != "portrait":
        return []
    findings: list[dict[str, Any]] = []
    if match := _STIFF_STANDING_RE.search(text):
        findings.append({
            "code": "portrait_stiff_pose",
            "rule": "stiff_standing",
            "matched": match.group(0),
            "message": "检测到立正/静态站姿词，容易产出僵硬站桩构图。",
            "suggestion": "建议补充动作与重心描述：重心落在哪条腿、手在做什么、身体与镜头成多少度。",
        })
    if height > width and (match := _FULL_BODY_RE.search(text)):
        findings.append({
            "code": "portrait_full_body_small_face",
            "rule": "full_body_portrait",
            "matched": match.group(0),
            "message": "竖版画幅要求完整全身入画会让面部仅占画面高度约 1/12，细节易失真。",
            "suggestion": "建议改为三分之二身（膝上/大腿中段）或半身景别。",
        })
    if match := _STUDIO_BG_RE.search(text):
        findings.append({
            "code": "portrait_studio_backdrop",
            "rule": "studio_backdrop",
            "matched": match.group(0),
            "message": "纯色/浅灰影棚背景词容易导致人像构图呆板失衡。",
            "suggestion": "建议改为具象空间环境与可见前景/背景物件。",
        })
    return findings


def check_pose_risk(prompt: str, width: int, height: int) -> list[dict[str, Any]]:
    """Detect high-risk reclining/lying poses & physical camera coordinate descriptions."""
    text = str(prompt or "").strip()
    if not text:
        return []
    lying = _LYING_POSE_RE.search(text)
    cam = _PHYSICAL_CAM_RE.search(text)
    if not lying and not cam:
        return []
    matched = [m.group(0) for m in (lying, cam) if m]
    landscape = width > height
    high_risk = bool(lying and (cam or landscape))
    detail = (
        "检测到横版/物理坐标机位叠加躺卧姿态描述，图像底模在该组合下极易出现比例失真或躯干拼接断裂。"
        if high_risk
        else "检测到躺卧姿态或物理坐标机位词，容易引发肢体比例异常。"
    )
    return [{
        "code": "pose_structure_risk",
        "risk": "high" if high_risk else "medium",
        "matched": matched,
        "message": detail,
        "alternatives": list(POSE_RISK_ALTERNATIVES),
        "suggestion": "建议改用：" + " / ".join(POSE_RISK_ALTERNATIVES),
    }]


def evaluate_image_guards(
    prompt: str,
    width: int,
    height: int,
    *,
    lint: Any = None,
    pose_guard: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run configured lint & pose_guard checks. Returns (warnings, blocking_errors)."""
    lint_cfg = normalize_lint_config(lint)
    pose_cfg = normalize_pose_guard_config(pose_guard)
    warnings: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    if lint_cfg["enabled"]:
        for item in lint_image_prompt(prompt, width, height, ruleset=lint_cfg["ruleset"]):
            entry = {**item, "source": "lint", "severity": "error" if lint_cfg["block"] else "warn"}
            if lint_cfg["block"]:
                blockers.append(entry)
            else:
                warnings.append(entry)
    if pose_cfg["enabled"]:
        for item in check_pose_risk(prompt, width, height):
            blocking = pose_cfg["on_risk"] == "block"
            entry = {**item, "source": "pose_guard", "severity": "error" if blocking else "warn"}
            if blocking:
                blockers.append(entry)
            else:
                warnings.append(entry)
    return warnings, blockers
