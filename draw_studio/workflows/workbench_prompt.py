"""Authoritative workbench system prompt, skills catalog, and 3-tier per-turn context note."""
from __future__ import annotations

from functools import cache
from pathlib import Path
import re

_SKILLS_DIR = Path(__file__).with_name("skills")
_FRONTMATTER_RE = re.compile(r"^---\r?\n([\s\S]*?)\r?\n---\r?\n*")


def _parse_skill_file(path: Path, fallback_name: str) -> tuple[str, str, str]:
    raw = path.read_text(encoding="utf-8")
    name = fallback_name
    description = fallback_name
    body = raw.strip()
    match = _FRONTMATTER_RE.match(raw)
    if match:
        for line in match.group(1).splitlines():
            kv = re.match(r"^([A-Za-z0-9_-]+):\s*(.+)$", line.strip())
            if not kv:
                continue
            val = kv.group(2).strip().strip("'\"")
            if kv.group(1) == "name" and val:
                name = val
            elif kv.group(1) == "description" and val:
                description = val
        body = raw[match.end():].strip()
    return name, description, body


@cache
def legacy_workbench_skill(workflow: bool) -> str:
    """Legacy full-skill block injected per-turn only for pre-1.4.0 bridge plugins."""
    folder = _SKILLS_DIR / "colabreel-workbench"
    skill = (folder / "SKILL.md").read_text(encoding="utf-8")
    section = (folder / ("workflow.md" if workflow else "composer.md")).read_text(encoding="utf-8")
    return f'<skill_content name="colabreel-workbench">\n{skill}\n{section}</skill_content>'


@cache
def workbench_system_prompt() -> str:
    """Authoritative static workbench instructions pushed once in hello_ack.system_prompt."""
    folder = _SKILLS_DIR / "colabreel-workbench"
    _, _, core = _parse_skill_file(folder / "SKILL.md", "colabreel-workbench")
    workflow_md = (folder / "workflow.md").read_text(encoding="utf-8").strip()
    composer_md = (folder / "composer.md").read_text(encoding="utf-8").strip()
    return (
        "本会话由 ColabReel 创作工作台发起。以下规则对整段会话持续有效；"
        "工作台网页端发出的回合会附带当前舞台快照与当区护栏，桌面端直接发消息或 /goal 自动续跑回合不会附带工作台快照，"
        "需通过 studio_read_context({}) 核对最新工作目标与状态，不再重复粘贴规则全文。\n\n"
        f"{core}\n\n{workflow_md}\n\n{composer_md}"
    )


@cache
def workbench_skills_payload() -> list[dict[str, str]]:
    """Authoritative skills pushed once in hello_ack.skills for DSH ctx.skills.register."""
    skills: list[dict[str, str]] = []
    wb_dir = _SKILLS_DIR / "colabreel-workbench"
    if (wb_dir / "SKILL.md").is_file():
        name, desc, core = _parse_skill_file(wb_dir / "SKILL.md", "colabreel-workbench")
        wf_text = (wb_dir / "workflow.md").read_text(encoding="utf-8").strip()
        cp_text = (wb_dir / "composer.md").read_text(encoding="utf-8").strip()
        skills.append({
            "name": name,
            "description": desc,
            "source": "colabreel",
            "content": f"{core}\n\n{wf_text}\n\n{cp_text}",
        })
    for slug in ("h3-prompt-writing", "image-prompt-writing"):
        path = _SKILLS_DIR / slug / "SKILL.md"
        if path.is_file():
            name, desc, body = _parse_skill_file(path, slug)
            skills.append({
                "name": name,
                "description": desc,
                "source": "colabreel",
                "content": body,
            })
    return skills


def _workspace_kind(workspace: str | None) -> str:
    return "workflow" if workspace == "workflow" else "composer"


def build_context_note(
    editor,
    *,
    prior_workspace: str | None = None,
    prior_run_id: str | None = None,
    dynamic_system_prompt: bool = True,
) -> str:
    """Build the per-turn context note.

    For v1.4.0+ plugins supporting ``dynamic_system_prompt``, emits a ~80-120 token
    live stage snapshot plus 2 workspace-tailored recency guardrail lines (and a
    one-line transition reminder on ``composer <-> workflow``, ``image <-> video``,
    or ``Run A <-> Run B`` transitions).
    For older plugins without ``dynamic_system_prompt``, falls back to embedding the
    legacy workbench skill document.
    """
    with editor.lock:
        workspace = editor.workspace
        run_id = editor.run_id
        selected = editor.selected
        selected_shot = editor.selected_shot
        editor_snap = editor.editor
        composer = dict(editor.composer) if isinstance(editor.composer, dict) else None

    if not dynamic_system_prompt:
        parts = [f"工作区={workspace}"]
        if run_id:
            parts.append(f"运行={run_id}")
        if selected:
            parts.append(f"选中节点={selected}")
        if selected_shot:
            parts.append(f"选中镜头={selected_shot}")
        return "，".join(parts) + "\n\n" + legacy_workbench_skill(workspace == "workflow")

    runtime = getattr(editor, "runtime", None)
    run = None
    if workspace == "workflow" and run_id and runtime is not None and getattr(runtime, "workflows", None) is not None:
        try:
            run = runtime.workflows.get_run(run_id)
        except Exception:
            run = None

    stage_parts = [f"工作区={workspace}"]
    if workspace == "workflow":
        stage_parts.append(f"运行={run_id or '未保存草稿'}")
        status = (run or {}).get("status", "draft")
        if status == "paused":
            paused_ids = (run or {}).get("paused_step_ids") or []
            if not paused_ids and (run or {}).get("paused_step_id"):
                paused_ids = [run["paused_step_id"]]
            paused_tag = f"paused({','.join(str(x) for x in paused_ids[:3])})" if paused_ids else "paused"
            stage_parts.append(f"状态={paused_tag}")
        else:
            stage_parts.append(f"状态={status}")
        if selected:
            steps = ((run or editor_snap).get("workflow") or {}).get("steps") or []
            step_type = next((s.get("type") for s in steps if isinstance(s, dict) and s.get("id") == selected), "")
            stage_parts.append(f"选中节点={selected}({step_type})" if step_type else f"选中节点={selected}")
        if selected_shot:
            stage_parts.append(f"选中镜头={selected_shot}")
    else:
        if composer:
            has_prompt = bool(str(composer.get("prompt") or "").strip())
            w, h = composer.get("width"), composer.get("height")
            size_tag = f"{w}x{h}" if w and h else ""
            stage_parts.append(f"提示词={'有' if has_prompt else '空'}")
            if size_tag:
                stage_parts.append(f"画幅={size_tag}")

    held_gpus = []
    if hasattr(editor, "_held_gpu_sessions"):
        try:
            held_gpus = editor._held_gpu_sessions()
        except Exception:
            held_gpus = []
    if held_gpus:
        gpu_desc = ",".join(f"{item['gpu']}({item['endpoint'][:12]})" for item in held_gpus[:3])
    else:
        gpu_desc = "无"
    stage_parts.append(f"已持GPU={gpu_desc}")

    auto_confirm = False
    held_only = True
    if runtime is not None and callable(getattr(runtime, "agent_settings", None)):
        try:
            settings = runtime.agent_settings()
            auto_confirm = bool(settings.get("auto_confirm", False))
            held_only = bool(settings.get("auto_confirm_held_only", True))
        except Exception:
            pass
    ac_label = "开(仅已持卡)" if (auto_confirm and held_only) else ("开" if auto_confirm else "关")
    stage_parts.append(f"自动确认={ac_label}")

    lines = ["，".join(stage_parts)]

    if prior_workspace and _workspace_kind(prior_workspace) != _workspace_kind(workspace):
        if workspace == "workflow":
            lines.append("工作区切换：已切至工作流画布，先调 studio_read_context({}) 同步当前节点与运行态。")
        else:
            lines.append("工作区切换：已切至创作台，用 studio_read_context({}) 读取草稿并通过 studio_generation / studio_references 操作。")
    elif prior_workspace in ("image", "video") and workspace in ("image", "video") and prior_workspace != workspace:
        dst_label = "视频创作台" if workspace == "video" else "图片创作台"
        lines.append(f"工作区切换：已切至{dst_label}，先调 studio_read_context({{}}) 同步当前创作台草稿与参数。")
    elif workspace == "workflow" and prior_run_id and run_id and prior_run_id != run_id:
        lines.append(f"目标切换：已从运行 {prior_run_id} 切至运行 {run_id}，先调 studio_read_context({{}}) 同步当前工作流的节点与运行态。")

    if workspace == "workflow":
        lines.append(
            "护栏1：查状态先调 studio_read_context({})；批量改图合并到单次 studio_edit_workflow"
            "（name/enabled/pause_after/position 放顶层，节点参数放 config，结构变更同步 set_description），改后调 studio_validate_workflow。"
        )
        lines.append(
            "护栏2：H3 固定 24fps 且 num_frames 对齐 17*n+5（124/175/243/345）；"
            "运行用 studio_request_run，缺关键信息时用 ask_user_question 确认。"
        )
    else:
        lines.append(
            "护栏1：调参数用 studio_generation(op='edit_composer', spec={...})，改参考槽用 studio_references，"
            "预检/出卡用 prepare/submit_image/submit_video（附 idempotency_key），勿猜测未声明字段。"
        )
        lines.append(
            "护栏2：写候选提示词走 studio_rewrite_prompt 两步法（先 instruction 读素材与图，再 plan_id+texts 出卡）；"
            "缺提示词或目标素材时用 ask_user_question 确认。"
        )

    return "\n".join(lines)
