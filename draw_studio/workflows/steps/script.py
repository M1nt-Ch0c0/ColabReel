"""Executor for the `llm_script` storyboard/text workflow step."""
from __future__ import annotations

import threading
import time
from typing import Any

from ..definitions import render_template
from ..execution_inputs import SCRIPT_DEFAULT, StepExecution
from ..prompt_rules import PromptConversation
from . import extract_json_object, safe_int, template_ctx

LLM_SCRIPT_TIMEOUT_SECONDS = 600
LLM_SCRIPT_PROGRESS_INTERVAL_SECONDS = 5.0


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}m {secs:02d}s" if mins else f"{secs}s"


def exec_llm_script(engine: Any, execution: StepExecution) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    scene_count = safe_int(cfg.get("scene_count"), 3, low=1, high=8)
    out_fmt = "text" if cfg.get("output_format") == "text" else "storyboard"
    ctx = template_ctx(run, {"scene_count": scene_count})
    instruction = render_template(cfg.get("instruction") or SCRIPT_DEFAULT, ctx)
    task_label = "撰写创作文本" if out_fmt == "text" else f"撰写 {scene_count} 镜分镜脚本"
    progress_lock = threading.Lock()
    progress_state = {"model": "", "chars": 0}
    started = time.monotonic()
    stop_heartbeat = threading.Event()

    def on_progress(active_model: str, chars: int) -> None:
        with progress_lock:
            if active_model:
                progress_state["model"] = active_model
            progress_state["chars"] = chars

    def heartbeat() -> None:
        while not stop_heartbeat.wait(LLM_SCRIPT_PROGRESS_INTERVAL_SECONDS):
            if stop_heartbeat.is_set() or engine._cancel_event.is_set():
                return
            with progress_lock:
                active_model, chars = progress_state["model"], progress_state["chars"]
            parts = [f"正在调用 {active_model or 'AI 导演'} {task_label}…"]
            if chars > 0:
                parts.append(f"已接收 {chars:,} 字")
            parts.append(f"已耗时 {_format_elapsed(time.monotonic() - started)}")
            try:
                engine._set_step_progress(run["id"], step["id"], " · ".join(parts))
            except Exception:
                pass

    conversation = PromptConversation(
        run["id"],
        "workflow",
        step.get("name") or "分镜脚本",
        run["id"],
        step["id"],
        engine._cancel_event,
        parallel_step=True,
        on_progress=on_progress,
    )
    engine._set_step_progress(run["id"], step["id"], f"正在调用 AI 导演{task_label}…")
    ticker = threading.Thread(target=heartbeat, name=f"llm-script-progress-{step['id']}", daemon=True)
    ticker.start()
    try:
        if out_fmt == "text":
            raw, model = engine.studio.call_llm(
                [
                    {"role": "system", "content": "你是资深电影导演与分镜策划，输出清晰、可直接执行的创作文本。"},
                    {"role": "user", "content": instruction},
                ],
                temperature=0.5,
                max_tokens=4096,
                timeout=LLM_SCRIPT_TIMEOUT_SECONDS,
                conversation=conversation,
            )
            return {"format": "text", "model": model, "text": raw.strip(), "scenes": []}

        sys_prompt = (
            "你是专业 AI 长视频导演与分镜设计师。"
            "请严格输出一个合法 JSON 对象（不要包含任何额外解释文字），结构如下：\n"
            "{\n"
            '  "title": "短片标题",\n'
            '  "style_bible": "统一视觉风格、光影色调与角色服装规范",\n'
            '  "scenes": [\n'
            "    {\n"
            '      "index": 1,\n'
            '      "title": "镜头标题",\n'
            '      "duration_s": 5,\n'
            '      "search_query": "short English search keywords for white-model pose or scene layout reference",\n'
            '      "keyframe_prompt": "详尽的中文生图关键帧提示词（融合参考构图与角色特征、光线材质、景别）",\n'
            '      "video_prompt": "该镜头的动态运镜、人物动作与情绪变化描述",\n'
            '      "audio_notes": "环境音、拟音、对白或配乐设计"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            f"scenes 数组长度必须严格为 {scene_count}，每镜内容连贯、细节具体。"
        )
        raw, model = engine.studio.call_llm(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": instruction},
            ],
            temperature=0.45,
            max_tokens=8192,
            timeout=LLM_SCRIPT_TIMEOUT_SECONDS,
            conversation=conversation,
        )
    finally:
        stop_heartbeat.set()
        ticker.join(timeout=5.0)
    parsed = extract_json_object(raw)
    if not parsed or not isinstance(parsed.get("scenes"), list) or not parsed["scenes"]:
        raise RuntimeError("助手回复中缺少含非空 scenes 数组的分镜 JSON，可在当前助手对话查看原文")
    scenes: list[dict[str, Any]] = []
    for idx, sc in enumerate(parsed["scenes"][:8], start=1):
        if not isinstance(sc, dict):
            continue
        scenes.append({
            "index": idx,
            "title": str(sc.get("title") or f"镜头 {idx}").strip()[:120],
            "duration_s": safe_int(sc.get("duration_s"), 5, low=3, high=15),
            "search_query": str(sc.get("search_query") or "").strip()[:200],
            "keyframe_prompt": str(sc.get("keyframe_prompt") or sc.get("prompt") or "").strip()[:3000],
            "video_prompt": str(sc.get("video_prompt") or sc.get("motion") or "").strip()[:2000],
            "audio_notes": str(sc.get("audio_notes") or "").strip()[:800],
        })
    if not scenes:
        raise RuntimeError("分镜 JSON 中没有有效镜头")
    return {
        "format": "storyboard",
        "model": model,
        "title": str(parsed.get("title") or execution.topic or "未命名短片").strip()[:120],
        "style_bible": str(parsed.get("style_bible") or "").strip()[:1000],
        "scenes": scenes,
        "text": raw[:4000],
    }
