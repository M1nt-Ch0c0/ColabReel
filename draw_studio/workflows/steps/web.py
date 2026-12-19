"""Executor for the `web_asset_fetch` workflow step."""
from __future__ import annotations

import time
from typing import Any

from ...errors import StepCanceled
from ...gallery import probe_image_dimensions
from ...logs import redact_secrets
from .. import web_assets as default_web_assets
from ..definitions import render_template
from ..execution_inputs import StepExecution
from ..prompt_rules import PromptConversation
from ..scene_identity import Scene, source_shot
from . import extract_json_object, get_scenes, safe_int, template_ctx


def exec_web_asset_fetch(engine: Any, execution: StepExecution, *, web_assets=default_web_assets) -> dict[str, Any]:
    run, step = execution.run, execution.step
    cfg = step["config"]
    ctx = template_ctx(run)
    direct_url = render_template(cfg.get("url") or "", ctx).strip()
    search_query = render_template(cfg.get("search_query") or "", ctx).strip()
    instruction = render_template(cfg.get("instruction") or "选择最清晰契合的参考图", ctx).strip()
    max_images = safe_int(cfg.get("max_images"), 2, low=1, high=6)
    scenes_from = str(cfg.get("scenes_from") or "").strip()

    candidates: list[dict[str, Any]] = []
    page_summary = ""
    search_failures: list[str] = []
    used_queries: list[str] = []
    query_mode = "search_query"
    transport = getattr(engine.studio, "proxies", None)

    if direct_url:
        query_mode = "direct_url"
        safe_direct_disp = web_assets.sanitize_url(direct_url, include_scheme=False) or redact_secrets(direct_url)
        if scenes_from or search_query:
            engine._append_run_log(run, f"已指定目标网页，直接抓取：{safe_direct_disp[:60]}（忽略分镜与搜索词）")
        engine._set_step_progress(run["id"], step["id"], f"正在抓取网页：{safe_direct_disp[:60]}…")
        raw, ctype, final_url = web_assets.fetch_public_bytes(
            direct_url, max_bytes=web_assets.MAX_WEB_HTML_BYTES, timeout=25, transport=transport,
        )
        if web_assets.image_extension(raw) or ctype.startswith("image/"):
            candidates.append({"url": final_url, "alt": "direct image", "page_url": final_url, "source": "direct"})
        else:
            parser = web_assets.PageImageExtractor(final_url)
            parser.feed(raw.decode("utf-8", errors="replace"))
            page_summary = web_assets.sanitize_text_urls(f"Title: {parser.title}\n" + " ".join(parser.text_parts))[:1200]
            for img in parser.images[:40]:
                img["page_url"] = final_url
                candidates.append(img)
    else:
        scene_list = get_scenes(run, scenes_from) if scenes_from else []
        if scene_list:
            query_mode = "scenes"
            query_cache: dict[str, list[dict[str, str]]] = {}
            for pos, sc in enumerate(scene_list[:8], start=1):
                if engine._cancel_event.is_set():
                    raise StepCanceled()
                sc_idx = safe_int(sc.get("index"), pos, low=1)
                q = str(sc.get("search_query") or "").strip()
                if not q:
                    continue
                if q not in query_cache:
                    used_queries.append(redact_secrets(q))
                    engine._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索第 {sc_idx} 镜图库：{q[:45]}…")
                    try:
                        query_cache[q] = web_assets.search_wikimedia_images(q, limit=10, transport=transport)
                    except Exception as exc:
                        query_cache[q] = []
                        detail = redact_secrets(f"第 {sc_idx} 镜检索「{q[:40]}」失败：{exc}")
                        search_failures.append(detail)
                        engine._append_run_log(run, detail)
                for cand in query_cache[q]:
                    candidates.append({**cand, **Scene(pos, sc_idx, source_shot(sc)).fields()})
            if used_queries:
                summary_q = " / ".join(q[:40] for q in used_queries[:3]) + (" 等" if len(used_queries) > 3 else "")
                fallback_note = "（节点搜索词作为兜底）" if search_query else ""
                engine._append_run_log(run, f"按分镜逐镜检索图库（{len(used_queries)} 个词：{summary_q}）{fallback_note}")
            fallback_q = search_query or str(execution.topic or "architecture studio reference")
            if not candidates and fallback_q and fallback_q not in query_cache:
                query_mode = "fallback_query"
                used_queries.append(redact_secrets(fallback_q))
                engine._append_run_log(run, f"各镜检索词未命中候选图，降级使用兜底搜索词：「{redact_secrets(fallback_q)[:60]}」")
                engine._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索图库：{fallback_q[:50]}…")
                try:
                    for cand in web_assets.search_wikimedia_images(fallback_q, limit=10, transport=transport):
                        candidates.append(dict(cand))
                except Exception as exc:
                    detail = redact_secrets(f"兜底检索「{fallback_q[:40]}」失败：{exc}")
                    search_failures.append(detail)
                    engine._append_run_log(run, detail)
        else:
            queries: list[str] = [search_query] if search_query else [str(execution.topic or "architecture studio reference")]
            for q in queries[:3]:
                if engine._cancel_event.is_set():
                    raise StepCanceled()
                used_queries.append(redact_secrets(q))
                engine._append_run_log(run, f"按节点搜索词检索图库：「{redact_secrets(q)[:60]}」")
                engine._set_step_progress(run["id"], step["id"], f"轻量 Agent 检索图库：{q[:50]}…")
                try:
                    found = web_assets.search_wikimedia_images(q, limit=10, transport=transport)
                    candidates.extend(found)
                except Exception as exc:
                    detail = redact_secrets(f"检索「{q[:40]}」失败：{exc}")
                    search_failures.append(detail)
                    engine._append_run_log(run, detail)

    if not candidates:
        if search_failures:
            raise RuntimeError(
                f"未从目标网页或检索词找到可用图片（{'；'.join(search_failures[:3])}），请更换网页链接、修改关键词，或暂停后手动上传参考图"
            )
        raise RuntimeError("未从目标网页或检索词找到可用图片，请更换网页链接、修改关键词，或暂停后手动上传参考图")

    chosen: list[dict[str, Any]] = []
    if len(candidates) > max_images:
        engine._set_step_progress(run["id"], step["id"], f"AI 正在从 {len(candidates)} 张候选图中筛选最佳参考图…")
        try:
            # Keep raw/signed candidate URLs strictly local; send only opaque indices, sanitized host/path, and alt text.
            pool = candidates[:25]
            cand_lines: list[str] = []
            for i, c in enumerate(pool):
                safe_loc = redact_secrets(
                    web_assets.sanitize_url(str(c.get("url") or ""), include_scheme=False)
                )[:160]
                alt_text = redact_secrets(web_assets.sanitize_text_urls(str(c.get("alt") or "")))[:120]
                prefix = f"[第 {c['scene_index']} 镜] " if c.get("scene_index") is not None else ""
                cand_lines.append(f"{i}. {prefix}path={safe_loc or c.get('source', 'image')} | alt={alt_text}")
            safe_summary = redact_secrets(web_assets.sanitize_text_urls(page_summary))[:600] if page_summary else ""
            prompt = (
                f"主题：{execution.topic}\n"
                f"筛选要求：{instruction}\n"
                + (f"页面摘要：{safe_summary}\n" if safe_summary else "")
                + "候选图片列表：\n"
                + "\n".join(cand_lines)
                + f"\n\n请选出最契合的 {max_images} 张图片（如有多个镜头请尽量每镜均匀覆盖），只输出 JSON：{{\"selected\": [0, 1], \"reason\": \"简短理由\"}}"
            )
            conversation = PromptConversation(
                run["id"],
                "workflow",
                step.get("name") or "搜索参考图",
                run["id"],
                step["id"],
                engine._cancel_event,
                parallel_step=True,
            )
            raw_sel, _ = engine.studio.call_llm(
                [
                    {"role": "system", "content": "你是精准的视觉参考图筛选 Agent，只输出合法 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1024,
                timeout=90,
                conversation=conversation,
            )
            obj = extract_json_object(raw_sel) or {}
            idxs = obj.get("selected") if isinstance(obj.get("selected"), list) else []
            for i in idxs:
                if type(i) is int and 0 <= i < len(pool) and pool[i] not in chosen:
                    chosen.append(pool[i])
        except StepCanceled:
            raise
        except Exception as exc:
            if engine._cancel_event.is_set() or getattr(exc, "code", None) == "turn_stopped":
                raise StepCanceled() from exc
            engine._append_run_log(run, f"LLM 选图降级为顺序选取：{exc}")

    for c in candidates:
        if c not in chosen:
            chosen.append(c)

    if any(c.get("scene_index") is not None for c in chosen):
        buckets: dict[int | None, list[dict[str, Any]]] = {}
        for c in chosen:
            buckets.setdefault(c.get("scene_index"), []).append(c)
        ordered: list[dict[str, Any]] = []
        while any(buckets.values()):
            for sc_key in list(buckets):
                bucket = buckets[sc_key]
                if bucket:
                    ordered.append(bucket.pop(0))
        chosen = ordered

    saved: list[dict[str, Any]] = []
    download_failures: list[str] = []
    adir = engine._assets_dir(run["id"])
    for idx, cand in enumerate(chosen[: min(len(chosen), max_images * 2)]):
        if len(saved) >= max_images:
            break
        if engine._cancel_event.is_set():
            raise StepCanceled()
        engine._set_step_progress(run["id"], step["id"], f"下载参考图 {len(saved) + 1}/{max_images}…")
        safe_cand = web_assets.sanitize_url(str(cand.get("url") or ""), include_scheme=False) or redact_secrets(str(cand.get("url") or ""))
        try:
            img_bytes, _, final_img_url = web_assets.fetch_public_bytes(
                cand["url"], max_bytes=web_assets.MAX_WEB_IMAGE_BYTES, timeout=30, accept="image/*", transport=transport,
            )
            ext = web_assets.image_extension(img_bytes)
            if not ext:
                download_failures.append("非支持的图片格式")
                engine._append_run_log(run, f"跳过非图片候选：{safe_cand[:80]}")
                continue
            fname = f"web_{step['id']}_{int(time.time() * 1000) % 100000000:08d}_{idx}{ext}"
            dest = adir / fname
            dest.write_bytes(img_bytes)
            w, h = probe_image_dimensions(dest)
            if (w and w < 128) or (h and h < 128):
                dest.unlink(missing_ok=True)
                download_failures.append(f"尺寸过小 ({w}x{h})")
                engine._append_run_log(run, f"跳过过小图片 ({w}x{h})：{safe_cand[:80]}")
                continue
            raw_page_url = str(cand.get("page_url") or direct_url or "")
            entry: dict[str, Any] = {
                "filename": fname,
                "source_url": web_assets.sanitize_url(final_img_url, include_scheme=True) or redact_secrets(final_img_url),
                "page_url": web_assets.sanitize_url(raw_page_url, include_scheme=True) if raw_page_url else "",
                "title": redact_secrets(web_assets.sanitize_text_urls(str(cand.get("alt") or ""))) or f"参考图 #{len(saved) + 1}",
                "bytes": len(img_bytes),
                "width": w,
                "height": h,
            }
            if cand.get("scene_index") is not None:
                entry["scene_index"] = cand["scene_index"]
            if cand.get("source_shot_id"):
                entry["source_shot_id"] = cand["source_shot_id"]
            saved.append(entry)
        except Exception as exc:
            clean_exc = redact_secrets(str(exc))
            download_failures.append(clean_exc)
            engine._append_run_log(run, f"跳过无效图片 {safe_cand[:80]}：{clean_exc}")

    if not saved:
        if download_failures:
            raise RuntimeError(
                f"候选图片全部下载或校验失败（{download_failures[-1][:160]}），请换一个公开网页 URL 或手动上传参考图"
            )
        raise RuntimeError("候选图片全部下载或校验失败，请换一个公开网页 URL 或手动上传参考图")

    return {
        "source_url": web_assets.sanitize_url(direct_url, include_scheme=True) if direct_url else "",
        "search_query": search_query,
        "query_mode": query_mode,
        "used_queries": used_queries,
        "page_summary": redact_secrets(web_assets.sanitize_text_urls(page_summary))[:600],
        "images": saved,
        "count": len(saved),
    }
