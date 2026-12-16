"""Executor for the `web_asset_fetch` workflow step."""
from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlsplit

from requests import HTTPError

from ...errors import StepCanceled
from ...gallery import probe_image_dimensions
from ...logs import redact_secrets
from ..definitions import render_template
from . import extract_json_object, get_scenes, safe_int, template_ctx


def _is_rate_limited(exc: Exception) -> bool:
    # The public fetch layer sanitizes requests errors and keeps the original as its cause.
    http_error = exc if isinstance(exc, HTTPError) else exc.__cause__
    return isinstance(http_error, HTTPError) and http_error.response is not None and http_error.response.status_code == 429


def _short_commons_query(query: str) -> str:
    """One fallback for long plain text; preserve custom Commons search syntax."""
    if not all(c.isalnum() or c.isspace() or c in "-'" for c in query):
        return ""
    terms = query.split()
    if len(terms) <= 4 or any(term.startswith("-") for term in terms):
        return ""
    generic = {"white", "model", "reference", "image", "photo", "photography", "the", "a", "an", "of", "in", "with"}
    narrowed = [term for term in terms if term.casefold() not in generic][:4]
    return " ".join(narrowed) if len(narrowed) >= 2 else ""


def exec_web_asset_fetch(engine: Any, engine_mod: Any, run: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    web_assets = engine_mod.web_assets
    cfg = step["config"]
    ctx = template_ctx(run)
    direct_url = render_template(cfg.get("url") or "", ctx).strip()
    search_query = render_template(cfg.get("search_query") or "", ctx).strip()
    instruction = render_template(cfg.get("instruction") or "选择最清晰契合的参考图", ctx).strip()
    max_images = safe_int(cfg.get("max_images"), 2, low=1, high=6)
    scenes_from = str(cfg.get("scenes_from") or "").strip()

    candidates: list[dict[str, Any]] = []
    page_summary = ""
    shared_scene_fallback = False
    search_failures: list[str] = []
    search_misses: list[str] = []
    transport = getattr(engine.studio, "proxies", None)

    if direct_url:
        safe_direct_disp = web_assets.sanitize_url(direct_url, include_scheme=False) or redact_secrets(direct_url)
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
        topic = str(run.get("topic") or "architecture studio reference")
        query_cache: dict[str, list[dict[str, str]]] = {}
        failed_queries: set[str] = set()
        overloaded = False

        def search(q: str) -> list[dict[str, str]]:
            nonlocal overloaded
            if engine._cancel_event.is_set():
                raise StepCanceled()
            if overloaded:
                return []
            if q not in query_cache:
                label = redact_secrets(web_assets.sanitize_text_urls(" ".join(q.split())))[:70]
                engine._set_step_progress(run["id"], step["id"], f"正在检索 Wikimedia Commons：{label}…")
                try:
                    found = web_assets.search_wikimedia_images(q, limit=10, transport=transport)
                except Exception as exc:
                    query_cache[q] = []
                    failed_queries.add(q)
                    reason = redact_secrets(web_assets.sanitize_text_urls(str(exc)))[:160]
                    detail = f"Wikimedia Commons 检索「{label}」失败：{reason}"
                    search_failures.append(detail)
                    engine._append_run_log(run, detail)
                    overloaded = (
                        isinstance(exc, web_assets.WikimediaSearchError) and exc.overloaded
                        or _is_rate_limited(exc)
                    )
                else:
                    query_cache[q] = found
                    detail = f"Wikimedia Commons 检索「{label}」：{len(found)} 张候选图"
                    engine._append_run_log(run, detail)
                    if not found:
                        search_misses.append(detail)
            return query_cache[q]

        def search_with_fallback(q: str) -> list[dict[str, str]]:
            found = search(q)
            if found or overloaded or q in failed_queries:
                return found
            shorter = _short_commons_query(q)
            return search(shorter) if shorter else []

        if scene_list:
            for pos, sc in enumerate(scene_list[:6], start=1):
                sc_idx = safe_int(sc.get("index"), pos, low=1)
                q = str(sc.get("search_query") or "").strip() or search_query or topic
                candidates.extend({**cand, "scene_index": sc_idx} for cand in search_with_fallback(q))
                if overloaded:
                    break
            if not candidates and search_query:
                # The node-level fallback is a shared reference, not a picture for only scene one.
                candidates.extend(search_with_fallback(search_query))
                shared_scene_fallback = bool(candidates)
        else:
            candidates.extend(search_with_fallback(search_query or topic))

    if not candidates:
        diagnostics = (search_failures + search_misses)[:3]
        if diagnostics:
            raise RuntimeError(
                f"未从目标网页或检索词找到可用图片（{'；'.join(diagnostics)}），请更换网页链接、修改关键词，或暂停后手动上传参考图"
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
                f"主题：{run.get('topic') or ''}\n"
                f"筛选要求：{instruction}\n"
                + (f"页面摘要：{safe_summary}\n" if safe_summary else "")
                + "候选图片列表：\n"
                + "\n".join(cand_lines)
                + f"\n\n请选出最契合的 {max_images} 张图片（如有多个镜头请尽量每镜均匀覆盖），只输出 JSON：{{\"selected\": [0, 1], \"reason\": \"简短理由\"}}"
            )
            raw_sel, _ = engine.studio.call_llm(
                [
                    {"role": "system", "content": "你是精准的视觉参考图筛选 Agent，只输出合法 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1024,
                timeout=90,
            )
            obj = extract_json_object(raw_sel) or {}
            idxs = obj.get("selected") if isinstance(obj.get("selected"), list) else []
            for i in idxs:
                if type(i) is int and 0 <= i < len(pool) and pool[i] not in chosen:
                    chosen.append(pool[i])
        except Exception as exc:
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
    rate_limited_hosts: set[str] = set()
    adir = engine._assets_dir(run["id"])
    for idx, cand in enumerate(chosen[: max(len(chosen), max_images * 2)]):
        if len(saved) >= max_images:
            break
        if engine._cancel_event.is_set():
            raise StepCanceled()
        engine._set_step_progress(run["id"], step["id"], f"下载参考图 {len(saved) + 1}/{max_images}…")
        safe_cand = web_assets.sanitize_url(str(cand.get("url") or ""), include_scheme=False) or redact_secrets(str(cand.get("url") or ""))
        host: str | None = None
        try:
            if cand.get("source") == "wikimedia":
                host = urlsplit(cand["url"]).hostname
            if host and host in rate_limited_hosts:
                continue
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
            saved.append(entry)
        except Exception as exc:
            if host and _is_rate_limited(exc):
                # Do not hammer this origin or retry before its Retry-After.
                rate_limited_hosts.add(host)
            clean_exc = redact_secrets(web_assets.sanitize_text_urls(str(exc)))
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
        "page_summary": redact_secrets(web_assets.sanitize_text_urls(page_summary))[:600],
        "images": saved,
        "count": len(saved),
        **({"shared_scene_fallback": True} if shared_scene_fallback else {}),
    }
