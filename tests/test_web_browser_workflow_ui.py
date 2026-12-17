"""Browser regressions for Workflow & AI Assistant UI fixes (#98, #99, #105, #106, #108, #110, #115, #116)."""
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from draw_studio.workflows import copilot
from test_web_browser import signed_in_browser
from tests.harness_fixture import stateful_model


def test_assistant_drawer_snippets_context_table_and_disconnect():
    """Verifies #98 (drawer never occludes settings tab), #99 (Markdown preview strip),
    #108 (context bar shows target workflow title), #110 (accurate reconnect copy),
    and #115 (3+ column Markdown table horizontal scroll wrapper without clipping)."""
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        run_a = rt.workflows.create_run({"workflow": {"name": "深夜拉面馆工作流", "steps": [
            {"id": "s1", "name": "步骤一", "type": "llm_script"},
        ]}})
        run_b = rt.workflows.create_run({"workflow": {"name": "海港黎明短片", "steps": [
            {"id": "s1", "name": "步骤一", "type": "llm_script"},
        ]}})

        rt.harness_store.touch_session(
            run_a["id"], scope=run_a["id"], workspace="workflow", run_id=run_a["id"],
            title="你好！我想做一个 60 秒的深夜拉面馆短片",
            preview="### 方案 **6 × 10s** 与 `image_gen` [文档](https://example.com) **截断",
            increment_count=True, activate=True,
        )
        copilot._remember(rt.root, run_a["id"], {
            "id": "turn_table_1",
            "user": "请给我四列表格对比",
            "answer": (
                "| 镜头 | 画面内容 | 运镜方式 | 时长与说明 |\n"
                "| --- | --- | --- | --- |\n"
                "| 第 1 镜 | 雨夜霓虹街道拉面馆门头 | 缓慢推进推镜头 | 约 6 秒，雨滴反光 |\n"
                "| 第 2 镜 | 热气腾腾的拉面特写 | 俯拍微摇镜头 | 约 5 秒，暖光对比 |\n"
            ),
            "tools": [],
            "state": "done",
        })

        rt.harness_store.touch_session(
            run_b["id"], scope=run_b["id"], workspace="workflow", run_id=run_b["id"],
            title="帮我检查节点", preview="", increment_count=True, activate=True,
        )
        copilot._remember(rt.root, run_b["id"], {
            "id": "turn_disconnect_1",
            "user": "帮我检查节点",
            "answer": "",
            "tools": [{"name": "studio_read_workflow", "ok": True}],
            "state": "error",
            "error_code": "host_disconnected",
        })

        driver.set_window_size(1440, 900)
        driver.get(f"{url}/?workflow={run_b['id']}")
        wait = WebDriverWait(driver, 12)

        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".workflow-agent")))

        # #110: connected host with persisted mid-turn disconnect shows recovery copy, never offline
        err_row = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-exchange .agent-error")))
        assert "回复中途连接中断，助手端已恢复" in err_row.text
        assert "助手端没连上" not in err_row.text

        # #98 + #99: open 最近会话, verify topbar 设置 tab is NOT occluded and preview strips Markdown
        driver.find_element(By.CSS_SELECTOR, "button[aria-label='最近会话']").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        settings_tab = next(
            b for b in driver.find_elements(By.CSS_SELECTOR, ".agent-head .seg button") if b.text.strip() == "设置"
        )
        tab_hit = driver.execute_script(
            "const r = arguments[0].getBoundingClientRect();"
            "const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);"
            "return arguments[0].contains(top);",
            settings_tab,
        )
        assert tab_hit is True, "设置 tab in topbar must not be occluded by 最近会话 drawer"

        preview_text = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-session-preview"))).text
        assert "###" not in preview_text and "**" not in preview_text and "`" not in preview_text
        assert "方案 6 × 10s 与 image_gen 文档 截断" in preview_text

        # #98: clicking topbar 设置 tab closes drawer and reveals settings panel without occlusion
        settings_tab.click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-plugins")))

        # #108 + #115: open run_a preview from 最近会话 -> clean workflow title in context bar + scrollable table
        driver.find_element(By.CSS_SELECTOR, "button[aria-label='最近会话']").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        target_row = next(
            el for el in driver.find_elements(By.CSS_SELECTOR, ".agent-session-main")
            if "60 秒" in el.text
        )
        target_row.click()
        ctx = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context")))
        assert "深夜拉面馆工作流" in ctx.text
        assert "你好！我想做一个" not in ctx.text

        table_wrap = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-table-box .agent-table-wrap")))
        metrics = driver.execute_script(
            "const w = arguments[0], p = document.querySelector('.workflow-agent');"
            "const cs = getComputedStyle(w);"
            "return { ox: cs.overflowX, wRect: w.getBoundingClientRect().right, pRect: p.getBoundingClientRect().right };",
            table_wrap,
        )
        assert metrics["ox"] in ("auto", "scroll")
        assert metrics["wRect"] <= metrics["pRect"] + 1


def test_zero_run_launcher_sidebar_toggle_topic_autogrow_and_description():
    """Verifies #105 (0-run bottom-right launcher + sidebar toggle preserves draft),
    #106 (auto-growing topic textarea for 3+ wrapped lines), and #116 (inline edit/clear description)."""
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        driver.set_window_size(1440, 900)
        driver.get(f"{url}/?workflow=")
        wait = WebDriverWait(driver, 12)

        # #105: with 0 runs, bottom-right .agent-launch is mounted and positioned on the right
        launch = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-launch")))
        lrect = driver.execute_script("return arguments[0].getBoundingClientRect()", launch)
        assert lrect["right"] > 1000, f"expected bottom-right launcher, got {lrect}"

        # Open a blank draft, type a multi-line topic (#106), and edit/clear description (#116)
        blank_btn = wait.until(
            EC.element_to_be_clickable((By.XPATH, "//aside[contains(@class,'wf-side')]//button[contains(., '空白工作流')]"))
        )
        blank_btn.click()

        topic_el = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-topic textarea")))
        h0 = driver.execute_script("return arguments[0].getBoundingClientRect().height", topic_el)
        long_topic = "第一行雨夜霓虹街道全景\n第二行镜头缓慢推进拉面馆暖黄灯光\n第三行特写热气腾腾的叉烧拉面\n第四行老板微笑递出热茶与雨声收尾"
        topic_el.send_keys(long_topic)
        wait.until(lambda d: d.execute_script("return arguments[0].getBoundingClientRect().height", topic_el) > h0 + 20)
        h1, scroll_h = driver.execute_script(
            "return [arguments[0].getBoundingClientRect().height, arguments[0].scrollHeight]", topic_el,
        )
        assert h1 >= scroll_h - 4
        saved_topic = topic_el.get_attribute("value")
        assert saved_topic.count("\n") == 3

        # #116: add -> edit -> clear description inline
        driver.find_element(By.CSS_SELECTOR, ".wf-desc-add").click()
        desc_input = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-desc-edit input")))
        desc_input.send_keys("三镜头雨夜短片简介" + Keys.ENTER)
        desc_p = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-desc > p")))
        assert desc_p.text == "三镜头雨夜短片简介"

        # #105: sidebar 打开助手 / 收起助手 toggles drawer without losing draft topic/description
        toggle_btn = wait.until(
            EC.element_to_be_clickable((By.XPATH, "//aside[contains(@class,'wf-side')]//button[contains(., '打开助手')]"))
        )
        toggle_btn.click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".workflow-agent")))
        close_btn = wait.until(
            EC.element_to_be_clickable((By.XPATH, "//aside[contains(@class,'wf-side')]//button[contains(., '收起助手')]"))
        )
        close_btn.click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".workflow-agent")))
        assert driver.find_element(By.CSS_SELECTOR, ".wf-topic textarea").get_attribute("value") == saved_topic
        assert driver.find_element(By.CSS_SELECTOR, ".wf-desc > p").text == "三镜头雨夜短片简介"

        # #116: clear description restores empty add button
        driver.find_element(By.CSS_SELECTOR, "button[aria-label='清空简介']").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-desc-add")))


def test_workflow_engine_ui_progress_partial_stale_truncation_and_web_priority():
    """Verifies #126 (batch + denoise progress), #132 (partial output + checkpoint resume buttons),
    #147 (max_scenes truncation warning & sync), #151 (stale output tag/banner after paused edit),
    and #155 (web_asset_fetch fallback query label & source mode hint)."""
    import threading
    import time
    from unittest.mock import patch
    from tests.http_fixture import png

    with signed_in_browser() as (rt, driver, url):
        p1 = rt.root / "k1.png"
        p1.write_bytes(png((128, 128)))
        r1 = rt.store.save(p1, "image", {"prompt": "shot 1"})
        r2 = rt.store.save(p1, "image", {"prompt": "shot 2"})

        run = rt.workflows.create_run({
            "topic": "海边灯塔与纸飞机",
            "workflow": {
                "name": "Wave2 Workflow UI",
                "steps": [
                    {"id": "script", "name": "1. AI 分镜", "type": "llm_script", "config": {"scene_count": 8, "instruction": "初版"}},
                    {"id": "web_refs", "name": "2. 网页找图", "type": "web_asset_fetch", "pause_after": True, "config": {"scenes_from": "script", "search_query": "lighthouse cliff", "max_images": 2}},
                    {"id": "keyframes", "name": "3. 生成关键帧", "type": "image_gen", "config": {"scenes_from": "script", "ref_sources": ["web_refs"], "max_scenes": 6}},
                ],
            },
        })
        rid = run["id"]

        # Seed paused run after script + web_refs done, then edit script.instruction -> #151 stale state
        rt.workflows.update_step_output(rid, "script", {
            "scenes": [{"index": i, "title": f"镜头{i}", "keyframe_prompt": f"kf {i}"} for i in range(1, 9)],
            "count": 8,
        })
        rt.workflows.update_step_output(rid, "web_refs", {
            "query_mode": "fallback_query",
            "used_queries": ["scene q", "lighthouse cliff"],
            "images": [],
            "count": 0,
        })
        with rt.workflows._lock:
            raw = rt.workflows._read_run_locked(rid, sync_shots=False)
            raw["status"] = "paused"
            raw["paused_step_id"] = "web_refs"
            raw["paused_step_ids"] = ["web_refs"]
            raw["pause_reason"] = "已在「2. 网页找图」后暂停，请检查或编辑结果后继续"
            raw["step_states"]["keyframes"].update(
                status="error",
                error="Connection was lost.",
                progress="执行失败",
                output={"items": [{"scene_index": 1, "round_id": r1}, {"scene_index": 2, "round_id": r2}], "round_ids": [r1, r2], "count": 2, "partial": True, "completed": 2, "total": 6},
                scene_jobs={"1:1": {"round_id": r1}},
            )
            rt.workflows._write_run_locked(raw)

        edited = {
            **rt.workflows.get_run(rid)["workflow"],
            "steps": [
                {**s, "config": {**s["config"], "instruction": "修改后指令"}} if s["id"] == "script" else s
                for s in rt.workflows.get_run(rid)["workflow"]["steps"]
            ],
        }
        rt.workflows.update_run_config(rid, {"workflow": edited})
        # Re-seed non-stale partial failed keyframes so we can inspect #132 + #147 + #151 + #155 in one page load
        with rt.workflows._lock:
            raw2 = rt.workflows._read_run_locked(rid, sync_shots=False)
            raw2["step_states"]["keyframes"].pop("stale", None)
            raw2["step_states"]["keyframes"].update(
                status="error",
                error="Connection was lost.",
                progress="执行失败",
                output={"items": [{"scene_index": 1, "round_id": r1}, {"scene_index": 2, "round_id": r2}], "round_ids": [r1, r2], "count": 2, "partial": True, "completed": 2, "total": 6},
                scene_jobs={"1:1": {"round_id": r1}},
            )
            rt.workflows._write_run_locked(raw2)

        driver.set_window_size(1440, 960)
        driver.get(f"{url}/?workflow={rid}")
        wait = WebDriverWait(driver, 12)

        # #151: Pause banner reflects config update & script shows stale tag + warning
        banner = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-review")))
        assert "旧产出将被覆盖" in banner.text
        assert "已在「2. 网页找图」后暂停" not in banner.text
        script_hdr = driver.find_element(By.ID, "workflow-step-script")
        assert "旧产出待重跑" in script_hdr.text
        script_hdr.click()
        wait.until(lambda _: "下方为旧产出" in driver.find_element(By.XPATH, "//*[@id='workflow-step-script']/..").text)

        # #155: web_refs shows fallback query label & source mode hint
        web_node = driver.find_element(By.CSS_SELECTOR, '.graph-node[data-step-id="web_refs"]')
        assert "兜底搜索词" in web_node.text
        assert "按分镜逐镜检索" in web_node.text

        # #132 & #147: keyframes card is auto-expanded (error), shows partial output + checkpoint buttons + max_scenes warning
        kf_card = driver.find_element(By.XPATH, "//*[@id='workflow-step-keyframes']/..")
        assert "已完成 2/6 镜，继续将从第 3 镜续跑" in kf_card.text
        assert "继续未完成镜头" in kf_card.text
        assert "重新生成全部" in kf_card.text
        assert "当前上限 6 镜，上游分镜有 8 镜" in kf_card.text
        sync_btn = kf_card.find_element(By.XPATH, ".//button[contains(., '同步为 8 镜')]")
        driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", sync_btn)
        sync_btn.click()
        wait.until(lambda _: "当前上限 6 镜" not in driver.find_element(By.XPATH, "//*[@id='workflow-step-keyframes']/..").text)

        # #126: Running batch step keeps scene index + title alongside denoising progress across all 3 views
        entered, release = threading.Event(), threading.Event()
        live_job = {
            "id": "j_img_126", "status": "running", "mode": "image", "engine": "diffusers", "comfy": None,
            "model": "qwen-2.1-bf16", "workflow": None, "gpu": "A100", "held_only": True, "runtime_endpoint": "ep-1",
            "width": 1280, "height": 768, "steps": 35, "seed": 1, "prompt": "p",
            "created_at": int(time.time()), "started_at": int(time.time()), "finished_at": None,
            "stage": "generating", "progress": {"label": "图像去噪", "pct": 3, "detail": "1/35", "rate": "82.1s/step"},
            "round_id": None, "boot_s": None, "infer_s": None, "error": "", "retryable": False, "retried_as": None,
            "workflow_run_id": rid, "workflow_step_id": "keyframes",
        }
        orig_run_step = rt.workflows._run_step

        def slow_kf(run_obj, step_obj, *args, **kwargs):
            if step_obj["id"] == "keyframes":
                rt.workflows._set_step_progress(rid, "keyframes", "正在生成关键帧 1/6：雨夜进店")
                entered.set()
                assert release.wait(15)
                return {"items": [], "round_ids": [], "count": 0}
            return orig_run_step(run_obj, step_obj, *args, **kwargs)

        def fake_snap():
            return {
                "phase": "generating", "error": "", "error_id": None, "active_gpu": "A100",
                "idle_minutes": 10, "idle_deadline": None, "current": live_job, "running": [live_job],
                "queue": [], "history": [], "releasing_endpoints": [],
            }

        # Mark script & web_refs done so single-step keyframes retry starts cleanly
        rt.workflows.update_step_output(rid, "script", {"scenes": [{"index": 1, "title": "雨夜进店", "keyframe_prompt": "kf"}], "count": 1})
        rt.workflows.update_step_output(rid, "web_refs", {"images": [], "count": 0})
        with patch.object(rt.studio, "snapshot", side_effect=fake_snap), \
             patch.object(rt.workflows, "_run_step", side_effect=slow_kf):
            try:
                rt.workflows.start_run(rid, from_step_id="keyframes", single_step=True)
                assert entered.wait(8)
                expected = "正在生成关键帧 1/6：雨夜进店 · 图像去噪 3% · 1/35 · 82.1s/step"
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title .run-live-progress"), expected))
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.graph-node[data-step-id="keyframes"] .graph-progress'), expected))
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".step.s-running .step-live-progress"), expected))
            finally:
                release.set()
        wait.until(lambda _: rt.workflows.get_run(rid)["status"] != "running")
