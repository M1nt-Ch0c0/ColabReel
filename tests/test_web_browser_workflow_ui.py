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
