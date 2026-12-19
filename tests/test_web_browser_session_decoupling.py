"""Browser E2E tests for v0.14 PR 2 Option B+ global sessions, Working Target Pill,
concurrent non-blocking switching, DELETE-run detachment, and cross-run safety."""
from __future__ import annotations

import asyncio
import threading
from unittest.mock import PropertyMock, patch

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from test_web_browser import signed_in_browser
from tests.harness_fixture import stateful_model


def test_cross_workspace_session_persistence_target_pill_and_rebind_errors():
    """Verifies global session persistence across tabs, Working Target Pill [前往] & [改绑当前页],
    and localized error feedback on 503 host_disconnected and 409 session_busy."""
    hold_started = threading.Event()
    hold_release = threading.Event()

    async def reply(payload, _emit):
        msg = payload["message"]
        if msg == "HOLD_REBIND_TURN":
            hold_started.set()
            await asyncio.to_thread(hold_release.wait, 15)
            return "长任务已完成"
        return f"已收到：{msg}"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply):
        driver.set_window_size(1440, 900)
        driver.get(url + "/?assistant=open")
        wait = WebDriverWait(driver, 15)

        # 1. Send Turn 1 on Image workspace -> auto-pins global as_* session to {kind: "image"}
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("第一轮生图对话", Keys.ENTER)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已收到：第一轮生图对话"))
        session_key = driver.execute_script("return sessionStorage.getItem('colabreel.activeSession')")
        assert session_key and session_key.startswith("as_"), f"expected global as_* key, got {session_key!r}"
        assert rt.harness_store.get_session(session_key)["target"]["kind"] == "image"

        # 2. Switch to Video workspace -> chat stays intact and shows Working Target Pill
        wait.until(EC.element_to_be_clickable((By.XPATH, "//header//button[contains(.,'视频')]"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='mismatch']")))
        ctx = driver.find_element(By.CSS_SELECTOR, ".agent-context")
        assert "目标：" in ctx.text and "生图" in ctx.text
        assert "已收到：第一轮生图对话" in driver.find_element(By.CSS_SELECTOR, ".agent-log").text

        # 3. Click [前往] -> navigates back to Image workspace and pill returns to matched state
        driver.find_element(By.XPATH, "//div[contains(@class,'agent-context')]//button[contains(.,'前往')]").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='matched']")))
        assert "生图" in driver.find_element(By.CSS_SELECTOR, ".agent-context").text

        # 4. Switch back to Video -> test 503 host_disconnected error feedback on [改绑当前页]
        wait.until(EC.element_to_be_clickable((By.XPATH, "//header//button[contains(.,'视频')]"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='mismatch']")))
        with patch.object(type(rt.dsh), "connected", new_callable=PropertyMock, return_value=False):
            driver.find_element(By.XPATH, "//div[contains(@class,'agent-context')]//button[contains(.,'改绑当前页')]").click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".toasts"), "助手端未连接，连上后再改绑当前页"))
        assert rt.harness_store.get_session(session_key)["target"]["kind"] == "image"

        # 5. Start an active turn on the pinned session -> test 409 session_busy feedback on [改绑当前页]
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("HOLD_REBIND_TURN", Keys.ENTER)
        try:
            assert hold_started.wait(8), "held turn did not start"
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
            driver.find_element(By.XPATH, "//div[contains(@class,'agent-context')]//button[contains(.,'改绑当前页')]").click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".toasts"), "这段对话正在回复，等完成后再改绑"))
            assert rt.harness_store.get_session(session_key)["target"]["kind"] == "image"
        finally:
            hold_release.set()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "长任务已完成"))

        # 6. Now idle -> click [改绑当前页] -> PATCH /target succeeds and persists {kind: "video"}
        driver.find_element(By.XPATH, "//div[contains(@class,'agent-context')]//button[contains(.,'改绑当前页')]").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='matched']")))
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-context"), "视频"))
        assert rt.harness_store.get_session(session_key)["target"]["kind"] == "video"


def test_concurrent_background_session_and_nonblocking_switch():
    """Verifies instant non-blocking 新对话 and session switch while another session runs
    concurrently in the background with live indicator and server-side completion."""
    session_a_started = threading.Event()
    session_a_release = threading.Event()

    async def reply(payload, _emit):
        msg = payload["message"]
        if msg == "BLOCK_SESSION_A":
            session_a_started.set()
            await asyncio.to_thread(session_a_release.wait, 15)
            return "会话甲后台完成"
        return f"会话乙即时完成：{msg}"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply):
        driver.set_window_size(1440, 900)
        driver.get(url + "/?assistant=open")
        wait = WebDriverWait(driver, 15)

        # 1. Start long-running turn on Session A
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("BLOCK_SESSION_A", Keys.ENTER)
        try:
            assert session_a_started.wait(8), "Session A turn did not start"
            key_a = driver.execute_script("return sessionStorage.getItem('colabreel.activeSession')")
            assert rt.harness_sessions.is_turn_active(key_a)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))

            # 2. Click 新对话 immediately while Session A is running -> zero blocking confirmation!
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button[aria-label='新对话']"))).click()
            wait.until(lambda d: d.execute_script("return sessionStorage.getItem('colabreel.activeSession')") != key_a)
            assert not driver.find_elements(By.CSS_SELECTOR, ".agent-confirm")
            assert rt.harness_sessions.is_turn_active(key_a), "Switching away must not cancel Session A"

            # 3. Complete a turn on Session B while Session A is still running
            box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
            box.send_keys("并发问候", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "会话乙即时完成：并发问候"))
            assert rt.harness_sessions.is_turn_active(key_a)

            # 4. Open session drawer -> Session A shows live running indicator [data-running] + dot.busy + 回复中
            driver.find_element(By.CSS_SELECTOR, "button[aria-label='最近会话']").click()
            running_row = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-session[data-running]")))
            assert "回复中" in running_row.text
            assert running_row.find_elements(By.CSS_SELECTOR, ".dot.busy")

            # Close drawer, release Session A in background while staying on Session B
            driver.find_element(By.CSS_SELECTOR, "button[aria-label='返回对话']").click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        finally:
            session_a_release.set()

        # 5. Wait for Session A to finish server-side in background, then switch back non-blockingly
        wait.until(lambda _: not rt.harness_sessions.is_turn_active(key_a))
        driver.find_element(By.CSS_SELECTOR, "button[aria-label='最近会话']").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        wait.until(lambda d: not d.find_elements(By.CSS_SELECTOR, ".agent-session[data-running]"))
        row_a = next(
            el for el in driver.find_elements(By.CSS_SELECTOR, ".agent-session-main")
            if "BLOCK_SESSION_A" in el.text
        )
        row_a.click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-sessions")))
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "会话甲后台完成"))
        assert not driver.find_elements(By.CSS_SELECTOR, ".agent-confirm")


def test_delete_run_detaches_session_preserving_history_and_allows_rebind():
    """Verifies DELETE /api/workflows/runs/{id} keeps the session & chat history intact,
    transitions context bar to detached state, and supports [绑定当前页]."""
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        run = rt.workflows.create_run({
            "workflow": {"name": "待删工作流", "steps": [{"id": "s1", "name": "分镜", "type": "llm_script"}]},
        })
        rid = run["id"]

        driver.set_window_size(1440, 900)
        driver.get(f"{url}/?workflow={rid}&assistant=open")
        wait = WebDriverWait(driver, 15)

        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("聊聊这个工作流", Keys.ENTER)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "聊聊这个工作流"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        session_key = driver.execute_script("return sessionStorage.getItem('colabreel.activeSession')")
        assert rt.harness_store.get_session(session_key)["target"]["run_id"] == rid

        # Delete the workflow run through the real HTTP endpoint
        status = driver.execute_async_script(
            "const done = arguments[arguments.length - 1];"
            "fetch('/api/workflows/runs/' + encodeURIComponent(arguments[0]), {method: 'DELETE'})"
            ".then(r => done(r.status)).catch(e => done(String(e)));",
            rid,
        )
        assert status == 200

        # Session survives with history intact & transitions to detached state via SSE session_updated
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='detached']")))
        assert "原目标已移除" in driver.find_element(By.CSS_SELECTOR, ".agent-context").text
        assert "聊聊这个工作流" in driver.find_element(By.CSS_SELECTOR, ".agent-log").text
        assert rt.harness_store.get_session(session_key)["target"]["kind"] == "none"

        # Switch to Image workspace -> detached bar exposes [绑定当前页] -> click to rebind
        wait.until(EC.element_to_be_clickable((By.XPATH, "//header//button[contains(.,'生图')]"))).click()
        bind_btn = wait.until(EC.element_to_be_clickable(
            (By.XPATH, "//div[contains(@class,'agent-context')]//button[contains(.,'绑定当前页')]"),
        ))
        bind_btn.click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='matched']")))
        assert "生图" in driver.find_element(By.CSS_SELECTOR, ".agent-context").text
        assert "聊聊这个工作流" in driver.find_element(By.CSS_SELECTOR, ".agent-log").text
        assert rt.harness_store.get_session(session_key)["target"]["kind"] == "image"


def test_cross_run_safety_session_a_never_mutates_run_b_canvas():
    """Verifies Session A pinned to Run A while viewing Run B never mutates Run B's canvas
    on workflow edits or shot proposals, and guards proposal Apply until user navigates to Run A."""
    with signed_in_browser() as (rt, driver, url):
        run_a = rt.workflows.create_run({
            "topic": "甲主题",
            "workflow": {"name": "工作流甲", "steps": [{"id": "script", "name": "分镜", "type": "llm_script"}]},
        })
        run_b = rt.workflows.create_run({
            "topic": "乙主题",
            "workflow": {"name": "工作流乙", "steps": [{"id": "script", "name": "分镜", "type": "llm_script"}]},
        })
        rt.workflows.update_step_output(run_a["id"], "script", {"scenes": [{"title": "甲镜一", "keyframe_prompt": "甲初始画面"}]})
        rt.workflows.update_step_output(run_b["id"], "script", {"scenes": [{"title": "乙镜一", "keyframe_prompt": "乙初始画面"}]})

        async def reply(payload, _emit):
            msg = payload["message"]
            sid = payload["session_id"]
            if msg == "MUTATE_RUN_A":
                await asyncio.to_thread(host.tool, sid, "studio_edit_workflow", {
                    "operations": [
                        {"op": "rename_workflow", "name": "工作流甲-已改"},
                        {"op": "set_topic", "text": "甲新主题"},
                    ],
                })
                plan = await asyncio.to_thread(host.tool, sid, "studio_rewrite_prompt", {
                    "target": "shots",
                    "step_id": "script",
                    "field": "keyframe_prompt",
                    "instruction": "增强雨夜光影",
                })
                await asyncio.to_thread(host.tool, sid, "studio_rewrite_prompt", {
                    "plan_id": plan["plan_id"],
                    "texts": ["甲改写后的霓虹雨夜"],
                })
                return "已更新工作流甲并生成改写提案。"
            return "已记住工作流甲。"

        with stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply) as (_, host):
            driver.set_window_size(1440, 900)
            driver.get(f"{url}/?workflow={run_a['id']}&assistant=open")
            wait = WebDriverWait(driver, 15)

            # 1. Pin Session A to Run A
            box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
            box.send_keys("记住甲", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已记住工作流甲"))

            # 2. Switch main canvas to Run B in sidebar (Session A stays open & pinned to Run A!)
            run_b_item = next(
                el for el in driver.find_elements(By.CSS_SELECTOR, ".wf-side .wf-item")
                if "工作流乙" in el.text
            )
            run_b_item.click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title h2"), "工作流乙"))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-context[data-target-state='mismatch']")))
            assert "工作流甲" in driver.find_element(By.CSS_SELECTOR, ".agent-context").text

            # 3. Execute workflow edit + shot proposal on Session A while viewing Run B
            box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
            box.send_keys("MUTATE_RUN_A", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已更新工作流甲并生成改写提案"))

            # 4. Run B's canvas MUST remain untouched while Run A was updated on disk!
            assert driver.find_element(By.CSS_SELECTOR, ".run-title h2").text.strip() == "工作流乙"
            assert rt.workflows.get_run(run_b["id"])["workflow"]["name"] == "工作流乙"
            assert rt.workflows.get_run(run_b["id"])["topic"] == "乙主题"
            assert rt.workflows.get_run(run_a["id"])["workflow"]["name"] == "工作流甲-已改"
            assert rt.workflows.get_run(run_a["id"])["topic"] == "甲新主题"

            # 5. ProposalCard on Run B shows target-mismatch guard (前往对应页面), NEVER direct Apply
            guard_footer = wait.until(EC.visibility_of_element_located(
                (By.CSS_SELECTOR, ".agent-log .proposal footer[data-controls='mismatch']"),
            ))
            assert "前往对应页面" in guard_footer.text

            # 6. Clicking [前往对应页面] navigates to Run A and unlocks pending Apply button
            guard_footer.find_element(By.CSS_SELECTOR, "button.primary").click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title h2"), "工作流甲-已改"))
            wait.until(EC.visibility_of_element_located(
                (By.CSS_SELECTOR, ".agent-log .proposal footer[data-controls='pending'] button.primary"),
            ))


def test_synced_catchup_and_case2_host_disconnected_inplace_upgrade():
    """Verifies seq-based `phase: 'synced'` SSE catch-up reloads timeline cleanly without
    clobbering live UI draft input, and upgrades a Case-2 `host_disconnected` stub in-place to `done`."""
    from draw_studio.workflows import copilot

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        sess = rt.harness_store.create_session(target_kind="image")
        session_key = sess["key"]
        copilot._remember(rt.root, session_key, {
            "id": "turn_keep_1",
            "user": "保留在界面上的旧消息",
            "answer": "旧回复还在",
            "tools": [],
            "state": "done",
            "origin": "studio",
            "target": {"kind": "image", "run_id": None, "draft_id": None},
        })
        copilot._remember(rt.root, session_key, {
            "id": "turn_case2_drop",
            "user": "离线续传问题",
            "answer": "",
            "tools": [{"name": "studio_read_context", "ok": True}],
            "state": "error",
            "origin": "studio",
            "error_code": "host_disconnected",
            "error_reason": "mid_turn_disconnect",
            "target": {"kind": "image", "run_id": None, "draft_id": None},
        })

        driver.set_window_size(1440, 900)
        driver.get(url)
        driver.execute_script("sessionStorage.setItem('colabreel.activeSession', arguments[0])", session_key)
        driver.get(url + "/?assistant=open")
        wait = WebDriverWait(driver, 15)

        # 1. Verify initial persisted history & Case-2 disconnect recovery notice render cleanly
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "保留在界面上的旧消息"))
        err_el = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-exchange .agent-error")))
        assert "回复中途连接中断，助手端已恢复" in err_el.text

        # 2. Type unsent composer draft so we prove `phase: synced` does not clobber live input
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("我还没发完的草稿")
        assert box.get_attribute("value") == "我还没发完的草稿"

        # 3. Upgrade Case-2 stub in-place to `done`, append newly synced offline turn, and emit `phase: synced` SSE
        copilot._write_recent_exchanges(rt.root, session_key, [
            {
                "id": "turn_keep_1",
                "user": "保留在界面上的旧消息",
                "answer": "旧回复还在",
                "tools": [],
                "state": "done",
                "origin": "studio",
                "target": {"kind": "image", "run_id": None, "draft_id": None},
            },
            {
                "id": "turn_case2_drop",
                "user": "离线续传问题",
                "answer": "断线后在宿主机完成的完整回复",
                "tools": [{"name": "studio_read_context", "ok": True}],
                "state": "done",
                "origin": "studio",
                "target": {"kind": "image", "run_id": None, "draft_id": None},
            },
            {
                "id": "turn_synced_new",
                "user": "离线新增回合",
                "answer": "离线新增结果",
                "tools": [],
                "state": "done",
                "origin": "goal",
                "target": {"kind": "image", "run_id": None, "draft_id": None},
            },
        ])
        rt.events.publish(
            "exchange",
            {
                "session_key": session_key,
                "phase": "synced",
                "added_count": 1,
                "upgraded_ids": ["turn_case2_drop"],
                "in_progress": False,
            },
            key=session_key,
        )

        # 4. Assert Case-2 stub upgraded in-place, new synced turn rendered, and live composer draft preserved!
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "断线后在宿主机完成的完整回复"))
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "离线新增结果"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-exchange .agent-error")))
        assert "保留在界面上的旧消息" in driver.find_element(By.CSS_SELECTOR, ".agent-log").text
        assert driver.find_element(By.CSS_SELECTOR, ".agent-compose textarea").get_attribute("value") == "我还没发完的草稿"
        assert len(driver.find_elements(By.CSS_SELECTOR, ".agent-exchange")) == 3



def test_history_drawer_restores_focus_once_and_never_steals_early_typing():
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()
        composer = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        history = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[aria-label="最近会话"]')))
        drawer = (By.CSS_SELECTOR, ".agent-sessions")

        def focus_after_paint():
            return driver.execute_async_script("""
                const done = arguments[arguments.length - 1]
                requestAnimationFrame(() => requestAnimationFrame(() => done(document.activeElement)))
            """)

        history.click()
        wait.until(EC.visibility_of_element_located(drawer))
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        wait.until(EC.invisibility_of_element_located(drawer))
        assert focus_after_paint() == history

        history.click()
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[aria-label="返回对话"]'))).click()
        assert focus_after_paint() == composer
        phrase = "keep the first words"
        driver.switch_to.active_element.send_keys(phrase)
        assert composer.get_attribute("value") == phrase
        assert focus_after_paint() == composer
