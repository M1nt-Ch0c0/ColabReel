"""Assistant messages and cards through the production browser, ASGI API and reverse WebSocket."""
import asyncio
import base64
import io
import threading
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from draw_studio.generation.parameters import normalize_job
from draw_studio.workflows.copilot import RECENT_EXCHANGES_CAP, _remember
from test_web_browser import signed_in_browser
from tests.harness_fixture import stateful_model
from tests.http_fixture import png


def paste(driver, files, text=""):
    driver.execute_script("""
        const data = new DataTransfer();
        for (const [name, type, b64] of arguments[0]) {
            const bytes = Uint8Array.from(atob(b64), ch => ch.charCodeAt(0));
            data.items.add(new File([bytes], name, {type}));
        }
        if (arguments[1]) data.setData('text/plain', arguments[1]);
        const input = document.querySelector('.agent-compose textarea');
        input.focus();
        input.dispatchEvent(new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true}));
    """, [(name, mime, base64.b64encode(raw).decode()) for name, mime, raw in files], text)


def test_clipboard_retry_stream_and_saved_chat():
    calls = []
    release = threading.Event()
    answer = ("## 镜头\n\n- **近景**\n- [资料](https://example.org/guide)\n\n"
              "[不可点击](javascript:void%280%29) ![外部图片](https://example.invalid/out.png)\n\n"
              '<span id="raw-html">原始标记</span>\n\n~~~text\n' + "W" * 500 + "\n~~~")

    async def reply(payload, emit):
        calls.append(payload)
        if len(calls) <= 2:
            raise RuntimeError("retry fixture")
        await emit({"type": "tool_call", "name": "skill", "call_id": "inspect", "args": {}})
        await emit({"type": "tool_result", "name": "skill", "call_id": "inspect", "ok": True})
        for chunk in (answer[:14], answer[14:]):
            await emit({"type": "text_delta", "text": chunk})
        await asyncio.to_thread(release.wait, 20)
        return answer

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply):
        wait = WebDriverWait(driver, 12)
        driver.set_window_size(600, 850)
        driver.get(url + "/?assistant=open")
        def clickable(css):
            return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, css)))

        clickable(".agent-compose textarea")
        before = rt.studio.refs_report()
        paste(driver, [("red.png", "image/png", png((7, 3), "red")),
                       ("remove.png", "image/png", png((2, 4), "white")),
                       ("blue.png", "image/png", png((3, 7), "blue"))], "请比较画面")
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".agent-compose .agent-image-open img")) == 3)
        clickable('.agent-compose button[aria-label="预览 red.png"]').click()
        assert driver.find_element(By.CSS_SELECTOR, "dialog[open] img").get_attribute("alt") == "red.png"
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        clickable('.agent-compose button[aria-label="移除 remove.png"]').click()
        paste(driver, [("broken.png", "image/png", b"broken")])
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.agent-image [role="alert"]')))
        assert not driver.find_element(By.CSS_SELECTOR, ".agent-send").is_enabled()
        clickable('.agent-compose button[aria-label="移除 broken.png"]').click()
        clickable(".agent-send").click()
        retry = ".agent-exchange:last-child .agent-links button:first-child"
        clickable(retry).click()
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".agent-exchange .agent-error")) == 2)
        assert rt.studio.refs_report() == before
        driver.refresh()
        clickable(retry).click()
        rendered = ".agent-exchange:last-child .agent-answer .agent-markdown"
        try:
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, rendered + " pre code")))
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-exchange:last-child .agent-working")
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-exchange:last-child .agent-tools")
            assert driver.find_element(By.CSS_SELECTOR, rendered + " li strong").text == "近景"
            links = driver.find_elements(By.CSS_SELECTOR, rendered + " a")
            assert [link.get_attribute("href") for link in links] == ["https://example.org/guide"]
            assert "noopener" in links[0].get_attribute("rel")
            assert not driver.find_elements(By.CSS_SELECTOR, rendered + " img, #raw-html")
            assert driver.execute_script("""
                const log = document.querySelector('.agent-log'), code = log.querySelector('pre');
                return log.scrollWidth <= log.clientWidth + 1 && code.scrollWidth > code.clientWidth;
            """)
            live = driver.find_element(By.CSS_SELECTOR, rendered).get_attribute("innerHTML")
        finally:
            release.set()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        assert len(calls) == 3
        for payload in calls:
            assert payload["message"] == "请比较画面"
            assert [im["label"] for im in payload["images"]] == ["red.png", "blue.png"]
            for img, size, channel in zip(payload["images"], [(7, 3), (3, 7)], [0, 2], strict=True):
                with Image.open(io.BytesIO(base64.b64decode(img["data_b64"]))) as decoded:
                    assert decoded.size == size and decoded.getpixel((0, 0))[channel] >= 250
        assert len({call["turn_id"] for call in calls}) == 3
        assert calls[0]["images"] == calls[1]["images"] == calls[2]["images"]

        clickable('button[aria-label="新对话"]').click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-exchange")))
        clickable('button[aria-label="最近会话"]').click()
        wait.until(EC.element_to_be_clickable((By.XPATH, '//*[contains(@class,"agent-session-main")][contains(.,"请比较画面")]'))).click()
        for reload in (False, True):
            if reload:
                driver.refresh()
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, rendered + " pre code")))
            assert driver.find_element(By.CSS_SELECTOR, rendered).get_attribute("innerHTML") == live
            thumbs = ".agent-exchange:last-child .agent-user .agent-image-open img"
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, thumbs)) == 2 and
                       all(image.get_property("naturalWidth") for image in d.find_elements(By.CSS_SELECTOR, thumbs)))
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-exchange:last-child .agent-tools")
        assert rt.studio.refs_report() == before


def test_operation_cards_follow_their_latest_exchange_after_reload():
    allow_operations = threading.Event()
    release = threading.Event()
    first_turn, next_turn = "准备两种构图", "再打开第一张卡片"

    async def reply(payload, _emit):
        is_first = payload["message"] == first_turn
        if is_first:
            await asyncio.to_thread(allow_operations.wait, 15)
        variants = ("first", "second", "first") if is_first else ("first",)
        for variant in variants:
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_generation", {
                "op": "submit_image", "idempotency_key": variant,
                "spec": {"prompt": variant, "width": 512 if variant == "first" else 768, "height": 512},
            })
        if is_first:
            await asyncio.to_thread(release.wait, 12)
        return "生成卡已准备。"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply) as (_, host):
        sess = rt.harness_store.create_session(target_kind="image")
        session_key = sess["key"]
        rt.operations.create(session_key, "unlinked", normalize_job({"mode": "image", "prompt": "Outside the chat",
                                                                     "width": 1024, "height": 512}))
        driver.execute_script("sessionStorage.setItem('colabreel.activeSession', arguments[0])", session_key)
        driver.get(url + "/?assistant=open")
        wait = WebDriverWait(driver, 10)

        def send(message):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea"))).send_keys(message)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-send"))).click()

        def layout():
            return driver.execute_script("""
                return Array.from(document.querySelectorAll('.agent-log .agent-exchange'), row => [
                    row.querySelector('.agent-user')?.textContent.trim() ?? '',
                    Array.from(row.querySelectorAll('.op-card .op-meta'), card => card.textContent.split(' · ').at(-1).replaceAll(' ', '')),
                ]);
            """)

        outside = ["", ["1024×512"]]
        wait.until(lambda _: layout() == [outside])
        send(first_turn)
        linked = [[first_turn, ["512×512", "768×512"]], outside]
        try:
            wait.until(lambda _: rt.harness_sessions.is_turn_active(session_key))
            sender = driver.current_window_handle
            driver.switch_to.new_window("tab")
            driver.get(url + "/?assistant=open")
            wait.until(lambda _: layout() == [[first_turn, []], outside])
            allow_operations.set()
            wait.until(lambda _: layout() == linked)
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-working")
            driver.close()
            driver.switch_to.window(sender)
            wait.until(lambda _: layout() == linked)
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-working")
        finally:
            allow_operations.set()
            release.set()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        send(next_turn)
        expected = [[first_turn, ["768×512"]], [next_turn, ["512×512"]], outside]
        wait.until(lambda _: layout() == expected)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        driver.refresh()
        wait.until(lambda _: layout() == expected)


def test_settled_unowned_operation_cards_stay_above_recent_exchanges_on_mobile():
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        run = rt.workflows.create_run({"workflow": {"name": "宿舍夜", "steps": [{"id": "refs", "type": "asset_input"}]}})
        sess = rt.harness_store.create_session(target_kind="workflow_run", target_id=run["id"])
        session_key = sess["key"]

        def make_done_op(key, width, height, color):
            op = rt.operations.create(session_key, key, normalize_job({"mode": "image", "prompt": key, "width": width, "height": height}))
            with patch.object(rt.colab, "has_credentials", return_value=True), \
                 patch.object(rt.studio, "_runner", SimpleNamespace(is_alive=lambda: True)):
                approved = rt.operations.approve(op["operation_id"])
            jid = approved["items"][0]["job_id"]
            src = rt.root / f"{key}.png"
            src.write_bytes(png((32, 24), color))
            rid = rt.store.save(src, "image", {"prompt": key, "job_id": jid})
            with rt.studio._lock:
                rt.studio._queue.clear()
                rt.studio._history.clear()
                rt.studio._save_state_locked()
            rt.operations.record_terminal({"id": jid, "status": "done", "round_id": rid})
            return op["operation_id"]

        old_done_1 = make_done_op("old-done-1", 512, 640, "navy")
        old_done_2 = make_done_op("old-done-2", 768, 960, "teal")
        old_canceled = rt.operations.create(session_key, "old-canceled", normalize_job({
            "mode": "image", "prompt": "canceled", "width": 512, "height": 512,
        }))["operation_id"]
        rt.operations.cancel(old_canceled)

        # Older turns owning these operations roll out of the RECENT_EXCHANGES_CAP recent.json window.
        _remember(rt.root, session_key, {
            "id": "evicted-1", "user": "旧生图回合", "answer": "已生成两张图。", "state": "done",
            "tools": [], "operation_ids": [old_done_1, old_done_2], "operation_id": old_done_2,
        })
        _remember(rt.root, session_key, {
            "id": "evicted-2", "user": "取消回合", "answer": "已取消。", "state": "done",
            "tools": [], "operation_ids": [old_canceled], "operation_id": old_canceled,
        })
        for n in range(1, RECENT_EXCHANGES_CAP + 1):
            _remember(rt.root, session_key, {
                "id": f"recent-{n}", "user": f"第 {n} 轮问题", "answer": f"第 {n} 轮回复内容",
                "state": "done", "tools": [],
            })

        driver.set_window_size(390, 844)
        driver.get(f"{url}/?workflow={run['id']}")
        wait = WebDriverWait(driver, 12)
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="sheet"]')))

        def layout():
            return driver.execute_script("""
                return Array.from(document.querySelectorAll('.agent-log .agent-exchange'), row => [
                    row.querySelector('.agent-user')?.textContent.trim() ?? '',
                    Array.from(row.querySelectorAll('.op-card .op-meta'), card => card.textContent.split(' · ').at(-1).replaceAll(' ', '')),
                ]);
            """)

        expected_leading = [["", ["512×640"]], ["", ["768×960"]], ["", ["512×512"]]]
        expected_recent = [[f"第 {n} 轮问题", []] for n in range(1, RECENT_EXCHANGES_CAP + 1)]
        wait.until(lambda _: layout() == expected_leading + expected_recent)
        cancel_notes = [el.text.strip() for el in driver.find_elements(By.CSS_SELECTOR, ".op-card[data-state='canceled'] .op-cancel-note")]
        assert cancel_notes == ["已手动取消"]

        # Mobile sheet must land at the latest exchange, with old settled cards scrolled above the fold.
        wait.until(lambda _: driver.execute_script("""
            const log = document.querySelector('.agent-log');
            const rows = document.querySelectorAll('.agent-log .agent-exchange');
            const logRect = log.getBoundingClientRect();
            const firstOldRect = rows[0].getBoundingClientRect();
            const latestRect = rows[rows.length - 1].getBoundingClientRect();
            const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight <= 48;
            return atBottom && latestRect.bottom <= logRect.bottom + 2 && latestRect.top >= logRect.top && firstOldRect.bottom <= logRect.top;
        """))

        # An actionable unlinked card (awaiting_approval) still appears at the bottom after recent exchanges.
        rt.operations.create(session_key, "live-pending", normalize_job({
            "mode": "image", "prompt": "pending", "width": 1024, "height": 512,
        }))
        driver.refresh()
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()
        wait.until(lambda _: layout() == expected_leading + expected_recent + [["", ["1024×512"]]])


def test_mobile_background_stream_drop_and_two_tab_live_sync():
    release = threading.Event()
    dropped = threading.Event()

    async def reply(payload, emit):
        if payload["message"] == "先做 seg6":
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_generation", {
                "op": "submit_image", "idempotency_key": "seg6-card",
                "spec": {"prompt": "seg6 frame", "width": 640, "height": 896},
            })
            await emit({"type": "text_delta", "text": "正在提交 seg6"})
            await asyncio.to_thread(release.wait, 12)
            return "seg6 生成卡已准备好。"
        return "普通回复"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply) as (_, host):
        run = rt.workflows.create_run({"workflow": {"name": "宿舍夜", "steps": [{"id": "refs", "type": "asset_input"}]}})
        scope = run["id"]
        wait = WebDriverWait(driver, 12)
        driver.set_window_size(390, 844)
        driver.get(f"{url}/?workflow={scope}&assistant=open")
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="sheet"]')))

        # Simulate iOS Safari dropping the HTTP fetch response right after the server accepted the 202 turn.
        driver.execute_script("""
            const origFetch = window.fetch.bind(window);
            window.__dropNextTurnStream = true;
            window.fetch = async function(input, init) {
                const res = await origFetch(input, init);
                const reqUrl = typeof input === 'string' ? input : input?.url || '';
                if (window.__dropNextTurnStream && reqUrl.includes('api/workflows/agent/turn')) {
                    window.__dropNextTurnStream = false;
                    window.__streamDropped = true;
                    throw new TypeError('Load failed');
                }
                return res;
            };
        """)

        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("先做 seg6")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-send"))).click()
        try:
            wait.until(lambda d: d.execute_script("return !!window.__streamDropped"))
            dropped.set()
            # UI must NOT show an error; it must keep tracking the server turn live via /timeline.
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-answer"), "正在提交 seg6"))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-log .op-card")))
            assert driver.find_elements(By.CSS_SELECTOR, ".agent-working")
            assert not driver.find_elements(By.CSS_SELECTOR, ".agent-error")
        finally:
            release.set()

        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-answer"), "seg6 生成卡已准备好。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        assert not driver.find_elements(By.CSS_SELECTOR, ".agent-error")
        assert driver.find_elements(By.CSS_SELECTOR, ".agent-exchange .op-card")

        # Two-tab / cross-device live sync: open Tab 2 on the same conversation and keep it idle.
        mobile_tab = driver.current_window_handle
        driver.switch_to.new_window("tab")
        desktop_tab = driver.current_window_handle
        driver.set_window_size(1440, 1000)
        driver.get(f"{url}/?workflow={scope}&assistant=open")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-answer"), "seg6 生成卡已准备好。"))

        # Start a new interactive question turn from Tab 1; Tab 2 receives and answers it without refreshing.
        driver.switch_to.window(mobile_tab)
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("ASK_QUESTION")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-question")))

        driver.switch_to.window(desktop_tab)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-question")))
        form = driver.find_elements(By.CSS_SELECTOR, ".agent-question")[-1]
        form.find_elements(By.CSS_SELECTOR, 'input[type="radio"]')[0].click()
        form.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已收到回答，继续制作。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))

        # Resolved question outcome + chosen answer must persist on the completed exchange (including across reload).
        desktop_answers = [el.text for el in driver.find_elements(By.CSS_SELECTOR, ".agent-question-answer")]
        assert "写实" in desktop_answers and "问题已结束" not in desktop_answers, desktop_answers
        assert any("已回答" in el.text for el in driver.find_elements(By.CSS_SELECTOR, ".agent-question-hint"))

        driver.refresh()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已收到回答，继续制作。"))
        reloaded_answers = [el.text for el in driver.find_elements(By.CSS_SELECTOR, ".agent-question-answer")]
        assert "写实" in reloaded_answers and "问题已结束" not in reloaded_answers, reloaded_answers

        driver.switch_to.window(mobile_tab)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已收到回答，继续制作。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        mobile_answers = [el.text for el in driver.find_elements(By.CSS_SELECTOR, ".agent-question-answer")]
        assert "写实" in mobile_answers and "问题已结束" not in mobile_answers, mobile_answers
        driver.switch_to.window(desktop_tab)
        driver.close()
        driver.switch_to.window(mobile_tab)


def test_unsaved_workflow_edits_apply_after_stream_drop():
    release_first = threading.Event()
    release_second = threading.Event()

    async def reply(payload, emit):
        if payload["message"] == "先改草稿":
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_edit_workflow", {
                "operations": [
                    {"op": "set_topic", "text": "断流保留草稿主题"},
                    {"op": "add_step", "step_id": "script", "step_type": "llm_script", "name": "分镜脚本", "config": {"scene_count": 3}},
                ],
            })
            await emit({"type": "text_delta", "text": "正在编辑未保存草稿"})
            await asyncio.to_thread(release_first.wait, 12)
            return "草稿修改完成。"
        if payload["message"] == "再改主题":
            await asyncio.to_thread(host.tool, payload["session_id"], "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "后台第二次修改"}],
            })
            await emit({"type": "text_delta", "text": "正在再次修改"})
            await asyncio.to_thread(release_second.wait, 12)
            return "第二次修改完成。"
        return "普通回复"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply) as (_, host):
        wait = WebDriverWait(driver, 12)
        driver.set_window_size(1440, 1000)
        driver.get(url + "/")
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space(.)='工作流']"))).click()
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space(.)='空白工作流']"))).click()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title .tag"), "未保存"))
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()

        drop_hook = """
            if (!window.__origFetchForDrop) {
                window.__origFetchForDrop = window.fetch.bind(window);
                window.fetch = async function(input, init) {
                    const res = await window.__origFetchForDrop(input, init);
                    const reqUrl = typeof input === 'string' ? input : input?.url || '';
                    if (window.__dropNextTurnStream && reqUrl.includes('api/workflows/agent/turn')) {
                        window.__dropNextTurnStream = false;
                        window.__streamDropped = true;
                        throw new TypeError('Load failed');
                    }
                    return res;
                };
            }
            window.__streamDropped = false;
            window.__dropNextTurnStream = true;
        """

        # 1. Detached edit on an unsaved workflow applies cleanly to DraftCanvas when the turn finishes.
        driver.execute_script(drop_hook)
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("先改草稿")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()
        try:
            wait.until(lambda d: d.execute_script("return !!window.__streamDropped"))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-answer"), "正在编辑未保存草稿"))
        finally:
            release_first.set()

        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "草稿修改完成。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, ".wf-topic textarea").get_attribute("value") == "断流保留草稿主题")
        assert driver.find_elements(By.CSS_SELECTOR, ".workflow-step-details li"), "added step should render on DraftCanvas"
        assert driver.find_elements(By.CSS_SELECTOR, ".agent-applied")
        assert not driver.find_elements(By.CSS_SELECTOR, ".agent-error")

        # 2. If the user manually edits the unsaved workflow while detached, do not overwrite local edits; mark stale instead.
        driver.execute_script(drop_hook)
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("再改主题")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()
        try:
            wait.until(lambda d: d.execute_script("return !!window.__streamDropped"))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "正在再次修改"))
            topic_box = driver.find_element(By.CSS_SELECTOR, ".wf-topic textarea")
            topic_box.clear()
            topic_box.send_keys("用户本地修改")
        finally:
            release_second.set()

        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".conflict-bar")))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        assert driver.find_element(By.CSS_SELECTOR, ".wf-topic textarea").get_attribute("value") == "用户本地修改"


def test_wash1_stop_reconciliation_autosave_flush_and_landscape_composer():
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url) as (_gw, backend):
        wait = WebDriverWait(driver, 12)
        run = rt.workflows.create_run({"topic": "原始主题", "workflow": {
            "name": "Wash1 回归", "steps": [{"id": "refs", "type": "asset_input"}],
        }})
        rid = run["id"]

        # 1. Debounced topic autosave flushes cleanly on immediate navigation unmount (W1-P0-14).
        driver.get(f"{url}/?workflow={rid}")
        topic = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".run-head textarea")))
        topic.clear()
        topic.send_keys("切页即刻落盘")
        # Navigate away immediately before the 450ms autosave debounce fires.
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[contains(.,'生图')]"))).click()
        wait.until(lambda _: rt.workflows.get_run(rid)["topic"] == "切页即刻落盘")

        # 2. Stop reconciliation clears busy state and allows immediate follow-up turn (W1-P0-17).
        driver.get(f"{url}/?workflow={rid}&assistant=open")
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("HOLD_ACTIVE_TURN")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()
        assert backend.held.wait(10)
        stop_btn = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-send.stop, button[aria-label='停止']")))
        stop_btn.click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        backend.release.set()
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("after stop ok")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "count"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))

        # 3. Mobile landscape viewport keeps assistant composer visible without clipping (W1-UX-01).
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": 700, "height": 380, "deviceScaleFactor": 1, "mobile": True,
        })
        wait.until(lambda d: d.execute_script("""
            const panel = document.querySelector('.workflow-agent');
            const compose = document.querySelector('.agent-compose');
            const ta = document.querySelector('.agent-compose textarea');
            if (!panel || !compose || !ta) return false;
            const pr = panel.getBoundingClientRect();
            const cr = compose.getBoundingClientRect();
            const tr = ta.getBoundingClientRect();
            return pr.bottom <= window.innerHeight + 1
                && cr.bottom <= window.innerHeight + 1
                && cr.height > 20
                && tr.height > 16
                && tr.bottom <= window.innerHeight + 1;
        """))


def test_goal_round_live_stream_stop_and_direct_host_turn_sync():
    round1_streaming = threading.Event()
    release_round1 = threading.Event()
    r1_id = "a" * 32
    r2_id = "b" * 32
    host_id = "c" * 32
    worker_errors: list[BaseException] = []

    async def reply(payload, _emit):
        msg = str(payload.get("message") or "")
        if msg.startswith("/goal "):
            sid = payload["session_id"]

            def push_round1() -> None:
                try:
                    host.emit_host_turn(sid, r1_id, 0, {
                        "type": "started",
                        "user": "继续执行目标（第 1 轮）",
                        "origin": "goal",
                        "model": "test",
                    })
                    host.emit_host_turn(sid, r1_id, 1, {
                        "type": "thinking_delta",
                        "text": "正在规划关键帧节点并检查连线…",
                        "block_id": "think_goal_1",
                    })
                    host.tool(sid, "studio_edit_workflow", {
                        "operations": [
                            {
                                "op": "add_step",
                                "step_id": "s2",
                                "step_type": "image_gen",
                                "name": "关键帧生图",
                                "config": {"scenes_from": "s1"},
                            },
                        ],
                    })
                    host.emit_host_turn(sid, r1_id, 2, {
                        "type": "text_delta",
                        "text": "正在执行第一轮：已添加关键帧生图步骤。",
                        "block_id": "txt_goal_1",
                    })
                    round1_streaming.set()
                    release_round1.wait(12)
                    host.emit_host_turn(sid, r1_id, 3, {
                        "type": "done",
                        "message": "第一轮完成：关键帧生图步骤已就绪。",
                    })
                except BaseException as exc:
                    worker_errors.append(exc)
                    round1_streaming.set()

            threading.Thread(target=push_round1, daemon=True).start()
            return "Goal created: 深海列车工作流自动构建"
        return "普通回复"

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=reply) as (_, host):
        run = rt.workflows.create_run({
            "topic": "深海列车",
            "workflow": {
                "name": "深海列车短片",
                "steps": [{"id": "s1", "name": "分镜脚本", "type": "llm_script"}],
            },
        })
        rid = run["id"]
        wait = WebDriverWait(driver, 15)
        driver.set_window_size(1440, 1000)
        driver.get(f"{url}/?workflow={rid}&assistant=open")

        # 1. Submit `/goal ...` -> sees Goal created complete AND Goal Round 1 stream live thinking/tool/answer with Stop active!
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("/goal 完成深海列车分镜与关键帧配置")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="submit"]'))).click()

        try:
            assert round1_streaming.wait(10), f"Round 1 did not start streaming: {worker_errors}"
            assert not worker_errors, worker_errors
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "Goal created: 深海列车工作流自动构建"))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"]'), "继续执行目标（第 1 轮）"))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"] .agent-origin'), "目标续跑"))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"] .agent-thinking')))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"] .agent-tools'), "修改工作流"))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"] .agent-answer'), "正在执行第一轮：已添加关键帧生图步骤。"))
            stop_btn = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "button[aria-label='停止']")))
            assert stop_btn.is_enabled(), "Stop button must be visible and enabled during Goal Round 1"
        finally:
            release_round1.set()

        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="goal"] .agent-answer'), "第一轮完成：关键帧生图步骤已就绪。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        wait.until(lambda d: any("关键帧生图" in el.text for el in d.find_elements(By.CSS_SELECTOR, ".workflow-step-details li")))

        # 2. Clicking Stop during an active Goal Round 2 stops the projected host turn cleanly.
        sid = driver.execute_script("return sessionStorage.getItem('colabreel.activeSession')")
        assert sid and sid.startswith("as_")
        r2_cancel = threading.Event()
        with host.cancel_lock:
            host.active_cancels[sid] = r2_cancel
        host.emit_host_turn(sid, r2_id, 0, {
            "type": "started",
            "user": "继续执行目标（第 2 轮）",
            "origin": "goal",
            "model": "test",
        })
        host.emit_host_turn(sid, r2_id, 1, {
            "type": "text_delta",
            "text": "正在执行第二轮…",
            "block_id": "txt_goal_2",
        })
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "继续执行目标（第 2 轮）"))
        stop_btn = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button[aria-label='停止']")))
        stop_btn.click()
        assert r2_cancel.wait(8), "Clicking Stop in browser must signal host bridge stop"
        host.emit_host_turn(sid, r2_id, 2, {"type": "error", "code": "turn_stopped", "message": "已停止"})
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-stopped")))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))

        # 3. Direct host-initiated turn (`origin="host"`) streams live into browser chat and updates workflow state!
        host.emit_host_turn(sid, host_id, 0, {
            "type": "started",
            "user": "把主题更新为：深海列车·荧光珊瑚站",
            "origin": "host",
            "model": "test",
        })
        host.tool(sid, "studio_edit_workflow", {
            "operations": [{"op": "set_topic", "text": "深海列车·荧光珊瑚站"}],
        })
        host.emit_host_turn(sid, host_id, 1, {
            "type": "text_delta",
            "text": "已在助手端同步更新工作流创作主题。",
            "block_id": "txt_host_1",
        })
        host.emit_host_turn(sid, host_id, 2, {
            "type": "done",
            "message": "已在助手端同步更新工作流创作主题。",
        })
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="host"] .agent-origin'), "助手端同步"))
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.agent-exchange[data-origin="host"] .agent-answer'), "已在助手端同步更新工作流创作主题。"))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, ".run-head textarea").get_property("value") == "深海列车·荧光珊瑚站")


