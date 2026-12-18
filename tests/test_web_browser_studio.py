"""Studio navigation and keyboard scope, with local media and no Colab connection."""
import time
from unittest.mock import patch

from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.actions.action_builder import ActionBuilder
from selenium.webdriver.common.actions.pointer_input import PointerInput
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.http_fixture import png
from tests.resource_fixture import resource_cloud
from tests.test_web_browser import SHORTCUT, signed_in_browser


def test_filmstrip_gallery_and_lightbox_share_the_same_results():
    with signed_in_browser() as (rt, driver, url):
        src = rt.root / "scene.png"
        for prompt, color in [("harbour morning", "blue"), ("forest", "green"), ("harbour night", "navy")]:
            src.write_bytes(png(color=color))
            rt.store.save(src, "image", {"prompt": prompt, "width": 128, "height": 128})
        driver.get(url)
        wait = WebDriverWait(driver, 10)

        def css(selector):
            return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))

        css(".lib-toggle").click()
        search = css(".lib-search input")
        search.send_keys("#002")
        assert css(".reel-frames button").get_attribute("title") == "forest"
        search.send_keys(SHORTCUT, "a", Keys.NULL, "HARBOUR")
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".lib-grid .tile")) == 2)
        assert len(driver.find_elements(By.CSS_SELECTOR, ".reel-frames button")) == 2
        css('.reel-frames button[title="harbour morning"]').click()
        ActionChains(driver).move_to_element(css('.viewer img[alt="harbour morning"]')).perform()
        css(".viewer .vnav.r").click()
        css('.viewer img[alt="harbour night"]')
        driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ARROW_LEFT)
        ActionChains(driver).move_to_element(css('.viewer img[alt="harbour morning"]')).perform()
        css(".viewer .vnav.expand").click()
        css(".lightbox .vnav.r").click()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".lb-bar b"), "#3"))
        css(".lb-bar button").click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".scrim")))
        css(".reel-heading .mini-link").click()
        assert len(driver.find_elements(By.CSS_SELECTOR, ".reel-frames button")) == 3
        css(".ab-info summary").click()
        assert "harbour night" in css(".ab-prompt").text
        driver.find_element(By.XPATH, "//button[normalize-space(.)='对比']").click()
        divider = css(".compare")
        divider.send_keys(Keys.ARROW_LEFT)
        assert divider.get_attribute("aria-valuenow") == "45"


def test_save_preset_shortcut_never_generates():
    with signed_in_browser() as (rt, driver, url), patch.object(rt.studio, "enqueue") as submitted:
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.ID, "studio-prompt"))).send_keys("draft")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".preset-bar .btn"))).click()
        wait.until(EC.element_to_be_clickable((By.ID, "name-prompt"))).send_keys("sunrise", SHORTCUT, Keys.ENTER, Keys.NULL)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".modal")))
        assert any(p["name"] == "sunrise" for p in rt.studio.studio_presets())
        assert not submitted.called
        assert driver.find_element(By.ID, "studio-prompt").get_property("value") == "draft"


def test_compact_workspace_preview_and_settings_navigation():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab):
        src = rt.root / "compact.png"
        src.write_bytes(png(color="blue"))
        rt.store.save(src, "image", {"prompt": "compact test", "width": 128, "height": 128})
        rt.colab.status_report(force=True)
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": 320, "height": 710, "deviceScaleFactor": 1, "mobile": True})
        driver.get(url)
        wait = WebDriverWait(driver, 10)

        def css(selector):
            return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))

        css(".topbar-resources")
        css(".reel-frames button")
        assert driver.execute_script("return innerWidth === 320 && document.body.scrollWidth === 320")
        css(".preview-jump").click()
        wait.until(lambda d: d.execute_script("return document.activeElement.id === 'preview'"))
        css(".reel-frames button").click()
        css(".viewer img")
        assert driver.execute_script("""
            const editor = document.querySelector('.workspace')
            const launcher = document.querySelector('.agent-launch')
            return editor.getBoundingClientRect().bottom <= launcher.getBoundingClientRect().top &&
                document.querySelector('.topbar-actions').scrollWidth <= innerWidth
        """)
        css(".stage-return").click()
        assert driver.switch_to.active_element.get_attribute("id") == "studio-prompt"
        css('button[title="设置"]').click()
        css('.settings-nav [aria-controls="settings-network"]').click()
        css('.settings-nav [aria-controls="settings-network"][aria-current="location"]')
        assert driver.execute_script("""
            const panel = document.querySelector('.settings-scroll')
            return panel.scrollTop > 0 && panel.scrollWidth <= panel.clientWidth + 1
        """)


def test_docked_assistant_clears_the_monitor_and_open_library():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab):
        rt.colab.status_report(force=True)
        driver.set_window_size(1366, 850)
        driver.get(url)
        wait = WebDriverWait(driver, 10)

        def click(selector):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).click()

        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".topbar-resources")))
        click(".agent-launch")
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".workflow-agent")))
        click(".lib-toggle")
        for width in (1366, 1551, 1281):
            driver.set_window_size(width, 850)
            wait.until(lambda d: d.execute_script("""
                const agent = document.querySelector('.workflow-agent[data-dock=right]')
                const dock = document.querySelector('.lib-dock')
                if (!agent || !dock) return false
                const bar = document.querySelector('.topbar').getBoundingClientRect()
                const rect = agent.getBoundingClientRect()
                return getComputedStyle(agent).transform === 'none' &&
                    rect.top >= bar.bottom && rect.left >= dock.getBoundingClientRect().right &&
                    dock.scrollWidth <= dock.clientWidth + 1
            """))
        click(".lib-head .dock-close")
        click('button[title="设置"]')
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".settings-nav")))
        idle = driver.find_element(By.CSS_SELECTOR, ".idle-times button[aria-describedby]")
        assert idle.get_attribute("aria-pressed") == "false"
        assert "仍会计费" in driver.find_element(By.ID, "idle-billing").text


def _drag_x(driver, element, dx):
    rect = driver.execute_script(
        "const r = arguments[0].getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2];",
        element,
    )
    sx, sy = int(rect[0]), int(rect[1])
    actions = ActionBuilder(driver, mouse=PointerInput("mouse", "resize-mouse"), duration=100)
    p = actions.pointer_action
    p.move_to_location(sx, sy)
    p.pointer_down()
    p.move_to_location(sx + dx, sy)
    p.pointer_up()
    actions.perform()


def test_reduced_motion_disables_spinner_and_indeterminate_bar_loops():
    with signed_in_browser() as (rt, driver, url):
        driver.execute_cdp_cmd("Emulation.setEmulatedMedia", {
            "features": [{"name": "prefers-reduced-motion", "value": "reduce"}],
        })
        running_job = {
            "id": "j_rm_1", "status": "running", "mode": "image", "engine": "diffusers", "comfy": None,
            "model": "qwen-2.1-bf16", "workflow": None, "gpu": "A100", "held_only": True, "runtime_endpoint": "ep-rm",
            "width": 768, "height": 1152, "steps": 35, "seed": 42, "prompt": "reduced motion test",
            "created_at": int(time.time()), "started_at": int(time.time()), "finished_at": None,
            "stage": "generating", "progress": None,
            "round_id": None, "boot_s": None, "infer_s": None, "error": "", "retryable": False, "retried_as": None,
        }
        snap = lambda: {
            "phase": "generating", "error": "", "error_id": None, "active_gpu": "A100",
            "idle_minutes": 10, "idle_deadline": None, "current": running_job, "running": [running_job],
            "queue": [], "history": [], "releasing_endpoints": [],
        }
        with patch.object(rt.studio, "snapshot", side_effect=snap):
            driver.get(url)
            wait = WebDriverWait(driver, 10)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".progress .spinner")))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".progress .bar.indet i")))
            state = driver.execute_script("""
                const sp = document.querySelector('.progress .spinner');
                const bar = document.querySelector('.progress .bar.indet');
                const fill = bar.querySelector('i');
                return {
                    spAnimName: getComputedStyle(sp).animationName,
                    spAnims: sp.getAnimations().length,
                    fillAnimName: getComputedStyle(fill).animationName,
                    fillAnims: fill.getAnimations().length,
                    fillRatio: fill.getBoundingClientRect().width / bar.getBoundingClientRect().width,
                };
            """)
            assert state["spAnimName"] == "none" and state["spAnims"] == 0
            assert state["fillAnimName"] == "none" and state["fillAnims"] == 0
            assert state["fillRatio"] >= 0.95

            running_job["progress"] = {"label": "采样", "pct": 64, "detail": "22/35", "rate": ""}
            rt.publish_studio()
            wait.until(lambda d: not d.find_elements(By.CSS_SELECTOR, ".progress .bar.indet"))
            pct_width = driver.execute_script("return document.querySelector('.progress .bar i').style.width")
            assert pct_width == "64%"


def test_resizable_sidebars_and_diffusers_model_guide():
    with signed_in_browser() as (rt, driver, url):
        driver.set_window_size(1440, 960)
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        css = lambda selector: wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))

        # 1. Diffusers section has no built-in preset fold, explains model input format, and top PresetBar has Q5 preset.
        engine_block = css(".engine-block")
        assert "内置预设" not in engine_block.text
        assert "Hugging Face" in engine_block.text and "owner/repo" in engine_block.text
        preset_sel = Select(css('select[aria-label="参数预设"]'))
        preset_sel.select_by_value("builtin:img-q5-portrait")
        model_input = css('input[list="model-suggest"]')
        assert model_input.get_property("value") == "qwen-2.1-q5"
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".gguf-links")))

        model_input.clear()
        model_input.send_keys("https://huggingface.co/black-forest-labs/FLUX.1-dev")
        wait.until(lambda _: "已识别为 Hugging Face 仓库 black-forest-labs/FLUX.1-dev" in engine_block.text)

        model_input.clear()
        model_input.send_keys("https://huggingface.co/owner/repo/blob/main/weights.safetensors")
        wait.until(lambda _: "ComfyUI" in css(".engine-block .warn-text").text)

        # 2. Resizable Composer sidebar persists across reload and resets on double click.
        composer = css(".composer")
        w0 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", composer)
        handle = css('[data-resize-panel="composer"]')
        _drag_x(driver, handle, 90)
        w1 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", composer)
        assert w1 >= w0 + 70
        driver.refresh()
        composer = css(".composer")
        w_reload = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", composer)
        assert abs(w_reload - w1) <= 2

        ActionChains(driver).double_click(css('[data-resize-panel="composer"]')).perform()
        wait.until(lambda d: abs(d.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", composer) - w0) <= 4)

        # 3. Resizable Library dock and Settings drawer via drag / keyboard.
        css(".lib-toggle").click()
        lib = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))
        lw0 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", lib)
        lib_handle = css('[data-resize-panel="library"]')
        lib_handle.send_keys(Keys.SHIFT, Keys.ARROW_LEFT)
        lw1 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", lib)
        assert lw1 >= lw0 + 40

        css('button[title="设置"]').click()
        drawer = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".drawer")))
        wait.until(lambda d: d.execute_script(
            "const s = getComputedStyle(arguments[0]); "
            "return Number(s.opacity) === 1 && (s.transform === 'none' || s.transform === 'matrix(1, 0, 0, 1, 0, 0)');",
            drawer,
        ))
        dw0 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", drawer)
        _drag_x(driver, css('[data-resize-panel="drawer"]'), -100)
        dw1 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", drawer)
        assert dw1 >= dw0 + 80
        css('.drawer button[aria-label="关闭"]').click()

        # 4. Coordinated re-clamping when neighboring panels open, undock width restore clamping, and viewport-safe right-edge resize.
        css(".lib-head .dock-close").click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))
        driver.execute_script(
            "localStorage.setItem('colabreel.panelWidths', JSON.stringify({composer: 640, library: 600, agent: 680}));"
        )
        driver.refresh()
        composer = css(".composer")
        wait.until(lambda d: d.execute_script(
            "return Math.round(arguments[0].getBoundingClientRect().width) === 640", composer
        ))
        css(".lib-toggle").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))
        wait.until(lambda d: d.execute_script("""
            const stage = document.querySelector('.stage').getBoundingClientRect();
            return stage.width >= 298 && document.documentElement.scrollWidth <= innerWidth;
        """))

        css(".agent-launch").click()
        agent = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="right"]')))
        wait.until(lambda d: d.execute_script("return getComputedStyle(arguments[0]).transform === 'none'", agent))
        wait.until(lambda d: d.execute_script("""
            const stage = document.querySelector('.stage').getBoundingClientRect();
            const dock = document.querySelector('.lib-dock').getBoundingClientRect();
            const panel = document.querySelector('.workflow-agent[data-dock="right"]').getBoundingClientRect();
            return stage.width >= 298 && panel.width < 680 && dock.right <= panel.left + 1 && document.documentElement.scrollWidth <= innerWidth;
        """))

        # Drag docked assistant slightly left into free mode: restoring saved 680px width must keep panel inside viewport.
        head = css(".workflow-agent .agent-head")
        _drag_x(driver, head, -100)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="free"]')))
        wait.until(lambda d: d.execute_script("""
            const r = document.querySelector('.workflow-agent[data-dock="free"]').getBoundingClientRect();
            return Math.round(r.width) === 680 && r.right <= innerWidth && r.left >= 0;
        """))
        # Shrink free width then expand its right edge near the right side of the viewport; must stay on-screen.
        _drag_x(driver, css('.workflow-agent [data-resize-edge="right"]'), -200)
        _drag_x(driver, css(".workflow-agent .agent-head"), 120)
        _drag_x(driver, css('.workflow-agent [data-resize-edge="right"]'), 60)
        assert driver.execute_script("""
            const r = document.querySelector('.workflow-agent[data-dock="free"]').getBoundingClientRect();
            return r.right <= innerWidth && r.left >= 0;
        """)
        css('.workflow-agent [data-resize-edge="right"]').send_keys(Keys.END)
        assert driver.execute_script("""
            const r = document.querySelector('.workflow-agent[data-dock="free"]').getBoundingClientRect();
            return r.right <= innerWidth && r.left >= 0 && r.width <= innerWidth - r.left;
        """)
        css('.workflow-agent .agent-head button[aria-label="收起"]').click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".workflow-agent")))
        css(".lib-head .dock-close").click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))
        wait.until(lambda d: d.execute_script(
            "return Math.round(document.querySelector('.composer').getBoundingClientRect().width) === 640"
        ))

        # 5. Mobile hides resize handles and keeps zero horizontal overflow.
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True,
        })
        wait.until(lambda d: d.execute_script(
            "return getComputedStyle(document.querySelector('[data-resize-panel=\"composer\"]')).display === 'none' && "
            "document.documentElement.scrollWidth <= innerWidth"
        ))


def test_wash1_mask_undo_mid_stroke_and_escape_layer_ordering():
    with signed_in_browser() as (rt, driver, url):
        src = rt.root / "mask-src.png"
        src.write_bytes(png((320, 240), color="teal"))
        rt.store.save(src, "image", {"prompt": "mask target", "width": 320, "height": 240})
        rt.studio.proxies.save("测试出口", "http://127.0.0.1:19999")
        driver.get(url)
        wait = WebDriverWait(driver, 12)

        def css(selector):
            return wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))

        def button(label):
            return wait.until(EC.element_to_be_clickable((By.XPATH, f"//button[normalize-space(.)='{label}']")))

        # 1. MaskEditor Undo mid-stroke resets pointer capture & ignores stray pointermove without crashing (W1-P0-15).
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.reel-frames button[title="mask target"]'))).click()
        button("局部改图").click()
        canvas = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".mask-canvas")))
        wait.until(lambda d: d.execute_script(
            "const img = arguments[0].querySelector('image'); return !!img && arguments[0].getBoundingClientRect().width > 50;",
            canvas,
        ))
        driver.execute_script("""
            const svg = arguments[0];
            const r = svg.getBoundingClientRect();
            const opts = { bubbles: true, cancelable: true, pointerId: 7, button: 0, isPrimary: true };
            svg.dispatchEvent(new PointerEvent('pointerdown', { ...opts, clientX: r.left + r.width * 0.3, clientY: r.top + r.height * 0.3 }));
            svg.dispatchEvent(new PointerEvent('pointermove', { ...opts, clientX: r.left + r.width * 0.5, clientY: r.top + r.height * 0.4 }));
        """, canvas)
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".mask-canvas g > *")) == 1)
        button("撤销一笔").click()
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".mask-canvas g > *")) == 0)
        # Stray pointermove after mid-stroke Undo must not throw or resurrect a ghost stroke.
        driver.execute_script("""
            const svg = arguments[0];
            const r = svg.getBoundingClientRect();
            svg.dispatchEvent(new PointerEvent('pointermove', {
                bubbles: true, cancelable: true, pointerId: 7, button: 0, isPrimary: true,
                clientX: r.left + r.width * 0.7, clientY: r.top + r.height * 0.6
            }));
        """, canvas)
        assert len(driver.find_elements(By.CSS_SELECTOR, ".mask-canvas g > *")) == 0
        # Fresh stroke still draws and saves cleanly.
        ActionChains(driver).move_to_element(canvas).click_and_hold().move_by_offset(20, 12).release().perform()
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".mask-canvas g > *")) == 1)
        button("使用这个选区").click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".mask-canvas")))

        # 2. Escape closes topmost Confirm modal before underlying Settings drawer (W1-UX-02/03).
        settings_btn = css('button[title="设置"]')
        settings_btn.click()
        drawer = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".drawer")))
        wait.until(lambda d: d.execute_script(
            "const s = getComputedStyle(arguments[0]); "
            "return Number(s.opacity) === 1 && (s.transform === 'none' || s.transform === 'matrix(1, 0, 0, 1, 0, 0)');",
            drawer,
        ))
        css('section[aria-label="出口线路"] button[title="删除线路"]').click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".confirm-body")))
        # First Escape closes only the Confirm modal, keeping the Settings drawer open.
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".confirm-body")))
        assert driver.find_elements(By.CSS_SELECTOR, ".drawer")
        # Second Escape closes the Settings drawer cleanly.
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".drawer")))

        # 3. Ctrl+Enter inside a focused NumericInput flushes the pending numeric edit and submits generation.
        rt.studio.colab.has_credentials = lambda: True
        rt.studio._start_runner_locked = lambda: False
        prompt_box = css(".composer textarea")
        prompt_box.clear()
        prompt_box.send_keys("numeric shortcut test")
        steps_num = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.composer .slider input[inputmode="numeric"]')))
        steps_num.click()
        steps_num.send_keys(Keys.END, Keys.BACKSPACE * 6, "24")
        ActionChains(driver).key_down(Keys.CONTROL).send_keys(Keys.ENTER).key_up(Keys.CONTROL).perform()
        wait.until(lambda _d: len(rt.studio._queue) == 1)
        assert rt.studio._queue[0]["payload"]["steps"] == 24
        assert rt.studio._queue[0]["payload"]["prompt"] == "numeric shortcut test"

        severe = [entry for entry in driver.get_log("browser") if entry.get("level") == "SEVERE"]
        assert not severe, severe


def test_studio_ui_wave2_polish():
    """Verifies #125 (composer datalist dedup), #137 (persistent viewer without black-flash unmount),
    #140 (non-modal logs toggle button & L/Esc shortcuts), #145 (assistant launcher clears library dock
    across >1180px and 761-1180px), #146 (dark opaque lightbox scrim & elevated bar), and
    #150 (ActionBar before background jobs, workflow job isolation & cancel confirmation)."""
    with signed_in_browser() as (rt, driver, url):
        src = rt.root / "studio_sample.png"
        src.write_bytes(png(size=(640, 480), color="teal"))
        rt.store.save(src, "image", {"prompt": "first preview", "width": 640, "height": 480})
        src.write_bytes(png(size=(640, 480), color="coral"))
        rt.store.save(src, "image", {"prompt": "second preview", "width": 640, "height": 480})
        rt.studio.add_recent_model("qwen-2.1-q5")
        rt.studio.add_recent_model("org/studio-custom")

        wf_run = rt.workflows.create_run({
            "topic": "后台工作流",
            "workflow": {"name": "后台视频流水线", "steps": [{"id": "clips", "name": "视频片段", "type": "video_gen"}]},
        })

        driver.set_window_size(1440, 900)
        driver.get(url)
        wait = WebDriverWait(driver, 10)

        def css(selector):
            return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))

        # #125: composer #model-suggest datalist has unique values and retains builtin label
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#model-suggest option")))
        dl = driver.execute_script(
            "return [...document.querySelectorAll('#model-suggest option')].map(o => ({v: o.value, t: o.textContent.trim()}));"
        )
        vals = [x["v"] for x in dl]
        assert len(vals) == len(set(vals)), dl
        assert "qwen-2.1-q5" in vals and "org/studio-custom" in vals
        assert next(x["t"] for x in dl if x["v"] == "qwen-2.1-q5")

        # #140: topbar 实时日志 button & L shortcut toggle non-modal logs panel without covering/inerting topbar
        logs_btn = css('button[aria-label="实时日志"]')
        logs_btn.click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))
        assert logs_btn.get_attribute("aria-pressed") == "true"
        assert "on" in (logs_btn.get_attribute("class") or "").split()
        assert driver.execute_script("""
            const btn = arguments[0], bar = document.querySelector('.topbar');
            const r = btn.getBoundingClientRect();
            const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
            return !bar.inert && btn.contains(hit);
        """, logs_btn)
        logs_btn.click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))
        assert logs_btn.get_attribute("aria-pressed") == "false"

        body = driver.find_element(By.TAG_NAME, "body")
        body.send_keys("l")
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))
        body.send_keys("l")
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))
        body.send_keys("l")
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))
        body.send_keys(Keys.ESCAPE)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".logs-panel")))

        # #145: opening .lib-dock shifts .agent-launch[data-composer] left of dock at 1440px AND keeps it clickable at 1024px
        css(".lib-toggle").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))
        for vw in (1440, 1024):
            driver.set_window_size(vw, 850)
            wait.until(lambda d: d.execute_script("""
                const dock = document.querySelector('.lib-dock');
                const launch = document.querySelector('.agent-launch[data-composer]');
                if (!dock || !launch) return false;
                const dr = dock.getBoundingClientRect(), lr = launch.getBoundingClientRect();
                const hit = document.elementFromPoint(lr.left + lr.width / 2, lr.top + lr.height / 2);
                return lr.right <= dr.left + 1 && launch.contains(hit);
            """))
        driver.set_window_size(1440, 900)
        css(".lib-toggle").click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".lib-dock")))

        # #137 + #146: switching filmstrip items reuses .viewer DOM without blank unmount; lightbox scrim is dark & elevated
        css('.reel-frames button[title="first preview"]').click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.viewer img.media-full[alt="first preview"]')))
        driver.execute_script("window.__viewerEl = document.querySelector('.viewer');")
        css('.reel-frames button[title="second preview"]').click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.viewer img.media-full[alt="second preview"]')))
        assert driver.execute_script("return document.querySelector('.viewer') === window.__viewerEl;")

        driver.execute_script("document.querySelector('.viewer .vnav.expand').click();")
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".scrim.lightbox-scrim .lightbox")))
        scrim_metrics = driver.execute_script("""
            const scrim = document.querySelector('.scrim.lightbox-scrim');
            const bar = document.querySelector('.lb-bar');
            const bg = getComputedStyle(scrim).backgroundColor;
            const m = bg.match(/rgba?\\([^,]+,[^,]+,[^,]+(?:,\\s*([0-9.]+))?\\)/);
            const alpha = m ? (m[1] === undefined ? 1 : Number(m[1])) : 0;
            return { bg, alpha, shadow: getComputedStyle(bar).boxShadow };
        """)
        assert scrim_metrics["alpha"] >= 0.85, scrim_metrics
        assert scrim_metrics["shadow"] != "none", scrim_metrics
        driver.switch_to.active_element.send_keys(Keys.ESCAPE)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".lightbox")))

        # #150: background workflow job sits BELOW ActionBar, labeled & isolated with 前往工作流 (no inline 取消)
        now_ts = int(time.time())
        wf_job = {
            "id": "j_bg_wf", "status": "running", "mode": "video", "engine": "diffusers", "comfy": None,
            "model": "MiniMax-H3", "workflow": "fl2va", "gpu": "G4", "held_only": True, "runtime_endpoint": "ep-g4",
            "width": 1280, "height": 768, "steps": 30, "seed": 42, "prompt": "background workflow clip 2/6",
            "created_at": now_ts, "started_at": now_ts, "finished_at": None,
            "stage": "generating", "progress": {"label": "H3 去噪", "pct": 33, "detail": "10/30", "rate": "4.0s/step"},
            "round_id": None, "boot_s": None, "infer_s": None, "error": "", "retryable": False, "retried_as": None,
            "workflow_run_id": wf_run["id"], "workflow_step_id": "clips",
        }
        studio_job = {
            **wf_job, "id": "j_bg_studio", "prompt": "standalone studio video",
            "workflow_run_id": None, "workflow_step_id": None,
        }
        active_job = {"job": wf_job}

        def bg_snapshot():
            j = active_job["job"]
            return {
                "phase": "generating", "error": "", "error_id": None, "active_gpu": "G4",
                "idle_minutes": 10, "idle_deadline": None, "current": j, "running": [j],
                "queue": [], "history": [], "releasing_endpoints": [],
            }

        canceled_ids = []
        with patch.object(rt.studio, "snapshot", side_effect=bg_snapshot), \
             patch.object(rt.studio, "cancel_job", side_effect=lambda jid: canceled_ids.append(jid) or True):
            rt.publish_studio()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".stage-bg-jobs")))
            bg = driver.find_element(By.CSS_SELECTOR, ".stage-bg-jobs")
            assert "后台运行中的任务" in bg.text
            assert "工作流任务" in bg.text
            assert "background workflow clip 2/6" in bg.text
            assert not bg.find_elements(By.CSS_SELECTOR, ".btn.danger")
            assert driver.execute_script("""
                const ab = document.querySelector('.actionbar').getBoundingClientRect();
                const bg = document.querySelector('.stage-bg-jobs').getBoundingClientRect();
                return ab.bottom <= bg.top + 2;
            """)

            # Standalone studio job in background strip requires confirmation before canceling
            active_job["job"] = studio_job
            rt.publish_studio()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".stage-bg-jobs .btn.danger")))
            driver.find_element(By.CSS_SELECTOR, ".stage-bg-jobs .btn.danger").click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".confirm-body")))
            assert canceled_ids == []
            driver.find_element(By.CSS_SELECTOR, ".modal .mf button:first-child").click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".confirm-body")))
            assert canceled_ids == []
            driver.find_element(By.CSS_SELECTOR, ".stage-bg-jobs .btn.danger").click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".modal .solid-danger"))).click()
            wait.until(lambda _: canceled_ids == ["j_bg_studio"])

            # Clicking 前往工作流 on a workflow job jumps to the workflow workspace
            active_job["job"] = wf_job
            rt.publish_studio()
            go_wf = wait.until(EC.element_to_be_clickable((By.XPATH, "//section[contains(@class,'stage-bg-jobs')]//button[contains(., '前往工作流')]")))
            go_wf.click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".wf-main .run-head")))
            assert "后台视频流水线" in driver.find_element(By.CSS_SELECTOR, ".run-head").text
