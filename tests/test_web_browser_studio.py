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
