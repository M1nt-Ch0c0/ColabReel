"""Studio navigation and keyboard scope, with local media and no Colab connection."""
from pathlib import Path
from unittest.mock import patch

from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.http_fixture import png
from tests.test_web_browser import SHORTCUT, chrome, signed_in_browser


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
    with chrome() as driver:
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": 320, "height": 710, "deviceScaleFactor": 1, "mobile": True})
        driver.get((Path(__file__).resolve().parents[1] / "web/dist-mock/index.html").as_uri())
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
    with chrome() as driver:
        driver.set_window_size(1366, 850)
        driver.get((Path(__file__).resolve().parents[1] / "web/dist-mock/index.html").as_uri())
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
