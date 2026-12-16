"""Check the browser's media support and the distributable single-file demo."""
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from test_web_browser import SHORTCUT, chrome, mock_bundle_path, signed_in_browser


def test_workbench_shows_the_release_tag(monkeypatch):
    tag = "v1.2.3-rc.1"
    monkeypatch.setenv("QP_RELEASE_VERSION", tag)
    with signed_in_browser() as (_, driver, url):
        driver.get(url + "/")
        badge = WebDriverWait(driver, 10).until(
            EC.visibility_of_element_located((By.CSS_SELECTOR, "header .brand small")))
        WebDriverWait(driver, 10).until(lambda _: badge.text == tag)
        assert badge.get_attribute("title") == tag


def test_mp4_codec_and_single_file_demo():
    page = mock_bundle_path()
    with chrome() as driver:
        assert driver.execute_script(
            """return document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E, mp4a.40.2"')"""
        ), "The browser must support H.264/AAC MP4"
        driver.get(page.as_uri())
        wait = WebDriverWait(driver, 12)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".stage")))
        if not driver.find_elements(By.CSS_SELECTOR, ".lib-dock"):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".lib-toggle"))).click()
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".lib-grid .tile"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".viewer img, .viewer video")))


def test_video_planner_quality_preference_and_algorithm_link_in_each_studio():
    demo = mock_bundle_path()
    atlas = "https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2"
    with signed_in_browser() as (rt, driver, url):
        preset, _ = rt.studio.save_studio_preset({
            "name": "固定的视频方案", "mode": "video", "offload_mode": "component", "h3_precision": "int8_encoder",
        })
        wait = WebDriverWait(driver, 10)
        for page in (url, demo.as_uri()):
            driver.get(page)
            wait.until(EC.element_to_be_clickable((By.XPATH, "//header//button[normalize-space(.)='视频']"))).click()
            field = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".offload-field")))
            assert field.accessible_name == "AutoOffload V2.0"
            assert "默认 BF16" in field.text
            assert not driver.find_elements(By.XPATH, "//select[option[@value='component'] or option[@value='int8_encoder']]")
            powered = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".autooffload-powered")))
            assert powered.accessible_name == "AutoOffload V2.0"
            link = powered.find_element(By.CSS_SELECTOR, "a.autooffload-badge")
            assert "Powered by" in link.text and "AutoOffload" in link.text and "V2.0" in link.text
            assert link.get_attribute("href") == atlas
            assert link.find_element(By.CSS_SELECTOR, "img.autooffload-logo").get_property("naturalWidth") > 0
            switch = (By.CSS_SELECTOR, ".offload-field [role=switch]")
            control = field.find_element(By.CSS_SELECTOR, "[role=switch]")
            assert control.accessible_name == "允许量化"
            assert control.get_attribute("aria-checked") == "false"
            control.click()
            wait.until(lambda d: d.find_element(*switch).get_attribute("aria-checked") == "true")
            assert "按需 INT8" in driver.find_element(By.CSS_SELECTOR, ".offload-field").text
            if page != demo.as_uri():
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".preset-bar .btn"))).click()
                wait.until(EC.element_to_be_clickable((By.ID, "name-prompt"))).send_keys(
                    "按需降低精度", SHORTCUT, Keys.ENTER, Keys.NULL
                )
                wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".modal")))
                saved = wait.until(
                    lambda _: next((p for p in rt.studio.studio_presets() if p["name"] == "按需降低精度"), None)
                )
                assert (saved["offload_mode"], saved["h3_precision"]) == ("auto", "auto_int8")
                Select(driver.find_element(By.CSS_SELECTOR, ".preset-bar select")).select_by_value(preset["id"])
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".offload-field"), "仅编码器 INT8"))
                assert "组件级卸载" in driver.find_element(By.CSS_SELECTOR, ".offload-field").text
                driver.find_element(By.CSS_SELECTOR, ".offload-field button").click()
                assert wait.until(EC.visibility_of_element_located(switch)).get_attribute("aria-checked") == "false"
