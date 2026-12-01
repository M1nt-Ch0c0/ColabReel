"""Check the browser's media support and the distributable single-file demo."""
from pathlib import Path

from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from test_web_browser import chrome, signed_in_browser
from draw_studio.generation.catalog import VIDEO_OFFLOAD_MODES


def test_mp4_codec_and_single_file_demo():
    page = Path(__file__).resolve().parents[1] / "web/dist-mock/index.html"
    assert page.is_file(), "Build the mock frontend with npm run build:mock"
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


def test_video_offload_catalog_and_algorithm_link_in_each_studio():
    demo = Path(__file__).resolve().parents[1] / "web/dist-mock/index.html"
    atlas = "https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2"
    expected = [(m["id"], f'{m["label"]} · {m["hint"]}') for m in VIDEO_OFFLOAD_MODES]
    with signed_in_browser() as (_, driver, url):
        wait = WebDriverWait(driver, 10)
        for page in (url, demo.as_uri(), url + "/legacy"):
            driver.get(page)
            if page.endswith("/legacy"):
                wait.until(EC.presence_of_element_located((By.ID, "offloadMode")))
                driver.find_element(By.ID, "wsVideo").click()
            else:
                wait.until(EC.element_to_be_clickable((By.XPATH, "//header//button[normalize-space(.)='视频']"))).click()
            field = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".offload-field")))
            control = field.find_element(By.TAG_NAME, "select")
            assert "Auto Offload V2" in control.accessible_name
            link = field.find_element(By.TAG_NAME, "a")
            assert link.accessible_name.strip() == "算法图解"
            assert link.get_attribute("href") == atlas
            select = Select(control)
            assert [(o.get_property("value"), o.text) for o in select.options] == expected
            assert select.first_selected_option.get_property("value") == "auto"
            select.select_by_value("group")
            assert select.first_selected_option.get_property("value") == "group"
