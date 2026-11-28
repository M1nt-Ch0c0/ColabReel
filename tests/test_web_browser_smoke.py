"""Check the browser's media support and the distributable single-file demo."""
from pathlib import Path

from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from test_web_browser import chrome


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
