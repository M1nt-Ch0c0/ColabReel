import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.resource_fixture import resource_cloud
from tests.test_web_browser import chrome, signed_in_browser


def capture(driver, name):
    directory = os.environ.get("CI_ARTIFACTS")
    if directory:
        path = Path(directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assert driver.save_screenshot(str(path))


def test_monitor_from_settings_selects_exact_card_and_observes_release():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab) as cloud:
        cloud.kernels["east"] = [{"id": "generating-kernel", "execution_state": "busy"}]
        cloud.kernels["west"] = []
        rt.colab.status_report(force=True)
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="设置"]'))).click()
        with patch.object(rt.studio, "job_stage_on", side_effect=lambda ep: "generating" if ep == "east" else None):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.drawer a[href="#monitor=east"]'))).click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-activity"), "正在生成"))
            panel = driver.find_element(By.CSS_SELECTOR, ".monitor-panel")
            assert "100%" in panel.text and "57.01 GiB / 95.59 GiB" in panel.text
            assert panel.find_element(By.TAG_NAME, "time").get_attribute("datetime")
            capture(driver, "card-monitor-desktop.png")
            driver.set_window_size(390, 844)
            assert driver.execute_script("return document.querySelector('.card-monitor').scrollWidth <= innerWidth")
            capture(driver, "card-monitor-mobile.png")
            Select(driver.find_element(By.CSS_SELECTOR, ".monitor-select select")).select_by_value("west")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-activity"), "尚未启动内核"))
            text = driver.find_element(By.CSS_SELECTOR, ".monitor-panel").text
            assert "0%" in text and "0 GiB / 暂无数据" in text and "1 GiB / 16 GiB" in text
        cloud.kernels["west"] = [{"id": "k", "execution_state": "idle"}]
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-activity"), "内核空闲"))
        cloud.held.remove("west")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-notice"), "已释放"))
        assert driver.current_url.endswith("#monitor=west")
        assert not driver.find_elements(By.CSS_SELECTOR, ".resource-metric")
        assert "east" in driver.find_element(By.CSS_SELECTOR, ".monitor-select").text
        assert all(method == "GET" for method, _ in cloud.calls)


def test_monitor_deep_link_requires_login_and_stops_polling_when_closed():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab):
        previous = driver.current_window_handle
        driver.delete_all_cookies()
        driver.switch_to.new_window("tab")
        driver.get(url + "/#monitor=west")
        wait = WebDriverWait(driver, 10)
        login = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.login input[type="password"]')))
        login.send_keys("fixture", Keys.ENTER)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-activity"), "内核运行中"))
        assert driver.current_url.endswith("#monitor=west")
        called = Event()
        original = rt.colab.resource_report

        def observe(endpoint):
            called.set()
            return original(endpoint)

        with patch.object(rt.colab, "resource_report", side_effect=observe):
            # Headless Shell does not emit native visibility events on tab switch.
            driver.execute_script("""Object.defineProperty(document, 'hidden', {value:true, configurable:true});
                                     document.dispatchEvent(new Event('visibilitychange'));""")
            assert not called.wait(5.5)
            driver.execute_script("delete document.hidden; document.dispatchEvent(new Event('visibilitychange'));")
            assert called.wait(3)
            driver.close()
            driver.switch_to.window(previous)
            called.clear()
            assert not called.wait(5.5)


def test_single_file_monitor_identifies_its_simulated_readings():
    demo = Path(__file__).resolve().parents[1] / "web/dist-mock/index.html"
    with chrome() as driver:
        driver.get(demo.as_uri() + "#monitor")
        WebDriverWait(driver, 10).until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".monitor-panel")))
        assert "模拟数据" in driver.find_element(By.CSS_SELECTOR, ".monitor-header").text
        assert "0%" in driver.find_element(By.CSS_SELECTOR, ".resource-metric").text
