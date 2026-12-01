import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.http_fixture import png
from tests.resource_fixture import resource_cloud
from tests.test_web_browser import chrome, signed_in_browser


def capture(driver, name):
    directory = os.environ.get("CI_ARTIFACTS")
    if directory:
        path = Path(directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assert driver.save_screenshot(str(path))


def open_monitor_tab(driver, selector):
    workbench = driver.current_window_handle
    handles = driver.window_handles
    wait = WebDriverWait(driver, 10)
    link = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
    assert "新标签页" in link.text and "新标签页" in link.accessible_name
    link.click()
    wait.until(EC.new_window_is_opened(handles))
    monitor, = set(driver.window_handles) - set(handles)
    driver.switch_to.window(monitor)
    assert driver.execute_script("return window.opener === null")
    return workbench


def test_monitor_from_settings_selects_exact_card_and_observes_release():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab) as cloud:
        cloud.kernels["east"] = [{"id": "generating-kernel", "execution_state": "busy"}]
        cloud.kernels["west"] = []
        rt.colab.status_report(force=True)
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="设置"]'))).click()
        with patch.object(rt.studio, "job_stage_on", side_effect=lambda ep: "generating" if ep == "east" else None):
            workbench = open_monitor_tab(driver, '.drawer a[href="#monitor=east"]')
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
        driver.close()
        driver.switch_to.window(workbench)
        assert driver.find_element(By.CSS_SELECTOR, ".drawer").is_displayed()


def test_composer_opens_selected_card_monitor_in_another_tab():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab):
        rt.colab.status_report(force=True)
        driver.get(url)
        workbench = open_monitor_tab(driver, '.gpu-list a[href="#monitor=west"]')
        wait = WebDriverWait(driver, 10)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-activity"), "内核运行中"))
        assert driver.current_url.endswith("#monitor=west")
        driver.close()
        driver.switch_to.window(workbench)
        assert driver.find_element(By.CSS_SELECTOR, ".composer").is_displayed()


@pytest.mark.parametrize("has_card", [True, False], ids=["held-card", "empty-list"])
def test_workflow_draft_and_local_file_survive_monitor_visit(tmp_path, has_card):
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab) as cloud:
        if not has_card:
            cloud.held.clear()
        rt.colab.status_report(force=True)
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space(.)='工作流']"))).click()
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space(.)='空白工作流']"))).click()
        topic = "雨后港湾的灯光"
        topic_box = (By.CSS_SELECTOR, ".run-head textarea")
        wait.until(EC.element_to_be_clickable(topic_box)).send_keys(topic)
        for kind in ("asset_input", "image_gen"):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f'[data-tool="{kind}"]'))).send_keys(Keys.ENTER)
        image = tmp_path / "harbour.png"
        image.write_bytes(png(size=(144, 96)))
        asset_node = '.graph-node[data-step-id="asset"]'
        driver.find_element(By.CSS_SELECTOR, asset_node + ' input[type="file"]').send_keys(str(image))
        preview = (By.CSS_SELECTOR, asset_node + ' img[alt="harbour.png"]')
        wait.until(lambda d: d.find_element(*preview).get_property("naturalWidth") == 144)
        assert rt.workflows.list_runs() == []
        original_url = driver.current_url

        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="设置"]'))).click()
        href = "#monitor=east" if has_card else "#monitor"
        workbench = open_monitor_tab(driver, f'.drawer a[href="{href}"]')
        if has_card:
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".monitor-panel")))
        else:
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".monitor-notice"), "当前没有持有的实例"))
        assert driver.current_url.endswith(href)
        driver.close()
        driver.switch_to.window(workbench)
        assert driver.current_url == original_url
        driver.find_element(By.CSS_SELECTOR, '.drawer button[aria-label="关闭"]').click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".drawer")))
        assert driver.find_element(*topic_box).get_property("value") == topic
        assert [n.get_attribute("data-step-id") for n in driver.find_elements(By.CSS_SELECTOR, ".graph-node")] == ["asset", "image"]
        assert driver.find_element(*preview).get_property("naturalWidth") == 144
        assert rt.workflows.list_runs() == []
        if has_card:
            capture(driver, "monitor-returned-draft.png")

        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space(.)='保存草稿']"))).click()
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title .tag"), "草稿"))
        summary, = rt.workflows.list_runs()
        saved = rt.workflows.get_run(summary["id"])
        assert saved["topic"] == topic
        asset, generation = saved["workflow"]["steps"]
        assert (asset["type"], generation["type"]) == ("asset_input", "image_gen")
        filename, = asset["config"]["asset_files"]
        saved_image = rt.workflows.asset_path(summary["id"], filename)
        assert saved_image is not None and saved_image.read_bytes() == image.read_bytes()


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
