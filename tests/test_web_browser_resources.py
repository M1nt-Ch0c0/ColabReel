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
from tests.test_web_browser import signed_in_browser

MONITOR = (By.CSS_SELECTOR, ".topbar-resources")
GPU = (By.CSS_SELECTOR, ".resource-gpu dd")
ACTIVITY = (By.CSS_SELECTOR, ".resource-activity")
SELECT = (By.CSS_SELECTOR, 'select[aria-label="监控实例"]')


def capture(driver, name):
    directory = os.environ.get("CI_ARTIFACTS")
    if directory:
        path = Path(directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assert driver.save_screenshot(str(path))


def test_topbar_monitor_updates_live_and_switches_cards_without_a_new_tab():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab) as cloud:
        cloud.kernels["east"] = [{"id": "generating-kernel", "execution_state": "busy"}]
        cloud.kernels["west"] = []
        rt.colab.status_report(force=True)
        driver.set_window_size(1560, 950)
        driver.get(url)
        wait = WebDriverWait(driver, 15)
        from draw_studio.generation.queue_state import job_public

        orig_snapshot = rt.studio.snapshot
        east_job = job_public({
            "id": "j-monitor-east", "status": "running", "stage": "generating",
            "runtime_endpoint": "east", "runtime_gpu": "G4",
            "payload": {"prompt": "monitor fixture", "gpu": "G4", "held_only": True},
        })

        def snapshot_with_east():
            snap = orig_snapshot()
            snap["current"] = east_job
            snap["running"] = [east_job]
            return snap

        with patch.object(rt.studio, "snapshot", side_effect=snapshot_with_east):
            rt.publish_studio()
            wait.until(EC.text_to_be_present_in_element(ACTIVITY, "正在生成"))
            panel = driver.find_element(*MONITOR)
            assert "100%" in panel.text and "57 / 95.6 GiB" in panel.text
            cloud.resources["east"]["gpus"][0]["gpuUtilization"] = .42
            wait.until(EC.text_to_be_present_in_element(GPU, "42%"))
            assert driver.find_element(By.CSS_SELECTOR, ".resource-gpu path").get_attribute("d").count("L") >= 1
            capture(driver, "card-monitor-desktop.png")
            driver.set_window_size(390, 844)
            assert driver.execute_script("""const bar = document.querySelector('.topbar');
                return bar.scrollWidth <= bar.clientWidth + 1;""")
            capture(driver, "card-monitor-mobile.png")

            handles = driver.window_handles
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="设置"]'))).click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.drawer button[aria-label="在顶栏监控 west"]'))).click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".drawer")))
            wait.until(EC.text_to_be_present_in_element(ACTIVITY, "尚未启动内核"))
            assert driver.window_handles == handles and driver.current_url == url + "/"
            assert Select(driver.find_element(*SELECT)).first_selected_option.get_attribute("value") == "west"
            text = driver.find_element(*MONITOR).text
            assert "0%" in text and "0 GiB" in text and "1 / 16 GiB" in text
            west_path = driver.find_element(By.CSS_SELECTOR, ".resource-gpu path").get_attribute("d")
            assert west_path.startswith("M") and "L" not in west_path
            cloud.held.remove("west")
            rt.colab.status_report(force=True)
            wait.until(EC.text_to_be_present_in_element(ACTIVITY, "正在生成"))
            assert not driver.find_elements(*SELECT)
            assert all(method == "GET" for method, _ in cloud.calls)


@pytest.mark.parametrize("has_card", [True, False], ids=["held-card", "empty-list"])
def test_workflow_draft_and_local_file_survive_monitor_selection(tmp_path, has_card):
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab) as cloud:
        if not has_card:
            cloud.held.clear()
        rt.colab.status_report(force=True)
        driver.get(url)
        wait = WebDriverWait(driver, 12)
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
        handles, original_url = driver.window_handles, driver.current_url

        # A real unmount must not orphan the selected File or start a run.
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[@role='tab' and normalize-space(.)='生图']"))).click()
        wait.until(EC.invisibility_of_element_located(preview))
        wait.until(EC.element_to_be_clickable((By.XPATH, "//button[@role='tab' and normalize-space(.)='工作流']"))).click()
        wait.until(lambda d: d.find_element(*preview).get_property("naturalWidth") == 144)
        assert not rt.workflows.list_runs()

        if has_card:
            Select(wait.until(EC.element_to_be_clickable(SELECT))).select_by_value("west")
            wait.until(EC.text_to_be_present_in_element(ACTIVITY, "内核运行中"))
        else:
            assert not driver.find_elements(*MONITOR)
        assert driver.current_url == original_url and driver.window_handles == handles
        assert driver.find_element(*topic_box).get_property("value") == topic
        assert [n.get_attribute("data-step-id") for n in driver.find_elements(By.CSS_SELECTOR, ".graph-node")] == ["asset", "image"]
        assert driver.find_element(*preview).get_property("naturalWidth") == 144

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


def test_monitor_deep_link_opens_workbench_and_pauses_polling_when_hidden():
    with signed_in_browser() as (rt, driver, url), resource_cloud(rt.colab):
        driver.delete_all_cookies()
        driver.get(url + "/#monitor=west")
        wait = WebDriverWait(driver, 12)
        login = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.login input[type="password"]')))
        login.send_keys("fixture", Keys.ENTER)
        wait.until(EC.text_to_be_present_in_element(ACTIVITY, "内核运行中"))
        assert Select(driver.find_element(*SELECT)).first_selected_option.get_attribute("value") == "west"
        assert driver.find_element(By.CSS_SELECTOR, ".composer").is_displayed()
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
