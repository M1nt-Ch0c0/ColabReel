"""Generation controls rendered against real FastAPI and bounded HF metadata fixtures."""
import threading
from types import SimpleNamespace
from unittest.mock import patch

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from test_lora_compat import FILE, QWEN_BASE, ROW, hub
from test_web_browser import SHORTCUT, signed_in_browser


def test_workflow_card_reuses_recent_lora_and_checks_the_selected_engine(hub):
    hub.repo(base=QWEN_BASE)
    with signed_in_browser() as (rt, driver, url):
        rt.studio.save_recent_lora(ROW)
        run = rt.workflows.create_run({"workflow": {"name": "挂载检查", "steps": [
            {"id": "image", "type": "image_gen", "config": {"scenes_from": "", "ref_sources": []}},
        ]}})
        driver.get(f"{url}/?workflow={run['id']}&node=image")
        wait = WebDriverWait(driver, 10)
        card = '.graph-node[data-step-id="image"] '

        def control(selector):
            return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, card + selector)))

        assert control(".offload-field").accessible_name == "Auto Offload V2"
        control(".lora-field summary").click()
        Select(control('select[aria-label="重用最近 LoRA"]')).select_by_index(1)
        result = (By.CSS_SELECTOR, card + ".lora-result")
        wait.until(EC.text_to_be_present_in_element(result, "基础模型匹配"))
        model = control("input[list]")
        model.clear()
        model.send_keys("flux2-dev")
        wait.until(EC.text_to_be_present_in_element(result, "不匹配"))
        wait.until(lambda _: rt.workflows.get_run(run["id"])["workflow"]["steps"][0]["config"]["model"] == "flux2-dev")
        saved = rt.workflows.get_run(run["id"])["workflow"]["steps"][0]["config"]["loras"]
        assert [(r["repo_id"], r["weight_name"], r["scale"]) for r in saved] == [(ROW["repo_id"], FILE, ROW["scale"])]
        control('[aria-label="生图引擎"] button:last-child').click()
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, card + ".offload-field")))


def test_lora_reuse_and_out_of_order_model_checks(hub):
    hub.repo(base=QWEN_BASE)
    with signed_in_browser() as (rt, driver, url):
        wait = WebDriverWait(driver, 10)
        def css(selector):
            return wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
        def text(selector, part):
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, selector), part))
        def button(label):
            return driver.find_element(By.XPATH, f"//button[normalize-space(.)='{label}']")

        entered, release = threading.Event(), threading.Event()
        original = rt.studio.check_loras
        def delay_first(request):
            if request.get("model") == "qwen-2.1-bf16" and not entered.is_set() and request.get("loras"):
                entered.set()
                assert release.wait(12)
            return original(request)
        co = {**rt.colab.status_report(), "authed": True, "sessions": [
            {"name": "fixture", "gpu": "A100", "shape": "test", "endpoint": "local"}]}
        with patch.object(rt.studio, "check_loras", delay_first), patch.object(rt.colab, "status_report", return_value=co), \
             patch.object(rt.colab, "has_credentials", return_value=True), \
             patch.object(rt.studio, "_runner", SimpleNamespace(is_alive=lambda: True)), \
             patch.object(rt.studio, "enqueue", wraps=rt.studio.enqueue) as submitted:
            driver.get(url)
            planner = css(".offload-field")
            assert planner.accessible_name == "Auto Offload V2" and not planner.find_elements(By.TAG_NAME, "button")
            css('textarea[rows="4"]').send_keys("studio race")
            css(".lora-field summary").click()
            repo = css('input[aria-label="LoRA 1 仓库"]')
            repo.send_keys(ROW["repo_id"])
            assert entered.wait(8)
            try:
                # Enter also goes through the store, even if the pending UI button is disabled.
                repo.send_keys(SHORTCUT, Keys.ENTER, Keys.NULL)
                model = css('input[list="model-suggest"]')
                model.clear()
                model.send_keys("flux2-dev")
                text(".lora-result", "不匹配")
            finally:
                release.set()
            wait.until(lambda d: any("生成参数已更改" in t.text for t in d.find_elements(By.CSS_SELECTOR, ".toasts")))
            assert not css("button.go").is_enabled() and submitted.call_count == 0
            assert "不匹配" in css(".lora-result").text
            repo.send_keys(SHORTCUT, Keys.ENTER, Keys.NULL)
            text(".toasts", "LoRA 不匹配")
            assert submitted.call_count == 0
            button("扫描").click()
            Select(css('select[aria-label="LoRA 1 扫描结果"]')).select_by_value(FILE)
            button("存到最近").click()
            wait.until(lambda _: rt.studio.recent_loras())
            driver.refresh()
            css(".lora-field summary").click()
            css('button[aria-label="移除 LoRA 1"]').click()
            Select(css('select[aria-label="重用最近 LoRA"]')).select_by_index(1)
            assert css('input[aria-label="LoRA 1 权重文件"]').get_property("value") == FILE
            model = css('input[list="model-suggest"]')
            model.clear()
            model.send_keys("demo/undocumented")
            text(".lora-result", "无法判定")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button.go"))).click()
            wait.until(lambda _: len(rt.studio._queue) == 1)
            assert submitted.call_count == 1
            button("ComfyUI").click()
            assert not driver.find_elements(By.CSS_SELECTOR, ".offload-field")
            text(".lora-result", "无法判定")
            button("Omni BF16 · 35步精细").click()
            Select(css('select[aria-label="重用最近 LoRA"]')).select_by_index(1)
            text(".lora-result", "基础模型匹配")
            button("视频").click()
            assert css(".offload-field [role=switch]").accessible_name == "允许按需降低精度"
            text(".lora-result", "不匹配")
            assert not css("button.go").is_enabled()


def test_legacy_image_planner_and_lora_history(hub):
    hub.repo(base=QWEN_BASE)
    with signed_in_browser() as (rt, driver, url):
        rt.studio.save_recent_lora(ROW)
        driver.get(url + "/legacy")
        wait = WebDriverWait(driver, 10)
        def css(selector):
            return wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
        assert not css("#offloadWrap .offload-field").find_elements(By.TAG_NAME, "button")
        css("#loraBlock summary").click()
        Select(css("#recentLoraSel")).select_by_index(1)
        wait.until(EC.text_to_be_present_in_element((By.ID, "loraResult"), "基础模型匹配"))
        assert css(".lsc").get_property("value") == "0.65"
        css("#wsVideo").click()
        wait.until(EC.text_to_be_present_in_element((By.ID, "loraResult"), "不匹配"))
        assert css("#offloadWrap [role=switch]").accessible_name == "允许按需降低精度"
        assert not css("#goBtn").is_enabled()
        css("#wsImage").click()
        css("#engComfy").click()
        assert not driver.find_elements(By.CSS_SELECTOR, "#offloadWrap .offload-field")
