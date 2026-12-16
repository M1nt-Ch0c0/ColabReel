"""Real browser regressions for the DSH question form and archived-session recovery."""
import os
from pathlib import Path
import unittest

from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.harness_fixture import stateful_model
from test_web_browser import signed_in_browser


class QuestionBrowserTests(unittest.TestCase):
    def test_answer_retry_skip_stop_and_archived_recovery(self):
        with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url) as (_, host):
            driver.get(url)
            wait = WebDriverWait(driver, 10)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()

            def send(message):
                submit = (By.CSS_SELECTOR, '.agent-send[type="submit"]')
                wait.until(EC.presence_of_element_located(submit))
                box = driver.find_element(By.CSS_SELECTOR, ".agent-compose textarea")
                box.send_keys(message)
                wait.until(EC.element_to_be_clickable(submit)).click()

            def active_form():
                return driver.find_elements(By.CSS_SELECTOR, ".agent-question")[-1]

            send("ASK_QUESTION")
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-question")))
            form = active_form()
            self.assertEqual(len(form.find_elements(By.CSS_SELECTOR, "input:checked")), 0)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "等待你回答"))
            form.find_elements(By.CSS_SELECTOR, 'input[type="radio"]')[0].click()
            for checkbox in form.find_elements(By.CSS_SELECTOR, 'input[type="checkbox"]'):
                checkbox.click()
            form.find_elements(By.CSS_SELECTOR, "textarea")[-1].send_keys("保持暖色光线")

            for width in (1440, 375):
                driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
                    "width": width, "height": 950, "deviceScaleFactor": 1, "mobile": width < 500})
                self.assertTrue(driver.execute_script("""
                  const f = document.querySelector('.agent-question');
                  return f.scrollWidth <= f.clientWidth + 1 && document.documentElement.scrollWidth <= innerWidth + 1
                """))
                directory = os.environ.get("CI_ARTIFACTS")
                if directory:
                    Path(directory).mkdir(parents=True, exist_ok=True)
                    driver.save_screenshot(str(Path(directory) / f"dsh-question-{width}.png"))
            driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})

            host.fail_answer_once = True
            form.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(lambda _: form.find_elements(By.CSS_SELECTOR, '[role="alert"]'))
            self.assertEqual(form.find_elements(By.CSS_SELECTOR, "textarea")[-1].get_attribute("value"), "保持暖色光线")
            form.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "已收到回答，继续制作。"))
            self.assertEqual(host.answers[0]["answers"], [
                {"id": "style", "selected": ["写实"]},
                {"id": "elements", "selected": ["雨", "夜景"]},
                {"id": "note", "selected": [], "custom": "保持暖色光线"},
            ])
            self.assertIn("已回答", active_form().text)

            send("ASK_QUESTION skip")
            wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, ".agent-question")) == 2)
            active_form().find_element(By.XPATH, './/button[normalize-space(.)="跳过问题"]').click()
            wait.until(lambda _: len(host.answers) == 2)
            wait.until(lambda _: "已回答" in active_form().text)
            self.assertTrue(all(not a["selected"] and not a.get("custom") for a in host.answers[1]["answers"]))

            send("ASK_QUESTION stop")
            wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, ".agent-question")) == 3)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.agent-send[type="button"]'))).click()
            wait.until(lambda _: "问题已结束" in active_form().text)
            wait.until(lambda _: not driver.find_elements(By.CSS_SELECTOR, ".agent-working"))

            send("SESSION_ARCHIVED")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "归档"))
            log_text = driver.find_element(By.CSS_SELECTOR, ".agent-log").text
            self.assertNotIn("模型这次没有回应", log_text)
            self.assertNotIn("DSH", log_text)
            driver.find_element(By.XPATH, '//div[contains(@class,"agent-error")]//button[normalize-space(.)="新建对话"]').click()
            wait.until(lambda _: not driver.find_elements(By.CSS_SELECTOR, ".agent-exchange"))
            send("New session works")
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-answer")))
