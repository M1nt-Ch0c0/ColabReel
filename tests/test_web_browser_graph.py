"""Real pointer, keyboard and touch editing against the production workflow API."""
import json
import threading
import time
from unittest.mock import patch

from selenium.webdriver.common.actions.action_builder import ActionBuilder
from selenium.webdriver.common.actions.pointer_input import PointerInput
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from test_web_browser import SHORTCUT, signed_in_browser
from tests.harness_fixture import stateful_model


def box(driver, element):
    return driver.execute_script("const r=arguments[0].getBoundingClientRect(); return [r.x,r.y,r.width,r.height]", element)


def center(driver, element):
    x, y, w, h = box(driver, element)
    return int(x + w / 2), int(y + h / 2)


def drag(driver, start, end, kind="mouse"):
    actions = ActionBuilder(driver, mouse=PointerInput(kind, "canvas-pointer"), duration=140)
    pointer = actions.pointer_action
    pointer.move_to_location(*start)
    pointer.pointer_down()
    pointer.move_to_location(*end)
    pointer.pointer_up()
    actions.perform()


def test_canvas_drag_ports_save_and_reload():
    with signed_in_browser() as (rt, driver, url):
        driver.get(url)
        wait = WebDriverWait(driver, 10)
        css = lambda selector: driver.find_element(By.CSS_SELECTOR, selector)
        button = lambda label: wait.until(EC.element_to_be_clickable((By.XPATH, f"//button[normalize-space(.)='{label}']")))
        button("工作流").click()
        button("空白工作流").click()
        view = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".graph-viewport")))
        driver.execute_script("arguments[0].scrollIntoView({block:'start'})", css(".graph-shell"))
        vx, vy, _, vh = box(driver, view)

        def tool(kind, x, y):
            drag(driver, center(driver, css(f'[data-tool="{kind}"]')), (int(vx + x), int(vy + y)))

        def node(node_id):
            return css(f'.graph-node[data-step-id="{node_id}"]')

        def port(node_id, field, extra=""):
            return css(f'[data-node="{node_id}"][data-port="{field}"]' + extra)

        def wires():
            return {(e.get_attribute("data-from"), e.get_attribute("data-to"), e.get_attribute("data-field"))
                    for e in driver.find_elements(By.CSS_SELECTOR, ".graph-wires [data-from]")}

        # Consumers can be created first. Fresh nodes have no implied template connections.
        tool("image_gen", 445, 60)
        tool("asset_input", 44, 60)
        tool("asset_input", 44, min(360, vh - 60))
        css('[data-tool="llm_script"]').send_keys(Keys.ENTER)
        wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, ".graph-node")) == 4)
        assert not wires()
        driver.execute_script("arguments[0].scrollTo(0,0)", view)
        drag(driver, center(driver, port("asset", "output").find_element(By.TAG_NAME, "i")),
             center(driver, port("image", "ref_sources").find_element(By.TAG_NAME, "i")))
        wait.until(lambda _: wires() == {("asset", "image", "ref_sources")})

        # Keyboard connection appends to an ordered multi-input and leaves the first port intact.
        port("asset_2", "output").send_keys(Keys.ENTER, Keys.ARROW_RIGHT)
        driver.switch_to.active_element.send_keys(Keys.ARROW_RIGHT)
        assert driver.switch_to.active_element == port("image", "ref_sources", ":not([data-source])")
        driver.switch_to.active_element.send_keys(Keys.ENTER)
        wait.until(lambda _: len(wires()) == 2)
        prompt = node("image").find_element(By.TAG_NAME, "textarea")
        prompt.send_keys(SHORTCUT, "a", Keys.NULL, "{{asset.role}} {{asset.role}} {{scene.keyframe_prompt}} {{vars.color}}")
        expected = {("asset", "image", "ref_sources"), ("asset_2", "image", "ref_sources"), ("asset", "image", "prompt_template")}
        wait.until(lambda _: wires() == expected)
        node("image").find_element(By.CSS_SELECTOR, '[aria-label="画幅"] button[title="768 × 1152"]').click()

        driver.execute_script("arguments[0].scrollTo(0,0)", view)
        head = node("asset").find_element(By.CLASS_NAME, "graph-handle")
        sx, sy = center(driver, head)
        drag(driver, (sx, sy), (sx + 56, sy + 34))
        head.send_keys(Keys.SHIFT, Keys.ARROW_RIGHT, Keys.NULL)
        at = driver.execute_script("return [arguments[0].offsetLeft, arguments[0].offsetTop]", node("asset"))
        button("保存草稿").click()
        wait.until(lambda _: rt.workflows.list_runs())
        run_id = rt.workflows.list_runs()[0]["id"]
        wait.until(lambda d: f"workflow={run_id}" in d.current_url)
        saved = rt.workflows.get_run(run_id)["workflow"]["steps"]
        assert [s["id"] for s in saved] == ["image", "asset", "asset_2", "llm"]
        assert saved[0]["config"]["ref_sources"] == ["asset", "asset_2"]
        assert [saved[0]["config"][k] for k in ("width", "height")] == [768, 1152]
        assert saved[1]["position"] == dict(zip(("x", "y"), at))
        assert "node=asset" in driver.current_url
        driver.refresh()
        wait.until(lambda _: wires() == expected)
        assert node("asset").get_attribute("data-selected") == "true"
        port("image", "ref_sources", '[data-source="asset"]').find_element(By.XPATH, "../button[@class='graph-unplug']").click()
        wait.until(lambda _: rt.workflows.get_run(run_id)["workflow"]["steps"][0]["config"]["ref_sources"] == ["asset_2"])
        assert ("asset", "image", "prompt_template") in wires()
        port("image", "prompt_template").find_element(By.XPATH, "../button[@class='graph-unplug']").click()
        wait.until(lambda _: wires() == {("asset_2", "image", "ref_sources")})
        assert "{{asset.role}}" not in node("image").find_element(By.TAG_NAME, "textarea").get_property("value")
        assert not any("Uncaught" in e["message"] for e in driver.get_log("browser"))


def test_touch_add_move_connect_and_delete_source():
    with signed_in_browser() as (rt, driver, url):
        run = rt.workflows.create_run({"workflow": {"name": "触屏画布", "steps": [
            {"id": "target", "type": "image_gen", "position": {"x": 348, "y": 22},
             "config": {"scenes_from": "", "ref_sources": []}},
        ]}})
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        driver.execute_cdp_cmd("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 1})
        driver.get(url + "/?workflow=" + run["id"])
        wait = WebDriverWait(driver, 10)
        css = lambda selector: driver.find_element(By.CSS_SELECTOR, selector)
        view = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".graph-viewport")))
        driver.execute_script("arguments[0].scrollIntoView({block:'start'})", css(".graph-shell"))
        for _ in range(2):
            css('button[aria-label="缩小"]').click()
        x, y, _, _ = box(driver, view)
        drag(driver, center(driver, css('[data-tool="asset_input"]')), (int(x + 38), int(y + 42)), "touch")
        asset = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, '[data-step-id="asset"]')))
        handle = asset.find_element(By.CLASS_NAME, "graph-handle")
        sx, sy = center(driver, handle)
        drag(driver, (sx, sy), (sx + 10, sy + 36), "touch")
        out = css('[data-node="asset"][data-port="output"]')
        inp = css('[data-node="target"][data-port="ref_sources"]')
        drag(driver, center(driver, out.find_element(By.TAG_NAME, "i")), center(driver, inp.find_element(By.TAG_NAME, "i")), "touch")
        edge = '.graph-wires [data-from="asset"][data-to="target"]'
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, edge)))
        saved = lambda: rt.workflows.get_run(run["id"])["workflow"]["steps"]
        wait.until(lambda _: len(saved()) == 2 and saved()[0]["config"]["ref_sources"] == ["asset"])
        assert saved()[1]["position"]["y"] > 100
        assert driver.execute_script("return document.documentElement.scrollWidth <= innerWidth")
        handle.click()
        css('button[aria-label="删除选中节点"]').click()
        wait.until(lambda _: len(saved()) == 1 and saved()[0]["config"]["ref_sources"] == [])
        assert not driver.find_elements(By.CSS_SELECTOR, edge)


def test_deactivating_ports_preserves_sources_across_browser_reload():
    with signed_in_browser() as (rt, driver, url):
        run = rt.workflows.create_run({"workflow": {"name": "条件端口", "steps": [
            {"id": "ref-a", "type": "asset_input"},
            {"id": "ref-b", "type": "asset_input"},
            {"id": "still", "type": "image_gen"},
            {"id": "clip", "type": "video_gen", "config": {"workflow": "t2va"}},
            {"id": "follow", "type": "video_gen", "config": {
                "workflow": "ref2va", "video_from": "clip", "keyframe_from": "still",
                "extra_ref_sources": ["ref-b", "ref-a"],
            }},
            {"id": "cut", "type": "video_stitch", "config": {"clips_from": "follow"}},
        ]}})
        driver.get(url + "/?workflow=" + run["id"])
        wait = WebDriverWait(driver, 12)

        def sources(node, field):
            return [wire.get_attribute("data-from") for wire in driver.find_elements(
                By.CSS_SELECTOR, f'.graph-wires [data-to="{node}"][data-field="{field}"]')]

        def config(node):
            steps = rt.workflows.get_run(run["id"])["workflow"]["steps"]
            return next(step["config"] for step in steps if step["id"] == node)

        def set_mode(label):
            choice = (By.XPATH, f"//li[.//*[@id='workflow-step-follow']]//*[@aria-label='视频工作流']/button[contains(.,'{label}')]")
            if driver.find_element(By.ID, "workflow-step-follow").get_attribute("aria-expanded") != "true":
                driver.find_element(By.ID, "workflow-step-follow").click()
            wait.until(EC.element_to_be_clickable(choice)).send_keys(Keys.ENTER)

        wait.until(lambda _: sources("follow", "video_from") == ["clip"])
        assert sources("follow", "extra_ref_sources") == ["ref-b", "ref-a"]
        set_mode("文生视频")
        wait.until(lambda _: config("follow")["workflow"] == "t2va")
        assert config("follow")["video_from"] == "clip"
        assert config("follow")["extra_ref_sources"] == ["ref-b", "ref-a"]
        assert sources("follow", "keyframe_from") == ["still"]
        assert not driver.find_elements(By.CSS_SELECTOR, '[data-node="follow"][data-port="video_from"]')

        cut = driver.find_element(By.ID, "workflow-step-cut")
        cut.click()
        clip_ids = (By.XPATH, "//li[.//*[@id='workflow-step-cut']]//label[span[normalize-space(.)='指定片段编号']]/input")
        wait.until(EC.element_to_be_clickable(clip_ids)).send_keys("007")
        wait.until(lambda _: config("cut")["clip_round_ids"] == ["007"])
        assert config("cut")["clips_from"] == "follow"
        assert not sources("cut", "clips_from")

        driver.refresh()
        wait.until(EC.element_to_be_clickable((By.ID, "workflow-step-follow")))
        assert not sources("follow", "video_from")
        set_mode("视频参考")
        wait.until(lambda _: config("follow")["workflow"] == "ref2va")
        assert sources("follow", "video_from") == ["clip"]
        assert sources("follow", "extra_ref_sources") == ["ref-b", "ref-a"]

        driver.find_element(By.ID, "workflow-step-cut").click()
        wait.until(EC.element_to_be_clickable(clip_ids)).send_keys(SHORTCUT, "a", Keys.NULL, Keys.BACKSPACE)
        wait.until(lambda _: config("cut")["clip_round_ids"] == [])
        assert sources("cut", "clips_from") == ["follow"]

        set_mode("文生视频")
        wait.until(lambda _: config("follow")["workflow"] == "t2va")
        driver.find_element(By.ID, "workflow-step-clip").click()
        wait.until(EC.element_to_be_clickable((By.XPATH, "//li[.//*[@id='workflow-step-clip']]//button[@aria-label='删除步骤']"))).send_keys(Keys.ENTER)
        wait.until(lambda _: config("follow")["video_from"] == "")
        set_mode("视频参考")
        wait.until(lambda _: config("follow")["workflow"] == "ref2va")
        assert not sources("follow", "video_from")
        assert sources("follow", "extra_ref_sources") == ["ref-b", "ref-a"]


def test_agent_editor_changes_graph_and_node_controls():
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        run = rt.workflows.create_run({"workflow": {"name": "助理改图", "steps": [
            {"id": "asset", "type": "asset_input"},
            {"id": "image", "type": "image_gen", "config": {"ref_sources": [], "scenes_from": ""}},
        ]}})
        driver.get(url + "/?workflow=" + run["id"] + "&node=image&assistant=open")
        wait = WebDriverWait(driver, 12)
        box_input = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        operations = {"operations": [{"op": "update_step", "step_id": "image", "config": {
            "ref_sources": ["asset"], "width": 768, "height": 1152, "prompt_template": "agent {{asset.role}}",
        }}]}
        box_input.send_keys("USE_CREATIVE_TOOL " + json.dumps(["studio_edit_workflow", operations]), Keys.ENTER)
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, '.graph-wires [data-from="asset"][data-to="image"]')) == 2)
        node = driver.find_element(By.CSS_SELECTOR, '[data-step-id="image"]')
        assert node.get_attribute("data-selected") == "true"
        assert node.find_element(By.TAG_NAME, "textarea").get_property("value") == "agent {{asset.role}}"
        assert node.find_element(By.CSS_SELECTOR, '[title="768 × 1152"]').get_attribute("aria-pressed") == "true"
        assert rt.workflows.get_run(run["id"])["workflow"]["steps"][1]["config"]["ref_sources"] == ["asset"]


def test_run_locks_graph_and_displays_step_status():
    with signed_in_browser() as (rt, driver, url):
        engine = rt.workflows
        run = engine.create_run({"workflow": {"name": "执行状态", "steps": [{"id": "refs", "type": "asset_input"}]}})
        driver.get(url + "/?workflow=" + run["id"])
        wait = WebDriverWait(driver, 10)
        done = threading.Event()
        execute = engine._exec_asset_input

        def delayed(*args, **kwargs):
            assert done.wait(12)
            return execute(*args, **kwargs)

        with patch.object(engine, "_exec_asset_input", side_effect=delayed):
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".run-head button.primary"))).click()
            try:
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".graph-state"), "执行中"))
                assert not driver.find_element(By.CSS_SELECTOR, '[data-tool="image_gen"]').is_enabled()
                assert not driver.find_element(By.CSS_SELECTOR, '[data-port="output"]').is_enabled()
                assert not driver.find_element(By.CSS_SELECTOR, '.graph-node input[type=file]').is_enabled()
            finally:
                done.set()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".graph-state"), "完成"))
            assert driver.find_element(By.CSS_SELECTOR, '[data-tool="image_gen"]').is_enabled()


def test_builtin_wires_route_around_unrelated_card():
    with signed_in_browser() as (rt, driver, url):
        run = rt.workflows.create_run({"workflow_id": "builtin:agent-long-video"})
        driver.get(url + "/?workflow=" + run["id"])
        wait = WebDriverWait(driver, 10)
        wire = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, '[data-from="character_assets"][data-to="keyframes"]')))
        obstacle = driver.find_element(By.CSS_SELECTOR, '[data-step-id="web_refs"]')
        assert not driver.find_elements(By.CSS_SELECTOR, '[data-from="character_assets"][data-to="web_refs"]')
        wait.until(lambda d: d.execute_script("""
            const [path, node] = arguments, length = path.getTotalLength()
            for (let i = 0; i < length; i += 3) {
              const p = path.getPointAtLength(i)
              if (p.x >= node.offsetLeft && p.x <= node.offsetLeft + node.offsetWidth &&
                  p.y >= node.offsetTop && p.y <= node.offsetTop + node.offsetHeight) return false
            }
            return true
        """, wire, obstacle))


def test_legacy_workflow_shows_held_endpoints_and_forward_sources():
    with signed_in_browser() as (rt, driver, url):
        run = rt.workflows.create_run({"workflow": {"name": "旧版选卡", "steps": [
            {"id": "image", "type": "image_gen", "config": {"runtime_endpoint": "retired", "ref_sources": [], "scenes_from": ""}},
            {"id": "character", "type": "asset_input"},
        ]}})
        report = rt.colab.status_report()
        report["sessions"] = [{"name": "external", "endpoint": "held-42", "gpu": "G4", "shape": "", "variant": "GPU"}]
        with patch.object(rt.colab, "status_report", return_value=report):
            driver.get(url + "/legacy")
            wait = WebDriverWait(driver, 10)
            wait.until(EC.element_to_be_clickable((By.ID, "wsWorkflow"))).click()
            select = Select(wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[data-wfc="image:runtime_endpoint"]'))))
            assert select.first_selected_option.get_property("value") == "retired"
            assert {o.get_property("value") for o in select.options} == {"", "retired", "held-42"}
            select.select_by_value("held-42")
            driver.find_element(By.CSS_SELECTOR, 'label:has([data-wfref="image:character"])').click()
            saved = lambda: rt.workflows.get_run(run["id"])["workflow"]["steps"][0]["config"]
            wait.until(lambda _: saved()["runtime_endpoint"] == "held-42" and saved()["ref_sources"] == ["character"])
            driver.find_element(By.CSS_SELECTOR, '[data-wfst-del="character"]').click()
            wait.until(lambda _: len(rt.workflows.get_run(run["id"])["workflow"]["steps"]) == 1 and saved()["ref_sources"] == [])


def test_legacy_mode_and_manual_clips_keep_inactive_sources():
    with signed_in_browser() as (rt, driver, url):
        run = rt.workflows.create_run({"workflow": {"name": "旧版端口", "steps": [
            {"id": "clip", "type": "video_gen", "config": {"workflow": "t2va"}},
            {"id": "follow", "type": "video_gen", "config": {"workflow": "ref2va", "video_from": "clip"}},
            {"id": "cut", "type": "video_stitch", "config": {"clips_from": "follow"}},
        ]}})
        driver.get(url + "/legacy")
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.ID, "wsWorkflow"))).click()

        def field(name):
            return (By.CSS_SELECTOR, f'[data-wfc="{name}"]')

        def config(node):
            return next(step["config"] for step in rt.workflows.get_run(run["id"])["workflow"]["steps"] if step["id"] == node)

        mode = field("follow:workflow")
        source = field("follow:video_from")
        clips = field("cut:clips_from")
        manual = field("cut:clip_round_ids:csv")
        Select(wait.until(EC.element_to_be_clickable(mode))).select_by_value("t2va")
        wait.until(EC.invisibility_of_element_located(source))
        wait.until(lambda _: config("follow")["workflow"] == "t2va")
        assert config("follow")["video_from"] == "clip"
        Select(wait.until(EC.element_to_be_clickable(mode))).select_by_value("ref2va")
        assert Select(wait.until(EC.element_to_be_clickable(source))).first_selected_option.get_property("value") == "clip"

        wait.until(EC.element_to_be_clickable(manual)).send_keys("007", Keys.TAB)
        wait.until(EC.invisibility_of_element_located(clips))
        wait.until(lambda _: config("cut")["clip_round_ids"] == ["007"])
        assert config("cut")["clips_from"] == "follow"
        wait.until(EC.element_to_be_clickable(manual)).send_keys(SHORTCUT, "a", Keys.NULL, Keys.BACKSPACE, Keys.TAB)
        assert Select(wait.until(EC.element_to_be_clickable(clips))).first_selected_option.get_property("value") == "follow"
        wait.until(lambda _: config("cut")["clip_round_ids"] == [])


def test_markdown_tables_size_ratio_fit_and_mobile_clearance():
    async def table_reply(payload, emit):
        text = (
            "已整理分镜表：\n\n"
            "| 镜头 | 景别 | 时长 |\n"
            "|---|---|---|\n"
            "| 1 | **远景** | 5s |\n"
            "| 2 | 特写 | 5s |\n\n"
            "```text\n| raw | pipe |\n|---|---|\n```\n"
        )
        await emit({"type": "text_delta", "text": text})
        return text

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=table_reply):
        # 1. SizePresets ratio highlight: 768x512 -> 3:2; 1536x1024 -> 3:2 高清 only
        run = rt.workflows.create_run({"workflow": {"name": "画幅与画布", "steps": [
            {"id": "img_ratio", "name": "比例图", "type": "image_gen", "config": {"width": 768, "height": 512}},
            {"id": "img_hd", "name": "高清图", "type": "image_gen", "config": {"width": 1536, "height": 1024}},
        ]}})
        driver.get(f"{url}/?workflow={run['id']}")
        wait = WebDriverWait(driver, 12)
        for step_id, expected_title, unpressed_title in [
            ("img_ratio", "1152 × 768", "1536 × 1024"),
            ("img_hd", "1536 × 1024", "1152 × 768"),
        ]:
            header = wait.until(EC.element_to_be_clickable((By.ID, f"workflow-step-{step_id}")))
            if header.get_attribute("aria-expanded") != "true":
                header.send_keys(Keys.ENTER)
            wait.until(lambda _: header.get_attribute("aria-expanded") == "true")
            step_li = driver.find_element(By.XPATH, f"//li[.//*[@id='workflow-step-{step_id}']]")
            wait.until(lambda _: step_li.find_element(By.CSS_SELECTOR, f'[aria-label="画幅"] button[title="{expected_title}"]').get_attribute("aria-pressed") == "true")
            assert step_li.find_element(By.CSS_SELECTOR, f'[aria-label="画幅"] button[title="{unpressed_title}"]').get_attribute("aria-pressed") == "false"

        # 2. NodeCanvas Fit button & 7-node auto-fit at 1440x1000
        driver.find_element(By.XPATH, "//aside[contains(@class,'wf-side')]//b[normalize-space(.)='长视频 Agent 流水线']").click()
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".graph-node")) == 7)
        wait.until(lambda d: int(d.find_element(By.CSS_SELECTOR, ".graph-scale").text.rstrip("%")) < 100)
        driver.find_element(By.CSS_SELECTOR, ".graph-scale").click()
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, ".graph-scale").text == "100%")
        driver.find_element(By.CSS_SELECTOR, 'button[aria-label="适应画布"]').click()
        wait.until(lambda d: int(d.find_element(By.CSS_SELECTOR, ".graph-scale").text.rstrip("%")) < 100)
        assert driver.execute_script("""
            const v = document.querySelector('.graph-viewport').getBoundingClientRect();
            return Array.from(document.querySelectorAll('.graph-node')).every(n => {
                const r = n.getBoundingClientRect();
                return r.left >= v.left - 2 && r.right <= v.right + 2 && r.top >= v.top - 2 && r.bottom <= v.bottom + 2;
            });
        """)

        # 3. ChatMarkdown table rendering + code block preservation
        driver.find_element(By.CSS_SELECTOR, ".agent-launch").click()
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("请列个分镜表", Keys.ENTER)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".agent-markdown table tbody tr")))
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))
        ths = driver.find_elements(By.CSS_SELECTOR, ".agent-markdown table thead th")
        assert [th.get_attribute("textContent") for th in ths] == ["镜头", "景别", "时长"]
        assert [th.text for th in ths] == ["镜头", "景别", "时长"], driver.find_element(By.CSS_SELECTOR, ".agent-markdown").get_attribute("outerHTML")
        assert driver.find_element(By.CSS_SELECTOR, ".agent-markdown table tbody td strong").text == "远景"
        assert "| raw | pipe |" in driver.find_element(By.CSS_SELECTOR, ".agent-markdown pre code").text

        # 4. Mobile bottom clearance & Topbar 待审核 pill at 390x844
        paused = rt.workflows.create_run({"topic": "移动端", "workflow": {"name": "移动端审核", "steps": [
            {"id": "s1", "name": "步骤一", "type": "llm_script", "pause_after": True},
            {"id": "s2", "name": "步骤二", "type": "image_gen", "config": {"scenes_from": "s1"}},
            {"id": "s3", "name": "步骤三", "type": "video_gen", "config": {"scenes_from": "s1", "keyframe_from": "s2"}},
        ]}})
        with patch.object(rt.workflows, "_run_step", return_value={"scenes": [{"title": "S1", "keyframe_prompt": "p1"}]}):
            rt.workflows.start_run(paused["id"])
            wait.until(lambda _: rt.workflows.get_run(paused["id"])["status"] == "paused")
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        driver.get(f"{url}/?workflow={paused['id']}")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".nav-badge.warn"), "待审核"))
        assert driver.execute_script("""
            const bar = document.querySelector('.topbar');
            const badge = document.querySelector('.nav-badge.warn').getBoundingClientRect();
            const bg = document.querySelector('.topbar .seg-bg').getBoundingClientRect();
            const wfMain = document.querySelector('.wf-main');
            wfMain.scrollTop = wfMain.scrollHeight;
            const actions = document.querySelector('.topbar-actions').getBoundingClientRect();
            const lastBlock = document.querySelector('.wf-main > .run > :last-child').getBoundingClientRect();
            return bar.scrollWidth <= bar.clientWidth + 1 && badge.bottom <= bg.top + 1 && lastBlock.bottom <= actions.top + 1;
        """)
        # Verify mobile assistant sheet opens scrolled to bottom without spurious 回到最新
        driver.find_element(By.CSS_SELECTOR, ".agent-launch").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="sheet"] .agent-log')))
        assert not driver.find_elements(By.CSS_SELECTOR, ".agent-jump")


def test_paused_auto_expand_live_progress_draft_auto_open_and_grab_status():
    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url):
        # 1. ISS-005 & ISS-008: paused run auto-expands review step & filters background exchanges
        run = rt.workflows.create_run({"topic": "自动展开", "workflow": {"name": "审核与进度", "steps": [
            {"id": "script", "name": "分镜脚本", "type": "llm_script", "pause_after": True},
            {"id": "clips", "name": "生成片段", "type": "video_gen", "config": {"scenes_from": "script"}},
        ]}})
        rid = run["id"]
        with patch.object(rt.workflows, "_run_step", return_value={"scenes": [{"title": "S1", "keyframe_prompt": "initial cue"}]}):
            rt.workflows.start_run(rid)
            WebDriverWait(driver, 10).until(lambda _: rt.workflows.get_run(rid)["status"] == "paused")

        # Seed a background exchange in the run's conversation to verify frontend filtering
        from draw_studio.workflows.copilot import _remember
        _remember(rt.root, rid, {
            "id": "bg_turn_1", "user": "内部步骤", "answer": '{"raw_json": true}',
            "tools": [], "state": "done", "background": True, "step_id": "script",
        })

        driver.get(f"{url}/?workflow={rid}")
        wait = WebDriverWait(driver, 12)
        script_hdr = wait.until(EC.presence_of_element_located((By.ID, "workflow-step-script")))
        assert script_hdr.get_attribute("aria-expanded") == "true"
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'textarea[aria-label="关键帧提示词"]')))
        # Collapse then click 检查步骤与产出 -> re-expands
        script_hdr.click()
        wait.until(lambda _: script_hdr.get_attribute("aria-expanded") == "false")
        driver.find_element(By.CSS_SELECTOR, ".wf-review button").click()
        wait.until(lambda _: script_hdr.get_attribute("aria-expanded") == "true")

        # Verify background exchange is filtered from interactive assistant chat
        driver.find_element(By.CSS_SELECTOR, ".agent-launch").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".agent-empty")))
        assert "raw_json" not in driver.find_element(By.CSS_SELECTOR, ".agent-log").text
        driver.find_element(By.CSS_SELECTOR, ".agent-head > button:last-child").click()

        # 2. ISS-007 & ISS-011: active grab state in Topbar + job progress scoped to matching (run_id, step_id)
        fake_report = {
            **rt.colab.status_report(),
            "grabbing": True, "grab_gpu": "A100", "grab_round": 1, "grab_rounds": 3, "grab_route": "direct",
        }
        other_job = {
            "id": "j_other_1", "status": "running", "mode": "video", "engine": "diffusers", "comfy": None,
            "model": "MiniMax-H3", "workflow": "fl2va", "gpu": "H100", "held_only": True, "runtime_endpoint": "ep-other",
            "width": 1280, "height": 768, "steps": 24, "seed": 2, "prompt": "other",
            "created_at": int(time.time()), "started_at": int(time.time()), "finished_at": None,
            "stage": "generating", "progress": {"label": "H3 去噪", "pct": 99, "detail": "23/24", "rate": "9.9s/it"},
            "round_id": None, "boot_s": None, "infer_s": None, "error": "", "retryable": False, "retried_as": None,
            "workflow_run_id": "wr_unrelated", "workflow_step_id": "clips",
        }
        matching_job = {
            "id": "j_live_1", "status": "running", "mode": "video", "engine": "diffusers", "comfy": None,
            "model": "MiniMax-H3", "workflow": "fl2va", "gpu": "A100", "held_only": True, "runtime_endpoint": "ep-a100",
            "width": 1280, "height": 768, "steps": 24, "seed": 1, "prompt": "clip",
            "created_at": int(time.time()), "started_at": int(time.time()), "finished_at": None,
            "stage": "generating", "progress": None,
            "round_id": None, "boot_s": None, "infer_s": None, "error": "", "retryable": False, "retried_as": None,
            "workflow_run_id": rid, "workflow_step_id": "clips",
        }
        entered, release = threading.Event(), threading.Event()
        orig_run_step = rt.workflows._run_step

        def slow_video(run_obj, step_obj, *args, **kwargs):
            if step_obj["id"] == "clips":
                rt.workflows._set_step_progress(rid, "clips", "正在生成视频片段 1/2")
                entered.set()
                assert release.wait(15)
                return {"items": [], "round_ids": []}
            return orig_run_step(run_obj, step_obj, *args, **kwargs)

        def snapshot_with_jobs():
            return {
                "phase": "generating", "error": "", "error_id": None, "active_gpu": "A100",
                "idle_minutes": 10, "idle_deadline": None, "current": other_job, "running": [other_job, matching_job],
                "queue": [], "history": [], "releasing_endpoints": [],
            }

        with patch.object(rt.colab, "status_report", return_value=fake_report), \
             patch.object(rt.studio, "snapshot", side_effect=snapshot_with_jobs), \
             patch.object(rt.workflows, "_run_step", side_effect=slow_video):
            try:
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".compute-state"), "正在抢卡 · A100 (1/3)"))
                driver.find_element(By.XPATH, "//div[contains(@class,'run-head')]//button[contains(.,'继续')]").click()
                assert entered.wait(8)
                # While matching_job has progress=None, step retains its own state.progress and ignores other_job
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".step.s-running .step-live-progress"), "正在生成视频片段 1/2"))
                assert "99%" not in driver.find_element(By.CSS_SELECTOR, ".run-title").text
                assert "99%" not in driver.find_element(By.CSS_SELECTOR, ".step.s-running").text
                assert "99%" not in driver.find_element(By.CSS_SELECTOR, '.graph-node[data-step-id="clips"]').text
                # Once matching_job reports progress, UI surfaces its progress cleanly
                matching_job["progress"] = {"label": "H3 去噪", "pct": 71, "detail": "17/24", "rate": "1.2s/it"}
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".run-title"), "H3 去噪 71% · 17/24 · 1.2s/it"))
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".step.s-running .step-live-progress"), "H3 去噪 71% · 17/24 · 1.2s/it"))
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, '.graph-node[data-step-id="clips"] .graph-progress'), "H3 去噪 71% · 17/24 · 1.2s/it"))
            finally:
                release.set()
        wait.until(lambda _: rt.workflows.get_run(rid)["status"] != "running")

        # 3. ISS-006: studio_create_draft from DraftCanvas auto-opens new wr_* run & preserves chat
        driver.find_element(By.XPATH, "//aside[contains(@class,'wf-side')]//button[contains(.,'用助手创建工作流')]").click()
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        payload = {"template_id": "builtin:storyboard-short", "topic": "雨夜街角三镜"}
        box.send_keys("USE_CREATIVE_TOOL " + json.dumps(["studio_create_draft", payload]), Keys.ENTER)
        wait.until(lambda d: "workflow=wr_" in d.current_url and d.current_url.split("workflow=")[1].split("&")[0] != rid)
        new_rid = driver.current_url.split("workflow=")[1].split("&")[0]
        assert rt.workflows.get_run(new_rid)["topic"] == "雨夜街角三镜"
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agent-log"), "USE_CREATIVE_TOOL"))
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".agent-log .agent-applied")))

        # From an existing RunCanvas, studio_create_draft renders a one-click 打开草稿 button
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("USE_CREATIVE_TOOL " + json.dumps(["studio_create_draft", {"template_id": "builtin:multi-shot-concept", "topic": "第二份草稿"}]), Keys.ENTER)
        open_btn = wait.until(EC.element_to_be_clickable((By.XPATH, "//div[contains(@class,'agent-log')]//button[normalize-space(.)='打开草稿']")))
        open_btn.click()
        wait.until(lambda d: "workflow=wr_" in d.current_url and d.current_url.split("workflow=")[1].split("&")[0] not in (rid, new_rid))
        second_rid = driver.current_url.split("workflow=")[1].split("&")[0]
        assert rt.workflows.get_run(second_rid)["topic"] == "第二份草稿"


def test_graph_refs_label_selection_highlight_and_resizable_workflow_panels():
    from tests.http_fixture import png

    with signed_in_browser() as (rt, driver, url):
        src = rt.root / "ref.png"
        src.write_bytes(png(color="blue"))
        r1 = rt.store.save(src, "image", {"prompt": "char a", "width": 128, "height": 128})
        src.write_bytes(png(color="green"))
        r2 = rt.store.save(src, "image", {"prompt": "char b", "width": 128, "height": 128})

        run = rt.workflows.create_run({"workflow": {"name": "素材栏与侧栏宽度", "steps": [
            {"id": "char_a", "name": "人设图 A", "type": "asset_input", "position": {"x": 24, "y": 24},
             "config": {"role": "character", "round_ids": [r1]}},
            {"id": "char_b", "name": "人设图 B", "type": "asset_input", "position": {"x": 24, "y": 220},
             "config": {"role": "scene", "round_ids": [r2]}},
            {"id": "draw", "name": "关键帧生图", "type": "image_gen", "position": {"x": 380, "y": 80},
             "config": {"ref_sources": ["char_a", "char_b"], "scenes_from": ""}},
        ]}})
        driver.set_window_size(1440, 960)
        driver.get(url + "/?workflow=" + run["id"])
        wait = WebDriverWait(driver, 12)
        css = lambda selector: wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))

        # 1. Issue #16: .graph-refs shows 「全部素材」 label and highlights thumbnails matching selected asset_input node.
        refs_bar = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".graph-refs")))
        assert refs_bar.find_element(By.CSS_SELECTOR, ".graph-refs-label").text == "全部素材"
        thumbs = refs_bar.find_elements(By.TAG_NAME, "button")
        assert len(thumbs) == 2
        assert all(t.text == "" for t in thumbs)
        assert [t.get_attribute("aria-pressed") for t in thumbs] == ["false", "false"]

        css('.graph-node[data-step-id="char_a"] .graph-handle').click()
        wait.until(lambda _: css('.graph-refs button[data-step-id="char_a"]').get_attribute("aria-pressed") == "true")
        assert css('.graph-refs button[data-step-id="char_b"]').get_attribute("aria-pressed") == "false"

        css('.graph-refs button[data-step-id="char_b"]').click()
        wait.until(lambda _: css('.graph-node[data-step-id="char_b"]').get_attribute("data-selected") == "true")
        assert css('.graph-refs button[data-step-id="char_b"]').get_attribute("aria-pressed") == "true"
        assert css('.graph-refs button[data-step-id="char_a"]').get_attribute("aria-pressed") == "false"

        css('.graph-node[data-step-id="draw"] .graph-handle').click()
        wait.until(lambda _: css('.graph-node[data-step-id="draw"]').get_attribute("data-selected") == "true")
        assert [t.get_attribute("aria-pressed") for t in driver.find_elements(By.CSS_SELECTOR, ".graph-refs button")] == ["false", "false"]

        # 2. Resizable workflow rail (.wf-side) + docked assistant panel (.workflow-agent).
        wf_side = css(".wf-side")
        sw0 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", wf_side)
        rail_handle = css('[data-resize-panel="wfRail"]')
        sx, sy = center(driver, rail_handle)
        drag(driver, (sx, sy), (sx + 80, sy))
        sw1 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", wf_side)
        assert sw1 >= sw0 + 60
        launch_w = driver.execute_script("return Math.round(document.querySelector('.agent-launch').getBoundingClientRect().width)")
        assert abs(launch_w - (sw1 - 24)) <= 4

        css(".agent-launch").click()
        agent = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.workflow-agent[data-dock="right"]')))
        wait.until(lambda d: d.execute_script("return getComputedStyle(arguments[0]).transform === 'none'", agent))
        aw0 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", agent)
        agent_handle = css('[data-resize-panel="agent"]')
        ax, ay = center(driver, agent_handle)
        drag(driver, (ax, ay), (ax - 90, ay))
        aw1 = driver.execute_script("return Math.round(arguments[0].getBoundingClientRect().width)", agent)
        assert aw1 >= aw0 + 70
        wf_pad = driver.execute_script("return Math.round(parseFloat(getComputedStyle(document.querySelector('.wf')).paddingRight))")
        assert wf_pad >= aw1 + 10


def test_markdown_tables_edge_cases_and_mobile_layout():
    async def rich_table_reply(payload, emit):
        text = (
            "使用 ```inline``` 标记不影响后续表格：\n\n"
            "| 段 | 时长 | `mode | opt` | 画面说明 | 状态 |\n"
            "| :--- | : --- : | --- | --- | ---: |\n"
            "| seg1 | 14.375s | `fast | quality` | 1. 宿舍夜灯开启<br>2. 尾帧定格 `<br>` 保留 | 已完成 |\n"
            "| seg6 | > 5s | a \\| b | -<br/>--- | - |\n\n"
            "| 参数 | 说明 |\n"
            "| --- | --- |\n"
            "| fps | 输出视频帧率，默认 24fps，与 stitch 阶段保持一致 |\n\n"
            "> | 项目 | 结果 |\n"
            "> | --- | --- |\n"
            "> | 衔接 | 正常 |\n"
        )
        await emit({"type": "text_delta", "text": text})
        return text

    with signed_in_browser() as (rt, driver, url), stateful_model(rt.root, runtime=rt, url=url, turn_reply=rich_table_reply):
        run = rt.workflows.create_run({"workflow": {"name": "表格渲染验证", "steps": [
            {"id": "s1", "name": "步骤一", "type": "llm_script"},
        ]}})
        driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        driver.get(f"{url}/?workflow={run['id']}")
        wait = WebDriverWait(driver, 12)
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-launch"))).click()
        box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".agent-compose textarea")))
        box.send_keys("给我看完整表格", Keys.ENTER)
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".agent-markdown table")) == 3)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".agent-working")))

        result = driver.execute_script("""
            const tables = Array.from(document.querySelectorAll('.agent-markdown table'));
            const t0 = tables[0];
            const t1 = tables[1];
            const t2 = tables[2];
            const wrap0 = t0.closest('.agent-table-wrap');
            const wrap1 = t1.closest('.agent-table-wrap');
            const log = document.querySelector('.agent-log');
            const headers0 = Array.from(t0.querySelectorAll('thead th')).map(el => el.textContent);
            const row0 = Array.from(t0.querySelectorAll('tbody tr:nth-child(1) td'));
            const row1 = Array.from(t0.querySelectorAll('tbody tr:nth-child(2) td'));
            return {
                headers0,
                row0Texts: row0.map(el => el.textContent),
                row0Codes: row0.map(el => Array.from(el.querySelectorAll('code')).map(c => c.textContent)),
                row0Breaks: row0[3].querySelectorAll('br').length,
                row1Texts: row1.map(el => el.textContent),
                row1Breaks: row1[3].querySelectorAll('br').length,
                blockTagsInCells: t0.querySelectorAll('td ul, td ol, td blockquote, td hr, td h1, td h2, td pre').length,
                seg1Rect: { w: Math.round(row0[0].getBoundingClientRect().width), h: Math.round(row0[0].getBoundingClientRect().height) },
                durRect: { w: Math.round(row0[1].getBoundingClientRect().width), h: Math.round(row0[1].getBoundingClientRect().height) },
                wrap0Scrolls: wrap0.scrollWidth > wrap0.clientWidth,
                wrap1Fits: wrap1.scrollWidth <= wrap1.clientWidth + 1,
                logNoHorizontalOverflow: log.scrollWidth <= log.clientWidth + 1,
                quotedTableExists: !!t2.closest('blockquote'),
                quotedCells: Array.from(t2.querySelectorAll('tbody td')).map(el => el.textContent),
            };
        """)
        assert result["headers0"] == ["段", "时长", "mode | opt", "画面说明", "状态"], result
        assert result["row0Codes"][2] == ["fast | quality"], result
        assert result["row0Codes"][3] == ["<br>"], result
        assert result["row0Breaks"] == 1, result
        assert result["row1Texts"] == ["seg6", "> 5s", "a | b", "----", "-"], result
        assert result["row1Breaks"] == 1, result
        assert result["blockTagsInCells"] == 0, result
        # Short cells must stay readable on a single line rather than crushing vertically
        assert result["seg1Rect"]["w"] >= 40, result
        assert result["durRect"]["w"] >= 58, result
        assert result["wrap0Scrolls"], result
        assert result["wrap1Fits"], result
        assert result["logNoHorizontalOverflow"], result
        assert result["quotedTableExists"], result
        assert result["quotedCells"] == ["衔接", "正常"], result
