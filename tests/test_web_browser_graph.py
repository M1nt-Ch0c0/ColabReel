"""Real pointer, keyboard and touch editing against the production workflow API."""
import json
import threading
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
