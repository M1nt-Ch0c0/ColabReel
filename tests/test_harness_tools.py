"""Tool edits use the same workflow model as the browser without changing a stored run."""
import asyncio
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from draw_studio.workflows.agent_tools import TOOL_LABELS, TOOLS, EditorTools, editor_revision
from draw_studio.workflows.definitions import normalize_workflow_def
from draw_studio.workflows.harness_errors import AGENT_ERROR_CODES, ERROR_DEFAULTS, HARNESS_ERROR_CODES, HarnessError
from tests.harness_fixture import local_runtime
from tests.http_fixture import png


def step(id, type, **config):
    return {"id": id, "type": type, "config": config}


def operation(op, **args):
    return {"op": op, **args}


def editor(*steps, run=False, status="draft"):
    workflow = normalize_workflow_def({"name": "Cut", "steps": list(steps)}) if steps else {"name": "Cut", "steps": []}
    snapshot = {"topic": "Moon", "workflow": workflow}
    record = {**snapshot, "status": status, "step_states": {}}
    runtime = SimpleNamespace(
        agent_settings=lambda: {},
        workflows=SimpleNamespace(get_run=lambda id: record),
        store=SimpleNamespace(list=lambda **kw: {"rounds": [{"id": "007", "kind": "image", "prompt": "Moon"}]}),
    )
    return EditorTools(runtime, snapshot, selected="script", run_id="wr_saved" if run else None)


class HarnessToolTests(unittest.TestCase):
    def edit(self, tools, *ops):
        return tools.call("studio_edit_workflow", {"operations": list(ops)})

    def config(self, tools, id):
        return next(st["config"] for st in tools.editor["workflow"]["steps"] if st["id"] == id)

    def assert_code(self, code, fn, *args):
        with self.assertRaises(HarnessError) as caught:
            fn(*args)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_add_step_starts_disconnected_until_explicitly_wired(self):
        with self.assertRaises(HarnessError) as missing_id:
            self.edit(editor(), operation("add_step", step_type="llm_script"))
        self.assertEqual(missing_id.exception.details["fields"], ["step_id"])
        tools = editor()
        self.edit(tools, operation("add_step", step_type="image_gen", step_id="first"))
        self.assertEqual(self.config(tools, "first")["ref_sources"], [])
        self.assertEqual(self.config(tools, "first")["scenes_from"], "")

        tools = editor(step("character_assets", "asset_input"), step("web_refs", "llm_script"))
        self.edit(tools, operation("add_step", step_type="image_gen", step_id="image"))
        self.assertEqual(self.config(tools, "image")["ref_sources"], [])
        self.assertEqual(self.config(tools, "image")["scenes_from"], "")
        for ref in ("web_refs", "missing"):
            self.assert_code("invalid_argument", self.edit, tools, operation(
                "add_step", step_type="image_gen", step_id="invalid", config={"ref_sources": [ref]},
            ))

        tools = editor(step("another", "asset_input"))
        self.assert_code("invalid_argument", self.edit, tools, operation(
            "add_step", step_type="h3_prompt", step_id="h3", config={"workflow": "ref2va", "extra_ref_sources": ["missing"]},
        ))
        self.edit(tools, operation("add_step", step_type="h3_prompt", step_id="h3",
                                   config={"workflow": "ref2va", "extra_ref_sources": ["another"]}))
        self.assertEqual(self.config(tools, "h3")["extra_ref_sources"], ["another"])

    def test_agent_writes_a_forward_edge_rejects_cycles_and_removes_attached_wires(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            run = runtime.workflows.create_run({"workflow": {"steps": [step("image", "image_gen")]}})
            tools = EditorTools(runtime, run, run_id=run["id"])
            report = {"sessions": [{"endpoint": "card", "gpu": "A100"}, {"endpoint": "cpu", "gpu": "CPU"}]}
            with patch.object(runtime.colab, "status_report", return_value=report):
                context = tools.call("studio_read_context", {})
                self.assertEqual(context["held_gpus"], [{"endpoint": "card", "gpu": "A100"}])
            self.edit(tools, operation("update_step", step_id="image", config={
                "scenes_from": "plan", "runtime_endpoint": "card", "seed": 12, "negative": "rain",
                "prompt_template": "{{plan.title}} {{scene.title}}",
            }), operation("add_step", step_id="plan", step_type="llm_script"))
            self.assertTrue(tools.call("studio_validate_workflow", {})["valid"])
            saved = runtime.workflows.update_run_config(run["id"], {
                "if_revision": editor_revision(run), "workflow": tools.editor["workflow"],
            })
            self.assertEqual(saved["workflow"]["steps"][0]["config"]["scenes_from"], "plan")
            before = copy.deepcopy(tools.editor)
            self.assert_code("invalid_argument", self.edit, tools, operation(
                "update_step", step_id="plan", config={"instruction": "{{image.items}}"},
            ))
            self.assertEqual(tools.editor, before)
            self.edit(tools, operation("remove_step", step_id="plan"))
            config = self.config(tools, "image")
            self.assertEqual((config["scenes_from"], config["prompt_template"]), ("", " {{scene.title}}"))
            self.assertTrue(tools.call("studio_validate_workflow", {})["valid"])

    def test_video_edges_and_gallery_ids_have_different_types(self):
        tools = editor(step("script", "llm_script"), step("video", "video_gen"),
                       step("cut", "video_stitch", clips_from="video"))
        self.edit(tools, operation("add_step", step_type="h3_prompt", step_id="h3",
                                   config={"workflow": "ref2va", "video_from": "cut", "video_task": "continue",
                                           "last_frame_round_id": "005"}))
        self.assertEqual(self.config(tools, "h3")["video_from"], "cut")
        self.edit(tools, operation("move_step", step_id="cut", after="h3"))
        self.assertEqual(self.config(tools, "h3")["video_from"], "cut")
        self.assert_code("invalid_argument", self.edit, tools, operation(
            "update_step", step_id="h3", config={"video_from": "script"},
        ))
        self.assert_code("invalid_argument", self.edit, tools, operation(
            "update_step", step_id="h3", config={"video_round_id": "001"},
        ))
        self.edit(tools, operation("update_step", step_id="h3", config={"video_from": "", "video_round_id": "001"}))
        self.assertEqual(self.config(tools, "h3")["video_round_id"], "001")
        self.assertEqual(self.config(tools, "h3")["last_frame_round_id"], "005")
        for field, value in (("video_from", "003"), ("video_round_id", "video"),
                             ("last_frame_round_id", 5), ("video_task", "publish")):
            with self.subTest(field=field):
                self.assert_code("invalid_argument", self.edit, tools,
                                 operation("update_step", step_id="h3", config={field: value}))

    def test_all_edit_operations_and_atomic_rejection(self):
        tools = editor(step("script", "llm_script"), run=True)
        applied = self.edit(tools, operation("set_topic", text="New topic"), operation("rename_workflow", name="New cut"),
                            operation("set_variable", name="style", value="film"),
                            operation("set_variable", name="flag", value=False),
                            operation("add_step", step_type="video_gen", step_id="video", after="",
                                      position={"x": 12.4, "y": 8000}, config={"offload_mode": "group"}),
                            operation("update_step", step_id="script", config={"scene_count": 5.0}, pause_after=True),
                            operation("move_step", step_id="script", after=""),
                            operation("remove_variable", name="flag"))
        self.assertEqual(applied["step_ids"], ["script", "video"])
        self.assertEqual(applied["staged"], 8)
        self.assertEqual(tools.editor["topic"], "New topic")
        self.assertEqual(tools.editor["workflow"]["name"], "New cut")
        self.assertEqual(tools.editor["workflow"]["variables"], {"style": "film"})
        self.assertEqual(tools.editor["workflow"]["steps"][1]["position"], {"x": 12, "y": 8000})
        self.assertIs(type(self.config(tools, "script")["scene_count"]), int)
        self.assertEqual(self.config(tools, "video")["offload_mode"], "group")
        before = copy.deepcopy(tools.editor)
        self.assert_code("invalid_argument", self.edit, tools, operation("set_topic", text="Discard this"),
                         operation("update_step", step_id="video", config={"offload_mode": "unknown"}))
        self.assertEqual(tools.editor, before)
        self.edit(tools, operation("update_step", step_id="script", position={"x": 3, "y": 5}),
                  operation("remove_step", step_id="video"))
        self.assertEqual(tools.editor["workflow"]["steps"][0]["position"], {"x": 3, "y": 5})
        self.assert_code("invalid_argument", self.edit, tools, operation("remove_step", step_id="script"))

    def test_strict_validation_and_ranges(self):
        invalid = [
            ("llm_script", "scene_count", True), ("llm_script", "scene_count", 0),
            ("llm_script", "scene_count", 9), ("llm_script", "scene_count", 2.5),
            ("image_gen", "cfg", float("nan")), ("image_gen", "cfg", float("inf")),
            ("image_gen", "cfg", False), ("image_gen", "cfg", 13), ("image_gen", "width", 511),
            ("image_gen", "height", True), ("image_gen", "steps", 61), ("image_gen", "max_scenes", 0),
            ("image_gen", "gpu", "H100"), ("image_gen", "gpu_pool", ["A100", "H100"]),
            ("image_gen", "poll_rounds", 2), ("image_gen", "poll_all_proxies", True),
            ("image_gen", "ref_sources", [None]), ("image_gen", "ref_sources", [""]),
            ("image_gen", "loras", [True]), ("image_gen", "loras", [{}]),
            ("image_gen", "loras", [{"repo_id": "owner/repo", "scale": True}]),
            ("image_gen", "loras", [{"repo_id": "owner/repo", "scale": float("inf")}]),
            ("image_gen", "loras", [{"repo_id": "owner/repo", "scale": 3}]),
            ("image_gen", "loras", [{"repo_id": "owner/repo"}] * 5),
            ("video_gen", "num_frames", 346), ("video_gen", "poll_rounds", 1),
            ("video_stitch", "fps", 11), ("video_stitch", "target_height", 9000),
            ("video_stitch", "fade_s", float("-inf")), ("video_stitch", "fade_s", .05),
            ("asset_input", "round_ids", [22]), ("video_stitch", "clip_round_ids", ["clip"]),
            ("web_asset_fetch", "max_images", 7),
        ]
        for kind, key, value in invalid:
            with self.subTest(key=key, value=value):
                tools = editor()
                self.assert_code("invalid_argument", self.edit, tools, operation(
                    "add_step", step_type=kind, step_id="new", config={key: value},
                ))
                self.assertEqual(tools.editor, tools.original)
        tools = editor(step("refs", "asset_input"))
        self.assert_code("invalid_argument", self.edit, tools, operation("update_step", step_id="refs", enabled=1))
        self.assert_code("invalid_argument", self.edit, tools, operation("update_step", step_id="refs",
                                                                         position={"x": True, "y": 1}))
        self.edit(tools, operation("update_step", step_id="refs", config={"round_ids": ["001", "000008"]}),
                  operation("add_step", step_id="image", step_type="image_gen",
                            config={"loras": [{"repo_id": "owner/repo", "scale": 1.2}]}))
        self.assertEqual(self.config(tools, "refs")["round_ids"], ["001", "000008"])
        self.assertEqual(self.config(tools, "image")["loras"][0]["repo_id"], "owner/repo")
        for node in tools.call("studio_get_catalog", {"section": "nodes"}):
            self.assertFalse({"gpu", "gpu_pool", "poll_rounds", "poll_all_proxies", "auto_fallback"} & node["default_config"].keys())
        self.assertNotIn("gpu", tools.call("studio_list_nodes", {"step_type": "image_gen"})["default_config"])

    def test_composer_workspace_blocks_workflow_tools(self):
        tools = EditorTools(editor().runtime, {"topic": "", "workflow": {"steps": [], "name": "生图"}},
                            scope="cr_" + "a" * 32, workspace="image", composer={"mode": "image", "prompt": "cat"})
        self.assert_code("invalid_argument", tools.call, "studio_read_workflow", {})
        self.assert_code("invalid_argument", tools.call, "studio_validate_workflow", {})
        self.assert_code("invalid_argument", tools.call, "studio_request_run", {})
        self.assert_code("invalid_argument", self.edit, tools, operation("add_step", step_id="s", step_type="llm_script"))

    def test_legacy_bad_reference_can_be_edited_but_not_supplied_again(self):
        tools = editor(step("image", "image_gen"))
        self.config(tools, "image")["ref_sources"] = ["missing"]  # Legacy draft before graph validation.
        self.edit(tools, operation("rename_workflow", name="Retitle"))
        self.assert_code("invalid_argument", self.edit, tools, operation(
            "update_step", step_id="image", config={"ref_sources": ["missing"]},
        ))
        self.edit(tools, operation("update_step", step_id="image", config={"ref_sources": []}))
        self.assertEqual(self.config(tools, "image")["ref_sources"], [])

    def test_run_requests_are_rechecked_after_edits_and_before_delivery(self):
        tools = editor(step("script", "llm_script"), step("asset", "asset_input"), run=True)
        self.assertTrue(tools.call("studio_request_run", {"step_id": "script"})["requested"])
        self.assertEqual(tools.final_run_request(), {"step_id": "script", "single_step": False})
        self.assertTrue(tools.call("studio_request_run", {"step_id": "script", "single_step": True})["requested"])
        self.assertEqual(tools.final_run_request(), {"step_id": "script", "single_step": True})
        for op in (operation("update_step", step_id="script", enabled=False),
                   operation("remove_step", step_id="script")):
            with self.subTest(op=op):
                tools = editor(step("script", "llm_script"), step("asset", "asset_input"), run=True)
                request = tools.call("studio_request_run", {"step_id": "script", "single_step": False})
                self.assertTrue(request["requested"])
                self.assertFalse(tools.final_run_request()["single_step"])
                self.assertTrue(self.edit(tools, op)["run_request_invalidated"])
                self.assertIsNone(tools.final_run_request())
                self.assert_code("invalid_argument", tools.call, "studio_request_run", {"step_id": "script"})
        tools = editor(step("script", "llm_script"))
        tools.call("studio_request_run", {})
        self.assertEqual(tools.final_run_request(), {"step_id": "", "single_step": False})
        self.assertTrue(self.edit(tools, operation("update_step", step_id="script", enabled=False))["run_request_invalidated"])
        self.assertIsNone(tools.final_run_request())
        self.assert_code("invalid_argument", tools.call, "studio_request_run", {"step_id": "script"})

    def test_catalog_read_library_read_only_guard_and_limit(self):
        tools = editor(step("script", "llm_script"), run=True, status="running")
        self.assertEqual(tools.call("studio_read_workflow", {})["status"], "running")
        self.assertEqual(tools.call("studio_list_nodes", {"step_type": "video_gen"})["default_config"]["offload_mode"], "auto")
        self.assertEqual(tools.call("studio_find_assets", {"query": "Moon", "kind": "image"})[0]["id"], "007")
        self.assert_code("running_locked", self.edit, tools, operation("rename_workflow", name="Locked"))
        self.assert_code("running_locked", tools.call, "studio_request_run", {})
        for _ in range(27):
            tools.call("studio_read_workflow", {})
        self.assert_code("tool_limit_reached", tools.call, "studio_read_workflow", {})
        self.assertEqual(len(tools.calls), 32)
        self.assertEqual(tools.context()["selected_step"], "script")

    def test_revision_tracks_editable_fields_and_run_state(self):
        tools = editor(step("script", "llm_script"))
        snapshot = tools.editor
        self.assertEqual(editor_revision(snapshot), editor_revision({**snapshot, "logs": ["log"]}))
        self.assertNotEqual(editor_revision(snapshot), editor_revision({**snapshot, "status": "running"}))
        self.edit(tools, operation("set_variable", name="flag", value=True))
        self.assertNotEqual(editor_revision(tools.original), editor_revision(tools.editor))

    def test_error_contract_has_all_standard_codes(self):
        from draw_studio.api.error_models import ERROR_CODES

        self.assertEqual(len(HARNESS_ERROR_CODES), 20)
        self.assertEqual(len(AGENT_ERROR_CODES), 20)
        self.assertTrue(set(AGENT_ERROR_CODES) <= set(ERROR_DEFAULTS))
        self.assertEqual(set(ERROR_DEFAULTS), set(ERROR_CODES))
        error = HarnessError("revision_conflict", details={"current_revision": "abc"})
        self.assertEqual(error.status, 409)
        self.assertEqual(error.body(), {"error": error.message, "code": "revision_conflict", "details": {"current_revision": "abc"}})
        self.assertEqual(error.event(), {"type": "error", "code": "revision_conflict", "message": error.message})
        self.assertEqual(HarnessError("model_error").status, 502)
        self.assertEqual(HarnessError("turn_timeout").status, 504)

    def test_registry_is_static_and_creative_only(self):
        expected = (
            "studio_read_context", "studio_get_catalog", "studio_list_templates", "studio_manage_template", "studio_list_runs",
            "studio_create_draft", "studio_read_workflow", "studio_list_nodes", "studio_edit_workflow", "studio_validate_workflow",
            "studio_manage_run_assets", "studio_read_shots", "studio_rewrite_prompt", "studio_apply_shot_edits", "studio_undo_change",
            "studio_request_run", "studio_run_status", "studio_find_assets", "studio_inspect_asset",
            "studio_edit_media", "studio_prepare_mask", "studio_references", "studio_library_actions",
            "studio_presets", "studio_generation", "studio_jobs",
        )
        self.assertEqual(tuple(TOOLS), expected)
        labels = TOOL_LABELS
        self.assertEqual(tuple(labels), expected)
        copy_source = (Path(__file__).resolve().parents[1] / "web/src/features/workflow/agentCopy.ts").read_text()
        for name, label in labels.items():
            self.assertIn(f"{name}: '{label}'", copy_source)

        tools = editor(step("script", "llm_script"))
        for name in ("studio_colab", "studio_hf_token", "studio_idle_timeout", "studio_proxy", "studio_llm_provider", "studio_purge"):
            self.assert_code("invalid_argument", tools.call, name, {})
        self.assertNotIn("idle", tools.call("studio_get_catalog", {"section": "limits"}))
        self.assert_code("invalid_argument", tools.call, "studio_get_catalog", {"section": "providers"})
        self.assert_code("invalid_argument", tools.call, "studio_list_runs", {"limit": True})
        self.assert_code("invalid_argument", tools.call, "studio_read_context", {"include_api_key": True})
        self.assert_code("invalid_argument", tools.call, "studio_find_assets", {"starred": 1})
        self.assert_code("invalid_argument", tools.call, "studio_find_assets", {"offset": -1})
        self.assert_code("invalid_argument", tools.call, "studio_find_assets", {"limit": 51})
        self.assert_code("invalid_argument", tools.call, "studio_inspect_asset", {"round_id": 7})
        self.assert_code("invalid_argument", tools.call, "studio_run_status", {"op": "cancel"})
        self.assert_code("invalid_argument", tools.call, "studio_create_draft", {"definition": {"steps": [step("refs", "asset_input", hf_token="no")]}})

    def test_context_preflight_templates_and_draft_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            definition = {"name": "Cut", "variables": {"tone": "blue"}, "steps": [
                step("refs", "asset_input", asset_files=["missing.png"]),
                step("script", "llm_script", instruction="{{vars.palette}}"),
                step("prompts", "h3_prompt", scenes_from="script", workflow="ref2va"),
                step("clips", "video_gen", scenes_from="script", prompts_from="prompts", extra_ref_sources=["refs"]),
            ]}
            run = runtime.workflows.create_run({"workflow": definition, "topic": "Moon"})
            # A historical record with a broken explicit wire can still be opened for repair.
            with runtime.workflows.shot_run(run["id"], write=True) as stored:
                stored["workflow"]["steps"][2]["config"]["video_from"] = "missing"
                runtime.workflows._write_run_locked(stored)
            run = runtime.workflows.get_run(run["id"])
            tools = EditorTools(runtime, run, run_id=run["id"], selected="script", selected_shot="sh_abcdef123456")
            context = tools.call("studio_read_context", {})
            self.assertEqual((context["workspace"], context["run_id"], context["selected_step"], context["selected_shot"]),
                             ("workflow", run["id"], "script", "sh_abcdef123456"))
            self.assertEqual(context["revision"], editor_revision(run))
            self.assertEqual(context["selected_node"], {
                key: run["workflow"]["steps"][1][key] for key in ("id", "name", "type")
            })
            self.assertEqual(context["references"], {"image_count": 0, "first": False, "last": False, "video": False})
            preflight = tools.call("studio_validate_workflow", {})
            self.assertFalse(preflight["valid"])
            self.assertEqual(preflight["affected_steps"], ["refs", "script", "prompts", "clips"])
            self.assertIn({"code": "upstream_invalid", "step_id": "prompts", "field": "video_from", "source": "missing"}, preflight["issues"])
            self.assertIn({"code": "variable_missing", "step_id": "script", "variable": "palette"}, preflight["issues"])
            self.assertIn({"code": "media_invalid", "step_id": "refs", "field": "asset_files"}, preflight["issues"])
            self.assertEqual(runtime.workflows.get_run(run["id"])["status"], "draft")
            self.assert_code("invalid_argument", tools.call, "studio_manage_template", {"op": "delete", "template_id": "builtin:story-short"})

            definition["steps"][2]["config"]["video_from"] = ""
            runtime.workflows.update_run_config(run["id"], {"workflow": definition, "topic": "Last light"})
            self.assertEqual(tools.call("studio_read_workflow", {})["topic"], "Last light")
            tools = EditorTools(runtime, runtime.workflows.get_run(run["id"]), run_id=run["id"], selected="script")
            saved = tools.call("studio_manage_template", {"op": "save", "name": "Saved cut"})
            template_id = saved["template_id"]
            self.assertEqual(runtime.workflows.get_workflow(template_id)["steps"][0]["config"]["asset_files"], [])
            self.assertIn(
                {
                    "id": template_id, "name": "Saved cut", "description": "", "builtin": False, "step_count": 4,
                    "steps": [
                        {"id": "refs", "type": "asset_input", "name": "视觉资产输入"},
                        {"id": "script", "type": "llm_script", "name": "AI 脚本与分镜"},
                        {"id": "prompts", "type": "h3_prompt", "name": "H3 多模态写视频词"},
                        {"id": "clips", "type": "video_gen", "name": "逐镜生成视频+音频"},
                    ],
                },
                tools.call("studio_list_templates", {}),
            )
            args = {"template_id": template_id, "request_id": "f" * 32}
            draft = tools.call("studio_create_draft", args)
            self.assertEqual(tools.call("studio_create_draft", args), draft)
            self.assertEqual((draft["run_id"], draft["status"]), ("wr_" + "f" * 32, "draft"))
            self.assertEqual(sum(item["id"] == draft["run_id"] for item in tools.call("studio_list_runs", {})), 1)
            self.assertEqual(tools.call("studio_manage_template", {"op": "delete", "template_id": template_id}), {"deleted": template_id})

    def test_run_assets_gallery_whitelist_and_incremental_logs(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = {"name": "Cut", "steps": [step("refs", "asset_input")]}
            run = runtime.workflows.create_run({"workflow": wf})
            rid = run["id"]
            uploaded = runtime.workflows.upload_asset(rid, png(), step_id="refs")
            original = runtime.workflows.get_run(rid)
            tools = EditorTools(runtime, original, run_id=rid, selected="refs", revision=editor_revision(original))
            first, second = "007", "008"
            for gallery_id in (first, second):
                (runtime.store.rounds / (gallery_id + ".png")).write_bytes(png((24, 12)))
                (runtime.store.rounds / (gallery_id + ".json")).write_text(json.dumps({"prompt": "Evening light", "steps": 30,
                    "starred": True, "source_rounds": ["003", 4], "api_key": "SECRET", "cookie": "SECRET"}))
            self.assertEqual(tools.call("studio_find_assets", {"query": "evening", "kind": "image", "starred": True,
                                                                 "offset": 1, "limit": 1})[0]["id"], first)
            asset = tools.call("studio_inspect_asset", {"round_id": first})
            self.assertEqual((asset["id"], asset["width"], asset["height"], asset["steps"], asset["source_rounds"]),
                             (first, 24, 12, 30, ["003"]))
            self.assertNotIn("SECRET", json.dumps(asset))
            self.assert_code("media_invalid", tools.call, "studio_manage_run_assets", {"op": "bind_rounds", "round_ids": ["009"]})
            tool = "studio_manage_run_assets"
            self.assertEqual(tools.call(tool, {"op": "bind_rounds", "round_ids": [first, first]})["round_ids"], [first])
            record = runtime.workflows.get_run(rid)
            self.assertEqual(tools.revision, editor_revision(record))
            self.assertEqual(tools.editor, tools.original)
            self.assertEqual(tools.call(tool, {"op": "list"})["assets"][0]["filename"], uploaded["filename"])
            self.assertEqual(tools.call(tool, {"op": "remove", "round_ids": [first]})["round_ids"], [])
            self.assertEqual(tools.call(tool, {"op": "remove", "filename": uploaded["filename"]}), {"assets": []})
            self.assertIsNotNone(runtime.store.media_path(first))
            self.assert_code("not_found", tools.call, tool, {"op": "remove", "filename": "../007.png"})

            engine = runtime.workflows
            with engine.shot_run(rid, write=True) as current, patch.object(engine, "log"):
                current["status"] = "paused"
                for n in range(250):
                    engine._append_log_locked(current, f"Step {n}")
                engine._write_run_locked(current)
            status = tools.call("studio_run_status", {"op": "watch", "log_offset": 249})
            self.assertEqual(status["next_log_offset"], 251)
            self.assertTrue(status["logs"][0].endswith("Step 248"))
            self.assert_code("invalid_argument", tools.call, "studio_run_status", {"op": "cancel"})
            canceled = tools.call("studio_run_status", {"op": "cancel", "run_id": rid})
            self.assertEqual(canceled["status"], "canceled")
            after = tools.call("studio_run_status", {"op": "watch", "log_offset": status["next_log_offset"]})
            self.assertEqual(len(after["logs"]), 1)

    def test_composer_proposal_and_shot_parameter_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            snapshot = {"workflow": {"name": "Cut", "steps": []}, "topic": ""}
            composer = {"prompt": "A street flooded with cool light", "model": "image-model", "num_frames": 129}
            tools = EditorTools(runtime, snapshot, workspace="video", composer=composer)
            self.assertEqual(tools.call("studio_read_context", {})["composer"], composer)
            with patch.object(runtime.studio, "write_prompt_rich") as hidden_writer:
                plan = tools.call("studio_rewrite_prompt", {"instruction": "Warmer light"})
                self.assertIn("MiniMax", plan["tasks"][0]["guide"])
                self.assertEqual(plan["required_text_count"], 1)
                finish = {"plan_id": plan["plan_id"], "texts": ["New shot"]}
                self.assert_code("invalid_argument", tools.call, "studio_rewrite_prompt", {**finish, "target": "shots"})
                self.assert_code("invalid_argument", tools.call, "studio_rewrite_prompt", {**finish, "instruction": "Again"})
                with self.assertRaises(HarnessError) as wrong_count:
                    tools.call("studio_rewrite_prompt", {**finish, "texts": ["One", "Two"]})
                self.assertEqual(wrong_count.exception.details, {"fields": ["texts"], "required_text_count": 1})
                proposal = tools.call("studio_rewrite_prompt", {**finish, "target": "composer"})
                hidden_writer.assert_not_called()
            self.assertEqual((proposal["kind"], proposal["before"][0]["n"], proposal["after"][0]["text"]), ("composer", 0, "New shot"))
            self.assertEqual(runtime.harness_store.get_proposal(proposal["proposal_id"]), proposal)
            self.assert_code("approval_required", tools.call, "studio_apply_shot_edits", {"proposal_id": proposal["proposal_id"]})
            other = EditorTools(runtime, snapshot)
            self.assert_code("not_found", other.call, "studio_apply_shot_edits", {"proposal_id": proposal["proposal_id"]})
            self.assert_code("invalid_argument", tools.call, "studio_rewrite_prompt", {"target": "composer", "instruction": "x", "field": "video_prompt"})
            edit = {"shot_id": "sh_abcdef123456", "field": "keyframe_prompt", "generation": True, "expected_version": 1, "value": "x"}
            self.assert_code("invalid_argument", tools.call, "studio_apply_shot_edits", {"run_id": "wr_other", "step_id": "script", "edits": [edit]})

    def test_media_tools_and_library_scope(self):
        from tests.http_fixture import mp4

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "Cut", "steps": []}})
            picture = Path(tmp) / "source.png"
            picture.write_bytes(png((64, 48)))
            rid = runtime.store.save(picture, "image", {})
            clip = runtime.store.save(mp4(Path(tmp) / "source.mp4", 3, audio=True), "video", {})
            crop = {"op": "crop", "round_id": rid, "x": 4, "y": 6, "width": 20, "height": 16}
            result = tools.call("studio_edit_media", crop)["round_id"]
            asset = runtime.store.get(result)
            self.assertEqual((asset["width"], asset["height"], asset["source_rounds"]), (20, 16, [rid]))
            self.assert_code("media_invalid", tools.call, "studio_edit_media", {**crop, "width": 1000})
            self.assert_code("invalid_argument", tools.call, "studio_edit_media", {**crop, "x": True})
            self.assert_code("media_invalid", tools.call, "studio_edit_media", {**crop, "round_id": clip})

            framed = tools.call("studio_edit_media", {"op": "extract_frame", "round_id": clip, "time_s": 1})["round_id"]
            self.assertEqual(runtime.store.get(framed)["source_rounds"], [clip])
            cut = tools.call("studio_edit_media", {"op": "clip_video", "round_id": clip, "start_s": .5, "end_s": 2.5, "mute": True})
            self.assertEqual(runtime.store.get(cut["round_id"])["media_duration_s"], 2)
            self.assert_code("media_invalid", tools.call, "studio_edit_media", {"op": "extract_frame", "round_id": clip, "time_s": 9})

            name = "studio_library_actions"
            self.assertTrue(tools.call(name, {"op": "star", "round_id": rid})["starred"])
            self.assertEqual(tools.call(name, {"op": "trash", "round_id": rid})["state"], "trashed")
            self.assertEqual(tools.call(name, {"op": "list_trash"})["rounds"][0]["id"], rid)
            self.assert_code("invalid_argument", tools.call, name, {"op": "purge", "round_id": rid})
            self.assert_code("invalid_argument", tools.call, name, {"op": "trash", "round_id": rid, "permanent": True})
            self.assertEqual(tools.call(name, {"op": "restore", "round_id": rid})["state"], "restored")
            self.assertTrue(runtime.store.get(rid)["starred"])

    def test_reference_order_masks_presets_and_composer_patch(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            source = Path(tmp) / "source.png"
            source.write_bytes(png((24, 16)))
            first, second, third = [runtime.store.save(source, "image", {}) for _ in range(3)]
            tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "Cut", "steps": []}},
                                workspace="image", composer={"prompt": "Fog", "revision": "a" * 32})
            ref = "studio_references"
            def bind(rid, **fields):
                return tools.call(ref, {"op": "use_round", "slot": "first", "round_id": rid, **fields})
            bind(first)
            after = bind(second, append=True)
            a, b = [item["id"] for item in after["items"]]
            replaced = bind(third, reference_id=a)
            self.assertEqual([(item["id"], item["source"]) for item in replaced["items"]], [(a, "round:" + third), (b, "round:" + second)])
            self.assertEqual([item["round_id"] for item in replaced["items"]], [third, second])
            self.assertEqual(tools.call(ref, {"op": "read"})["first"]["round_id"], third)
            self.assertNotIn("round_id", replaced["last"])
            removed = tools.call(ref, {"op": "remove", "slot": "first", "reference_id": a})
            self.assertEqual(removed["items"][0]["id"], b)
            tools.call(ref, {"op": "use_round", "slot": "last", "round_id": first})
            self.assertTrue(tools.call(ref, {"op": "read"})["last"]["set"])
            self.assertFalse(tools.call(ref, {"op": "clear", "slot": "last"})["last"]["set"])

            hint = tools.call("studio_prepare_mask", {"source_id": third})["mask_editor"]
            self.assertEqual(hint, {"source_id": third, "mask_id": None})
            self.assert_code("invalid_argument", tools.call, "studio_prepare_mask",
                             {"source_id": third, "strokes": [{"size": True, "points": [[0, .5]]}]})
            strokes = [{"size": .1, "points": [[.3, .4]]}]
            mask = tools.call("studio_prepare_mask", {"source_id": third, "strokes": strokes})
            self.assertEqual(tools.mask_editor["mask_id"], mask["mask_id"])
            self.assertEqual(runtime.operations.get_mask(mask["mask_id"])["source_id"], third)

            preset = "studio_presets"
            parsed = tools.call(preset, {"op": "parse_comfy_link", "url": "org/repo :: weights/main.gguf"})
            self.assertEqual(parsed["spec"]["basename"], "main.gguf")
            sp = tools.call(preset, {"op": "save", "preset": {"name": "Preview", "width": 1024}})["preset"]
            self.assertEqual(tools.call(preset, {"op": "list"})["custom"][0]["id"], sp["id"])
            cp = tools.call(preset, {"op": "save", "kind": "comfy", "preset": {"name": "Comfy", "comfy": {
                "diffusion": "test/weights:q.gguf"}}})["preset"]
            self.assertEqual(tools.call(preset, {"op": "list", "kind": "comfy"})["custom"][0]["id"], cp["id"])
            self.assertEqual(tools.call(preset, {"op": "delete", "kind": "comfy", "preset_id": cp["id"]})["deleted"], cp["id"])
            self.assert_code("invalid_argument", tools.call, preset, {"op": "delete", "preset_id": "builtin:qwen"})
            self.assert_code("invalid_argument", tools.call, preset, {"op": "save", "preset": {"name": "Infra", "idle_minutes": 5}})
            patch_result = tools.call("studio_generation", {"op": "edit_composer", "spec": {"width": 1000, "mask_id": mask["mask_id"]}})
            self.assertEqual(patch_result["composer_patch"]["changes"]["width"], 1024)
            self.assertEqual(patch_result["composer_patch"]["base_revision"], "a" * 32)
            prepared = tools.call("studio_generation", {"op": "prepare"})
            self.assertEqual((prepared["state"], prepared["confirmation_op"]), ("validated", "submit_image"))
            self.assertEqual(tools.operation_ids, [])
            self.assertEqual(prepared["references"], {"images": 1, "last": False, "video": False, "mask": True})
            self.assert_code("invalid_argument", tools.call, "studio_generation", {"op": "edit_composer",
                             "spec": {"workflow": "ref2va"}})
            self.assert_code("invalid_argument", tools.call, "studio_generation", {"op": "submit_video", "idempotency_key": "z",
                             "spec": {"model": "not-a-valid-video-model", "prompt": "Fog"}})
            self.assert_code("invalid_argument", tools.call, "studio_generation", {"op": "submit_image", "idempotency_key": "z",
                             "spec": {"poll_all_proxies": True}})
            self.assertFalse(runtime.studio.snapshot()["queue"])

    def test_studio_rewrite_refused_normalizes_curly_apostrophe(self):
        from draw_studio.generation.studio import Studio

        self.assertTrue(Studio._rewrite_refused("I can\u2019t write explicit sexual content."))
        self.assertTrue(Studio._rewrite_refused("I won\u2019t do that."))
        self.assertFalse(Studio._rewrite_refused("For the target video, at 0.00 seconds..."))

    def test_dsh_bridge_bidirectional_cancel(self):
        from draw_studio.workflows.dsh_daemon import DshBridge

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            bridge = DshBridge(runtime)
            loop = asyncio.new_event_loop()
            sent = []
            ready = threading.Event()
            cancel_sent = threading.Event()

            class FakeWs:
                async def send_text(self, text):
                    msg = json.loads(text)
                    sent.append(msg)
                    if msg.get("type") == "cancel":
                        cancel_sent.set()

            ws = FakeWs()

            def run_loop():
                asyncio.set_event_loop(loop)
                with bridge._lock:
                    bridge._ws = ws
                    bridge._ws_lock = asyncio.Lock()
                    bridge._loop = loop
                ready.set()
                loop.run_forever()

            thread = threading.Thread(target=run_loop, daemon=True)
            thread.start()
            self.assertTrue(ready.wait(2))
            try:
                # 1. Outbound _call_ws with cancel sends {"type": "cancel", "req_id": ...} and raises turn_stopped.
                cancel_ev = threading.Event()

                def trigger_cancel():
                    threading.Event().wait(0.05)
                    cancel_ev.set()

                threading.Thread(target=trigger_cancel, daemon=True).start()
                with self.assertRaises(HarnessError) as caught:
                    bridge._call_ws("llm", {"messages": []}, timeout=5.0, cancel=cancel_ev)
                self.assertEqual(caught.exception.code, "turn_stopped")
                self.assertTrue(cancel_sent.wait(1))
                req_frames = [m for m in sent if m.get("type") == "request"]
                cancel_frames = [m for m in sent if m.get("type") == "cancel"]
                self.assertEqual(len(req_frames), 1)
                self.assertEqual(len(cancel_frames), 1)
                self.assertEqual(cancel_frames[0]["req_id"], req_frames[0]["req_id"])

                # 2. Inbound rpc_cancel sets the cancel event passed to ToolBridge.handle and suppresses reply.
                inbound_entered = threading.Event()
                inbound_cancelled = threading.Event()
                sent_before = len(sent)

                def fake_handle(path, body, *, cancel=None):
                    del path, body
                    inbound_entered.set()
                    self.assertIsNotNone(cancel)
                    while not cancel.is_set():
                        threading.Event().wait(0.01)
                    inbound_cancelled.set()
                    raise HarnessError("turn_stopped")

                with patch.object(bridge._bridge, "handle", side_effect=fake_handle):
                    rpc_cancel = threading.Event()
                    with bridge._lock:
                        bridge._inbound_rpc_cancels[(ws, "rpc-1")] = rpc_cancel
                    fut = asyncio.run_coroutine_threadsafe(
                        bridge._handle_inbound_rpc(
                            ws,
                            bridge._ws_lock,
                            {"type": "rpc_to_studio", "req_id": "rpc-1", "path": "/tool", "body": {}},
                            rpc_cancel,
                        ),
                        loop,
                    )
                    self.assertTrue(inbound_entered.wait(2))
                    bridge._fail_socket_waiters(ws)
                    fut.result(2)
                self.assertTrue(inbound_cancelled.is_set())
                self.assertEqual(len(sent), sent_before)
            finally:
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=2)
                loop.close()

    def test_cancelled_tool_cannot_edit_the_draft(self):
        tools = editor()
        cancel = threading.Event()
        cancel.set()
        self.assert_code("turn_stopped", lambda: tools.call("studio_read_context", {}, cancel=cancel))
        self.assertEqual(tools.calls, [])

    def test_video_gen_aligns_with_held_gpu_endpoint_and_hides_infra_fields(self):
        from draw_studio.workflows.agent_bridge import ToolBridge
        from draw_studio.workflows.definitions import BUILTIN_WORKFLOWS, STEP_CATALOG

        video_cat = next(s for s in STEP_CATALOG if s["type"] == "video_gen")
        self.assertEqual(video_cat["default_config"]["gpu"], "A100")
        self.assertEqual(video_cat["default_config"]["gpu_pool"][0], "A100")
        for tpl in BUILTIN_WORKFLOWS:
            for st in tpl["steps"]:
                if st["type"] == "video_gen":
                    self.assertEqual(st["config"]["gpu"], "A100")

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            report = {"sessions": [{"endpoint": "ep-a100", "gpu": "A100"}]}
            with patch.object(runtime.colab, "status_report", return_value=report):
                tools = EditorTools(runtime, {"topic": "Harbor", "workflow": {"name": "Draft", "steps": []}})
                self.edit(tools, operation("add_step", step_id="vid", step_type="video_gen",
                                           config={"runtime_endpoint": "ep-a100", "workflow": "t2va"}))
                # Internal config aligns gpu/gpu_pool with held A100 endpoint instead of stale H100
                self.assertEqual(self.config(tools, "vid")["gpu"], "A100")
                self.assertEqual(self.config(tools, "vid")["gpu_pool"], ["A100"])

                # studio_read_workflow and /context never expose INFRA_CONFIG_FIELDS to the Assistant
                read_wf = tools.call("studio_read_workflow", {})
                self.assertFalse({"gpu", "gpu_pool", "poll_rounds", "poll_all_proxies", "auto_fallback"}
                                 & read_wf["steps"][0]["config"].keys())
                self.assertFalse({"gpu", "gpu_pool", "poll_rounds", "poll_all_proxies", "auto_fallback"}
                                 & tools.context()["steps"][0]["config"].keys())

                # studio_create_draft aligns held GPUs and exposes created_run_id / open_run_id (ISS-006)
                emitted = []
                bridge = ToolBridge(runtime=runtime)
                with bridge.bind(tools, emitted.append, threading.Event()):
                    created = bridge.handle("/tool", {"name": "studio_create_draft", "args": {"request_id": "e" * 32}})
                self.assertEqual(created["run_id"], "wr_" + "e" * 32)
                self.assertEqual(created["created_run_id"], "wr_" + "e" * 32)
                self.assertEqual(created["open_run_id"], "wr_" + "e" * 32)
                tool_done = next(ev for ev in emitted if ev["type"] == "tool" and ev["ok"] is True)
                self.assertEqual(tool_done["created_run_id"], "wr_" + "e" * 32)
                self.assertEqual(tool_done["open_run_id"], "wr_" + "e" * 32)
                persisted = runtime.workflows.get_run(created["run_id"])
                self.assertEqual(persisted["workflow"]["steps"][0]["config"]["gpu"], "A100")

    def test_batched_discovery_catalog_sizes_and_context_summary(self):
        tools = editor(step("script", "llm_script"), step("clips", "video_gen"))
        all_nodes = tools.call("studio_list_nodes", {})
        self.assertEqual(len(all_nodes), 7)
        video_node = next(n for n in all_nodes if n["type"] == "video_gen")
        self.assertEqual(video_node["name"], video_node["label"])
        self.assertIn("default_config", video_node)
        self.assertEqual(
            set(video_node["config_options"]["h3_precision"]),
            {"bf16", "auto_int8", "int8_encoder", "int8_denoiser", "int8_both"},
        )
        self.assertIn("允许量化", video_node["config_notes"]["h3_precision"])
        self.assertIn("17*n + 5", video_node["config_notes"]["num_frames"])

        summary = tools.call("studio_list_nodes", {"detail": "summary"})
        self.assertEqual(len(summary), 7)
        self.assertNotIn("default_config", summary[0])
        self.assertEqual(summary[0]["name"], summary[0]["label"])
        subset = tools.call("studio_list_nodes", {"step_types": ["video_gen", "video_stitch", "video_gen"]})
        self.assertEqual([n["type"] for n in subset], ["video_gen", "video_stitch"])
        self.assertEqual(subset[1]["config_options"]["transition"], ["cut", "fade", "none"])
        self.assert_code("invalid_argument", tools.call, "studio_list_nodes", {"step_type": "video_gen", "step_types": ["video_gen"]})

        multi = tools.call("studio_get_catalog", {"sections": ["image", "video", "limits"]})
        self.assertEqual(set(multi.keys()), {"image", "video", "limits"})
        self.assertIn({"label": "16:9", "width": 1280, "height": 768}, multi["image"]["size_presets"])
        self.assertEqual(multi["video"]["fps"], 24)
        self.assertEqual([p["frames"] for p in multi["video"]["frame_presets"]], [124, 175, 243, 345])
        self.assertEqual(multi["video"]["defaults"]["h3_precision"], "bf16")
        self.assertEqual(multi["limits"]["scene_count_max"], 8)
        self.assertEqual((multi["limits"]["frames_align_step"], multi["limits"]["frames_align_offset"]), (17, 5))
        all_cat = tools.call("studio_get_catalog", {"section": "all"})
        self.assertEqual(tools.call("studio_get_catalog", {}), all_cat)
        self.assert_code("invalid_argument", tools.call, "studio_get_catalog", {"section": "video", "sections": ["limits"]})

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            run = runtime.workflows.create_run({
                "topic": "Night",
                "workflow": {
                    "name": "Cut", "description": "6 步短片", "variables": {"mood": "noir"},
                    "steps": [step("script", "llm_script"), step("clips", "video_gen")],
                },
            })
            ctx = EditorTools(runtime, run, run_id=run["id"]).call("studio_read_context", {})
            self.assertEqual(ctx["workflow"]["description"], "6 步短片")
            self.assertEqual(ctx["workflow"]["step_count"], 2)
            self.assertEqual([s["id"] for s in ctx["workflow"]["steps"]], ["script", "clips"])
            self.assertEqual(ctx["workflow"]["variable_names"], ["mood"])

    def test_h3_frames_alignment_precision_and_description_mutations(self):
        from draw_studio.generation.catalog import STUDIO_BUILTIN_PRESETS, is_h3_frames_aligned

        ref_preset = next(p for p in STUDIO_BUILTIN_PRESETS if p["id"] == "builtin:vid-h3-ref2va-7s")
        self.assertEqual(ref_preset["num_frames"], 175)
        self.assertTrue(is_h3_frames_aligned(ref_preset["num_frames"]))

        tools = editor(step("h3", "h3_prompt"), step("clips", "video_gen", prompts_from="h3"))
        err = self.assert_code("invalid_argument", self.edit, tools, operation("update_step", step_id="clips", config={"num_frames": 244}))
        self.assertIn("17*n + 5", err.details["reason"])
        self.assertIn("243", err.details["hint"])
        self.edit(
            tools,
            operation("update_step", step_id="h3", config={"num_frames": 243}),
            operation("update_step", step_id="clips", config={"num_frames": 243, "h3_precision": "auto_int8"}),
            operation("set_description", description="新流程简介"),
        )
        self.assertEqual(self.config(tools, "clips")["num_frames"], 243)
        self.assertEqual(self.config(tools, "clips")["h3_precision"], "auto_int8")
        self.assertEqual(tools.editor["workflow"]["description"], "新流程简介")
        self.edit(tools, operation("set_description", text=""))
        self.assertEqual(tools.editor["workflow"]["description"], "")
        self.edit(tools, operation("rename_workflow", name="新名", description="同步副标题"))
        self.assertEqual((tools.editor["workflow"]["name"], tools.editor["workflow"]["description"]), ("新名", "同步副标题"))
        self.assert_code("invalid_argument", self.edit, tools, operation("set_description", text="a", description="b"))

        prec_err = self.assert_code("invalid_argument", self.edit, tools, operation("update_step", step_id="clips", config={"h3_precision": "fp8"}))
        self.assertIn("允许量化", prec_err.details["reason"])

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            # studio_generation also enforces 17*n+5 alignment
            vid_tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "V", "steps": []}}, workspace="video",
                                    composer={"mode": "video", "prompt": "Ocean", "workflow": "t2va"})
            self.assert_code("invalid_argument", vid_tools.call, "studio_generation", {"op": "edit_composer", "spec": {"num_frames": 180}})
            ok_patch = vid_tools.call("studio_generation", {"op": "edit_composer", "spec": {"num_frames": 175, "h3_precision": "auto_int8"}})
            self.assertEqual(ok_patch["composer_patch"]["changes"]["num_frames"], 175)
            self.assertEqual(ok_patch["composer_patch"]["changes"]["h3_precision"], "auto_int8")

            # validate_workflow flags legacy unaligned frames and h3_prompt/video_gen mismatch
            run = runtime.workflows.create_run({
                "workflow": {
                    "name": "LegacyFrames",
                    "steps": [step("h3", "h3_prompt", num_frames=175), step("clips", "video_gen", prompts_from="h3", num_frames=244)],
                },
            })
            preflight = EditorTools(runtime, run, run_id=run["id"]).call("studio_validate_workflow", {})
            self.assertFalse(preflight["valid"])
            self.assertTrue(any(i["code"] == "num_frames_unaligned" and i["aligned_frames"] == 260 for i in preflight["issues"]))
            self.assertTrue(any(w["code"] == "num_frames_mismatch" for w in preflight["warnings"]))

    def test_immediate_flush_conflict_ephemeral_cas_promotion_and_leaf_locks(self):
        from draw_studio.workflows.agent_bridge import ToolBridge

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            run = runtime.workflows.create_run({"topic": "V1", "workflow": {"name": "Cut", "steps": [step("script", "llm_script")]}})
            rid = run["id"]
            tools = EditorTools(runtime, run, run_id=rid, revision=editor_revision(run))
            bridge = ToolBridge(runtime=runtime)
            emitted: list[dict] = []

            # Verify leaf-lock discipline: neither ToolBridge.lock nor EditorTools.lock is held during WorkflowEngine calls
            orig_update = runtime.workflows.update_run_config
            lock_states: list[tuple[bool, bool]] = []

            def spy_update(target_rid, patch):
                bridge_held = not bridge.lock.acquire(blocking=False)
                if not bridge_held:
                    bridge.lock.release()
                # Probe EditorTools.lock from another thread (RLock is reentrant on same thread)
                ed_held = [False]

                def probe():
                    got = tools.lock.acquire(blocking=False)
                    ed_held[0] = not got
                    if got:
                        tools.lock.release()

                t = threading.Thread(target=probe)
                t.start()
                t.join(timeout=2)
                lock_states.append((bridge_held, ed_held[0]))
                return orig_update(target_rid, patch)

            with patch.object(runtime.workflows, "update_run_config", side_effect=spy_update):
                with bridge.bind(tools, emitted.append, threading.Event(), session_id="as_" + "a" * 32):
                    r1 = bridge.handle("/tool", {"session_id": "as_" + "a" * 32, "name": "studio_edit_workflow", "args": {"operations": [operation("set_topic", text="V2")]}})
                    r2 = bridge.handle("/tool", {"session_id": "as_" + "a" * 32, "name": "studio_edit_workflow", "args": {"operations": [operation("set_description", description="Desc2")]}})
                    self.assertEqual((r1["state"], r1["saved"]), ("saved", True))
                    self.assertEqual((r2["state"], r2["saved"]), ("saved", True))
                    # Both calls emit per-call refresh_run (#135)
                    done_events = [e for e in emitted if e["type"] == "tool" and e["ok"] is True]
                    self.assertEqual([e.get("refresh_run") for e in done_events], [True, True])
                    self.assertEqual(lock_states, [(False, False), (False, False)])
                    self.assertEqual(tools.edit_save_outcome["editor_saved"], True)
                    self.assertEqual(tools.edit_save_outcome["editor_revision"], r2["revision"])

                    # External human edit causes revision_conflict; staged edits stay recoverable (#111-be)
                    runtime.workflows.update_run_config(rid, {"topic": "HumanEdit", "workflow": runtime.workflows.get_run(rid)["workflow"]})
                    r3 = bridge.handle("/tool", {"session_id": "as_" + "a" * 32, "name": "studio_edit_workflow", "args": {"operations": [operation("set_topic", text="StaleAgentEdit")]}})
                    self.assertEqual((r3["state"], r3["saved"], r3["conflict"], r3["error_code"]), ("conflict", False, True, "revision_conflict"))
                    self.assertEqual(tools.editor["topic"], "StaleAgentEdit")
                    self.assertNotEqual(tools.editor, tools.original)
                    self.assertEqual(tools.edit_save_outcome, {
                        "editor_saved": False, "editor_conflict": True, "editor_revision": None, "editor_error_code": "revision_conflict",
                    })

            # Direct unbumped editor mutation flushes cleanly and records edit_save_outcome
            fresh = runtime.workflows.get_run(rid)
            direct_ed = EditorTools(runtime, fresh, run_id=rid, revision=editor_revision(fresh))
            direct_ed.editor["topic"] = "DirectMutation"
            saved_direct, outcome_direct = direct_ed.flush_saved_edits()
            self.assertIsNotNone(saved_direct)
            self.assertEqual((direct_ed.original["topic"], outcome_direct["editor_saved"]), ("DirectMutation", True))
            self.assertEqual(outcome_direct["editor_revision"], direct_ed.revision)

            # Ephemeral flush rejects revision conflict rather than silently clobbering newer human edits
            stale_ed = EditorTools(runtime, fresh, run_id=rid, revision="stale-rev")
            self.edit(stale_ed, operation("set_topic", text="EphemeralClobber"))
            self.assert_code("revision_conflict", lambda: stale_ed.flush_saved_edits(ephemeral=True, require_revision=True))

            # Draft promotion validates canonical workflow match & emits promoted_run_id (#111-be)
            draft_hex = "d" * 32
            draft_scope = "wr_" + draft_hex
            existing = runtime.workflows.create_run({
                "request_id": draft_hex,
                "topic": "HumanSavedDraft",
                "workflow": {"name": "Human", "steps": [step("script", "llm_script")]},
            })
            conflict_tools = EditorTools(runtime, {"topic": "AgentDraft", "workflow": {"name": "Agent", "steps": [step("script", "llm_script")]}},
                                         scope=draft_scope, workspace="workflow")
            self.assert_code("revision_conflict", conflict_tools.call, "studio_create_draft", {"request_id": draft_hex})

            promo_hex = "c" * 32
            promo_tools = EditorTools(runtime, {"topic": "Launch", "workflow": {"name": "Promo", "steps": [step("script", "llm_script")]}},
                                      scope="wr_" + promo_hex, workspace="workflow")
            promo_events: list[dict] = []
            with bridge.bind(promo_tools, promo_events.append, threading.Event(), session_id="as_" + "b" * 32):
                res = bridge.handle("/tool", {"session_id": "as_" + "b" * 32, "name": "studio_create_draft", "args": {}})
            self.assertEqual(res["run_id"], "wr_" + promo_hex)
            self.assertEqual(promo_tools.promoted_run_id, "wr_" + promo_hex)
            promo_ev = next(e for e in promo_events if e["type"] == "tool" and e["ok"] is True)
            self.assertEqual(promo_ev["promoted_run_id"], "wr_" + promo_hex)
            self.assertEqual(promo_ev["open_run_id"], "wr_" + promo_hex)
            self.assertEqual(existing["id"], draft_scope)

            # R1-03: direct host promotion keeps arbitrary host session_id ephemeral (never inserts invalid Studio key)
            host_sid = "dsh-web-draft-1"
            bridge.handle("/tool", {"session_id": host_sid, "name": "studio_edit_workflow", "args": {"operations": [operation("add_step", step_id="script", step_type="llm_script")]}})
            host_res = bridge.handle("/tool", {"session_id": host_sid, "name": "studio_create_draft", "args": {}})
            self.assertIsNone(runtime.harness_store.get_session(host_sid))
            self.assertEqual(
                runtime.harness_store.list_sessions(target_kind="workflow_run", target_id=host_res["run_id"]),
                [],
            )
            follow = bridge.handle("/tool", {"session_id": host_sid, "name": "studio_read_workflow", "args": {}})
            self.assertEqual(follow["steps"][0]["id"], "script")
