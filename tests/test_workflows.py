#!/usr/bin/env python3
"""Unit & integration tests for Studio v3 features:
- SwarmUI-style prompt wildcard expansion
- General parameter presets persistence & recovery
- End-to-end 7-step Long-Video Agent Workflow (asset_input -> llm_script ->
  web_asset_fetch -> image_gen [pause_after] -> human edit -> resume ->
  h3_prompt -> video_gen -> video_stitch)
- Single-step retry & strict isolation from Tab 1/2 user references
- Real FFmpeg stitching when ffmpeg is present in PATH
"""

from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(sys.argv[1]).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


from tests.workflow_fixture import WorkflowStudioCase, make_png, make_mp4_via_ffmpeg
from draw_studio.generation.parameters import expand_prompt_wildcards, normalize_grab, normalize_job
from draw_studio.generation.studio import Studio
from draw_studio.workflows import video, web_assets
from draw_studio.workflows.engine import WorkflowEngine
from draw_studio.workflows.execution_inputs import StepExecution
from draw_studio.workflows.steps.registry import EXECUTORS


class StudioV3Tests(WorkflowStudioCase):

    # ── 1. SwarmUI-style wildcards ────────────────────────────────────

    def test_expand_prompt_wildcards(self) -> None:
        tpl = "A cyberpunk {girl|samurai|android} in {rainy night|golden sunset}, {json_kept}"
        a = expand_prompt_wildcards(tpl, 42)
        b = expand_prompt_wildcards(tpl, 42)
        self.assertEqual(a, b)
        self.assertIn("{json_kept}", a)
        self.assertNotIn("|", a)
        # Across multiple seeds, we observe multiple variants
        seen = {expand_prompt_wildcards(tpl, s) for s in range(1, 30)}
        self.assertGreaterEqual(len(seen), 3)
        # Escaped braces stay literal
        self.assertEqual(expand_prompt_wildcards(r"literal \{a|b\} text", 7), "literal {a|b} text")

    # ── 2. General Studio Parameter Presets ───────────────────────────

    def test_studio_presets_crud_and_recovery(self) -> None:
        entry, all_p = self.studio.save_studio_preset({
            "name": "我的电影人像",
            "mode": "image",
            "model": "qwen-2.1-bf16",
            "gpu": "A100",
            "width": 1024,
            "height": 1536,
            "steps": 40,
            "cfg": 5.0,
        })
        self.assertTrue(entry["id"].startswith("sp_"))
        self.assertEqual(len(all_p), 1)

        # Recover in a fresh Studio instance
        studio2 = Studio(self.tmp, self.secret, self.colab, self.store, self.log, 600)
        studio2.recover()
        recovered = studio2.studio_presets()
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["name"], "我的电影人像")
        self.assertEqual(recovered[0]["width"], 1024)

        removed, rest = studio2.delete_studio_preset(entry["id"])
        self.assertTrue(removed)
        self.assertEqual(rest, [])
        studio2.shutdown()

    # ── 4. Workflow Definition CRUD ───────────────────────────────────

    def test_workflow_definition_crud(self) -> None:
        listed = self.wf.list_workflows()
        self.assertGreaterEqual(len(listed["builtin"]), 3)
        self.assertEqual(len(listed["step_catalog"]), 7)

        saved, custom = self.wf.save_workflow({
            "name": "测试自定义流程",
            "description": "测试用",
            "steps": [
                {"id": "s1", "type": "llm_script", "name": "脚本", "config": {"scene_count": 2}},
                {"id": "s2", "type": "image_gen", "name": "出图", "config": {"scenes_from": "s1"}},
            ],
        })
        self.assertTrue(saved["id"].startswith("wf_"))
        self.assertEqual(len(custom), 1)
        with self.assertRaises(ValueError):
            self.wf.delete_workflow("builtin:agent-long-video")
        removed, rest = self.wf.delete_workflow(saved["id"])
        self.assertTrue(removed)
        self.assertEqual(rest, [])

    def test_workflow_variables_and_step_positions(self) -> None:
        wf, _ = self.wf.save_workflow({
            "name": "带变量与坐标",
            "variables": {"tone": "冷调", "shots": 3, "ratio": 1.5, "fast": True},
            "steps": [
                {"id": "img", "type": "image_gen", "position": {"x": 10.6, "y": 20},
                 "config": {"prompt_template": "{{topic}} · {{ vars.tone }} · {{vars.shots}} · {{vars.fast}}"}},
            ],
        })
        self.assertEqual(wf["variables"], {"tone": "冷调", "shots": 3, "ratio": 1.5, "fast": True})
        self.assertEqual(wf["steps"][0]["position"], {"x": 11, "y": 20})

        # Persists cleanly across engine reload.
        reloaded = WorkflowEngine(self.tmp, self.studio, self.store, self.log)
        stored = reloaded.get_workflow(wf["id"])
        self.assertIsNotNone(stored)
        self.assertEqual(stored["variables"], wf["variables"])
        self.assertEqual(stored["steps"][0]["position"], {"x": 11, "y": 20})

        # Optional None / empty values are omitted without failing.
        plain, _ = self.wf.save_workflow({
            "name": "无变量无坐标",
            "variables": None,
            "steps": [{"id": "s1", "type": "asset_input", "position": None}],
        })
        self.assertNotIn("variables", plain)
        self.assertNotIn("position", plain["steps"][0])

        # Validation failures for variables and positions.
        too_many = {f"v{i}": i for i in range(33)}
        for bad_vars, pattern in [
            ([], "最多定义 32 个变量"),
            (too_many, "最多定义 32 个变量"),
            ({"1bad": "x"}, "英文字母或下划线开头"),
            ({"a" * 49: "x"}, "英文字母或下划线开头"),
            ({"a": None}, "需要文本"),
            ({"a": "x" * 2001}, "需要文本"),
            ({"a": float("inf")}, "需要文本"),
            ({"a": float("nan")}, "需要文本"),
            ({"a": ["x"]}, "需要文本"),
        ]:
            with self.subTest(bad_vars=type(bad_vars).__name__ if isinstance(bad_vars, dict) and len(bad_vars) > 5 else bad_vars):
                with self.assertRaisesRegex(ValueError, pattern):
                    self.wf.save_workflow({"name": "无效变量", "variables": bad_vars,
                                           "steps": [{"id": "s1", "type": "asset_input"}]})

        with self.assertRaisesRegex(ValueError, "步骤 ID 不能为 vars"):
            self.wf.save_workflow({"name": "保留步骤名", "variables": {"tone": "冷调"},
                                   "steps": [{"id": "vars", "type": "asset_input"}]})

        # Without variables, a legacy step named "vars" stays accepted.
        legacy_vars, _ = self.wf.save_workflow({"name": "旧步骤名", "steps": [{"id": "vars", "type": "asset_input"}]})
        self.assertEqual(legacy_vars["steps"][0]["id"], "vars")

        for bad_pos in (
            {"x": -1, "y": 0},
            {"x": 0, "y": 8001},
            {"x": 10},
            {"x": True, "y": 20},
            {"x": float("nan"), "y": 10},
            {"x": float("inf"), "y": 10},
            [10, 20],
        ):
            with self.subTest(bad_pos=bad_pos):
                with self.assertRaisesRegex(ValueError, "画布坐标必须在 0–8000 之间"):
                    self.wf.save_workflow({"name": "无效坐标",
                                           "steps": [{"id": "s1", "type": "asset_input", "position": bad_pos}]})

        # Run creation, update_run_config preservation/clearing, and template interpolation.
        run = self.wf.create_run({"workflow_id": wf["id"], "topic": "雨夜街头"})
        self.assertEqual(run["workflow"]["variables"], wf["variables"])
        self.assertEqual(run["workflow"]["steps"][0]["position"], {"x": 11, "y": 20})

        # Updating only steps preserves existing variables; explicit {} clears them.
        kept = self.wf.update_run_config(run["id"], {"workflow": {"steps": run["workflow"]["steps"]}})
        self.assertEqual(kept["workflow"]["variables"], wf["variables"])

        self.wf.start_run(run["id"])
        finished = self._wait_run_not_running(run["id"])
        self.assertEqual(finished["status"], "done", finished["error"])
        self.assertEqual(self.colab.uploaded_jobs[-1]["prompt"], "雨夜街头 · 冷调 · 3 · True")

        cleared = self.wf.update_run_config(run["id"], {"workflow": {"steps": run["workflow"]["steps"], "variables": {}}})
        self.assertNotIn("variables", cleared["workflow"])

    # ── 5. Full 7-Step End-to-End Pipeline + Pause/Edit/Resume + Isolation ──

    def test_workflow_step_option_contract(self):
        steps = [
            {"id": "single", "type": "image_gen", "config": {"gpu": "L4"}},
            {"id": "ordered", "type": "image_gen", "config": {"gpu_pool": ["G4", "T4", "G4"]}},
            {"id": "custom", "type": "video_gen", "config": {"gpu": "A100", "gpu_pool": ["L4", "H100"]}},
            {"id": "default", "type": "image_gen"},
            {"id": "join", "type": "video_stitch", "config": {"transition": "none"}},
        ]
        wf, _ = self.wf.save_workflow({"name": "参数契约", "steps": steps})
        single, ordered, custom, default, join = [s["config"] for s in wf["steps"]]
        for cfg, expected in [(single, ["L4"]), (ordered, ["G4", "T4"]), (custom, ["L4", "H100"]), (default, ["A100", "H100"])]:
            self.assertEqual((cfg["gpu"], cfg["gpu_pool"]), (expected[0], expected))
        self.assertEqual(join["transition"], "cut")
        for kind, config in [("image_gen", {"poll_all_proxies": "flase"}), ("video_stitch", {"transition": "unknown"})]:
            with self.assertRaises(ValueError):
                self.wf.create_run({"workflow": {"name": "无效配置", "steps": [{"type": kind, "config": config}]}})
        # Direct API callers can still explicitly order candidates, independent of the editor's dropdown.
        options = {"gpu": "L4", "gpu_pool": [" a100 ", "H100", "a100"], "poll_all_proxies": "false"}
        job = normalize_job({"prompt": "fixture", **options})
        grab = normalize_grab(options)
        self.assertEqual(job["gpu"], "A100")
        self.assertEqual(job["gpu_pool"], grab["gpu_pool"])
        self.assertEqual(grab["gpu_pool"], ["A100", "H100"])
        self.assertEqual((job["poll_rounds"], grab["poll_rounds"]), (1, 2))
        self.assertIs(job["poll_all_proxies"], False)
        self.assertIs(grab["poll_all_proxies"], False)
        self.assertEqual(normalize_grab({"gpu": " l4 ", "gpu_pool": []})["gpu_pool"], ["L4"])

    def test_legacy_workflow_options_reach_worker(self):
        wf, _ = self.wf.save_workflow({"name": "旧版参数", "steps": [
            {"id": "image", "type": "image_gen"}, {"id": "video", "type": "video_gen"},
            {"id": "join", "type": "video_stitch", "enabled": False},
        ]})
        run = self.wf.create_run({"workflow_id": wf["id"], "topic": "fixture"})
        # Write exactly what the previous React form could leave on disk.
        image, clip, join = [s["config"] for s in wf["steps"]]
        image.update(gpu="L4", poll_all_proxies="false")
        clip.pop("offload_mode", None)
        clip.update(gpu="G4", poll_all_proxies="true", auto_offload="false", workflow="t2va")
        join["transition"] = "none"
        self.wf.defs_path.write_text(json.dumps([wf]))
        path = self.wf.runs_dir / run["id"] / "run.json"
        stored = json.loads(path.read_text())
        stored["workflow"] = wf
        path.write_text(json.dumps(stored))

        self.wf = WorkflowEngine(self.tmp, self.studio, self.store, self.log)
        for definition in [self.wf.list_workflows()["custom"][0], self.wf.get_run(run["id"])["workflow"]]:
            image, clip, join = [s["config"] for s in definition["steps"]]
            self.assertEqual(image["gpu_pool"], ["L4"])
            self.assertIs(image["poll_all_proxies"], False)
            self.assertEqual(clip["gpu_pool"], ["G4"])
            self.assertIs(clip["auto_offload"], False)
            self.assertEqual(join["transition"], "cut")
        self.wf.start_run(run["id"])
        finished = self._wait_run_not_running(run["id"])
        self.assertEqual(finished["status"], "done", finished["error"])
        by_mode = {job["mode"]: job for job in self.colab.uploaded_jobs}
        image_job, video_job = by_mode["image"], by_mode["video"]
        self.assertEqual((image_job["runtime_endpoint"], image_job["gpu"], image_job["gpu_pool"]), ("ep-h100", "H100", ["L4"]))
        self.assertIs(image_job["poll_all_proxies"], False)
        self.assertEqual((video_job["runtime_endpoint"], video_job["gpu"], video_job["gpu_pool"]), ("ep-h100", "H100", ["G4"]))
        self.assertIs(video_job["poll_all_proxies"], True)
        self.assertIs(video_job["auto_offload"], False)
        self.assertEqual(video_job["offload_mode"], "none")

    def test_video_node_inherits_gallery_clip_and_character_from_h3_step(self):
        clip = self.tmp / "blocking.mp4"
        make_mp4_via_ffmpeg(clip, dur_s=2)
        clip_id = self.store.save(clip, "video", {})
        character = self.tmp / "character.png"
        character.write_bytes(make_png(color=(220, 10, 100)))
        character_id = self.store.save(character, "image", {})
        sentinel = make_png(color=(20, 70, 50))
        self.studio.set_ref("first", sentinel, "user")
        run = self.wf.create_run({"topic": "follow the turn", "workflow": {"name": "动作参考", "steps": [
            {"id": "character", "type": "asset_input", "config": {"round_ids": [character_id]}},
            {"id": "prompt", "type": "h3_prompt", "config": {"workflow": "ref2va", "video_round_id": clip_id,
             "video_task": "motion", "extra_ref_sources": ["character"]}},
            {"id": "video", "type": "video_gen", "config": {"workflow": "ref2va", "prompts_from": "prompt"}},
        ]}})
        uploads = {}
        def record(session, path, dest):
            uploads[dest] = path.read_bytes()
        with mock.patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "follow the turn"}) as writer, \
             mock.patch.object(self.colab, "upload_file", side_effect=record):
            self.wf.start_run(run["id"])
            finished = self._wait_run_not_running(run["id"])
        self.assertEqual(finished["status"], "done", finished["error"])
        self.assertEqual(writer.call_args.kwargs["video_task"], "motion")
        self.assertEqual(writer.call_args.kwargs["override_images"], [("<Picture 1>", character.read_bytes())])
        self.assertEqual(uploads["content/reference_video.mp4"], clip.read_bytes())
        self.assertEqual(uploads["content/reference.bin"], character.read_bytes())
        self.assertEqual(json.loads(uploads["content/job.json"])["workflow"], "ref2va")
        self.assertEqual(self.studio.ref_blobs(), [sentinel])
        self.assertIsNone(self.studio.refs_report()["video"])
        self.store.delete([clip_id])
        self.wf.start_run(run["id"], from_step_id="video", single_step=True)
        stale = self._wait_run_not_running(run["id"])
        self.assertEqual(stale["step_states"]["video"]["status"], "error")
        self.assertIn("已移除", stale["step_states"]["video"]["error"])

    def test_video_steps_chain_upstream_clips_by_scene(self):
        clip = self.tmp / "source.mp4"
        make_mp4_via_ffmpeg(clip, dur_s=2)
        self.colab._mp4 = clip.read_bytes()
        scenes = [{"index": i, "title": title, "video_prompt": title} for i, title in [(4, "turn"), (9, "walk")]]
        steps = [
            {"id": "outline", "type": "llm_script"},
            {"id": "originals", "type": "video_gen", "config": {"workflow": "t2va", "scenes_from": "outline"}},
            {"id": "reverse", "type": "llm_script"},
            {"id": "retouch", "type": "h3_prompt", "config": {"workflow": "ref2va", "scenes_from": "reverse",
             "video_from": "originals", "video_task": "edit"}},
            {"id": "edited", "type": "video_gen", "config": {"workflow": "ref2va", "prompts_from": "retouch"}},
            {"id": "next", "type": "video_gen", "config": {"workflow": "ref2va", "video_from": "edited", "video_task": "continue"}},
        ]
        run = self.wf.create_run({"topic": "follow her", "workflow": {"name": "逐镜续拍", "steps": steps[::-1]}})
        with mock.patch.dict(EXECUTORS, llm_script=lambda engine, task: {"scenes": scenes if task.step["id"] == "outline" else scenes[::-1]}), \
             mock.patch.object(self.studio, "write_prompt_rich", return_value={"prompt": "change the coat"}):
            self.wf.start_run(run["id"])
            done = self._wait_run_not_running(run["id"])
        self.assertEqual(done["status"], "done", done["error"])
        outputs = {sid: state["output"] for sid, state in done["step_states"].items()}
        inputs = [item["video_round_id"] for item in outputs["retouch"]["items"]]
        self.assertEqual(inputs, outputs["originals"]["round_ids"][::-1])
        self.assertEqual([item["scene_index"] for item in outputs["next"]["items"]], [9, 4])
        jobs = self.colab.uploaded_jobs
        self.assertEqual([(j["video_task"], j["video_round_id"]) for j in jobs[2:]],
                         [("edit", rid) for rid in inputs] + [("continue", rid) for rid in outputs["edited"]["round_ids"]])
        self.assertFalse(self.studio.refs_report()["video"])

    def test_removing_a_referenced_video_step_keeps_the_saved_workflow(self):
        original = {"id": "original", "type": "video_gen"}
        for consumer in ("h3_prompt", "video_gen"):
            with self.subTest(consumer=consumer):
                follow = {"id": "next", "type": consumer, "config": {
                    "workflow": "ref2va", "video_from": "original", "video_task": "continue",
                }}
                run = self.wf.create_run({"workflow": {"name": "续拍", "steps": [original, follow]}})
                for invalid in ([follow], [{**original, "type": "image_gen"}, follow]):
                    with self.assertRaisesRegex(ValueError, "上游视频步骤 original"):
                        self.wf.update_run_config(run["id"], {"workflow": {"steps": invalid}})
                    self.assertEqual(self.wf.get_run(run["id"])["workflow"], run["workflow"])

                edited = self.wf.update_run_config(run["id"], {"workflow": {
                    "steps": [follow, {**original, "type": "video_stitch"}],
                }})
                self.assertEqual(edited["workflow"]["steps"][0]["config"]["video_from"], "original")

    def test_failed_stitch_cleans_partial_files(self) -> None:
        run = self.wf.create_run({"workflow_id": "builtin:agent-long-video"})
        step = {"id": "final_cut", "type": "video_stitch", "config": {"clip_round_ids": ["001"]}}
        staged = []

        def fail(_clips, output, thumb, **_kwargs):
            for path in (output, thumb):
                path.write_bytes(b"partial")
                staged.append(path)
            raise RuntimeError("interrupted stitch")

        with mock.patch.object(self.wf.store, "media_path", return_value=("video", self.tmp / "clip.mp4")), \
             mock.patch.object(video, "stitch_videos", side_effect=fail), self.assertRaisesRegex(RuntimeError, "interrupted stitch"):
            self.wf._run_step(StepExecution(run, step))
        self.assertFalse(any(path.exists() for path in staged))
        self.assertEqual(self.wf.get_run(run["id"])["assets"], [])

    def test_full_7_step_agent_pipeline_and_tab_ref_isolation(self) -> None:
        # Put a sentinel user reference in Tab 1/2 to guarantee workflows NEVER touch it!
        tab1_sentinel = make_png(64, 64, (255, 0, 0))
        self.studio.set_ref("first", tab1_sentinel, "user-tab1")

        # Create run from the full 7-step built-in template
        run = self.wf.create_run({
            "workflow_id": "builtin:agent-long-video",
            "topic": "雨夜街头机械伞短片",
        })
        run_id = run["id"]

        # Upload character sheet asset to step 1 (character_assets)
        char_png = make_png(256, 256, (10, 200, 120))
        up = self.wf.upload_asset(run_id, char_png, step_id="character_assets", label="char")
        self.assertTrue(up["asset"]["filename"].startswith("char_"))

        # Customize workflow: 2 scenes, direct webpage URL on web_refs, pause ONLY after script & keyframes
        run = self.wf.get_run(run_id)
        for st in run["workflow"]["steps"]:
            if st["id"] == "script":
                st["config"]["scene_count"] = 2
                st["pause_after"] = True
            elif st["id"] == "web_refs":
                st["config"]["url"] = "https://mock-models.example/clay"
                st["config"]["max_images"] = 1
                st["pause_after"] = False
            elif st["id"] == "keyframes":
                st["pause_after"] = True
            elif st["id"] == "h3_prompts":
                st["pause_after"] = False
        self.wf.update_run_config(run_id, {"workflow": run["workflow"]})

        # Mock model gateway, web fetch, and stitch_videos (unless real ffmpeg tested separately)
        fake_storyboard = json.dumps({
            "title": "雨夜霓虹",
            "style_bible": "赛博朋克胶片质感",
            "scenes": [
                {
                    "index": 1, "title": "巷口登场", "duration_s": 5,
                    "search_query": "white clay standing pose",
                    "keyframe_prompt": "图1姿态白模融合图2人设，雨夜霓虹巷口",
                    "video_prompt": "缓慢推镜头，雨滴落在透明伞面",
                    "audio_notes": "淅沥雨声与霓虹电流声",
                },
                {
                    "index": 2, "title": "回头凝望", "duration_s": 5,
                    "search_query": "white clay look back pose",
                    "keyframe_prompt": "图1回眸白模融合图2人设，远处飞船升空",
                    "video_prompt": "镜头环绕至侧面特写，主角回头微笑",
                    "audio_notes": "远处飞船低鸣与柔和合成器配乐",
                },
            ],
        }, ensure_ascii=False)

        white_model_png = make_png(320, 320, (230, 230, 230))
        mock_html = b'<html><title>Clay</title><body><img src="https://mock-models.example/clay_01.png" alt="white clay pose"></body></html>'

        def fake_fetch(url: str, **kwargs):
            if url.endswith(".png"):
                return white_model_png, "image/png", url
            return mock_html, "text/html", url

        def fake_model_chat(messages, **kwargs):
            sys_txt = messages[0]["content"]
            if "分镜" in sys_txt:
                return fake_storyboard, "fixture-model"
            if "筛选" in sys_txt:
                return '{"selected": [0]}', "fixture-model"
            # MiniMax-H3 prompt rewriter
            return (
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                "integrated_multimodal_description: [Shot 1] Cinematic rain scene.\n"
                "overall_soundscape: Gentle rain hitting umbrella.\n"
                "non_diegetic_music: Soft ambient synth."
            ), "fixture-model"

        def fake_stitch(clip_paths, out_mp4: Path, out_thumb: Path | None = None, **kwargs):
            self.assertEqual(len(clip_paths), 2)
            out_mp4.write_bytes(b"\x00\x00\x00\x20ftypisom" + (b"\x01" * 4096))
            if out_thumb:
                out_thumb.write_bytes(b"\xff\xd8\xff" + (b"\x00" * 200))
                assets = self.wf.get_run(run_id)["assets"]
                self.assertNotIn(out_thumb.name, [asset["filename"] for asset in assets])
            self.assertIsNone(self.wf.asset_path(run_id, out_mp4.name))
            return {"duration_s": 9.65, "clip_count": 2, "width": 1280, "height": 768, "fps": 24, "transition": "fade"}

        def fake_write_prompt_rich(text, **kwargs):
            imgs = kwargs.get("override_images") or []
            return {
                "prompt": (
                    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                    "integrated_multimodal_description: [Shot 1] Cinematic rain scene.\n"
                    "overall_soundscape: Gentle rain hitting umbrella.\n"
                    "non_diegetic_music: Soft ambient synth."
                ),
                "model": "fixture-model",
                "format": "H3 三段式 (I2VA · 看首帧)",
                "images_used": len(imgs),
            }

        with mock.patch.object(self.studio, "call_llm", side_effect=fake_model_chat), \
             mock.patch.object(self.studio, "write_prompt_rich", side_effect=fake_write_prompt_rich), \
             mock.patch.object(web_assets, "fetch_public_bytes", side_effect=fake_fetch), \
             mock.patch.object(video, "stitch_videos", side_effect=fake_stitch):

            # Phase 1: Start -> pauses after `script`
            self.wf.start_run(run_id)
            r1 = self._wait_run_not_running(run_id)
            self.assertEqual(r1["status"], "paused")
            self.assertEqual(r1["step_states"]["character_assets"]["status"], "done")
            self.assertEqual(r1["step_states"]["script"]["status"], "done")
            self.assertEqual(len(r1["step_states"]["script"]["output"]["scenes"]), 2)

            # Human edits Scene 1 keyframe_prompt while paused!
            edited_scenes = list(r1["step_states"]["script"]["output"]["scenes"])
            edited_scenes[0]["keyframe_prompt"] = "人工微调：图1白模姿态 + 图2人设，特写雨夜霓虹"
            self.wf.update_step_output(run_id, "script", {"scenes": edited_scenes})

            # Phase 2: Resume -> runs web_refs + keyframes (2 scenes) -> pauses after keyframes
            self.wf.start_run(run_id)
            r2 = self._wait_run_not_running(run_id)
            self.assertEqual(r2["status"], "paused")
            self.assertEqual(r2["step_states"]["web_refs"]["output"]["count"], 1)
            kf_out = r2["step_states"]["keyframes"]["output"]
            self.assertEqual(kf_out["count"], 2)
            self.assertIn("人工微调", kf_out["items"][0]["prompt"])
            # Each keyframe job received BOTH web white-model image + character sheet (2 refs!)
            self.assertEqual(kf_out["items"][0]["ref_count"], 2)
            self.assertEqual(self.colab.uploaded_ref_counts[:2], [2, 2])

            # Phase 3: Resume -> runs h3_prompts -> clips (2 videos) -> final_cut (stitch) -> DONE!
            self.wf.start_run(run_id)
            r3 = self._wait_run_not_running(run_id)
            self.assertEqual(r3["status"], "done")
            self.assertEqual(r3["step_states"]["h3_prompts"]["output"]["count"], 2)
            self.assertEqual(r3["step_states"]["h3_prompts"]["output"]["items"][0]["images_used"], 1)
            self.assertEqual(r3["step_states"]["clips"]["output"]["count"], 2)
            final_rid = r3["step_states"]["final_cut"]["output"]["final_round_id"]
            self.assertTrue(self.store.valid_id(final_rid))
            final_meta = self.store.get(final_rid)
            self.assertEqual(final_meta["kind"], "video")
            self.assertEqual(final_meta["workflow_run_id"], run_id)
            self.assertEqual(len(final_meta["source_rounds"]), 2)

            # Single-step retry on `h3_prompts` should only re-run `h3_prompts`, preserving `script` & `keyframes`
            self.wf.start_run(run_id, from_step_id="h3_prompts", single_step=True)
            r4 = self._wait_run_not_running(run_id)
            self.assertEqual(r4["step_states"]["h3_prompts"]["status"], "done")
            self.assertEqual(r4["step_states"]["keyframes"]["output"]["count"], 2)

        # Verify Tab 1/2 user sentinel reference is 100% untouched!
        self.assertEqual(self.studio.ref_blobs(), [tab1_sentinel])

    # ── 6. Real FFmpeg Stitch Integration Test (when ffmpeg is installed) ─

    def test_real_ffmpeg_stitch_if_available(self) -> None:
        if not video.ffmpeg_available():
            self.skipTest("ffmpeg not installed in this local test environment")
        c1 = self.tmp / "c1.mp4"
        c2 = self.tmp / "c2.mp4"
        out_mp4 = self.tmp / "stitched.mp4"
        out_thumb = self.tmp / "stitched.jpg"
        # Clip 1 has audio, Clip 2 has NO audio — verify auto silent-track normalization + xfade!
        make_mp4_via_ffmpeg(c1, color="red", dur_s=1.2, with_audio=True)
        make_mp4_via_ffmpeg(c2, color="green", dur_s=1.2, with_audio=False)
        info = video.stitch_videos(
            [c1, c2], out_mp4, out_thumb,
            target_width=320, target_height=240, fps=24, transition="fade", fade_s=0.3,
        )
        self.assertTrue(out_mp4.exists() and out_mp4.stat().st_size > 2048)
        self.assertTrue(out_thumb.exists() and out_thumb.stat().st_size > 200)
        self.assertEqual(info["clip_count"], 2)
        self.assertGreater(info["duration_s"], 1.5)
        self.assertEqual(info["transition"], "fade")
        cuts = []
        for value in ("cut", "none"):
            cut = video.stitch_videos([c1, c2], self.tmp / f"{value}.mp4", target_width=320, target_height=240,
                                      fps=24, transition=value, fade_s=0.3)
            self.assertEqual(cut["transition"], "cut")
            self.assertGreater(cut["duration_s"], info["duration_s"] + 0.2)
            cuts.append(cut["duration_s"])
        self.assertAlmostEqual(*cuts, delta=1 / 24)

    # ── 7. Live HTTP API Integration Test (app.Handler) ───────────────

    def test_http_api_presets_and_workflows(self) -> None:
        import urllib.request
        from app import create_app
        from tests.http_fixture import serving
        from draw_studio.runtime import Runtime

        runtime = Runtime(self.tmp, self.secret, self.log, self.colab, self.store, self.studio, self.wf)
        with serving(create_app(root=self.tmp, services=runtime)) as base:
            def req(method: str, path: str, body: dict | bytes | None = None, ctype: str = "application/json"):
                headers = {"Authorization": "Bearer " + self.secret["token"]}
                raw = None
                if isinstance(body, dict):
                    raw = json.dumps(body).encode("utf-8")
                    headers["Content-Type"] = "application/json"
                elif isinstance(body, bytes):
                    raw = body
                    headers["Content-Type"] = ctype
                r = urllib.request.Request(base + path, data=raw, method=method, headers=headers)
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return resp.status, resp.read(), resp.headers.get("Content-Type", "")

            # /healthz exposes busy / queue_len / workflow_running (non-sensitive deploy guard)
            r_hz = urllib.request.urlopen(base + "/healthz", timeout=10)
            hz = json.loads(r_hz.read())
            self.assertEqual(hz["ok"], True)
            self.assertEqual(hz["busy"], False)
            self.assertEqual(hz["queue_len"], 0)
            self.assertEqual(hz["workflow_running"], False)

            # /api/config exposes studio_presets, workflow_step_catalog, video_offload_modes, ffmpeg_available
            code, raw, _ = req("GET", "/api/config")
            self.assertEqual(code, 200)
            cfg = json.loads(raw)
            self.assertEqual(cfg["version"], hz["version"])
            self.assertIn("studio_presets", cfg)
            self.assertEqual(len(cfg["video_offload_modes"]), 4)
            self.assertEqual(len(cfg["workflow_step_catalog"]), 7)

            # /api/presets CRUD
            code, raw, _ = req("POST", "/api/presets", {"name": "API 测试预设", "mode": "image", "width": 768, "height": 1152})
            self.assertEqual(code, 200)
            pid = json.loads(raw)["preset"]["id"]
            code, raw, _ = req("DELETE", f"/api/presets/{pid}")
            self.assertEqual(code, 200)

            # /api/workflows + runs + asset upload/fetch/delete
            code, raw, _ = req("GET", "/api/workflows")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(json.loads(raw)["builtin"]), 3)

            code, raw, _ = req("POST", "/api/workflows", {
                "name": "API 变量模板",
                "variables": {"tone": "霓虹", "count": 2},
                "steps": [{"id": "s1", "type": "asset_input", "position": {"x": 64.4, "y": 128}}],
            })
            self.assertEqual(code, 200)
            tpl = json.loads(raw)["workflow"]
            self.assertEqual(tpl["variables"], {"tone": "霓虹", "count": 2})
            self.assertEqual(tpl["steps"][0]["position"], {"x": 64, "y": 128})
            code, _, _ = req("DELETE", f"/api/workflows/{tpl['id']}")
            self.assertEqual(code, 200)

            code, raw, _ = req("POST", "/api/workflows/runs", {"workflow_id": "builtin:agent-long-video", "topic": "API 测试短片"})
            self.assertEqual(code, 201)
            rid = json.loads(raw)["run"]["id"]

            png = make_png(128, 128)
            code, raw, _ = req("POST", f"/api/workflows/runs/{rid}/assets?step_id=character_assets", png, ctype="image/png")
            self.assertEqual(code, 200)
            fname = json.loads(raw)["asset"]["filename"]

            code, img_raw, img_ct = req("GET", f"/api/workflows/runs/{rid}/assets/{fname}")
            self.assertEqual(code, 200)
            self.assertEqual(img_ct, "image/png")
            self.assertEqual(img_raw, png)

            code, _, _ = req("DELETE", f"/api/workflows/runs/{rid}/assets/{fname}")
            self.assertEqual(code, 200)

            code, _, _ = req("DELETE", f"/api/workflows/runs/{rid}")
            self.assertEqual(code, 200)

    # ── 8. Universal Model-Agnostic Memory & Offload Planner ──────────

    def test_video_offload_mode_and_worker_resolver(self) -> None:
        from draw_studio.colab import h3_execution

        hook = mock.Mock()
        module = types.SimpleNamespace(requires_grad_=mock.Mock(return_value="module"))
        with mock.patch.dict(sys.modules, {
            "torch": types.SimpleNamespace(device=str),
            "diffusers.hooks": types.SimpleNamespace(apply_group_offloading=hook),
        }), mock.patch.object(h3_execution, "disk_origin", return_value=False):
            h3_execution.install_group(module, "transformer", "disk", self.tmp)
        self.assertEqual(hook.call_args.kwargs["offload_to_disk_path"], str(self.tmp / "transformer"))
        self.assertEqual(module._h3_backing_kind, "group_files")

        j_auto = normalize_job({"mode": "video", "prompt": "test"})
        self.assertEqual(j_auto["offload_mode"], "auto")
        self.assertTrue(j_auto["auto_offload"])

        j_group = normalize_job({"mode": "video", "prompt": "test", "offload_mode": "group"})
        self.assertEqual(j_group["offload_mode"], "group")
        self.assertTrue(j_group["auto_offload"])

        j_legacy_off = normalize_job({"mode": "video", "prompt": "test", "auto_offload": False})
        self.assertEqual(j_legacy_off["offload_mode"], "none")
        self.assertFalse(j_legacy_off["auto_offload"])

    def test_h3_prompt_normalizes_chinese_alignment_headers(self) -> None:
        from draw_studio.workflows.prompt_rules import build_rewrite_prompt, normalize_h3_prompt

        sys_p, _, _ = build_rewrite_prompt("雨夜灯笼", mode="video", workflow="fl2va", num_frames=124, eff_refs=1)
        self.assertIn("NEVER translate the alignment header line into Chinese", sys_p)

        # Localized Chinese I2VA headers observed in R1A
        bad_i2va = (
            "<Picture 1> 是视频在 0.00 秒处的首帧，完整参考其画面。\n"
            "对于目标视频，在视频的 0.00 秒处，<Picture 1>（出自 [Shot 1]）被完全参考。\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic harbor.\n"
            "overall_soundscape: Gentle waves.\n"
            "non_diegetic_music: Sparse piano."
        )
        norm_i2va = normalize_h3_prompt(bad_i2va, workflow="fl2va", num_frames=124, has_first_image=True, has_last_image=False)
        self.assertTrue(
            norm_i2va.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\nintegrated_multimodal_description:"),
            norm_i2va,
        )

        # Valid English header is preserved verbatim
        self.assertEqual(
            normalize_h3_prompt(norm_i2va, workflow="fl2va", num_frames=124, has_first_image=True, has_last_image=False),
            norm_i2va,
        )

        # FL2VA localized Chinese header normalizes with duration formatted to 2 decimals
        bad_fl2va = "参考图与目标视频对齐：首帧 0.00 秒，尾帧 5.38 秒。\n\nintegrated_multimodal_description: [Shot 1] Morph smoothly."
        norm_fl2va = normalize_h3_prompt(bad_fl2va, workflow="fl2va", num_frames=124, has_first_image=True, has_last_image=True)
        self.assertTrue(
            norm_fl2va.startswith("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark"),
            norm_fl2va,
        )

        # Plain text without H3 structure is untouched
        self.assertEqual(normalize_h3_prompt("The camera tracks low.", workflow="fl2va", has_first_image=True), "The camera tracks low.")

        # _exec_h3_prompt applies normalize_h3_prompt to model output
        kf_id = self.store.save(self.tmp / "kf.png" if (self.tmp / "kf.png").exists() else (lambda p: (p.write_bytes(make_png()), p)[1])(self.tmp / "kf.png"), "image", {})
        run = self.wf.create_run({
            "topic": "harbor",
            "workflow": {
                "name": "H3 header norm",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 1}},
                    {"id": "keyframes", "type": "image_gen"},
                    {"id": "h3_prompts", "type": "h3_prompt", "config": {"scenes_from": "script", "keyframe_from": "keyframes", "workflow": "fl2va"}},
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {"scenes": [{"index": 1, "title": "Shot 1", "video_prompt": "推镜头"}]})
        self.wf.update_step_output(run["id"], "keyframes", {"items": [{"scene_index": 1, "round_id": kf_id}], "round_ids": [kf_id]})
        with mock.patch.object(self.studio, "write_prompt_rich", return_value={"prompt": bad_i2va, "format": "H3", "images_used": 1}):
            self.wf.start_run(run["id"], from_step_id="h3_prompts", single_step=True)
            done = self._wait_run_not_running(run["id"])
        self.assertEqual(done["status"], "done", done["error"])
        self.assertTrue(
            done["step_states"]["h3_prompts"]["output"]["items"][0]["video_prompt"].startswith(
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
            )
        )

    def test_image_and_video_gen_enqueue_include_workflow_run_and_step_ids(self) -> None:
        run = self.wf.create_run({
            "topic": "harbor",
            "workflow": {
                "name": "Step Job Attribution",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 1}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script"}},
                    {
                        "id": "h3_prompts",
                        "type": "h3_prompt",
                        "config": {"scenes_from": "script", "keyframe_from": "keyframes", "workflow": "i2va"},
                    },
                    {
                        "id": "videos",
                        "type": "video_gen",
                        "config": {"workflow": "i2va", "prompts_from": "h3_prompts", "keyframe_from": "keyframes"},
                    },
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {
            "scenes": [
                {
                    "index": 1,
                    "title": "Shot 1",
                    "image_prompt": "harbor lantern",
                    "video_prompt": "slow pan across glowing lantern",
                }
            ]
        })

        seen_payloads: list[dict] = []
        orig_enqueue = self.studio.enqueue_with_refs

        def spy_enqueue(payload, ref_blobs=None, last_ref=None, **kwargs):
            seen_payloads.append(dict(payload))
            return orig_enqueue(payload, ref_blobs=ref_blobs, last_ref=last_ref, **kwargs)

        with mock.patch.object(
            self.studio,
            "write_prompt_rich",
            return_value={
                "prompt": "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\nSlow pan across glowing lantern.",
                "format": "H3",
                "images_used": 1,
            },
        ), mock.patch.object(self.studio, "enqueue_with_refs", side_effect=spy_enqueue):
            self.wf.start_run(run["id"], from_step_id="keyframes")
            done = self._wait_run_not_running(run["id"])

        self.assertEqual(done["status"], "done", done["error"])
        self.assertEqual(len(seen_payloads), 2)
        self.assertEqual(seen_payloads[0].get("mode"), "image")
        self.assertEqual(seen_payloads[0].get("workflow_run_id"), run["id"])
        self.assertEqual(seen_payloads[0].get("workflow_step_id"), "keyframes")
        self.assertEqual(seen_payloads[1].get("mode"), "video")
        self.assertEqual(seen_payloads[1].get("workflow_run_id"), run["id"])
        self.assertEqual(seen_payloads[1].get("workflow_step_id"), "videos")

    def test_video_stitch_fails_explicitly_with_missing_clip_ids(self) -> None:
        """W1-P1-23: video_stitch fails listing missing clip IDs instead of silently shortening."""
        v1 = self.store.save(self.tmp / "c1.mp4" if (self.tmp / "c1.mp4").exists() else self._make_tiny_mp4("c1.mp4"), "video", {"prompt": "clip1"})
        run = self.wf.create_run({
            "topic": "Missing clip",
            "workflow": {
                "name": "Missing Clip Stitch",
                "steps": [
                    {"id": "stitch", "type": "video_stitch", "config": {"clips_from": [], "clip_round_ids": [v1, "9999", "8888"]}},
                ],
            },
        })
        self.wf.start_run(run["id"])
        after = self._wait_run_not_running(run["id"])
        self.assertEqual(after["status"], "error")
        self.assertIn("9999", after["step_states"]["stitch"]["error"])
        self.assertIn("8888", after["step_states"]["stitch"]["error"])

    def test_upload_asset_rejects_truncated_jpeg(self) -> None:
        """W1-P2-02: validate_upload_image runs bounded img.load() so truncated JPEGs are rejected."""
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 80, 40)).save(buf, format="JPEG", quality=90)
        full_jpeg = buf.getvalue()
        truncated_jpeg = full_jpeg[: len(full_jpeg) // 2]
        run = self.wf.create_run({
            "topic": "Truncated JPEG",
            "workflow": {"name": "Upload", "steps": [{"id": "assets", "type": "asset_input"}]},
        })
        with self.assertRaises(ValueError):
            self.wf.upload_asset(run["id"], truncated_jpeg, step_id="assets", label="trunc")

    def test_legacy_scene_index_and_v010_rollback_fields_preserved(self) -> None:
        """W1-P2-03: scene_index='' normalizes to None; disk lint/pose_guard/scene_lock survive round-trip."""
        from draw_studio.workflows.definitions import normalize_workflow_def

        wf = normalize_workflow_def({
            "name": "Empty Scene Index",
            "steps": [{"id": "ig", "type": "image_gen", "config": {"scene_index": ""}}],
        })
        self.assertIsNone(wf["steps"][0]["config"]["scene_index"])

        run = self.wf.create_run({
            "topic": "Legacy v0.10.0",
            "workflow": {
                "name": "Rollback",
                "steps": [
                    {"id": "ig", "type": "image_gen"},
                    {"id": "hp", "type": "h3_prompt", "config": {"keyframe_from": "ig"}},
                ],
            },
        })
        # Inject v0.10.0 legacy fields directly onto run.json on disk.
        run_path = self.wf._run_file(run["id"])
        raw = json.loads(run_path.read_text(encoding="utf-8"))
        raw["workflow"]["steps"][0]["config"]["lint"] = {"enabled": True, "block": False}
        raw["workflow"]["steps"][0]["config"]["pose_guard"] = {"enabled": True}
        raw["workflow"]["steps"][0]["config"]["scene_index"] = ""
        raw["workflow"]["steps"][1]["config"]["scene_lock"] = {"enabled": True, "source": "first_frame"}
        run_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

        loaded = self.wf.get_run(run["id"])
        self.assertIsNone(loaded["workflow"]["steps"][0]["config"]["scene_index"])
        self.assertEqual(loaded["workflow"]["steps"][0]["config"]["lint"], {"enabled": True, "block": False})
        self.assertEqual(loaded["workflow"]["steps"][0]["config"]["pose_guard"], {"enabled": True})
        self.assertEqual(loaded["workflow"]["steps"][1]["config"]["scene_lock"], {"enabled": True, "source": "first_frame"})

        updated = self.wf.update_run_config(run["id"], {"topic": "Updated Topic", "workflow": loaded["workflow"]})
        self.assertEqual(updated["workflow"]["steps"][0]["config"]["lint"], {"enabled": True, "block": False})
        self.assertEqual(updated["workflow"]["steps"][0]["config"]["pose_guard"], {"enabled": True})
        self.assertEqual(updated["workflow"]["steps"][1]["config"]["scene_lock"], {"enabled": True, "source": "first_frame"})

    def test_multi_scene_video_reference_requires_exact_match_unless_auto_chain(self) -> None:
        """W1-P2-04: Multi-scene video_reference fails on missing scene unless allow_previous_fallback=True."""
        from draw_studio.workflows.steps import video_reference

        shots = {
            1: {"scene_index": 1, "round_id": "001"},
            2: {"scene_index": 2, "round_id": "002"},
        }
        cfg = {"workflow": "ref2va", "video_task": "edit"}
        self.assertEqual(video_reference(cfg, shots, 2)["video_round_id"], "002")
        with self.assertRaises(ValueError):
            video_reference(cfg, shots, 3)
        self.assertEqual(video_reference(cfg, shots, 3, allow_previous_fallback=True)["video_round_id"], "002")

    def test_workflow_restart_reconciles_persisted_scene_jobs_without_duplicate_enqueue(self) -> None:
        """W1-P1-08: Persisted per-scene job_id reconciles queued/gallery results on restart without duplicate GPU jobs."""
        run = self.wf.create_run({
            "topic": "Restart dedup",
            "workflow": {
                "name": "Restart Dedup",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 2}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script"}},
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {
            "scenes": [
                {"index": 1, "title": "S1", "keyframe_prompt": "harbor dawn"},
                {"index": 2, "title": "S2", "keyframe_prompt": "harbor dusk"},
            ],
        })

        submitted_prompts: list[str] = []
        created_jobs: dict[str, dict] = {}

        def fake_enqueue(payload, ref_blobs=None, last_ref=None, *, reservation):
            jid = reservation.job_id
            submitted_prompts.append(payload["prompt"])
            created_jobs[jid] = {"id": jid, "status": "queued", "payload": dict(payload)}
            return [{"id": jid}]

        call_no = {"n": 0}

        def crash_on_second_wait(jid, *, cancel_check=None, timeout=7200):
            call_no["n"] += 1
            if call_no["n"] == 1:
                # Scene 1 completes and saves to gallery.
                p = self.tmp / f"{jid}.png"
                p.write_bytes(make_png(128, 128, (30, 60, 90)))
                rid = self.store.save(p, "image", {"prompt": "harbor dawn", "job_id": jid})
                created_jobs[jid].update(status="done", round_id=rid, seed=11)
                return dict(created_jobs[jid])
            if call_no["n"] == 2:
                # Simulate crash while Scene 2's job is still running in queue!
                created_jobs[jid]["status"] = "running"
                raise RuntimeError("simulated crash during wait")
            # On resume, Scene 2 attaches to the existing job and finishes without re-enqueuing!
            p = self.tmp / f"{jid}.png"
            p.write_bytes(make_png(128, 128, (90, 60, 30)))
            rid = self.store.save(p, "image", {"prompt": "harbor dusk", "job_id": jid})
            created_jobs[jid].update(status="done", round_id=rid, seed=22)
            return dict(created_jobs[jid])

        with mock.patch.object(self.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
             mock.patch.object(self.studio, "wait_for_job", side_effect=crash_on_second_wait), \
             mock.patch.object(self.studio, "find_job", side_effect=lambda jid: created_jobs.get(jid)):
            self.wf.start_run(run["id"], from_step_id="keyframes")
            failed = self._wait_run_not_running(run["id"])
            self.assertEqual(failed["status"], "error")
            self.assertEqual(len(submitted_prompts), 2)

            # Emulate server crash recovery leaving the running step paused/pending with persisted scene_jobs.
            with self.wf._lock:
                raw_run = self.wf._read_run_locked(run["id"], sync_shots=False)
                raw_run["status"] = "running"
                raw_run["step_states"]["keyframes"]["status"] = "running"
                self.wf._write_run_locked(raw_run)
            self.wf._recover_interrupted_runs()
            recovered = self.wf.get_run(run["id"])
            self.assertEqual(recovered["status"], "paused")
            self.assertEqual(recovered["step_states"]["keyframes"]["status"], "pending")
            self.assertIn("1:1", recovered["step_states"]["keyframes"].get("scene_jobs", {}))
            self.assertIn("2:2", recovered["step_states"]["keyframes"].get("scene_jobs", {}))

            # Resume: Scene 1 reuses saved gallery round & Scene 2 attaches to running job -> ZERO duplicate enqueues!
            self.wf.start_run(run["id"])
            done = self._wait_run_not_running(run["id"])
            self.assertEqual(done["status"], "done", done["error"])
            self.assertEqual(len(submitted_prompts), 2)
            self.assertEqual(done["step_states"]["keyframes"]["output"]["count"], 2)

    def test_w2a_p1_05_scene_job_preallocated_before_queue_admission_eliminates_enospc_dup(self) -> None:
        """W2A-P1-05: Preallocating job_id/fingerprint before queue admission prevents duplicate submissions on ENOSPC."""
        import errno

        run = self.wf.create_run({
            "topic": "Prealloc dedup",
            "workflow": {
                "name": "Prealloc Dedup",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 1}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script"}},
                    {"id": "videos", "type": "video_gen", "config": {"workflow": "t2va", "scenes_from": "script"}},
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {
            "scenes": [{"index": 1, "title": "S1", "keyframe_prompt": "dawn sea", "video_prompt": "gentle waves"}],
        })

        # 1. ENOSPC during pre-admission scene_jobs persistence fails BEFORE admitting any Studio job!
        with mock.patch.object(self.studio, "_start_runner_locked", return_value=None), \
             mock.patch.object(self.wf, "_record_step_scene_job", side_effect=OSError(errno.ENOSPC, "No space left")):
            with self.assertRaises(OSError):
                self.wf._run_step(StepExecution(self.wf.get_run(run["id"]), run["workflow"]["steps"][1]))
            with self.assertRaises(OSError):
                self.wf._run_step(StepExecution(self.wf.get_run(run["id"]), run["workflow"]["steps"][2]))
        with self.studio._lock:
            self.assertEqual(len(self.studio._queue), 0)

        # 2. Real Studio enqueue_with_refs commits the EXACT preallocated job_id already persisted in scene_jobs;
        #    injecting ENOSPC on post-completion recording then repeating reconciles with ZERO duplicate enqueues!
        orig_record = self.wf._record_step_scene_job
        orig_enqueue = self.studio.enqueue_with_refs
        submitted_image_jids: list[str] = []
        record_calls = {"n": 0}

        def spy_submission(payload, **kwargs):
            submitted_image_jids.append(kwargs["reservation"].job_id)
            with mock.patch.object(self.studio, "_start_runner_locked", return_value=None):
                return orig_enqueue(payload, **kwargs)

        def fail_second_record(rid, sid, key, entry):
            record_calls["n"] += 1
            if record_calls["n"] == 2:
                raise OSError(errno.ENOSPC, "No space left after completion")
            return orig_record(rid, sid, key, entry)

        def fake_wait(jid, *, cancel_check=None, timeout=7200):
            p = self.tmp / f"{jid}.png"
            p.write_bytes(make_png(128, 128, (40, 80, 120)))
            rid = self.store.save(p, "image", {"prompt": "dawn sea", "job_id": jid})
            return {"id": jid, "status": "done", "round_id": rid, "seed": 42}

        with mock.patch.object(self.studio, "enqueue_with_refs", side_effect=spy_submission), \
             mock.patch.object(self.studio, "wait_for_job", side_effect=fake_wait), \
             mock.patch.object(self.wf, "_record_step_scene_job", side_effect=fail_second_record):
            with self.assertRaises(OSError):
                self.wf._run_step(StepExecution(self.wf.get_run(run["id"]), run["workflow"]["steps"][1]))

            # Preallocated reservation is already durable on disk with the exact Studio job_id!
            persisted_jobs = self.wf._get_step_scene_jobs(run["id"], "keyframes")
            self.assertEqual(len(submitted_image_jids), 1)
            self.assertEqual(persisted_jobs["1:1"]["job_id"], submitted_image_jids[0])

            # Repeat the step: reconciles completed round via persisted job_id -> ZERO duplicate submissions!
            out = self.wf._run_step(StepExecution(self.wf.get_run(run["id"]), run["workflow"]["steps"][1]))
            self.assertEqual(out["count"], 1)
            self.assertEqual(len(submitted_image_jids), 1)

    def test_w2a_p1_17_video_stitch_rejects_empty_selected_upstream_step(self) -> None:
        """W2A-P1-17: A selected `done` upstream video step with round_ids=[] fails explicitly instead of silent omission."""
        v1 = self.store.save(self._make_tiny_mp4("seg1.mp4"), "video", {"prompt": "clip1"})
        run = self.wf.create_run({
            "topic": "Partial upstream clips",
            "workflow": {
                "name": "Stitch Validate Each Source",
                "steps": [
                    {"id": "seg1", "type": "video_gen", "config": {"workflow": "t2va"}},
                    {"id": "seg2", "type": "video_gen", "config": {"workflow": "t2va"}},
                    {"id": "stitch", "type": "video_stitch", "config": {"clips_from": ["seg1", "seg2"]}},
                ],
            },
        })
        with self.wf._lock:
            rec = self.wf._read_run_locked(run["id"], sync_shots=False)
            rec["step_states"]["seg1"] = {"status": "done", "output": {"items": [{"scene_index": 1, "round_id": v1}], "round_ids": [v1]}}
            rec["step_states"]["seg2"] = {"status": "done", "output": {"items": [], "round_ids": []}}
            self.wf._write_run_locked(rec)

        with mock.patch("draw_studio.workflows.video.stitch_videos", side_effect=AssertionError("must not stitch")):
            self.wf.start_run(run["id"], from_step_id="stitch", single_step=True)
            after = self._wait_run_not_running(run["id"])

        self.assertEqual(after["status"], "error")
        self.assertIn("seg2", after["step_states"]["stitch"]["error"])

    def test_w2a_p1_19_upload_asset_stages_and_fsyncs_outside_workflow_lock(self) -> None:
        """W2A-P1-19: upload_asset() writes and fsyncs uploaded bytes outside WorkflowEngine._lock."""
        import os as _os
        import threading as _threading
        from draw_studio.workflows import run_repository

        run = self.wf.create_run({
            "topic": "Unlocked upload",
            "workflow": {"name": "Upload Lock Check", "steps": [{"id": "assets", "type": "asset_input"}]},
        })
        blob = make_png(128, 128, (30, 180, 90))
        orig_stage = run_repository.stage_uploaded_asset
        lock_free_during_stage: list[bool] = []

        def checked_stage(*args, **kwargs):
            # Probe from a second thread whether WorkflowEngine._lock can be acquired immediately (non-blocking).
            acquired: list[bool] = []

            def probe():
                ok = self.wf._lock.acquire(blocking=False)
                if ok:
                    self.wf._lock.release()
                acquired.append(ok)

            t = _threading.Thread(target=probe)
            t.start()
            t.join(timeout=2.0)
            lock_free_during_stage.extend(acquired)
            return orig_stage(*args, **kwargs)

        with mock.patch("draw_studio.workflows.engine.stage_uploaded_asset", side_effect=checked_stage):
            res = self.wf.upload_asset(run["id"], blob, step_id="assets", label="hero")

        self.assertEqual(lock_free_during_stage, [True])
        self.assertEqual(res["asset"]["width"], 128)
        self.assertEqual(res["asset"]["height"], 128)
        self.assertTrue(_os.path.isfile(self.wf.asset_path(run["id"], res["filename"])))

    def test_w4_p1_03_sanitize_text_urls_strips_query_and_fragment_with_embedded_apostrophe(self) -> None:
        """W4-P1-03: Embedded apostrophes in URL paths (e.g. O'Brien.jpg?md5=...#frag) still strip queries & fragments."""
        raw = (
            "Photo: https://cdn.example.com/O'Brien.jpg?md5=private&expires=1799999999#frag "
            "and quoted 'https://cdn.example.com/O'Connor.png?sig=secret_2#sec' "
            "plus css url('https://cdn.example.com/d'art.webp?token=tok_3')"
        )
        cleaned = web_assets.sanitize_text_urls(raw)
        self.assertIn("https://cdn.example.com/O'Brien.jpg", cleaned)
        self.assertIn("'https://cdn.example.com/O'Connor.png'", cleaned)
        self.assertIn("url('https://cdn.example.com/d'art.webp')", cleaned)
        for secret in ("md5=", "private", "1799999999", "#frag", "sig=", "secret_2", "#sec", "token=", "tok_3"):
            self.assertNotIn(secret, cleaned)

    def test_issue_131_single_image_gen_anchor_broadcasts_and_multi_scene_stays_strict(self) -> None:
        """#131: Single-image image_gen broadcasts across scenes; multi-scene image_gen never substitutes scene 1."""
        from draw_studio.workflows import shot_service

        anchor_png = make_png(128, 128, (220, 40, 40))
        s1_png = make_png(128, 128, (40, 220, 40))
        s2_png = make_png(128, 128, (40, 40, 220))
        p_anchor = self.tmp / "anchor.png"
        p_anchor.write_bytes(anchor_png)
        p_s1 = self.tmp / "s1.png"
        p_s1.write_bytes(s1_png)
        p_s2 = self.tmp / "s2.png"
        p_s2.write_bytes(s2_png)
        r_anchor = self.store.save(p_anchor, "image", {"prompt": "anchor"})
        r_s1 = self.store.save(p_s1, "image", {"prompt": "s1"})
        r_s2 = self.store.save(p_s2, "image", {"prompt": "s2"})

        # A. Single-image anchor (max_scenes=1 with scene_index=2) broadcasts to scenes 1..3
        run_single = self.wf.create_run({
            "topic": "Consistency anchor",
            "workflow": {
                "name": "Anchor Broadcast",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 3}},
                    {"id": "anchor", "type": "image_gen", "config": {"scenes_from": "script", "max_scenes": 1, "scene_index": 2}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script", "ref_sources": ["anchor"]}},
                    {"id": "h3", "type": "h3_prompt", "config": {"scenes_from": "script", "keyframe_from": "anchor", "workflow": "ref2va", "video_task": "motion", "extra_ref_sources": ["anchor"]}},
                ],
            },
        })
        self.wf.update_step_output(run_single["id"], "script", {
            "scenes": [
                {"index": 1, "title": "S1", "keyframe_prompt": "p1", "video_prompt": "v1"},
                {"index": 2, "title": "S2", "keyframe_prompt": "p2", "video_prompt": "v2"},
                {"index": 3, "title": "S3", "keyframe_prompt": "p3", "video_prompt": "v3"},
            ],
        })
        self.wf.update_step_output(run_single["id"], "anchor", {
            "items": [{"scene_index": 2, "title": "S2", "round_id": r_anchor}],
            "round_ids": [r_anchor],
            "count": 1,
        })

        seen_refs: list[list[bytes]] = []
        orig_enqueue = self.studio.enqueue_with_refs

        def spy_enqueue(payload, ref_blobs=None, last_ref=None, **kwargs):
            seen_refs.append(list(ref_blobs or []))
            return orig_enqueue(payload, ref_blobs=ref_blobs, last_ref=last_ref, **kwargs)

        with mock.patch.object(self.studio, "enqueue_with_refs", side_effect=spy_enqueue):
            self.wf.start_run(run_single["id"], from_step_id="keyframes", single_step=True)
            done = self._wait_run_not_running(run_single["id"])
        self.assertEqual(done["step_states"]["keyframes"]["status"], "done", done["error"])
        self.assertEqual([len(r) for r in seen_refs], [1, 1, 1])
        self.assertTrue(all(r == [anchor_png] for r in seen_refs))

        # Verify ref2va motion video_images succeeds on scene 2 & 3 (no ValueError) and _matching_round resolves scene 2
        from draw_studio.workflows.steps import video_images
        live = self.wf.get_run(run_single["id"])
        for sc_idx in (1, 2, 3):
            blobs = video_images(self.wf, live, "ref2va", "", ["anchor"], sc_idx, "motion")
            self.assertEqual(blobs, [anchor_png])
        h3_step = next(s for s in live["workflow"]["steps"] if s["id"] == "h3")
        self.assertEqual(shot_service._matching_round(live, h3_step, "image_gen", 2), r_anchor)
        self.assertEqual(shot_service._matching_round(live, h3_step, "image_gen", 3), r_anchor)

        # B. Multi-scene upstream image_gen (2 items) -> 3-scene downstream: scene 3 gets 0 refs + warning, never scene 1
        run_multi = self.wf.create_run({
            "topic": "Multi-scene strict",
            "workflow": {
                "name": "Multi Strict",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 3}},
                    {"id": "base_kf", "type": "image_gen", "config": {"scenes_from": "script", "max_scenes": 2}},
                    {"id": "refine", "type": "image_gen", "config": {"scenes_from": "script", "ref_sources": ["base_kf"]}},
                ],
            },
        })
        self.wf.update_step_output(run_multi["id"], "script", {
            "scenes": [
                {"index": 1, "title": "S1", "keyframe_prompt": "p1"},
                {"index": 2, "title": "S2", "keyframe_prompt": "p2"},
                {"index": 3, "title": "S3", "keyframe_prompt": "p3"},
            ],
        })
        self.wf.update_step_output(run_multi["id"], "base_kf", {
            "items": [
                {"scene_index": 1, "title": "S1", "round_id": r_s1},
                {"scene_index": 2, "title": "S2", "round_id": r_s2},
            ],
            "round_ids": [r_s1, r_s2],
            "count": 2,
        })
        seen_multi: list[list[bytes]] = []
        with mock.patch.object(
            self.studio,
            "enqueue_with_refs",
            side_effect=lambda payload, ref_blobs=None, last_ref=None, **kwargs: (
                seen_multi.append(list(ref_blobs or [])),
                orig_enqueue(payload, ref_blobs=ref_blobs, last_ref=last_ref, **kwargs),
            )[1],
        ):
            self.wf.start_run(run_multi["id"], from_step_id="refine", single_step=True)
            done_multi = self._wait_run_not_running(run_multi["id"])
        self.assertEqual(done_multi["status"], "done", done_multi["error"])
        self.assertEqual(seen_multi, [[s1_png], [s2_png], []])
        self.assertTrue(any("第 3 镜未在上游" in line for line in done_multi["logs"]), done_multi["logs"])

        # C. Sibling single-scene image_gen nodes: exact scene_index match wins over single-image broadcast
        sib_run = self.wf.create_run({
            "topic": "Sibling shot lookup",
            "workflow": {
                "name": "Sibling Exact Match",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 2}},
                    {"id": "kf1", "type": "image_gen", "config": {"scenes_from": "script", "scene_index": 1}},
                    {"id": "kf2", "type": "image_gen", "config": {"scenes_from": "script", "scene_index": 2}},
                ],
            },
        })
        self.wf.update_step_output(sib_run["id"], "kf1", {"items": [{"scene_index": 1, "round_id": r_s1}], "round_ids": [r_s1], "count": 1})
        self.wf.update_step_output(sib_run["id"], "kf2", {"items": [{"scene_index": 2, "round_id": r_s2}], "round_ids": [r_s2], "count": 1})
        sib_live = self.wf.get_run(sib_run["id"])
        script_step = sib_live["workflow"]["steps"][0]
        self.assertEqual(shot_service._matching_round(sib_live, script_step, "image_gen", 1), r_s1)
        self.assertEqual(shot_service._matching_round(sib_live, script_step, "image_gen", 2), r_s2)

    def test_issue_132_134_partial_output_checkpoint_retry_and_single_error_log(self) -> None:
        """#132 & #134: Incremental partial output survives failure, step retry/cancel preserves scene_jobs,
        clear_checkpoint forces restart, offload changes keep fingerprint, and failure is logged once."""
        from draw_studio.errors import StateConflict
        from draw_studio.workflows.steps import legacy_video_scene_fingerprints, reconcile_scene_job, scene_job_fingerprint

        # Offload/precision tuning does not invalidate scene_job_fingerprint, and legacy digests still reconcile even after tuning
        base_payload = {"mode": "video", "prompt": "waves", "width": 1280, "height": 768, "offload_mode": "auto", "auto_offload": True, "h3_precision": "bf16"}
        tuned_payload = {**base_payload, "offload_mode": "group", "auto_offload": True, "h3_precision": "auto_int8"}
        new_fp = scene_job_fingerprint(tuned_payload)
        legacy_fp = scene_job_fingerprint(base_payload, include_offload=True)
        self.assertEqual(new_fp, scene_job_fingerprint(base_payload))
        self.assertNotEqual(new_fp, legacy_fp)
        v_legacy = self.store.save(self._make_tiny_mp4("legacy_fp.mp4"), "video", {"prompt": "waves"})
        rec_rid, _, _ = reconcile_scene_job(
            self.wf,
            {"fingerprint": legacy_fp, "round_id": v_legacy, "seed": 9},
            expected_kind="video",
            fingerprint=new_fp,
            legacy_fingerprints=legacy_video_scene_fingerprints(tuned_payload),
        )
        self.assertEqual(rec_rid, v_legacy)

        run = self.wf.create_run({
            "topic": "Partial checkpoint",
            "workflow": {
                "name": "Partial Resume",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 3}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script"}},
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {
            "scenes": [
                {"index": 1, "title": "雨夜进店", "keyframe_prompt": "shot 1"},
                {"index": 2, "title": "拉面特写", "keyframe_prompt": "shot 2"},
                {"index": 3, "title": "门外雨景", "keyframe_prompt": "shot 3"},
            ],
        })
        submitted: list[str] = []
        created_jobs: dict[str, dict] = {}
        fail_third = {"active": True}

        def fake_enqueue(payload, ref_blobs=None, last_ref=None, *, reservation):
            jid = reservation.job_id
            submitted.append(payload["prompt"])
            created_jobs[jid] = {"id": jid, "status": "queued", "prompt": payload["prompt"]}
            return [{"id": jid}]

        def fake_wait(jid, *, cancel_check=None, timeout=7200):
            prompt = created_jobs[jid]["prompt"]
            if prompt == "shot 3" and fail_third["active"]:
                created_jobs[jid].update(status="error", error="Connection was lost.")
                return dict(created_jobs[jid])
            p = self.tmp / f"{jid}.png"
            p.write_bytes(make_png(128, 128, (30, 80, 140)))
            rid = self.store.save(p, "image", {"prompt": prompt, "job_id": jid})
            created_jobs[jid].update(status="done", round_id=rid, seed=7)
            return dict(created_jobs[jid])

        with mock.patch.object(self.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
             mock.patch.object(self.studio, "wait_for_job", side_effect=fake_wait), \
             mock.patch.object(self.studio, "find_job", side_effect=lambda jid: created_jobs.get(jid)):
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            failed = self._wait_run_not_running(run["id"])
            self.assertEqual(failed["status"], "error")
            self.assertIn("Connection was lost.", failed["error"])

            # #134: Failure log appears ONCE, never duplicated
            fail_lines = [line for line in failed["logs"] if "步骤「" in line and "失败：" in line]
            self.assertEqual(len(fail_lines), 1, failed["logs"])

            # #132: Partial output from scenes 1 & 2 is persisted on the failed step
            kf_out = failed["step_states"]["keyframes"]["output"]
            self.assertTrue(kf_out.get("partial"))
            self.assertEqual(kf_out.get("completed"), 2)
            self.assertEqual(kf_out.get("total"), 3)
            self.assertEqual(len(kf_out.get("round_ids") or []), 2)

            # #132: Step-level retry preserves scene_jobs and only generates scene 3
            fail_third["active"] = False
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            done = self._wait_run_not_running(run["id"])
            self.assertEqual(done["status"], "done", done["error"])
            self.assertEqual(submitted, ["shot 1", "shot 2", "shot 3", "shot 3"])
            self.assertTrue(any("复用已完成关键帧 1/3" in line for line in done["logs"]), done["logs"])
            self.assertNotIn("partial", done["step_states"]["keyframes"]["output"])
            self.assertEqual(done["step_states"]["keyframes"]["output"]["count"], 3)

            # #132: Canceled step preserves checkpoint; clear_checkpoint=True forces full regen
            fail_third["active"] = True
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            failed2 = self._wait_run_not_running(run["id"])
            self.assertEqual(failed2["status"], "error")
            with self.wf._lock:
                raw = self.wf._read_run_locked(run["id"], sync_shots=False)
                raw["status"] = "canceled"
                raw["step_states"]["keyframes"]["status"] = "canceled"
                self.wf._write_run_locked(raw)
            fail_third["active"] = False
            before_resume = len(submitted)
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            done2 = self._wait_run_not_running(run["id"])
            self.assertEqual(done2["status"], "done", done2["error"])
            self.assertEqual(len(submitted) - before_resume, 1)

            # clear_checkpoint=True rejects while a checkpointed job is still queued/running in Studio,
            # even after a scene-selection edit (max_scenes 6 -> 8) invalidates the step
            fail_third["active"] = True
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            self._wait_run_not_running(run["id"])
            last_jid = next(iter(reversed(created_jobs)))
            created_jobs[last_jid]["status"] = "running"
            cur_wf = self.wf.get_run(run["id"])["workflow"]
            self.wf.update_run_config(run["id"], {
                "workflow": {
                    **cur_wf,
                    "steps": [
                        {**s, "config": {**s["config"], "max_scenes": 7}} if s["id"] == "keyframes" else s
                        for s in cur_wf["steps"]
                    ],
                },
            })
            with self.assertRaises(StateConflict):
                self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True, clear_checkpoint=True)
            created_jobs[last_jid]["status"] = "error"

            # Manual output replacement clears partial metadata and scene_jobs cleanly
            patched = self.wf.update_step_output(run["id"], "keyframes", {"items": [{"scene_index": 1, "round_id": "001"}], "round_ids": ["001"], "count": 1})
            self.assertEqual(patched["step_states"]["keyframes"]["status"], "done")
            self.assertNotIn("partial", patched["step_states"]["keyframes"]["output"])
            self.assertNotIn("scene_jobs", patched["step_states"]["keyframes"])

            # clear_checkpoint=True on an error/partial step re-runs all 3 scenes
            fail_third["active"] = True
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
            self._wait_run_not_running(run["id"])
            fail_third["active"] = False
            before_clear = len(submitted)
            self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True, clear_checkpoint=True)
            done3 = self._wait_run_not_running(run["id"])
            self.assertEqual(done3["status"], "done", done3["error"])
            self.assertEqual(len(submitted) - before_clear, 3)

        # #134: Retrying independent branch A after sibling B failed must not duplicate B's failure log
        sib_err = self.wf.create_run({
            "topic": "Sibling error log dedup",
            "workflow": {
                "name": "Sibling Err Dedup",
                "steps": [
                    {"id": "a", "name": "分支A", "type": "asset_input"},
                    {"id": "b", "name": "分支B", "type": "asset_input"},
                ],
            },
        })
        fail_a = {"v": True}

        def run_sib(task):
            step = task.step
            if step["id"] == "b" or (step["id"] == "a" and fail_a["v"]):
                raise RuntimeError(f"{step['id']} boom")
            return {"count": 0}

        with mock.patch.object(self.wf, "_run_step", side_effect=run_sib):
            self.wf.start_run(sib_err["id"])
            r_err = self._wait_run_not_running(sib_err["id"])
            self.assertEqual(sum("步骤「分支B」失败" in line for line in r_err["logs"]), 1)
            fail_a["v"] = False
            self.wf.start_run(sib_err["id"], from_step_id="a", single_step=True)
            r_after = self._wait_run_not_running(sib_err["id"])
            self.assertEqual(sum("步骤「分支B」失败" in line for line in r_after["logs"]), 1, r_after["logs"])

        # #132: auto_chain re-extracts last frame when upstream video round changes
        v_old = self.store.save(self._make_tiny_mp4("chain_old.mp4"), "video", {"prompt": "old"})
        v_new = self.store.save(self._make_tiny_mp4("chain_new.mp4"), "video", {"prompt": "new"})
        p_kf_old = self.tmp / "kf_old.png"
        p_kf_old.write_bytes(make_png(128, 128, (200, 10, 10)))
        r_kf_old = self.store.save(p_kf_old, "image", {"prompt": "old last frame"})
        p_kf_new = self.tmp / "kf_new.png"
        p_kf_new.write_bytes(make_png(128, 128, (10, 200, 10)))
        r_kf_new = self.store.save(p_kf_new, "image", {"prompt": "new last frame"})
        ac_run = self.wf.create_run({
            "topic": "Auto chain refresh",
            "workflow": {
                "name": "Auto Chain",
                "steps": [
                    {"id": "v1", "type": "video_gen", "config": {"workflow": "t2va"}},
                    {"id": "v2", "type": "video_gen", "config": {"workflow": "fl2va", "video_from": "v1", "auto_chain": {"enabled": True}}},
                ],
            },
        })
        self.wf.update_step_output(ac_run["id"], "v1", {"items": [{"scene_index": 1, "round_id": v_new}], "round_ids": [v_new], "count": 1})
        with self.wf._lock:
            ac_raw = self.wf._read_run_locked(ac_run["id"], sync_shots=False)
            ac_raw["step_states"]["v2"]["status"] = "error"
            ac_raw["step_states"]["v2"]["scene_jobs"] = {
                "1:1": {"job_id": "j" + "a" * 24, "round_id": None, "keyframe_round_id": r_kf_old, "auto_chain_video_id": v_old, "fingerprint": "old"},
            }
            self.wf._write_run_locked(ac_raw)
        extracted_from: list[str] = []
        with mock.patch("draw_studio.media.video_frame", side_effect=lambda _s, vid, *_a: (extracted_from.append(vid), r_kf_new)[1]):
            self.wf.start_run(ac_run["id"], from_step_id="v2", single_step=True)
            ac_done = self._wait_run_not_running(ac_run["id"])
        self.assertEqual(ac_done["status"], "done", ac_done["error"])
        self.assertEqual(extracted_from, [v_new])
        self.assertEqual(ac_done["step_states"]["v2"]["output"]["items"][0]["keyframe_round_id"], r_kf_new)

    def test_issue_147_and_155_eight_scenes_warning_and_web_query_modes(self) -> None:
        """#147 & #155: Default max_scenes=8, 8-scene web+image execution, truncation warning, and web query_mode/fallback."""
        from types import SimpleNamespace
        from draw_studio.workflows.definitions import BUILTIN_WORKFLOWS, STEP_CATALOG
        from draw_studio.workflows.editor_mutations import validate_workflow

        img_cat = next(c for c in STEP_CATALOG if c["type"] == "image_gen")
        self.assertEqual(img_cat["default_config"]["max_scenes"], 8)
        for tpl in BUILTIN_WORKFLOWS:
            for st in tpl["steps"]:
                if st["type"] == "image_gen":
                    self.assertEqual(st["config"]["max_scenes"], 8, tpl["id"])

        # validate_workflow flags max_scenes < script.scene_count
        warn_wf = {
            "steps": [
                {"id": "script", "type": "llm_script", "enabled": True, "config": {"scene_count": 8}},
                {"id": "keyframes", "type": "image_gen", "enabled": True, "config": {"scenes_from": "script", "max_scenes": 6, "scene_index": None}},
            ]
        }
        val_res = validate_workflow(SimpleNamespace(store=self.store, workflows=self.wf), None, warn_wf)
        self.assertTrue(val_res["valid"])
        self.assertTrue(any(w["code"] == "max_scenes_truncates_script" and w["max_scenes"] == 6 and w["scene_count"] == 8 for w in val_res.get("warnings", [])))

        # Text-only llm_script must NOT emit max_scenes truncation warning
        text_wf = {
            "steps": [
                {"id": "script", "type": "llm_script", "enabled": True, "config": {"scene_count": 8, "output_format": "text"}},
                {"id": "keyframes", "type": "image_gen", "enabled": True, "config": {"scenes_from": "script", "max_scenes": 6, "scene_index": None}},
            ]
        }
        text_res = validate_workflow(SimpleNamespace(store=self.store, workflows=self.wf), None, text_wf)
        self.assertFalse(any(w["code"] == "max_scenes_truncates_script" for w in text_res.get("warnings", [])))

        # Direct URL on web_asset_fetch makes scenes_from inactive so a disabled script does not block validation
        url_wf = {
            "steps": [
                {"id": "script", "type": "llm_script", "enabled": False, "config": {"scene_count": 3}},
                {"id": "web_refs", "type": "web_asset_fetch", "enabled": True, "config": {"scenes_from": "script", "url": "https://example.com/gallery"}},
            ]
        }
        url_res = validate_workflow(SimpleNamespace(store=self.store, workflows=self.wf), None, url_wf)
        self.assertTrue(url_res["valid"], url_res)

        # Template URL ({{vars.url}}) may render empty at runtime, so scenes_from stays an active dependency
        from draw_studio.workflows.graph import WorkflowGraph
        tpl_url_wf = {
            "variables": {"url": ""},
            "steps": [
                {"id": "script", "type": "llm_script", "enabled": True, "config": {"scene_count": 3}},
                {"id": "web_refs", "type": "web_asset_fetch", "enabled": True, "config": {"scenes_from": "script", "url": "{{vars.url}}"}},
            ],
        }
        self.assertIn("script", WorkflowGraph(tpl_url_wf["steps"]).parents["web_refs"])

        # 8-scene web_asset_fetch + truncation log on image_gen(max_scenes=6)
        run = self.wf.create_run({
            "topic": "lighthouse",
            "workflow": {
                "name": "Eight Scenes & Web Modes",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 8}},
                    {"id": "web_refs", "type": "web_asset_fetch", "config": {"scenes_from": "script", "search_query": "lighthouse cliff", "max_images": 2}},
                    {"id": "keyframes", "type": "image_gen", "config": {"scenes_from": "script", "max_scenes": 6}},
                ],
            },
        })
        self.wf.update_step_output(run["id"], "script", {
            "scenes": [
                {"index": i, "title": f"镜 {i}", "search_query": f"scene query {i}", "keyframe_prompt": f"kf {i}"}
                for i in range(1, 9)
            ],
        })
        seen_queries: list[str] = []
        img_png = make_png(256, 256, (100, 150, 200))

        def fallback_search(q: str, limit: int = 10, **kwargs):
            seen_queries.append(q)
            if q == "lighthouse cliff":
                return [{"url": "https://commons.example/lh.png", "alt": "lighthouse", "page_url": "https://commons.example/p"}]
            return []

        with mock.patch.object(web_assets, "search_wikimedia_images", side_effect=fallback_search), \
             mock.patch.object(web_assets, "fetch_public_bytes", return_value=(img_png, "image/png", "https://commons.example/lh.png")):
            self.wf.start_run(run["id"], from_step_id="web_refs", single_step=True)
            web_done = self._wait_run_not_running(run["id"])
        self.assertEqual(web_done["step_states"]["web_refs"]["status"], "done", web_done["error"])
        # All 8 scenes queried (no [:6] truncation!) + fallback node search_query
        self.assertEqual(seen_queries, [*(f"scene query {i}" for i in range(1, 9)), "lighthouse cliff"])
        web_out = web_done["step_states"]["web_refs"]["output"]
        self.assertEqual(web_out["query_mode"], "fallback_query")
        self.assertEqual(web_out["used_queries"], seen_queries)
        # Fallback image is global (no scene_index pinned to scene 1)
        self.assertIsNone(web_out["images"][0].get("scene_index"))
        self.assertTrue(any("降级使用兜底搜索词" in line for line in web_done["logs"]), web_done["logs"])

        # image_gen with explicit max_scenes=6 logs truncation warning instead of silent slicing
        self.wf.start_run(run["id"], from_step_id="keyframes", single_step=True)
        kf_done = self._wait_run_not_running(run["id"])
        self.assertEqual(kf_done["status"], "done", kf_done["error"])
        self.assertEqual(kf_done["step_states"]["keyframes"]["output"]["count"], 6)
        self.assertTrue(any("max_scenes=6 小于上游分镜数（8）" in line for line in kf_done["logs"]), kf_done["logs"])

        # Empty per-scene search_query values fall back once as global unindexed fallback_query (never duplicate scene-tagged results)
        empty_q_run = self.wf.create_run({
            "topic": "harbor",
            "workflow": {
                "name": "Empty Scene Queries Fallback",
                "steps": [
                    {"id": "script", "type": "llm_script", "config": {"scene_count": 2}},
                    {"id": "web_refs", "type": "web_asset_fetch", "config": {"scenes_from": "script", "search_query": "lighthouse cliff", "max_images": 2}},
                ],
            },
        })
        self.wf.update_step_output(empty_q_run["id"], "script", {
            "scenes": [{"index": 1, "title": "S1", "search_query": ""}, {"index": 2, "title": "S2", "search_query": ""}],
        })
        eq_calls: list[str] = []
        with mock.patch.object(
            web_assets,
            "search_wikimedia_images",
            side_effect=lambda q, limit=10, **kw: (eq_calls.append(q), [{"url": "https://commons.example/lh.png", "alt": "lh", "page_url": "https://commons.example/p"}])[1],
        ), mock.patch.object(web_assets, "fetch_public_bytes", return_value=(img_png, "image/png", "https://commons.example/lh.png")):
            self.wf.start_run(empty_q_run["id"], from_step_id="web_refs", single_step=True)
            eq_done = self._wait_run_not_running(empty_q_run["id"])
        self.assertEqual(eq_calls, ["lighthouse cliff"])
        eq_out = eq_done["step_states"]["web_refs"]["output"]
        self.assertEqual(eq_out["query_mode"], "fallback_query")
        self.assertEqual(len(eq_out["images"]), 1)
        self.assertIsNone(eq_out["images"][0].get("scene_index"))


if __name__ == "__main__":
    from tests.test_workflow_web_assets import WorkflowWebAssetTests

    suite = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromTestCase(case)
        for case in (StudioV3Tests, WorkflowWebAssetTests)
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
