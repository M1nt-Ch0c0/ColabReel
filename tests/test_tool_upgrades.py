"""Comprehensive tests covering ColabReel tool & workflow upgrades."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from draw_studio.workflows.execution_inputs import StepExecution
from draw_studio.application import create_app
from draw_studio.colab import h3_runner, worker
from draw_studio.generation.parameters import _detect_weight_format, normalize_job, validate_video_model
from draw_studio.workflows.agent_tools import EditorTools, editor_revision
from draw_studio.workflows.definitions import STEPS_MAX, normalize_workflow_def
from draw_studio.workflows.graph import WorkflowGraph
from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.prompt_rules import build_rewrite_prompt
from tests.harness_fixture import local_runtime
from tests.http_fixture import mp4


def make_png(size=(32, 24), color=(120, 80, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def seed_image_round(runtime, rid: str, *, prompt: str = "Evening light", created_at: int | None = None) -> str:
    (runtime.store.rounds / f"{rid}.png").write_bytes(make_png())
    meta = {"prompt": prompt, "kind": "image", "model": "qwen-2.1-bf16", "steps": 30, "seed": 42}
    if created_at is not None:
        meta["created_at"] = created_at
    (runtime.store.rounds / f"{rid}.json").write_text(json.dumps(meta), encoding="utf-8")
    return rid


def seed_video_round(runtime, rid: str, *, prompt: str = "Motion clip", created_at: int | None = None) -> str:
    mp4(runtime.store.rounds / f"{rid}.mp4", 2.5)
    meta = {"prompt": prompt, "kind": "video", "model": "minimax-h3", "workflow": "fl2va", "num_frames": 120}
    if created_at is not None:
        meta["created_at"] = created_at
    (runtime.store.rounds / f"{rid}.json").write_text(json.dumps(meta), encoding="utf-8")
    return rid


class ToolUpgradeTests(unittest.TestCase):
    def assert_code(self, code: str, fn, *args, **kwargs):
        with self.assertRaises(HarnessError) as caught:
            fn(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    # ── D1 / T5-A: ref2va video continuation & failure details ────────

    def test_d1_video_continue_sets_has_video_and_worker_detects_it(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            vid = seed_video_round(runtime, "112", prompt="Prev clip")
            tools = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}, "topic": ""},
                                workspace="video", composer={"mode": "video", "prompt": "Continue motion", "revision": "a" * 32})
            prep = tools.call("studio_generation", {
                "op": "prepare",
                "spec": {"workflow": "ref2va", "video_task": "continue", "video_round_id": vid},
            })
            self.assertEqual(prep["state"], "validated")
            self.assertTrue(prep["references"]["video"])
            self.assertTrue(prep["parameters"]["has_video"])
            self.assertEqual(prep["parameters"]["video_reference_source"], f"round:{vid}")

            # Verify worker._run_video_job & h3_runner.shadow detect video ref even when video_round_id is popped
            stripped_job = dict(prep["parameters"])
            self.assertNotIn("video_round_id", stripped_job)
            self.assertNotIn("video_reference_id", stripped_job)
            has_video_ref = bool(
                stripped_job.get("has_video")
                or stripped_job.get("video_task")
                or stripped_job.get("video_reference_source")
                or stripped_job.get("video_reference_id")
                or stripped_job.get("video_round_id")
            )
            self.assertTrue(has_video_ref)

            # Verify worker._run_video_job passes /content/reference_video.mp4 to attempt.prepare even when video_round_id is popped
            import sys
            from types import SimpleNamespace
            from draw_studio.colab import worker
            captured_video = {}

            class _StopAfterPrepare(Exception):
                pass

            def fake_prepare(_refs, video_arg, _last, _token, _loras):
                captured_video["video"] = video_arg
                raise _StopAfterPrepare()

            fake_attempt = SimpleNamespace(prepare=fake_prepare)
            orig_is_file = Path.is_file

            def fake_is_file(self_path):
                if self_path == Path("/content/reference_video.mp4"):
                    return True
                return orig_is_file(self_path)

            with patch.dict(sys.modules, {"torch": SimpleNamespace()}), \
                 patch.object(worker, "_load_ref_paths", return_value=[]), \
                 patch.object(worker, "_load_last_ref_path", return_value=Path("/content/_absent_last.png")), \
                 patch.object(Path, "is_file", fake_is_file):
                with self.assertRaises(_StopAfterPrepare):
                    worker._run_video_job(stripped_job, "", attempt=fake_attempt)
            self.assertEqual(captured_video.get("video"), Path("/content/reference_video.mp4"))

            # Verify failure details propagate into OperationItem.error_detail
            submitted = tools.call("studio_generation", {
                "op": "submit_video",
                "idempotency_key": "vid-continue-fail",
                "spec": {"workflow": "ref2va", "video_task": "continue", "video_round_id": vid},
            })
            oid = submitted["operation_id"]
            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "_acquire_session", side_effect=RuntimeError("H3 worker exploded: OOM on ref2va")):
                runtime.operations.approve(oid)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    cur = runtime.operations.get(oid)
                    if cur["state"] == "failed":
                        break
                    time.sleep(0.05)
            failed = runtime.operations.get(oid)
            self.assertEqual(failed["state"], "failed")
            self.assertIn("H3 worker exploded", failed["items"][0]["error_detail"])
            self.assertIn("H3 worker exploded", failed["error_detail"])

    # ── D2 / T6: keyframe_from asset_input, bind_rounds, clips_from multi ──

    def test_d2_t6_keyframe_asset_input_bind_rounds_and_clips_from_list(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            r1 = seed_image_round(runtime, "001", prompt="Frame 1")
            r2 = seed_image_round(runtime, "002", prompt="Frame 2")
            v1 = seed_video_round(runtime, "010", prompt="Clip 1")
            v2 = seed_video_round(runtime, "011", prompt="Clip 2")

            wf = {
                "name": "Asset Keyframe Chain",
                "steps": [
                    {"id": "img_in", "type": "asset_input", "name": "外部首帧", "config": {"round_ids": [r1]}},
                    {"id": "script", "type": "llm_script", "name": "脚本", "config": {"scene_count": 2}},
                    {"id": "kf", "type": "image_gen", "name": "关键帧", "config": {"scenes_from": "script"}},
                    {"id": "h3p", "type": "h3_prompt", "name": "提示词", "config": {"scenes_from": "script", "keyframe_from": "img_in"}},
                    {"id": "seg1", "type": "video_gen", "name": "片段1", "config": {"scenes_from": "script", "keyframe_from": "img_in", "prompts_from": "h3p", "scene_index": 1}},
                    {"id": "seg2", "type": "video_gen", "name": "片段2", "config": {"scenes_from": "script", "keyframe_from": "kf", "prompts_from": "h3p", "scene_index": 2}},
                    {"id": "stitch", "type": "video_stitch", "name": "拼接", "config": {"clips_from": ["seg1", "seg2"]}},
                ],
            }
            norm = normalize_workflow_def(wf)
            self.assertEqual(WorkflowGraph(norm["steps"]).issues, [])

            run = runtime.workflows.create_run({"workflow": norm})
            rid = run["id"]
            tools = EditorTools(runtime, run, run_id=rid, selected="kf", revision=editor_revision(run))

            # bind_rounds works on image_gen too!
            res_img = tools.call("studio_manage_run_assets", {"op": "bind_rounds", "step_id": "kf", "round_ids": [r2]})
            self.assertEqual(res_img["step_type"], "image_gen")
            self.assertEqual(res_img["round_ids"], [r2])
            updated_run = runtime.workflows.get_run(rid)
            self.assertEqual(updated_run["step_states"]["kf"]["status"], "done")
            self.assertEqual(updated_run["step_states"]["kf"]["output"]["items"][0]["round_id"], r2)

            # bind_rounds fails with structured wrong_step_type on llm_script (D6)
            err = self.assert_code("not_found", tools.call, "studio_manage_run_assets",
                                   {"op": "bind_rounds", "step_id": "script", "round_ids": [r1]})
            self.assertEqual(err.details.get("reason"), "wrong_step_type")
            self.assertEqual(err.details.get("step_type"), "llm_script")

            # Same-turn staged asset_input can be bound without flushing first
            tools.call("studio_edit_workflow", {
                "operations": [{"op": "add_step", "step_id": "new_in", "step_type": "asset_input"}],
            })
            staged_res = tools.call("studio_manage_run_assets", {
                "op": "bind_rounds", "step_id": "new_in", "round_ids": [r1],
            })
            self.assertTrue(staged_res.get("staged"))
            self.assertEqual(staged_res["round_ids"], [r1])

            # video_stitch accepts multiple clips_from sources in order
            with runtime.workflows.shot_run(rid, write=True) as rec:
                rec["step_states"]["seg1"] = {"status": "done", "output": {"items": [{"scene_index": 1, "round_id": v1}], "round_ids": [v1]}}
                rec["step_states"]["seg2"] = {"status": "done", "output": {"items": [{"scene_index": 2, "round_id": v2}], "round_ids": [v2]}}
                runtime.workflows._write_run_locked(rec)
            collected = []

            def fake_stitch(paths, out_mp4, _out_thumb, **_kw):
                collected.extend(Path(p).stem for p in paths)
                mp4(Path(out_mp4), 5.0)
                return {
                    "duration_s": 5.0,
                    "width": 1280,
                    "height": 768,
                    "bytes": Path(out_mp4).stat().st_size,
                    "transition": "fade",
                }

            with patch("draw_studio.workflows.video.stitch_videos", side_effect=fake_stitch):
                out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(rid), norm["steps"][-1]))
            self.assertEqual(collected, [v1, v2])
            self.assertEqual(out["source_rounds"], [v1, v2])

    # ── D3 / T5-B: scene_index filtering & auto_chain last frame ──────

    def test_d3_t5b_scene_index_and_auto_chain_last_frame(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            v1 = seed_video_round(runtime, "020", prompt="Segment 1")
            wf = normalize_workflow_def({
                "name": "Auto Chain Test",
                "steps": [
                    {"id": "script", "type": "llm_script", "name": "脚本", "config": {"scene_count": 3}},
                    {"id": "seg1", "type": "video_gen", "name": "段1", "config": {"scenes_from": "script", "workflow": "t2va", "scene_index": 1}},
                    {"id": "seg2", "type": "video_gen", "name": "段2", "config": {
                        "scenes_from": "script",
                        "workflow": "fl2va",
                        "video_from": "seg1",
                        "scene_index": 2,
                        "auto_chain": {"enabled": True, "from": "previous_segment"},
                    }},
                ],
            })
            self.assertEqual(WorkflowGraph(wf["steps"]).issues, [])
            run = runtime.workflows.create_run({"workflow": wf})
            with runtime.workflows.shot_run(run["id"], write=True) as rec:
                rec["step_states"]["script"] = {
                    "status": "done",
                    "output": {"scenes": [
                        {"index": 1, "title": "S1", "video_prompt": "Prompt 1"},
                        {"index": 2, "title": "S2", "video_prompt": "Prompt 2"},
                        {"index": 3, "title": "S3", "video_prompt": "Prompt 3"},
                    ]},
                }
                rec["step_states"]["seg1"] = {
                    "status": "done",
                    "output": {"items": [{"scene_index": 1, "round_id": v1}], "round_ids": [v1]},
                }
                runtime.workflows._write_run_locked(rec)

            captured_jobs = []

            def fake_enqueue(payload, *, ref_blobs=(), last_ref=None, **_kw):
                captured_jobs.append((payload, list(ref_blobs)))
                return [{"id": _kw["reservation"].job_id}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": v1, "seed": 7}):
                result = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][2]))

            self.assertEqual(len(captured_jobs), 1)
            self.assertEqual(captured_jobs[0][0]["prompt"], "Prompt 2")
            self.assertEqual(len(captured_jobs[0][1]), 1)
            self.assertTrue(len(captured_jobs[0][1][0]) > 100)  # real PNG extracted from previous MP4's last frame
            self.assertEqual(result["items"][0]["scene_index"], 2)
            self.assertTrue(result["items"][0]["keyframe_round_id"])

    # ── Weight format label & no heuristic guards/probes ──────────────

    def test_no_heuristic_guards_or_probes_and_weight_format_label(self):
        self.assertEqual(_detect_weight_format("qwen-image21-bf16.gguf"), "GGUF")
        self.assertEqual(_detect_weight_format("model-fp8.safetensors"), "FP8")

        # Legacy workflow definitions carrying removed heuristic keys still normalize cleanly.
        legacy_wf = normalize_workflow_def({
            "name": "Legacy Config Compat",
            "steps": [
                {"id": "ig", "type": "image_gen", "name": "生图", "config": {
                    "lint": {"enabled": True, "block": True},
                    "pose_guard": {"enabled": True, "on_risk": "block"},
                }},
                {"id": "hp", "type": "h3_prompt", "name": "写词", "config": {
                    "keyframe_from": "ig",
                    "scene_lock": {"enabled": True, "source": "first_frame", "extra_deny": ["neon"]},
                }},
            ],
        })
        self.assertNotIn("lint", legacy_wf["steps"][0]["config"])
        self.assertNotIn("pose_guard", legacy_wf["steps"][0]["config"])
        self.assertNotIn("scene_lock", legacy_wf["steps"][1]["config"])

        # Prompt rewrite does not inject any hardcoded SCENE LOCK block.
        sys_prompt, _, _ = build_rewrite_prompt(
            "character walks across kitchen",
            mode="video",
            workflow="fl2va",
            attached=[("图1", b"frame")],
        )
        self.assertNotIn("SCENE LOCK", sys_prompt)

        # studio_generation prepare/submit emit no heuristic warnings, backend_probe, or ref_applied,
        # and reject removed lint/pose_guard spec fields.
        prompt = "1536x896横图，角色俯卧在地板上，机位齐平地面 35cm，正面站立，浅灰背景"
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            tools = EditorTools(
                runtime,
                {"workflow": {"name": "W", "steps": []}, "topic": ""},
                workspace="image",
                composer={"mode": "image", "prompt": prompt, "width": 1536, "height": 896, "revision": "a" * 32},
            )
            prep = tools.call("studio_generation", {"op": "prepare"})
            self.assertEqual(prep["state"], "validated")
            self.assertNotIn("warnings", prep)
            self.assertNotIn("backend_probe", prep)
            self.assertNotIn("ref_applied", prep)
            self.assertNotIn("ref_mode", prep)

            sub = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "no-guard-ok"})
            self.assertIn("operation_id", sub)
            self.assertNotIn("warnings", sub)

            self.assert_code("invalid_argument", tools.call, "studio_generation", {
                "op": "prepare", "spec": {"lint": {"enabled": True}},
            })
            self.assert_code("invalid_argument", tools.call, "studio_generation", {
                "op": "prepare", "spec": {"pose_guard": {"enabled": True}},
            })

    # ── D6 / D7 / D8 / D9 / D10 / D11 / D12 / D13 / D14 / D16 / D17 ──

    def test_d6_to_d17_ergonomics_pagination_filters_and_reasons(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            r1 = seed_image_round(runtime, "001", prompt="Alpha", created_at=1000)
            r2 = seed_image_round(runtime, "002", prompt="Beta", created_at=2000)
            r3 = seed_image_round(runtime, "003", prompt="Gamma", created_at=3000)
            runtime.store.delete([r3])  # move r3 to trash

            tools = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}, "topic": ""},
                                workspace="image", composer={"mode": "image", "prompt": "Fog", "revision": "a" * 32})

            # D6: round_trashed & expired_operation reasons
            err_trash = self.assert_code("not_found", tools.call, "studio_inspect_asset", {"round_id": r3})
            self.assertEqual(err_trash.details.get("reason"), "round_trashed")
            err_op = self.assert_code("not_found", tools.call, "studio_jobs", {"op": "read", "operation_id": "op_" + "0" * 24})
            self.assertEqual(err_op.details.get("reason"), "expired_operation")

            # D10: find_assets round_ids exact lookup + time range + limit up to 50
            exact = tools.call("studio_find_assets", {"round_ids": [r2, r1], "limit": 50})
            self.assertEqual([item["id"] for item in exact], [r2, r1])
            window = tools.call("studio_find_assets", {"created_after": 1500, "created_before": 2500})
            self.assertEqual([item["id"] for item in window], [r2])

            # D7 / D8: cancel logs reason, reusing idempotency_key after cancel creates fresh op, retry reopens canceled op
            sub1 = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "reuse-me"})
            oid1 = sub1["operation_id"]
            canceled = tools.call("studio_jobs", {"op": "cancel", "operation_id": oid1})
            self.assertEqual(canceled["operation"]["state"], "canceled")
            self.assertEqual(canceled["operation"]["cancel_reason"], "agent_canceled")

            # Retry on canceled reopens to awaiting_approval
            reopened = tools.call("studio_jobs", {"op": "retry", "operation_id": oid1})
            self.assertEqual(reopened["operation"]["state"], "awaiting_approval")
            self.assertTrue(reopened["retry_requires_approval"])

            # Cancel again, then reuse same idempotency_key -> new operation!
            tools.call("studio_jobs", {"op": "cancel", "operation_id": oid1})
            sub2 = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "reuse-me"})
            self.assertNotEqual(sub2["operation_id"], oid1)
            self.assertEqual(sub2["operation"]["state"], "awaiting_approval")

            # D9: studio_jobs list pagination & status filter
            listed = tools.call("studio_jobs", {"op": "list", "limit": 1, "offset": 0, "status": "awaiting_approval"})
            self.assertEqual(len(listed["operations"]), 1)
            self.assertEqual(listed["operations"][0]["operation_id"], sub2["operation_id"])
            self.assertIn("history_total", listed)

            # D11: video model validation & worker resolution
            self.assertEqual(validate_video_model("minimax-h3"), "minimax-h3")
            self.assertEqual(validate_video_model("org/h3-variant"), "org/h3-variant")
            self.assertEqual(worker._resolve_video_repo("org/h3-variant"), "org/h3-variant")
            vid_job = normalize_job({"mode": "video", "prompt": "Wind", "model": "org/h3-variant"})
            self.assertEqual(vid_job["model"], "org/h3-variant")

            # D12 / D13 / D14 / D17: 32 steps, 64 ops, >90KB draft, helpful name-in-config hint, auto-disconnect
            wf_tools = EditorTools(runtime, {"workflow": {"name": "Big", "steps": []}, "topic": ""}, workspace="workflow")
            self.assertEqual(STEPS_MAX, 32)
            add_ops = [{"op": "add_step", "step_id": f"s{i}", "step_type": "asset_input", "name": f"Step {i}"} for i in range(1, 21)]
            res_add = wf_tools.call("studio_edit_workflow", {"operations": add_ops})
            self.assertEqual(len(res_add["step_ids"]), 20)

            # D13: config.name returns explicit top-level hint
            err_name = self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": [{"op": "update_step", "step_id": "s1", "config": {"name": "Wrong place"}}],
            })
            self.assertIn("config.name", err_name.details.get("fields", []))
            self.assertIn("顶层", err_name.details.get("hint", ""))

            # D14: large instruction (>90KB) fits under 300KB cap
            wf_tools.call("studio_edit_workflow", {
                "operations": [
                    {"op": "add_step", "step_id": "sc", "step_type": "llm_script", "config": {"instruction": "中" * 30000}},
                ],
            })
            # D12: remove_step auto-disconnects downstream references
            wf_tools.call("studio_edit_workflow", {
                "operations": [
                    {"op": "add_step", "step_id": "ig", "step_type": "image_gen", "config": {"scenes_from": "sc"}},
                    {"op": "remove_step", "step_id": "sc"},
                ],
            })
            ig_step = next(s for s in wf_tools.editor["workflow"]["steps"] if s["id"] == "ig")
            self.assertEqual(ig_step["config"]["scenes_from"], "")

            # T4 explicitly excluded: face_anchor rejected
            self.assert_code("invalid_argument", tools.call, "studio_generation", {
                "op": "prepare", "spec": {"face_anchor": "lead_a"},
            })
            self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": [{"op": "update_step", "step_id": "ig", "config": {"face_anchor": "lead_a"}}],
            })

    # ── D15 / D16: blocking watch + pause_reason ──────────────────────

    def test_d15_d16_watch_wait_until_and_pause_reason(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Watchable",
                "steps": [{"id": "s1", "type": "asset_input", "name": "输入", "config": {}}],
            })
            run = runtime.workflows.create_run({"workflow": wf})
            rid = run["id"]
            with runtime.workflows.shot_run(rid, write=True) as rec:
                rec["status"] = "running"
                runtime.workflows._write_run_locked(rec)

            tools = EditorTools(runtime, run, run_id=rid, workspace="workflow")

            def flip_paused():
                time.sleep(0.15)
                with runtime.workflows._lock:
                    rec2 = runtime.workflows._read_run_locked(rid)
                    rec2["status"] = "paused"
                    rec2["pause_reason"] = "等待人工审核第 1 步"
                    runtime.workflows._write_run_locked(rec2)

            t = threading.Thread(target=flip_paused, daemon=True)
            t.start()
            watched = tools.call("studio_run_status", {
                "op": "watch", "run_id": rid, "wait_until": "paused_or_terminal", "timeout_ms": 3000,
            })
            t.join(timeout=2)
            self.assertTrue(watched["matched"])
            self.assertFalse(watched["timed_out"])
            self.assertEqual(watched["status"], "paused")
            self.assertEqual(watched["pause_reason"], "等待人工审核第 1 步")

            # Operation watch unblocks when operation transitions
            img_tools = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}, "topic": ""},
                                    workspace="image", composer={"mode": "image", "prompt": "Wait test", "revision": "a" * 32})
            oid = img_tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "watch-op"})["operation_id"]

            def cancel_soon():
                time.sleep(0.15)
                runtime.operations.cancel(oid, reason="user_canceled")

            t2 = threading.Thread(target=cancel_soon, daemon=True)
            t2.start()
            op_watch = img_tools.call("studio_jobs", {
                "op": "watch", "operation_id": oid, "wait_until": "terminal", "timeout_ms": 3000,
            })
            t2.join(timeout=2)
            self.assertTrue(op_watch["matched"])
            self.assertEqual(op_watch["operation"]["state"], "canceled")

    # ── T7: auto_confirm Assistant gate + API + retry_once ────────────

    def test_t7_auto_confirm_gate_and_retry_once(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "secret.env"
            secret.write_text("password=test-pass\ntoken=test-token\n", encoding="utf-8")
            with patch.dict(os.environ, {"QP_SECRET": str(secret)}):
                app = create_app(root=root)
                with TestClient(app, headers={"Authorization": "Bearer test-token"}) as client:
                    runtime = app.state.runtime
                    login = client.post("/api/login", json={"password": "test-pass"})
                    self.assertEqual(login.status_code, 200)

                    # Default is OFF
                    res = client.get("/api/workflows/agent/settings")
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.json(), {"auto_confirm": False, "auto_confirm_held_only": True})

                    # Denied when OFF
                    img_tools = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}, "topic": ""},
                                            workspace="image", composer={"mode": "image", "prompt": "Sunset", "revision": "a" * 32})
                    denied = img_tools.call("studio_generation", {
                        "op": "submit_image", "idempotency_key": "ac-denied", "auto_confirm": True,
                    })
                    self.assertTrue(denied["auto_confirm_denied"])
                    self.assertEqual(denied["operation"]["state"], "awaiting_approval")

                    wf = normalize_workflow_def({"name": "AutoRun", "steps": [{"id": "a1", "type": "asset_input", "name": "A", "config": {}}]})
                    run = runtime.workflows.create_run({"workflow": wf})
                    wf_tools = EditorTools(runtime, run, run_id=run["id"], workspace="workflow", revision=editor_revision(run))
                    run_denied = wf_tools.call("studio_request_run", {"auto_confirm": True})
                    self.assertTrue(run_denied["auto_confirm_denied"])
                    self.assertEqual(run_denied["state"], "awaiting_editor")

                    # Enable via Assistant Settings PATCH endpoint
                    patched = client.patch("/api/workflows/agent/settings", json={"auto_confirm": True, "auto_confirm_held_only": False})
                    self.assertEqual(patched.status_code, 200)
                    self.assertEqual(patched.json(), {"auto_confirm": True, "auto_confirm_held_only": False})

                    # Now studio_generation auto-confirms and retry_once retries exactly once on failure
                    attempts = {"n": 0}

                    def failing_acquire(*_a, **_kw):
                        attempts["n"] += 1
                        raise RuntimeError(f"transient glitch #{attempts['n']}")

                    with patch.object(runtime.colab, "has_credentials", return_value=True), \
                         patch.object(runtime.studio, "_acquire_session", side_effect=failing_acquire):
                        approved = img_tools.call("studio_generation", {
                            "op": "submit_image",
                            "idempotency_key": "ac-enabled-retry",
                            "auto_confirm": True,
                            "retry_once": True,
                        })
                        self.assertTrue(approved["auto_confirmed"])
                        self.assertIn(approved["operation"]["state"], {"queued", "running", "failed"})
                        oid = approved["operation_id"]
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            cur = runtime.operations.get(oid)
                            if cur["state"] == "failed" and cur["items"][0]["retry_count"] >= 1:
                                break
                            time.sleep(0.05)
                        final_op = runtime.operations.get(oid)
                        self.assertEqual(final_op["state"], "failed")
                        self.assertEqual(attempts["n"], 2)
                        self.assertEqual(final_op["items"][0]["retry_count"], 1)
                        self.assertIn("transient glitch #2", final_op["items"][0]["error_detail"])

                    # And studio_request_run auto-starts the workflow!
                    with patch.object(runtime.workflows, "start_run") as mock_start:
                        run_ok = wf_tools.call("studio_request_run", {"auto_confirm": True})
                    self.assertTrue(run_ok["auto_confirmed"])
                    self.assertTrue(run_ok["started"])
                    self.assertEqual(run_ok["state"], "running")
                    mock_start.assert_called_once_with(
                        run["id"], from_step_id=None, single_step=False, if_revision=editor_revision(run),
                    )

    # ── Codex Review Regressions: H3 repo cache key & asset_file handoff ─

    def test_h3_runner_cache_identity_separates_video_repositories(self):
        self.assertNotEqual(
            h3_runner.cache_key("t2va", "bf16", "rev1", repo="MiniMaxAI/MiniMax-H3"),
            h3_runner.cache_key("t2va", "bf16", "rev1", repo="org/custom-h3"),
        )
        self.assertEqual(h3_runner._resolve_repo({"model": "minimax-h3"}, worker), "MiniMaxAI/MiniMax-H3")
        self.assertEqual(h3_runner._resolve_repo({"model": "org/custom-h3"}, worker), "org/custom-h3")

        seen_repos: list[str] = []

        def fake_try_cache(repo_id: str, filename: str):
            seen_repos.append(repo_id)
            return f"/fake-hf/{repo_id.replace('/', '--')}/snapshots/rev-{repo_id.split('/')[-1]}/{filename}"

        fake_torch = type("FakeTorch", (), {
            "__version__": "2.6.0",
            "version": type("V", (), {"cuda": "12.4"})(),
            "cuda": type("C", (), {
                "get_device_name": staticmethod(lambda: "A100"),
                "get_device_capability": staticmethod(lambda: (8, 0)),
            })(),
        })()
        with patch("huggingface_hub.try_to_load_from_cache", side_effect=fake_try_cache):
            v_default = h3_runner.versions(fake_torch, repo="MiniMaxAI/MiniMax-H3")
            v_custom = h3_runner.versions(fake_torch, repo="org/custom-h3")
            ckpt_state, _ = h3_runner.checkpoint_files("t2va", repo="org/custom-h3")

        self.assertEqual(v_default["repo"], "MiniMaxAI/MiniMax-H3")
        self.assertEqual(v_custom["repo"], "org/custom-h3")
        self.assertEqual(v_default["checkpoint_revision"], "rev-MiniMax-H3")
        self.assertEqual(v_custom["checkpoint_revision"], "rev-custom-h3")
        self.assertEqual(seen_repos, ["MiniMaxAI/MiniMax-H3", "org/custom-h3", "org/custom-h3"])
        self.assertEqual(ckpt_state, "partial")

    def test_uploaded_asset_input_keyframe_preserved_through_h3_prompt_handoff(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Uploaded Keyframe Handoff",
                "steps": [
                    {"id": "ref_in", "type": "asset_input", "name": "上传首帧", "config": {"asset_files": ["hero.png"]}},
                    {"id": "prompt_step", "type": "h3_prompt", "name": "写提示词", "config": {
                        "workflow": "fl2va", "keyframe_from": "ref_in",
                    }},
                    {"id": "vid_step", "type": "video_gen", "name": "生成视频", "config": {
                        "workflow": "fl2va", "prompts_from": "prompt_step",
                    }},
                ],
            })
            self.assertEqual(WorkflowGraph(wf["steps"]).issues, [])
            run = runtime.workflows.create_run({"workflow": wf})
            hero_bytes = make_png()
            assets_dir = runtime.workflows._assets_dir(run["id"])
            assets_dir.mkdir(parents=True, exist_ok=True)
            (assets_dir / "hero.png").write_bytes(hero_bytes)

            with patch.object(runtime.studio, "write_prompt_rich", return_value={
                "prompt": "Summary: [First Frame] A hero steps forward in golden hour light.",
                "format": "structured",
                "images_used": 1,
            }) as mock_write:
                prompt_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][1]))
            self.assertEqual(len(prompt_out["items"]), 1)
            self.assertEqual(prompt_out["items"][0]["keyframe_round_id"], "")
            self.assertEqual(prompt_out["items"][0]["keyframe_asset_file"], "hero.png")
            self.assertEqual(len(mock_write.call_args.kwargs["override_images"]), 1)

            with runtime.workflows.shot_run(run["id"], write=True) as rec:
                rec["step_states"]["prompt_step"] = {"status": "done", "output": prompt_out}
                runtime.workflows._write_run_locked(rec)

            captured_refs: list[list[bytes]] = []

            def fake_enqueue(body, ref_blobs=None, **_kw):
                captured_refs.append(list(ref_blobs or []))
                return [{"id": _kw["reservation"].job_id}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "077"}):
                vid_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][2]))
            self.assertEqual(vid_out["round_ids"], ["077"])
            self.assertEqual(captured_refs, [[hero_bytes]])

    def test_retry_once_triggers_even_when_reconcile_persists_failure_first(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            with patch.object(runtime.colab, "has_credentials", return_value=True):
                spec = normalize_job({"mode": "image", "prompt": "Reconcile race"})
                op = runtime.operations.create("once-" + "a" * 32, "race-k1", spec, retry_once=True)
                oid = op["operation_id"]
                with patch.object(runtime.studio, "_start_runner_locked", return_value=False):
                    approved = runtime.operations.approve(oid)
                first_jid = approved["items"][0]["job_id"]

                # Simulate _run_job marking the job failed in history BEFORE record_terminal runs.
                with runtime.studio._lock:
                    raw_job = runtime.studio._queue.popleft()
                    raw_job["status"] = "error"
                    raw_job["error"] = "simulated transient failure"
                    runtime.studio._history.appendleft(raw_job)

                retried_jobs: list[str] = []
                orig_retry = runtime.operations.retry

                def spy_retry(op_id, item_keys=None, **kw):
                    retried_jobs.append(f"{op_id}:{item_keys}:{kw.get('held_only')}")
                    with patch.object(runtime.studio, "_start_runner_locked", return_value=False):
                        return orig_retry(op_id, item_keys, **kw)

                with patch.object(runtime.operations, "retry", side_effect=spy_retry):
                    # First path: status read / watch reconciles the failure BEFORE record_terminal.
                    polled = runtime.operations.get(oid)
                    self.assertEqual(polled["state"], "failed")
                    # Second path: record_terminal arrives late for the already-reconciled job.
                    runtime.operations.record_terminal(raw_job)

                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and not retried_jobs:
                        time.sleep(0.02)
                    # Give any hypothetical duplicate thread a moment to settle.
                    time.sleep(0.1)

                self.assertEqual(len(retried_jobs), 1)
                self.assertEqual(retried_jobs[0], f"{oid}:['1']:False")
                after = runtime.operations.get(oid)
                self.assertEqual(after["items"][0]["retry_count"], 1)
                self.assertNotEqual(after["items"][0]["job_id"], first_jid)

    def test_video_preset_persists_and_validates_video_model(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            saved, custom = runtime.studio.save_studio_preset({
                "name": "自定义视频模型预设",
                "mode": "video",
                "model": "org/custom-h3-variant",
                "workflow": "ref2va",
                "num_frames": 141,
            })
            self.assertEqual(saved["model"], "org/custom-h3-variant")
            self.assertEqual(custom[0]["model"], "org/custom-h3-variant")

            defaulted, _ = runtime.studio.save_studio_preset({
                "name": "默认视频模型预设",
                "mode": "video",
                "workflow": "t2va",
            })
            self.assertEqual(defaulted["model"], "minimax-h3")

            with self.assertRaises(ValueError):
                runtime.studio.save_studio_preset({
                    "name": "非法视频模型",
                    "mode": "video",
                    "model": "not a valid repo!!",
                })

    def test_auto_chain_continuation_with_scene_index_without_script_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            v1 = seed_video_round(runtime, "030", prompt="Segment 1")
            wf = normalize_workflow_def({
                "name": "Standalone Continuation",
                "steps": [
                    {"id": "seg1", "type": "video_gen", "name": "段1", "config": {"workflow": "t2va", "scene_index": 1}},
                    {"id": "seg2", "type": "video_gen", "name": "段2", "config": {
                        "workflow": "fl2va",
                        "video_from": "seg1",
                        "scene_index": 2,
                        "auto_chain": {"enabled": True, "from": "previous_segment"},
                    }},
                ],
            })
            self.assertEqual(WorkflowGraph(wf["steps"]).issues, [])
            run = runtime.workflows.create_run({"workflow": wf, "topic": "Continue camera orbit smoothly"})
            with runtime.workflows.shot_run(run["id"], write=True) as rec:
                rec["step_states"]["seg1"] = {
                    "status": "done",
                    "output": {"items": [{"scene_index": 1, "round_id": v1}], "round_ids": [v1]},
                }
                runtime.workflows._write_run_locked(rec)

            submitted_prompts: list[str] = []
            captured_refs: list[int] = []

            def fake_enqueue(body, ref_blobs=None, **_kw):
                submitted_prompts.append(body["prompt"])
                captured_refs.append(len(ref_blobs or []))
                return [{"id": _kw["reservation"].job_id}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "032"}):
                out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][1]))

            self.assertEqual(out["round_ids"], ["032"])
            self.assertEqual(out["items"][0]["scene_index"], 2)
            self.assertEqual(submitted_prompts, ["Continue camera orbit smoothly"])
            self.assertEqual(captured_refs, [1])

    def test_single_keyframe_asset_input_works_with_later_scene_index(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            r1 = seed_image_round(runtime, "040", prompt="Scene 2 custom keyframe")
            wf = normalize_workflow_def({
                "name": "Single Keyframe Later Scene",
                "steps": [
                    {"id": "kf_in", "type": "asset_input", "name": "第二段首帧", "config": {"round_ids": [r1]}},
                    {"id": "h3_s2", "type": "h3_prompt", "name": "第二段提示词", "config": {
                        "workflow": "fl2va", "keyframe_from": "kf_in", "scene_index": 2,
                    }},
                    {"id": "vid_s2", "type": "video_gen", "name": "第二段视频", "config": {
                        "workflow": "fl2va", "keyframe_from": "kf_in", "scene_index": 2,
                    }},
                ],
            })
            self.assertEqual(WorkflowGraph(wf["steps"]).issues, [])
            run = runtime.workflows.create_run({"workflow": wf, "topic": "Camera glides forward along the corridor"})

            with patch.object(runtime.studio, "write_prompt_rich", return_value={
                "prompt": "Summary: [First Frame] Slow dolly forward.",
                "format": "structured",
                "images_used": 1,
            }) as mock_write:
                p_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][1]))
            self.assertEqual(p_out["items"][0]["scene_index"], 2)
            self.assertEqual(p_out["items"][0]["keyframe_round_id"], r1)
            self.assertEqual(len(mock_write.call_args.kwargs["override_images"]), 1)

            captured: list[tuple[str, int]] = []

            def fake_enqueue(body, ref_blobs=None, **_kw):
                captured.append((body["prompt"], len(ref_blobs or [])))
                return [{"id": _kw["reservation"].job_id}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "041"}):
                v_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][2]))
            self.assertEqual(v_out["items"][0]["scene_index"], 2)
            self.assertEqual(v_out["round_ids"], ["041"])
            self.assertEqual(captured, [("Camera glides forward along the corridor", 1)])

    def test_studio_recover_preserves_expanded_history_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with local_runtime(root) as rt:
                for i in range(45):
                    rt.studio._remember_job({
                        "id": f"j{i:024x}",
                        "status": "done",
                        "created_at": 1700000000 + i,
                        "finished_at": 1700000010 + i,
                        "payload": normalize_job({"mode": "image", "prompt": f"Job #{i}"}),
                    })
                with rt.studio._lock:
                    rt.studio._save_state_locked(strict=True)

            with local_runtime(root) as restarted:
                restarted.studio.recover()
                rows, total = restarted.studio.list_history(limit=20, offset=30)
                self.assertEqual(total, 45)
                self.assertEqual(len(rows), 15)

    def test_list_operations_reconciles_live_state_before_status_filter(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            with patch.object(runtime.colab, "has_credentials", return_value=True):
                spec = normalize_job({"mode": "image", "prompt": "Live status filter"})
                scope = "once-" + "b" * 32
                op = runtime.operations.create(scope, "live-filter-k1", spec)
                oid = op["operation_id"]
                with patch.object(runtime.studio, "_start_runner_locked", return_value=False):
                    approved = runtime.operations.approve(oid)
                self.assertEqual(approved["state"], "queued")

                # Simulate the queue worker starting the job while SQLite still holds state='queued'.
                with runtime.studio._lock:
                    raw_job = runtime.studio._queue.popleft()
                    raw_job["status"] = "running"
                    runtime.studio._running[raw_job["id"]] = raw_job

                running_ops = runtime.operations.list(scope=scope, status="running")
                self.assertEqual([o["operation_id"] for o in running_ops], [oid])
                self.assertEqual(running_ops[0]["state"], "running")
                queued_ops = runtime.operations.list(scope=scope, status="queued")
                self.assertEqual(queued_ops, [])

    def test_standalone_image_gen_scene_index_preserves_topic(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Standalone Image Scene",
                "steps": [
                    {"id": "img_s2", "type": "image_gen", "name": "单帧生图", "config": {
                        "scene_index": 2,
                        "width": 1536,
                        "height": 896,
                    }},
                ],
            })
            self.assertEqual(WorkflowGraph(wf["steps"]).issues, [])
            topic = "Portrait of a model lying down on a wool rug, warm lamp light"
            run = runtime.workflows.create_run({"workflow": wf, "topic": topic})

            submitted: list[str] = []

            def fake_enqueue(body, ref_blobs=None, **_kw):
                submitted.append(body["prompt"])
                return [{"id": _kw["reservation"].job_id}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "051"}):
                out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(run["id"]), wf["steps"][0]))

            self.assertEqual(out["round_ids"], ["051"])
            self.assertEqual(out["items"][0]["scene_index"], 2)
            self.assertEqual(submitted, [topic])
            saved_logs = runtime.workflows.get_run(run["id"]).get("logs") or []
            self.assertFalse(any("提示词提醒" in line for line in saved_logs), saved_logs)

    def test_auto_confirm_run_rebases_revision_and_preserves_concurrent_edit_guard(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            runtime.update_agent_settings({"auto_confirm": True})
            wf = normalize_workflow_def({
                "name": "Auto Start Rebase Flow",
                "steps": [
                    {"id": "refs", "type": "asset_input", "name": "素材", "config": {}},
                ],
            })
            run = runtime.workflows.create_run({"workflow": wf, "topic": "Initial topic"})
            rid = run["id"]
            editor = EditorTools(
                runtime,
                {"topic": run["topic"], "workflow": copy.deepcopy(run["workflow"])},
                run_id=rid,
                revision=editor_revision(run),
            )

            # 1. Auto-start -> wait until done -> edit -> auto-start again in the same turn.
            started = editor.call("studio_request_run", {"auto_confirm": True})
            self.assertTrue(started["started"])
            watched = editor.call("studio_run_status", {"op": "watch", "wait_until": "terminal", "timeout_ms": 5000})
            self.assertTrue(watched["matched"])
            self.assertEqual(watched["status"], "done")
            self.assertEqual(editor.revision, editor_revision(runtime.workflows.get_run(rid)))

            editor.call("studio_edit_workflow", {"operations": [{"op": "set_topic", "text": "Revised topic"}]})
            started2 = editor.call("studio_request_run", {"auto_confirm": True})
            self.assertTrue(started2["started"])
            watched2 = editor.call("studio_run_status", {"op": "watch", "wait_until": "terminal", "timeout_ms": 5000})
            self.assertTrue(watched2["matched"])
            self.assertEqual(runtime.workflows.get_run(rid)["topic"], "Revised topic")

            # 2. Edit after completion without auto-starting again -> end-of-turn save uses fresh revision.
            editor.call("studio_edit_workflow", {"operations": [{"op": "set_topic", "text": "End of turn topic"}]})
            saved = runtime.workflows.update_run_config(rid, {
                "topic": editor.editor["topic"],
                "workflow": editor.editor["workflow"],
                "if_revision": editor.revision,
            })
            self.assertEqual(saved["topic"], "End of turn topic")
            editor.original = copy.deepcopy(editor.editor)
            editor.revision = editor_revision(saved)

            # 3. Concurrent external edit after an agent-started run finishes must still trigger revision_conflict.
            started3 = editor.call("studio_request_run", {"auto_confirm": True})
            self.assertTrue(started3["started"])
            # Wait at engine level so the run reaches 'done', then simulate a concurrent edit from another tab.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and runtime.workflows.get_run(rid)["status"] == "running":
                time.sleep(0.05)
            self.assertEqual(runtime.workflows.get_run(rid)["status"], "done")
            runtime.workflows.update_run_config(rid, {"topic": "External tab edit"})

            watched3 = editor.call("studio_run_status", {"op": "watch", "wait_until": "terminal", "timeout_ms": 5000})
            self.assertTrue(watched3["matched"])
            self.assertNotEqual(editor.revision, editor_revision(runtime.workflows.get_run(rid)))
            editor.call("studio_edit_workflow", {"operations": [{"op": "set_topic", "text": "Conflicting edit"}]})
            with self.assertRaises(HarnessError) as ctx:
                editor.call("studio_request_run", {"auto_confirm": True})
            self.assertEqual(ctx.exception.code, "revision_conflict")

            # 4. Even with NO staged edits, a concurrent external update must block auto-start atomically.
            fresh_run = runtime.workflows.create_run({"workflow": wf, "topic": "Before external change"})
            fresh_rid = fresh_run["id"]
            stale_editor = EditorTools(
                runtime,
                {"topic": fresh_run["topic"], "workflow": copy.deepcopy(fresh_run["workflow"])},
                run_id=fresh_rid,
                revision=editor_revision(fresh_run),
            )
            runtime.workflows.update_run_config(fresh_rid, {"topic": "Changed by another tab"})
            with self.assertRaises(HarnessError) as ctx2:
                stale_editor.call("studio_request_run", {"auto_confirm": True})
            self.assertEqual(ctx2.exception.code, "revision_conflict")
            self.assertEqual(runtime.workflows.get_run(fresh_rid)["status"], "draft")

    def test_rewrite_shot_preserves_uploaded_asset_input_keyframe(self):
        from draw_studio.workflows.shot_service import RewriteInput, prepare_rewrite, read_shots, rewrite_materials

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Uploaded Asset Shot Rewrite",
                "steps": [
                    {"id": "assets", "type": "asset_input", "name": "上传图", "config": {"asset_files": ["hero.png"]}},
                    {"id": "prompt", "type": "h3_prompt", "name": "提示词", "config": {
                        "keyframe_from": "assets",
                        "workflow": "fl2va",
                    }},
                ],
            })
            run = runtime.workflows.create_run({"workflow": wf, "topic": "Warm lamp light room"})
            rid = run["id"]
            assets_dir = runtime.workflows._assets_dir(rid)
            assets_dir.mkdir(parents=True, exist_ok=True)
            hero_bytes = make_png((48, 32), (210, 120, 60))
            (assets_dir / "hero.png").write_bytes(hero_bytes)

            def fake_write_prompt_rich(brief, **_kw):
                return {"prompt": "Static medium shot of the warm-lit room.", "format": "plain", "images_used": 1}

            with patch.object(runtime.studio, "write_prompt_rich", side_effect=fake_write_prompt_rich):
                asset_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(rid), wf["steps"][0]))
                runtime.workflows.update_step_output(rid, "assets", asset_out)
                prompt_out = runtime.workflows._run_step(StepExecution(runtime.workflows.get_run(rid), wf["steps"][1]))
                runtime.workflows.update_step_output(rid, "prompt", prompt_out)

            shots = read_shots(runtime, rid, "prompt")
            self.assertEqual(len(shots), 1)
            self.assertIsNone(shots[0]["keyframe_round_id"])
            self.assertEqual(shots[0]["keyframe_asset_file"], "hero.png")

            proposal, jobs = prepare_rewrite(
                runtime,
                RewriteInput(shot_ids=[shots[0]["shot_id"]], instruction="Add a gentle camera push-in"),
                scope=rid,
                run_id=rid,
                step_id="prompt",
            )
            self.assertEqual(len(jobs), 1)
            _brief, params = jobs[0]
            self.assertTrue(params["has_image"])
            self.assertEqual(params["ref_count"], 1)
            self.assertEqual(params["override_images"], [("<Picture 1> (First Frame at 0.00s)", hero_bytes)])
            self.assertEqual(len(proposal["references_used"]), 1)
            self.assertEqual(proposal["references_used"][0]["id"], "asset:hero.png")
            self.assertIn(f"api/workflows/runs/{rid}/assets/hero.png?thumb=1", proposal["references_used"][0]["thumb"])

            materials = rewrite_materials(jobs)
            self.assertEqual(len(materials["images"]), 1)
            self.assertIn("Active mode: I2VA", materials["tasks"][0]["guide"])
            self.assertIn("<Picture 1> (from [Shot 1]) is fully referenced", materials["tasks"][0]["guide"])

    # ── #143: studio_edit_workflow batch error diagnostics ──────────────

    def test_edit_workflow_batch_error_reports_index_op_fields_and_hint(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf_tools = EditorTools(
                runtime,
                {"workflow": {"name": "Batch", "steps": [{"id": "s1", "type": "asset_input", "name": "输入", "config": {}}]}, "topic": ""},
                workspace="workflow",
            )
            # 1. Wrong field on rename_workflow at index 1 reports index, op, field, and allowed keys.
            err_field = self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": [
                    {"op": "set_topic", "text": "雨夜拉面"},
                    {"op": "rename_workflow", "text": "错误字段名"},
                ],
            })
            self.assertEqual(err_field.details.get("operation_index"), 1)
            self.assertEqual(err_field.details.get("op"), "rename_workflow")
            self.assertEqual(err_field.details.get("fields"), ["text"])
            self.assertIn("operations[1]", err_field.details.get("reason", ""))
            self.assertIn("name", err_field.details.get("hint", ""))

            # 2. Unknown op at index 1 lists allowed operations in hint.
            err_op = self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "ok"}, {"op": "bogus_op"}],
            })
            self.assertEqual(err_op.details.get("operation_index"), 1)
            self.assertEqual(err_op.details.get("op"), "bogus_op")
            self.assertEqual(err_op.details.get("fields"), ["op"])
            self.assertIn("rename_workflow", err_op.details.get("hint", ""))

            # 3. Non-dict item at index 0 and bare ValueError at index 1 both carry index context.
            err_non_dict = self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": ["not-an-object"],
            })
            self.assertEqual(err_non_dict.details.get("operation_index"), 0)
            self.assertIn("operations[0]", err_non_dict.details.get("reason", ""))

            err_val = self.assert_code("invalid_argument", wf_tools.call, "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "ok"}, {"op": "move_step", "step_id": "s1"}],
            })
            self.assertEqual(err_val.details.get("operation_index"), 1)
            self.assertEqual(err_val.details.get("op"), "move_step")
            self.assertEqual(err_val.details.get("step_id"), "s1")
            self.assertEqual(err_val.details.get("fields"), ["operations[1]"])
            self.assertIn("operations[1]", err_val.details.get("reason", ""))

            # 4. not_found preserves machine-readable step_not_found reason while adding operation_index & op.
            err_missing = self.assert_code("not_found", wf_tools.call, "studio_edit_workflow", {
                "operations": [{"op": "set_topic", "text": "ok"}, {"op": "update_step", "step_id": "missing", "name": "X"}],
            })
            self.assertEqual(err_missing.details.get("reason"), "step_not_found")
            self.assertEqual(err_missing.details.get("operation_index"), 1)
            self.assertEqual(err_missing.details.get("op"), "update_step")
            self.assertEqual(err_missing.details.get("step_id"), "missing")

    # ── #144: llm_script independent timeout + periodic progress ──────

    def test_llm_script_independent_timeout_and_periodic_progress(self):
        from draw_studio.workflows import copilot as copilot_mod
        from draw_studio.workflows.dsh_daemon import TURN_IDLE_SECONDS
        from draw_studio.workflows.prompt_rules import PromptConversation
        from draw_studio.workflows.steps import script as script_mod

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Long Script",
                "steps": [{"id": "script", "type": "llm_script", "name": "分镜", "config": {"scene_count": 4}}],
            })
            run = runtime.workflows.create_run({"workflow": wf, "topic": "深夜拉面馆"})
            rid = run["id"]
            seen: dict = {"timeouts": [], "progress": []}
            orig_set_progress = runtime.workflows._set_step_progress

            def record_progress(run_id, step_id, text):
                seen["progress"].append(text)
                orig_set_progress(run_id, step_id, text)

            def slow_call_llm(messages, **kwargs):
                seen["timeouts"].append(kwargs.get("timeout"))
                conv = kwargs.get("conversation")
                if conv and conv.on_progress:
                    conv.on_progress("kimi-k3.1-pro", 1280)
                time.sleep(0.14)
                return json.dumps({
                    "title": "拉面馆", "style_bible": "暖光胶片",
                    "scenes": [{"index": 1, "title": "开场", "duration_s": 5, "keyframe_prompt": "猫"}],
                }), "kimi-k3.1-pro"

            with patch.object(script_mod, "LLM_SCRIPT_PROGRESS_INTERVAL_SECONDS", 0.04), \
                 patch.object(runtime.workflows, "_set_step_progress", side_effect=record_progress), \
                 patch.object(runtime.studio, "call_llm", side_effect=slow_call_llm):
                out = script_mod.exec_llm_script(runtime.workflows, StepExecution(run, wf["steps"][0]))

            self.assertEqual(out["model"], "kimi-k3.1-pro")
            self.assertEqual(seen["timeouts"], [script_mod.LLM_SCRIPT_TIMEOUT_SECONDS])
            self.assertGreater(script_mod.LLM_SCRIPT_TIMEOUT_SECONDS, 180)
            self.assertTrue(
                any("kimi-k3.1-pro" in msg and "1,280" in msg and "已耗时" in msg for msg in seen["progress"]),
                seen["progress"],
            )
            # Heartbeat must be fully stopped before returning so later status writes are never clobbered.
            count_after = len(seen["progress"])
            time.sleep(0.08)
            self.assertEqual(len(seen["progress"]), count_after)

            # run_prompt_turn splits idle timeout vs total ceiling only for parallel_step workflow calls.
            dsh_calls: list[dict] = []

            def fake_run_turn(editor, key, turn_id, message, prior, on_event, cancel, **kwargs):
                dsh_calls.append(kwargs)
                on_event({"type": "session", "model": "kimi-k3.1-pro"})
                on_event({"type": "text_delta", "text": "hello "})
                on_event({"type": "text_delta", "text": "world"})
                return "hello world"

            events: list[tuple[str, int]] = []
            with patch.object(runtime.dsh, "run_turn", side_effect=fake_run_turn):
                conv_parallel = PromptConversation(
                    rid, "workflow", "分镜", rid, "script", parallel_step=True,
                    on_progress=lambda m, c: events.append((m, c)),
                )
                copilot_mod.run_prompt_turn(runtime, conv_parallel, "guide", "user", [], "init", timeout=600)
                conv_nested = PromptConversation("cr_" + "1" * 32, "image", "改写", parallel_step=False)
                copilot_mod.run_prompt_turn(runtime, conv_nested, "guide", "user", [], "init", timeout=180)

            self.assertEqual(dsh_calls[0]["timeout_seconds"], TURN_IDLE_SECONDS)
            self.assertEqual(dsh_calls[0]["max_seconds"], 600)
            self.assertEqual(dsh_calls[1]["timeout_seconds"], 180)
            self.assertEqual(dsh_calls[1]["max_seconds"], 180)
            self.assertIn(("kimi-k3.1-pro", 11), events)

    # ── #152: image assistant engine sync from model_registry SSOT ────

    def test_image_assistant_derives_engine_from_model_registry_and_rejects_conflicts(self):
        from draw_studio.colab.model_registry import model_engine

        self.assertEqual(model_engine("qwen-2.1-bf16", mode="image"), "diffusers")
        self.assertEqual(model_engine("Qwen/Qwen-Image-2.1", mode="image"), "diffusers")
        self.assertEqual(model_engine("flux2-dev", mode="image"), "diffusers")
        self.assertEqual(model_engine("comfyui:qwen-image-2.1/foo.gguf", mode="image"), "comfyui")
        self.assertIsNone(model_engine("unknown/repo", mode="image"))

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            comfy_cfg = {
                "template": "qwen-image-2.1",
                "diffusion": "https://huggingface.co/owner/repo/resolve/main/diff.gguf",
                "text_encoder": "https://huggingface.co/owner/repo/resolve/main/te.safetensors",
                "vae": "https://huggingface.co/owner/repo/resolve/main/vae.safetensors",
            }
            comfy_composer = {
                "mode": "image", "engine": "comfyui", "model": "qwen-2.1-bf16",
                "prompt": "Neon alley", "comfy": comfy_cfg, "revision": "a" * 32,
            }
            tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                                scope="cr_" + "a" * 32, workspace="image", composer=comfy_composer)

            # 1. Invalid model must be rejected instead of silently ignored under comfyui.
            self.assert_code("invalid_argument", tools.call, "studio_generation", {
                "op": "edit_composer", "spec": {"model": "completely-invalid-model!!!"},
            })

            # 2. Setting a Diffusers model switches engine back to diffusers across patch, context, prepare & submit.
            edited = tools.call("studio_generation", {"op": "edit_composer", "spec": {"model": "qwen-2.1-bf16"}})
            self.assertEqual(edited["composer_patch"]["changes"]["engine"], "diffusers")
            self.assertEqual(edited["composer_patch"]["changes"]["model"], "qwen-2.1-bf16")
            ctx = tools.call("studio_read_context", {})
            self.assertEqual((ctx["composer"]["engine"], ctx["composer"]["model"]), ("diffusers", "qwen-2.1-bf16"))
            prep = tools.call("studio_generation", {"op": "prepare", "spec": {}})
            self.assertEqual((prep["parameters"]["engine"], prep["parameters"]["model"]), ("diffusers", "qwen-2.1-bf16"))
            submitted = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "switch-diff", "spec": {}})
            self.assertEqual(submitted["operation"]["model"], "Qwen-Image-2.1 · BF16")

            # 3. Direct prepare with model (no prior edit_composer) also switches engine to diffusers.
            direct_tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                                       scope="cr_" + "b" * 32, workspace="image", composer=comfy_composer)
            direct_prep = direct_tools.call("studio_generation", {"op": "prepare", "spec": {"model": "flux2-dev"}})
            self.assertEqual((direct_prep["parameters"]["engine"], direct_prep["parameters"]["model"]), ("diffusers", "flux2-dev"))

            # 4. Reverse: setting comfy on a diffusers draft switches engine to comfyui.
            diff_tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                                     scope="cr_" + "c" * 32, workspace="image",
                                     composer={"mode": "image", "engine": "diffusers", "model": "qwen-2.1-bf16",
                                               "prompt": "Neon alley", "revision": "c" * 32})
            rev = diff_tools.call("studio_generation", {"op": "edit_composer", "spec": {"comfy": comfy_cfg}})
            self.assertEqual(rev["composer_patch"]["changes"]["engine"], "comfyui")
            rev_prep = diff_tools.call("studio_generation", {"op": "prepare", "spec": {}})
            self.assertEqual(rev_prep["parameters"]["engine"], "comfyui")

            # 5. Explicit conflicts & unsupported GGUF custom_transformer_* rejected with hint.
            for bad_spec in (
                {"engine": "comfyui", "model": "qwen-2.1-bf16"},
                {"engine": "diffusers", "comfy": {"sampler": "euler"}},
                {"model": "qwen-2.1-bf16", "comfy": {"sampler": "euler"}},
                {"model": "comfyui:qwen-image-2.1/diff.gguf"},
                {"custom_transformer_repo": "unsloth/Qwen-Image-2.1-GGUF", "custom_transformer_file": "q.gguf"},
                {"model": "flux2-dev", "custom_transformer_repo": "unsloth/Qwen-Image-2.1-GGUF"},
            ):
                err = self.assert_code("invalid_argument", diff_tools.call, "studio_generation", {
                    "op": "edit_composer", "spec": bad_spec,
                })
                self.assertTrue(err.details.get("hint"))

            # Specifying a GGUF-capable model from model_registry with custom_transformer_* succeeds,
            # while explicitly passing empty model="" with custom_transformer_* resolves to default BF16 and is rejected.
            gguf_ok = diff_tools.call("studio_generation", {
                "op": "edit_composer",
                "spec": {
                    "model": "qwen-2.1-q5",
                    "custom_transformer_repo": "unsloth/Qwen-Image-2.1-GGUF",
                    "custom_transformer_file": "qwen-image-2.1-Q5_K_M.gguf",
                },
            })
            self.assertEqual(gguf_ok["composer_patch"]["changes"]["engine"], "diffusers")
            self.assertEqual(gguf_ok["composer_patch"]["changes"]["model"], "qwen-2.1-q5")
            self.assert_code("invalid_argument", diff_tools.call, "studio_generation", {
                "op": "edit_composer",
                "spec": {"model": "", "custom_transformer_file": "qwen-image-2.1-Q5_K_M.gguf"},
            })

            # Switching comfyui -> diffusers -> fresh comfyui resets stale comfy sampler/denoise cleanly.
            roundtrip = EditorTools(
                runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                scope="cr_" + "7" * 32, workspace="image",
                composer={"mode": "image", "engine": "comfyui", "model": "qwen-2.1-bf16", "prompt": "Neon",
                          "comfy": {**comfy_cfg, "sampler": "heun", "scheduler": "karras", "denoise": 0.7}, "revision": "7" * 32},
            )
            roundtrip.call("studio_generation", {"op": "edit_composer", "spec": {"model": "qwen-2.1-bf16"}})
            back = roundtrip.call("studio_generation", {
                "op": "edit_composer",
                "spec": {"comfy": {"diffusion": "https://huggingface.co/owner/repo/resolve/main/new.gguf"}},
            })
            self.assertEqual(back["composer_patch"]["changes"]["comfy"]["sampler"], "euler")
            self.assertEqual(back["composer_patch"]["changes"]["comfy"]["denoise"], 1.0)

    # ── #153: studio_references syncs composer.has_image ──────────────

    def test_studio_references_syncs_composer_has_image_and_ephemeral_bridge(self):
        from draw_studio.workflows.agent_bridge import ToolBridge
        from draw_studio.workflows.composer_sessions import sync_composer
        from draw_studio.workflows.operation_service import MaskInput

        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            img_path = Path(tmp) / "cat.png"
            img_path.write_bytes(make_png((32, 24), (240, 140, 60)))
            r1 = runtime.store.save(img_path, "image", {"prompt": "orange cat"})
            mask = runtime.operations.create_mask(MaskInput(source_id=r1, strokes=[{"size": 0.1, "points": [[0.2, 0.2], [0.5, 0.5]]}]))

            # 1. Image workspace: use_round(first) turns on has_image, disables chain & clears active mask_id.
            tools = EditorTools(
                runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                scope="cr_" + "d" * 32, workspace="image",
                composer={"mode": "image", "prompt": "cat at ramen bar", "has_image": False,
                          "chain": True, "mask_id": mask["mask_id"], "revision": "d" * 32},
            )
            res = tools.call("studio_references", {"op": "use_round", "slot": "first", "round_id": r1})
            self.assertEqual(res["composer_patch"]["changes"], {"has_image": True, "chain": False, "mask_id": None})
            ctx = tools.call("studio_read_context", {})
            self.assertTrue(ctx["composer"]["has_image"])
            self.assertFalse(ctx["composer"]["chain"])
            self.assertIsNone(ctx["composer"]["mask_id"])
            prep = tools.call("studio_generation", {"op": "prepare", "spec": {}})
            self.assertTrue(prep["parameters"]["has_image"])
            self.assertEqual(prep["references"]["images"], 1)

            # 2. Explicit edit_composer override still wins after studio_references.
            tools.call("studio_generation", {"op": "edit_composer", "spec": {"has_image": False}})
            self.assertFalse(tools.call("studio_read_context", {})["composer"]["has_image"])

            # 3. Re-add then clear first slot resets has_image to False so prepare stays valid t2i.
            tools.call("studio_references", {"op": "use_round", "slot": "first", "round_id": r1})
            cleared = tools.call("studio_references", {"op": "clear", "slot": "first"})
            self.assertFalse(cleared["composer_patch"]["changes"]["has_image"])
            prep_t2i = tools.call("studio_generation", {"op": "prepare", "spec": {}})
            self.assertFalse(prep_t2i["parameters"]["has_image"])
            self.assertEqual(prep_t2i["references"]["images"], 0)

            # 4. Video workspace (fl2va): use_round(first) enables has_image, clear disables it.
            vtools = EditorTools(
                runtime, {"topic": "", "workflow": {"name": "视频", "steps": []}},
                scope="cr_" + "e" * 32, workspace="video",
                composer={"mode": "video", "workflow": "fl2va", "prompt": "cat eats ramen",
                          "has_image": False, "revision": "e" * 32},
            )
            vres = vtools.call("studio_references", {"op": "use_round", "slot": "first", "round_id": r1})
            self.assertTrue(vres["composer_patch"]["changes"]["has_image"])
            vclr = vtools.call("studio_references", {"op": "clear", "slot": "first"})
            self.assertFalse(vclr["composer_patch"]["changes"]["has_image"])

            # 5. Reused historical local mask (has_local_mask=True, mask_id=None, has_image=True):
            #    clear(first) must NOT wipe the local mask; use_round(first) MUST clear it and enable useRef.
            local_mask_tools = EditorTools(
                runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                scope="cr_" + "1" * 32, workspace="image",
                composer={"mode": "image", "prompt": "masked edit", "has_image": True, "chain": False,
                          "mask_id": None, "has_local_mask": True, "revision": "1" * 32},
            )
            self.assertNotIn("composer_patch", local_mask_tools.call("studio_references", {"op": "clear", "slot": "first"}))
            lm_use = local_mask_tools.call("studio_references", {"op": "use_round", "slot": "first", "round_id": r1})
            self.assertEqual(lm_use["composer_patch"]["changes"], {"has_image": True, "chain": False, "mask_id": None})
            self.assertNotIn("has_local_mask", local_mask_tools.call("studio_read_context", {})["composer"])

            # Direct edit_composer(has_image=True) on local mask also clears local mask so later clear(first) turns off has_image.
            lm_direct = EditorTools(
                runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}},
                scope="cr_" + "8" * 32, workspace="image",
                composer={"mode": "image", "prompt": "masked edit", "has_image": True, "chain": False,
                          "mask_id": None, "has_local_mask": True, "revision": "8" * 32},
            )
            lm_direct.call("studio_generation", {"op": "edit_composer", "spec": {"has_image": True}})
            lm_cleared = lm_direct.call("studio_references", {"op": "clear", "slot": "first"})
            self.assertFalse(lm_cleared["composer_patch"]["changes"]["has_image"])

            # 6. Ephemeral ToolBridge stages studio_references patch, normalizes ack without false conflict,
            #    and surfaces structured revision_conflict (with references_updated=True) when draft changed mid-call.
            from draw_studio.workflows.composer_sessions import composer_stage_key
            sid = "cr_" + "f" * 32
            img_stage = composer_stage_key("image")
            vid_stage = composer_stage_key("video")
            snap = {"mode": "image", "prompt": "cat", "engine": "comfyui", "comfy": {"sampler": "euler"},
                    "has_image": False, "chain": False, "mask_id": mask["mask_id"], "revision": "f" * 32}
            sync_composer(runtime.harness_store, img_stage, "cli-1", "f" * 32, "image", snap, claim=True)
            bridge = ToolBridge(runtime=runtime)
            ephemeral_res = bridge.handle("/tool", {
                "session_id": sid, "name": "studio_references",
                "args": {"op": "use_round", "slot": "first", "round_id": r1},
            })
            self.assertEqual(ephemeral_res.get("delivery"), "pending_browser")
            self.assertTrue(ephemeral_res["composer_patch"]["changes"]["has_image"])
            polled = sync_composer(runtime.harness_store, img_stage, "cli-1", "f" * 32, "image", None)
            new_rev = polled["patch"]["revision"]
            # Browser acks new_rev with normalized snapshot (mask_id omitted) -> zero false conflict!
            ack_snap = {"mode": "image", "prompt": "cat", "engine": "comfyui", "comfy": {"sampler": "euler"},
                        "has_image": True, "chain": False, "revision": new_rev}
            self.assertEqual(sync_composer(runtime.harness_store, img_stage, "cli-1", new_rev, "image", ack_snap), {})

            # Concurrent browser edit during ephemeral studio_references surfaces structured conflict instead of silent drop.
            sid2 = "cr_" + "2" * 32
            snap2 = {"mode": "image", "prompt": "v1", "has_image": False, "chain": False, "revision": "2" * 32}
            sync_composer(runtime.harness_store, img_stage, "cli-1", "2" * 32, "image", snap2, claim=True)
            from draw_studio.workflows import agent_bridge as bridge_mod
            orig_stage = bridge_mod.stage_composer

            def race_stage(store, key, patch):
                sync_composer(store, key, "cli-1", "3" * 32, "image", {**snap2, "prompt": "v2", "revision": "3" * 32})
                return orig_stage(store, key, patch)

            with patch.object(bridge_mod, "stage_composer", side_effect=race_stage):
                err_race = self.assert_code("revision_conflict", bridge.handle, "/tool", {
                    "session_id": sid2, "name": "studio_references",
                    "args": {"op": "use_round", "slot": "first", "round_id": r1},
                })
            self.assertTrue(err_race.details.get("references_updated"))
            self.assertTrue(err_race.details.get("hint"))

            # Video fl2va last-slot conflict points to has_last_image (not has_image).
            sid3 = "cr_" + "4" * 32
            runtime.harness_store.ensure_session(key=sid3, scope=sid3, workspace="video")
            vsnap = {"mode": "video", "workflow": "fl2va", "prompt": "v1", "has_image": False, "has_last_image": False, "revision": "4" * 32}
            sync_composer(runtime.harness_store, vid_stage, "cli-1", "4" * 32, "video", vsnap, claim=True)

            def race_last(store, key, patch):
                sync_composer(store, key, "cli-1", "5" * 32, "video", {**vsnap, "prompt": "v2", "revision": "5" * 32})
                return orig_stage(store, key, patch)

            with patch.object(bridge_mod, "stage_composer", side_effect=race_last):
                err_last = self.assert_code("revision_conflict", bridge.handle, "/tool", {
                    "session_id": sid3, "name": "studio_references",
                    "args": {"op": "use_round", "slot": "last", "round_id": r1},
                })
            self.assertIn("has_last_image", err_last.details.get("reason", ""))
            self.assertIn("has_last_image", err_last.details.get("hint", ""))
            self.assertNotIn("edit_composer", err_last.details.get("hint", ""))

    # ── #154: multi-keyword AND search across Store.list & studio_find_assets ──

    def test_find_assets_and_gallery_multi_keyword_idea_and_hash_id(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            img_path = Path(tmp) / "sample.png"
            img_path.write_bytes(make_png((24, 24), (200, 120, 40)))
            r1 = runtime.store.save(img_path, "image", {
                "prompt": "一只可爱的橘猫坐在深夜温暖的拉面馆吧台前",
                "model": "qwen-2.1-bf16",
            })
            r2 = runtime.store.save(img_path, "image", {
                "prompt": "A cinematic orange tabby cat eating noodles inside a glowing ramen shop",
                "idea": "深夜拉面馆里的橘猫",
                "model": "flux2-dev",
            })
            for _ in range(8):
                runtime.store.save(img_path, "image", {"prompt": "unrelated landscape", "model": "flux2-dev"})
            # Now 010 also exists; searching #001 or 1 must match only 001, not 010.

            tools = EditorTools(runtime, {"topic": "", "workflow": {"name": "生图", "steps": []}}, workspace="image")
            find_ids = lambda q: [row["id"] for row in tools.call("studio_find_assets", {"query": q})]
            self.assertEqual(set(find_ids("橘猫 拉面馆")), {r1, r2})
            self.assertEqual(set(find_ids("橘猫\u3000拉面馆")), {r1, r2})
            self.assertEqual(find_ids("ORANGE   ramen"), [r2])
            self.assertEqual(find_ids("橘猫 ramen"), [r2])
            self.assertEqual(find_ids("qwen 橘猫"), [r1])
            self.assertEqual(find_ids("#001"), [r1])
            self.assertEqual(find_ids("#１"), [])
            self.assertEqual(find_ids("#1"), [r1])
            self.assertEqual(find_ids("1"), [r1])
            self.assertEqual(find_ids("#002 拉面馆"), [r2])
            self.assertEqual(find_ids("橘猫 不存在词"), [])


if __name__ == "__main__":
    unittest.main()
