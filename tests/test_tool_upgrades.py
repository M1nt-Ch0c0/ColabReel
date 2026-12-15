"""Comprehensive tests covering ColabReel tool & workflow upgrades (D1–D17, T1–T3, T5–T8)."""
from __future__ import annotations

import copy
import io
import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from draw_studio.application import create_app
from draw_studio.colab import h3_runner, worker
from draw_studio.generation.hub_metadata import (
    assess_reference_support,
    parse_gguf_header,
    probe_backend_loadability,
)
from draw_studio.generation.parameters import _detect_weight_format, normalize_job, validate_video_model
from draw_studio.generation.prompt_guard import evaluate_image_guards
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


def make_gguf_bytes(arch: str, version: int = 3) -> bytes:
    """Build a minimal valid GGUF header containing general.architecture."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", 0)  # tensor_count
    out += struct.pack("<Q", 1)  # metadata_kv_count
    key = b"general.architecture"
    val = arch.encode("utf-8")
    out += struct.pack("<Q", len(key)) + key
    out += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    out += struct.pack("<Q", len(val)) + val
    return bytes(out)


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

            # Verify h3_runner.shadow passes /content/reference_video.mp4 even when video_round_id is popped
            import sys
            from types import SimpleNamespace
            captured_video = {}

            def fake_shape_for(job_arg, refs_arg, video_arg, last_arg):
                captured_video["video"] = video_arg
                raise OSError("stop after shape_for")

            fake_worker = SimpleNamespace(
                _load_ref_paths=lambda _j: [],
                _load_last_ref_path=lambda _j: None,
                _run_video_job=lambda *_a, **_kw: None,
            )
            fake_torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: False),
            )
            with patch.dict(sys.modules, {"torch": fake_torch}), \
                 patch.object(h3_runner, "shape_for", side_effect=fake_shape_for):
                h3_runner.shadow(fake_worker, stripped_job, "")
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

            with patch("draw_studio.workflows.engine.video.stitch_videos", side_effect=fake_stitch):
                out = runtime.workflows._exec_video_stitch(
                    runtime.workflows.get_run(rid),
                    norm["steps"][-1],
                )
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
                return [{"id": "j" + "a" * 24}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": v1, "seed": 7}):
                result = runtime.workflows._exec_video_gen(runtime.workflows.get_run(run["id"]), wf["steps"][2])

            self.assertEqual(len(captured_jobs), 1)
            self.assertEqual(captured_jobs[0][0]["prompt"], "Prompt 2")
            self.assertEqual(len(captured_jobs[0][1]), 1)
            self.assertTrue(len(captured_jobs[0][1][0]) > 100)  # real PNG extracted from previous MP4's last frame
            self.assertEqual(result["items"][0]["scene_index"], 2)
            self.assertTrue(result["items"][0]["keyframe_round_id"])

    # ── D4 / T2 / T3: pose_guard & portrait lint ──────────────────────

    def test_d4_t2_t3_pose_guard_and_portrait_lint(self):
        risky_prompt = "1536x896横图，角色俯卧在地板上，机位齐平地面 35cm，上方 1.2m 向下 20 度拍摄"
        warns, blocks = evaluate_image_guards(risky_prompt, 1536, 896)
        self.assertEqual(blocks, [])
        self.assertTrue(any(w["code"] == "pose_structure_risk" for w in warns))
        pose_warn = next(w for w in warns if w["code"] == "pose_structure_risk")
        self.assertEqual(len(pose_warn["alternatives"]), 3)

        # Blocking mode on pose_guard
        _, blocks2 = evaluate_image_guards(risky_prompt, 1536, 896, pose_guard={"enabled": True, "on_risk": "block"})
        self.assertEqual(len(blocks2), 1)

        # Portrait lint rules
        stiff_prompt = "正面站立，双脚与肩同宽，双臂自然下垂，完整全身入画，浅灰背景"
        _, lint_blocks = evaluate_image_guards(
            stiff_prompt, 1024, 1536,
            lint={"enabled": True, "block": True, "ruleset": "portrait"},
        )
        codes = {item["code"] for item in lint_blocks}
        self.assertEqual(codes, {"portrait_stiff_pose", "portrait_full_body_small_face", "portrait_studio_backdrop"})

        # End-to-end through studio_generation
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            tools = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}, "topic": ""},
                                workspace="image", composer={"mode": "image", "prompt": risky_prompt, "width": 1536, "height": 896, "revision": "a" * 32})
            prep = tools.call("studio_generation", {"op": "prepare"})
            self.assertTrue(any(w["code"] == "pose_structure_risk" for w in prep.get("warnings", [])))

            # Default non-blocking submit succeeds with warnings
            sub = tools.call("studio_generation", {"op": "submit_image", "idempotency_key": "pose-warn-ok"})
            self.assertIn("operation_id", sub)
            self.assertTrue(any(w["code"] == "pose_structure_risk" for w in sub.get("warnings", [])))

            # Explicit block rejects submission
            err = self.assert_code("invalid_argument", tools.call, "studio_generation", {
                "op": "submit_image",
                "idempotency_key": "pose-block",
                "spec": {"pose_guard": {"enabled": True, "on_risk": "block"}},
            })
            self.assertTrue(err.details.get("violations"))

    # ── D5 / T8: GGUF format detection, header probe, ref_applied ─────

    def test_d5_t8_gguf_header_probe_and_ref_applied(self):
        self.assertEqual(_detect_weight_format("qwen-image21-bf16.gguf"), "GGUF")
        self.assertEqual(_detect_weight_format("model-fp8.safetensors"), "FP8")

        header_bad = parse_gguf_header(make_gguf_bytes("qwen_image21"))
        self.assertEqual(header_bad["general.architecture"], "qwen_image21")
        header_ok = parse_gguf_header(make_gguf_bytes("flux"))
        self.assertEqual(header_ok["general.architecture"], "flux")

        comfy_payload = {
            "mode": "image",
            "engine": "comfyui",
            "comfy": {
                "template": "flux",
                "diffusion": {"source": "hf", "repo_id": "org/qwen-gguf", "filename": "model.gguf", "revision": "main", "ext": ".gguf"},
                "denoise": 1.0,
            },
        }
        with patch("draw_studio.generation.hub_metadata.gguf_header", return_value=header_bad):
            probe = probe_backend_loadability(comfy_payload)
        self.assertFalse(probe["can_load"])
        self.assertEqual(probe["arch"], "qwen_image21")

        with patch("draw_studio.generation.hub_metadata.gguf_header", return_value=header_ok):
            probe_ok = probe_backend_loadability(comfy_payload)
        self.assertTrue(probe_ok["can_load"])
        self.assertEqual(probe_ok["arch"], "flux")

        # ref_applied detection for ComfyUI denoise=1.0 vs <1.0
        ref_ignored = assess_reference_support(comfy_payload, ref_count=1)
        self.assertFalse(ref_ignored["ref_applied"])
        self.assertTrue(any(w["code"] == "comfy_denoise_ignores_ref" for w in ref_ignored["warnings"]))

        comfy_i2i = {**comfy_payload, "comfy": {**comfy_payload["comfy"], "denoise": 0.65}}
        ref_ok = assess_reference_support(comfy_i2i, ref_count=1)
        self.assertTrue(ref_ok["ref_applied"])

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

    # ── T1: scene_lock in prompt_rules ────────────────────────────────

    def test_t1_scene_lock_injection_and_disable(self):
        locked_sys, _, _ = build_rewrite_prompt(
            "character walks across kitchen",
            mode="video",
            workflow="fl2va",
            attached=[("图1", b"frame")],
            scene_lock={"enabled": True, "source": "first_frame", "extra_deny": ["extra mirror", "neon sign"]},
        )
        self.assertIn("SCENE LOCK", locked_sys)
        self.assertIn("extra mirror", locked_sys)
        self.assertIn("neon sign", locked_sys)

        unlocked_sys, _, _ = build_rewrite_prompt(
            "character walks across kitchen",
            mode="video",
            workflow="fl2va",
            attached=[("图1", b"frame")],
            scene_lock={"enabled": False},
        )
        self.assertNotIn("SCENE LOCK", unlocked_sys)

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
                prompt_out = runtime.workflows._exec_h3_prompt(
                    runtime.workflows.get_run(run["id"]),
                    wf["steps"][1],
                )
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
                return [{"id": "j" + "f" * 24}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "077"}):
                vid_out = runtime.workflows._exec_video_gen(
                    runtime.workflows.get_run(run["id"]),
                    wf["steps"][2],
                )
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
                return [{"id": "j" + "e" * 24}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "032"}):
                out = runtime.workflows._exec_video_gen(runtime.workflows.get_run(run["id"]), wf["steps"][1])

            self.assertEqual(out["round_ids"], ["032"])
            self.assertEqual(out["items"][0]["scene_index"], 2)
            self.assertEqual(submitted_prompts, ["Continue camera orbit smoothly"])
            self.assertEqual(captured_refs, [1])

    def test_edit_composer_rejects_lint_and_pose_guard(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            tools = EditorTools(
                runtime,
                {"workflow": {"name": "W", "steps": []}, "topic": ""},
                workspace="image",
                composer={"mode": "image", "prompt": "Portrait", "revision": "b" * 32},
            )
            err_lint = self.assert_code(
                "invalid_argument",
                tools.call,
                "studio_generation",
                {"op": "edit_composer", "spec": {"lint": {"enabled": True, "block": True}}},
            )
            self.assertIn("spec.lint", err_lint.details.get("fields", []))

            err_guard = self.assert_code(
                "invalid_argument",
                tools.call,
                "studio_generation",
                {"op": "edit_composer", "spec": {"pose_guard": {"enabled": True, "on_risk": "block"}}},
            )
            self.assertIn("spec.pose_guard", err_guard.details.get("fields", []))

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
                p_out = runtime.workflows._exec_h3_prompt(runtime.workflows.get_run(run["id"]), wf["steps"][1])
            self.assertEqual(p_out["items"][0]["scene_index"], 2)
            self.assertEqual(p_out["items"][0]["keyframe_round_id"], r1)
            self.assertEqual(len(mock_write.call_args.kwargs["override_images"]), 1)

            captured: list[tuple[str, int]] = []

            def fake_enqueue(body, ref_blobs=None, **_kw):
                captured.append((body["prompt"], len(ref_blobs or [])))
                return [{"id": "j" + "d" * 24}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "041"}):
                v_out = runtime.workflows._exec_video_gen(runtime.workflows.get_run(run["id"]), wf["steps"][2])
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

    def test_standalone_image_gen_scene_index_preserves_topic_and_logs_guard_warning(self):
        with tempfile.TemporaryDirectory() as tmp, local_runtime(Path(tmp)) as runtime:
            wf = normalize_workflow_def({
                "name": "Standalone Image Scene With Guard Warning",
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
                return [{"id": "j" + "c" * 24}]

            with patch.object(runtime.colab, "has_credentials", return_value=True), \
                 patch.object(runtime.studio, "enqueue_with_refs", side_effect=fake_enqueue), \
                 patch.object(runtime.studio, "wait_for_job", return_value={"status": "done", "round_id": "051"}):
                out = runtime.workflows._exec_image_gen(runtime.workflows.get_run(run["id"]), wf["steps"][0])

            self.assertEqual(out["round_ids"], ["051"])
            self.assertEqual(out["items"][0]["scene_index"], 2)
            self.assertEqual(submitted, [topic])
            saved_logs = runtime.workflows.get_run(run["id"]).get("logs") or []
            self.assertTrue(any("提示词提醒" in line for line in saved_logs), saved_logs)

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
                asset_out = runtime.workflows._exec_asset_input(runtime.workflows.get_run(rid), wf["steps"][0])
                runtime.workflows.update_step_output(rid, "assets", asset_out)
                prompt_out = runtime.workflows._exec_h3_prompt(runtime.workflows.get_run(rid), wf["steps"][1])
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


if __name__ == "__main__":
    unittest.main()
