"""A second, incompatible video adapter must not accidentally run the H3 policy."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from draw_studio.colab import model_registry as registry, worker, worker_module_names_for
from draw_studio.generation.parameters import normalize_job
from draw_studio.workflows import creative_service
from draw_studio.workflows.harness_errors import HarnessError


@pytest.fixture
def preview(monkeypatch):
    spec = registry.ModelSpec(
        id="preview-12", repo="test/preview", label="Preview", hint="test", family="Preview",
        profile=registry.RuntimeProfile(
            mode="video", engine="diffusers", runner="preview_runner", modules=("preview_codec",),
            workflows=("t2va",), timing=registry.VideoTiming(
                fps=12, step=4, offset=1, minimum=5, maximum=32, default=13, presets=(9, 13, 25),
            ),
        ),
    )
    monkeypatch.setattr(registry, "BUILTIN_MODEL_SPECS", registry.BUILTIN_MODEL_SPECS + (spec,))
    return spec


def test_model_contract_reaches_catalog_command_normalization_and_runtime(preview, monkeypatch):
    rows = registry.catalog_entries("video")
    caps = next(row for row in rows if row["id"] == preview.id)
    assert caps["frame_alignment"] == {
        "min": 5, "max": 29, "fps": 12, "step": 4, "offset": 1,
        "valid_values": [5, 9, 13, 17, 21, 25, 29],
    }
    assert caps["frame_presets"][-1]["duration_s"] == 2.08
    assert caps["workflows"] == ["t2va"] and not caps["precisions"]
    job = normalize_job({"mode": "video", "model": preview.id, "prompt": "sunrise"})
    assert job["num_frames"] == 13 and "h3_precision" not in job
    assert normalize_job({**job, "num_frames": 999})["num_frames"] == 29
    assert creative_service.validate_video_frames(13, model=preview.id) == 13
    with pytest.raises(HarnessError) as exc:
        creative_service.validate_video_frames(14, model=preview.repo)
    assert "17" in str(exc.value.details) and "345" not in str(exc.value.details)
    with pytest.raises(ValueError):
        normalize_job({**job, "workflow": "ref2va"})
    modules = set(worker_module_names_for("video", model=preview.id))
    assert {"preview_codec", "preview_runner"} <= modules
    assert not any(m.startswith("h3_") or m == "memory_planner" for m in modules)

    calls = []
    fake = SimpleNamespace(run=lambda host, body, token: calls.append((host, body, token)))
    original = worker._worker_module
    monkeypatch.setattr(worker, "_worker_module", lambda key: fake if key == "preview_runner" else original(key))
    worker.dispatch_job({**job, "runner": "h3_runner"}, "")
    assert len(calls) == 1 and calls[0][0] is worker and calls[0][1]["model"] == preview.id


def test_timing_rounding_does_not_invent_an_invalid_last_preset(preview):
    timing = preview.profile.timing
    assert timing.bracket(0) == (5, 5)
    assert timing.bracket(14) == (13, 17)
    assert timing.bracket(99) == (29, 29)
    assert timing.duration(14) == pytest.approx(17 / 12)
    assert not timing.accepts(True)
    with pytest.raises(ValueError):
        registry.VideoTiming(fps=0, step=4, offset=1, minimum=5, maximum=32, default=13)


def test_legacy_h3_alias_and_custom_repo_have_the_same_timing_and_bundle():
    for model in ("minimax-h3", "MiniMaxAI/MiniMax-H3", "owner/h3-compatible", ""):
        profile = registry.runtime_profile("video", model)
        assert profile.runner == "h3_runner"
        assert profile.timing.align(121) == 124 and profile.timing.align(360) == 345
        assert {"h3_runner", "h3_loras", "memory_planner"} <= set(worker_module_names_for("video", model=model))
    with pytest.raises(ValueError):
        registry.runtime_profile("video", "minimax-h3", engine="comfyui")
    with pytest.raises(ValueError):
        registry.runtime_profile("video", "qwen-2.1-bf16")


def test_extension_controls_standalone_video_node_defaults_and_restoration(preview):
    from draw_studio.workflows.definitions import normalize_workflow_def, upgrade_stored_workflow

    step = {"type": "video_gen", "id": "preview", "config": {"model": preview.id}}
    normalized = normalize_workflow_def({"name": "Preview", "steps": [step]})
    config = normalized["steps"][0]["config"]
    assert (config["workflow"], config["num_frames"]) == ("t2va", 13)
    assert "h3_precision" not in config
    restored = upgrade_stored_workflow({"name": "Restored", "steps": [step]})
    assert restored["steps"][0]["config"]["num_frames"] == 13
    assert "h3_precision" not in restored["steps"][0]["config"]


def test_legacy_gallery_timing_uses_the_saved_model_but_never_replaces_measured_duration(preview, tmp_path):
    import json
    from draw_studio.runtime import Runtime

    (tmp_path / "secret.env").write_text("password=test\ntoken=test\n")
    rt = Runtime.open(tmp_path)
    try:
        folder = rt.store.rounds
        (folder / "001.mp4").write_bytes(b"legacy placeholder")
        meta = {"model": preview.repo, "num_frames": 14}
        (folder / "001.json").write_text(json.dumps(meta))
        assert rt.store.get("001")["media_duration_s"] == 1.417
        (folder / "001.json").write_text(json.dumps({**meta, "media_duration_s": 7.25}))
        assert rt.store.get("001")["media_duration_s"] == 7.25
    finally:
        rt.shutdown()


@pytest.mark.parametrize("requested,expected", [(None, 13), (9, 9), (45, 29)])
def test_presets_and_jobs_share_model_limits_after_a_restart(preview, tmp_path, requested, expected):
    from tests.harness_fixture import local_runtime

    body = {"mode": "video", "name": "New adapter", "model": preview.id}
    if requested is not None:
        body["num_frames"] = requested
    with local_runtime(tmp_path) as rt:
        preset, _ = rt.studio.save_studio_preset(body)
        assert preset["num_frames"] == expected and "h3_precision" not in preset
        with pytest.raises(ValueError):
            rt.studio.save_studio_preset(dict(body, workflow="ref2va"))
    with local_runtime(tmp_path) as reopened:
        reopened.recover()
        restored, = reopened.studio.studio_presets()
        job = normalize_job({**restored, "prompt": "test"})
        assert job["num_frames"] == expected and job["workflow"] == "t2va"
        assert "h3_precision" not in job


def test_non_h3_video_failure_does_not_record_planner_telemetry(preview, tmp_path):
    from unittest.mock import patch
    from tests.harness_fixture import local_runtime

    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "_acquire_session", side_effect=OSError("offline")), \
         patch.object(rt.colab, "has_credentials", return_value=True):
        job, = rt.studio.enqueue(normalize_job({"mode": "video", "model": preview.id, "prompt": "test"}))
        failed = rt.studio.wait_for_job(job["id"], timeout=4)
        assert failed["status"] == "error" and failed["model"] == preview.id
        assert rt.studio.memory_attempts(job["id"]) is None


def test_legacy_video_mode_is_canonical_before_validating_reference_fields():
    job = normalize_job({"mode": "video", "workflow": "i2va", "reference_round_ids": ["001"], "prompt": "test"})
    assert job["workflow"] == "fl2va" and job["has_image"]


def test_assistant_model_change_corrects_only_inherited_options(preview, tmp_path):
    from draw_studio.workflows.agent_tools import EditorTools
    from tests.harness_fixture import local_runtime

    with local_runtime(tmp_path) as rt:
        editor = EditorTools(rt, {"topic": "", "workflow": {"name": "Switch", "steps": []}}, workspace="video",
                             composer={"mode": "video", "prompt": "studio", "workflow": "ref2va",
                                       "model": "minimax-h3", "num_frames": 124, "h3_precision": "auto_int8"})

        def edit(**patch):
            return editor.call("studio_generation", {"op": "edit_composer", "spec": patch})["composer_patch"]["changes"]

        edit(h3_precision="bf16")
        switched = edit(model=preview.id)
        assert switched["num_frames"] == 13 and switched["workflow"] == "t2va"
        assert "h3_precision" not in switched
        for request in ({"workflow": "ref2va"}, {"num_frames": 20}, {"h3_precision": "auto_int8"}):
            with pytest.raises(HarnessError) as err:
                edit(**request)
            assert err.value.code == "invalid_argument"
        assert edit(num_frames=21)["num_frames"] == 21
        assert edit(model="minimax-h3")["num_frames"] == registry.H3_TIMING.default
