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
