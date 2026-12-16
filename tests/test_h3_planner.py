from types import SimpleNamespace
import json

import pytest

from draw_studio.colab.memory_planner import Candidate, H3Shape, Resources, choose_plan, fastest_feasible
from draw_studio.colab.h3_telemetry import append_event


G4 = Resources(94.3, 164, 320)


def test_real_shapes_and_quality_constraints():
    light = H3Shape(1280, 768, 243, 30, ((2048, 1170),))
    long = H3Shape(1280, 768, 345, 30, video=(1280, 768, 345, 24))
    assert light.features()["frames"] == 243
    assert long.features()["den"] > 195_840
    assert long.features()["evaluations"] == 29
    assert H3Shape(768, 512, 124, 2).features()["evaluations"] == 1
    p = choose_plan(light, G4)
    assert p["placement"]["denoiser"] == "full" and p["precision"] == "bf16"
    heavy = choose_plan(long, G4, cached=p)
    assert heavy["signature"] != p["signature"]
    for plan in (p, heavy):
        assert plan["gpu"] + plan["reserve"] <= G4.gpu
        assert plan["ram"] <= G4.ram
    small_host = Resources(39.5, 83.5 * .8 - 12, 300)
    with pytest.raises(ValueError, match="可行"):
        choose_plan(long, small_host)
    with pytest.raises(ValueError):
        choose_plan(long, G4, precision="int8_denoiser", has_lora=True)
    fresh = choose_plan(long, G4, rejected={heavy["signature"]}, retry=1)
    assert fresh["signature"] != heavy["signature"] and fresh["placement"]["chunk"] > 0
    both = choose_plan(light, G4, precision="int8_both")
    assert both["precision"] == "int8_both" and "disk" not in both["placement"].values()


def test_event_sink_survives_duplicates_and_concurrent_writers(tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    path = tmp_path / "a.jsonl"
    path.write_bytes(b'null\n{"incomplete":"\xe5')
    events = [{"attempt": "first", "seq": seq} for seq in (1, 1, 2, 1)] + [{"attempt": "second", "seq": 1}]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(append_event, [path] * len(events), events))
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    assert lines[:2] == ["null", '{"incomplete":"\ufffd']
    records = [json.loads(line) for line in lines[2:]]
    assert sorted((ev["attempt"], ev["seq"]) for ev in records) == [("first", 1), ("first", 2), ("second", 1)]


def test_generic_selection_accepts_another_models_plans():
    def candidate(name, gpu, ram, disk, seconds):
        return Candidate(SimpleNamespace(signature=name), gpu, ram, disk, seconds, 0, 0, {"image_decode": gpu}, {})
    plans = [candidate("local-all", 24, 16, 0, 1), candidate("local-cpu", 15, 64, 0, 4),
             candidate("local-fast", 17, 9, 0, 5), candidate("local-disk", 7, 8, 12, 20)]
    best, admitted = fastest_feasible(plans, Resources(20, 32, 50), reserve=2)
    assert best.placement.signature == "local-fast" and len(admitted) == 2
    best, _ = fastest_feasible(plans, Resources(20, 32, 50), reserve=2,
                               observations={"local-fast": {"excess": 3}})
    assert best.placement.signature == "local-disk"


def test_residuals_follow_the_stage_that_raised_the_peak():
    from draw_studio.colab.h3_telemetry import positive_residuals
    estimated = {"encode": 52., "denoise": 86., "vae": 12.}
    measured = {"text_encoder": 50., "denoise.denoise": 85.,
                "decode.video": 22., "decode.audio": 16.}
    residuals = positive_residuals(measured, estimated)
    assert residuals == {"encode": 0., "denoise": 0., "vae": 10.}
    plan = Candidate(SimpleNamespace(signature="test"), 86., 24., 0., 50., 0., 0., estimated, {})
    history = {"test": {"excess": 10., "excess_by_stage": residuals}}
    selected, _ = fastest_feasible([plan], Resources(95., 32., 0.), reserve=6., observations=history)
    assert selected is plan
    measured["denoise.denoise"] = 90.
    history["test"]["excess_by_stage"] = positive_residuals(measured, estimated)
    selected, _ = fastest_feasible([plan], Resources(95., 32., 0.), reserve=6., observations=history)
    assert selected is None


def test_completed_component_is_released_before_next_stage_preprocessing():
    from contextlib import nullcontext
    from draw_studio.colab.h3_telemetry import trace_pipeline
    calls = []
    names = ["text_encoder", "denoise.denoise", "decode.video", "decode.audio"]
    blocks = {n: (lambda p, s, n=n: calls.append(n)) for n in names}
    pipe = SimpleNamespace(_blocks=SimpleNamespace(sub_blocks=blocks))
    trace = SimpleNamespace(stage=lambda n: nullcontext(), torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    layout = SimpleNamespace(release=lambda: calls.append("release"))
    with trace_pipeline(pipe, trace, None, layout):
        for block in blocks.values():
            block(pipe, None)
    assert calls == [s for n in names for s in (n, "release")]


def test_first_forward_never_sets_steady_cost_for_one_evaluation():
    from draw_studio.colab.h3_telemetry import step_statistics, step_calibration
    assert step_statistics([204349]) == {"first": 204.349}
    row = dict(attempt="one", step_bucket="local-g4", cache="checkpoint", signature="bf16/full/full/50/0",
               step_times=step_statistics([204349]))
    measured = step_calibration([row, row], "local-g4", {})
    assert measured[row["signature"]] == {"first": 204.349}
    assert step_statistics([200000, 1000, 3000])["steady"] == 2.


def test_calibration_matches_load_transition_and_avoids_counting_device_wait_twice(tmp_path):
    from draw_studio.colab.h3_telemetry import calibration, step_calibration
    path = tmp_path / "j103.jsonl"
    sig = "bf16/cpu/full/50/0"
    events = [dict(event="device", checkpoint="ready"),
              dict(event="plan", bucket="b-3", step_bucket="b", cache="checkpoint",
                   signature=sig, previous_signature=None, stage_gib={})]
    stages = {"probe": 1, "load": 5, "text_encoder": 10, "denoise.denoise": 60,
              "denoise.after_denoise": 12, "decode.video": 4, "export": 1}
    for name, duration in stages.items():
        events.append(dict(event="stage_end", stage=name, ok=True, seconds=duration))
    events.extend([dict(event="steps", device_ms=[50000, 20000]), dict(event="finish", status="ok")])
    for seq, event in enumerate(events):
        append_event(path, dict(v=2, attempt="prior", seq=seq, **event))
    records = calibration(tmp_path)
    assert records[0]["step_total_s"] == 70
    terms = step_calibration(records, "b", {}, "ready")[sig]
    assert terms == {"load": 5, "encode": 10, "output": 7, "first": 50}
    assert "load" not in step_calibration(records, "b", {}, "missing")[sig]
    assert "load" not in step_calibration(records, "b", {"signature": "other"}, "ready")[sig]


def test_h3_selected_state_survives_visual_injection_and_trimming():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from draw_studio.colab.h3_execution import capture_hidden, trim_conditioner

    torch.manual_seed(11)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, bos_token_id=1,
                         eos_token_id=2, pad_token_id=0,
                         rope_parameters=dict(rope_type="default", mrope_section=[1, 1, 2])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, deepstack_visual_indexes=[0], num_position_embeddings=64,
                           patch_size=4, spatial_merge_size=2, temporal_patch_size=2),
        image_token_id=125, video_token_id=124, vision_start_token_id=123, vision_end_token_id=122)
    model = Qwen3VLForConditionalGeneration(config).eval()
    inputs = dict(input_ids=torch.tensor([[1, 123, 125, 125, 125, 125, 122, 4, 2]]),
                  mm_token_type_ids=torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0]]),
                  pixel_values=torch.randn(16, 96), image_grid_thw=torch.tensor([[1, 4, 4]]),
                  use_cache=False, output_hidden_states=True)
    with torch.inference_mode():
        reference = model.model(**inputs).hidden_states[2]
        assert trim_conditioner(SimpleNamespace(text_encoder=model, text_encoder_layer=2))
        with capture_hidden(model, 2):
            actual = model.model(**inputs).hidden_states[2]
        assert torch.equal(actual, reference)
        assert "forward" not in vars(model.model)


def test_ffn_non_divisible_sequence_and_storage_identity():
    torch = pytest.importorskip("torch")
    from draw_studio.colab.h3_execution import chunk_forward, parameter_bytes
    net = torch.nn.Sequential(torch.nn.Linear(8, 14), torch.nn.SiLU(), torch.nn.Linear(14, 8)).eval()
    x = torch.randn(2, 29, 8)
    with torch.inference_mode():
        torch.testing.assert_close(chunk_forward(net.forward, 8)(x), net(x))
    assert parameter_bytes(net) == sum(t.numel() * t.element_size() for t in net.parameters())


def test_encoder_disk_group_owns_direct_embedding_call(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hooks = pytest.importorskip("diffusers.hooks")
    from draw_studio.colab.h3_execution import install_group, remove_group
    from torch import nn
    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = nn.Module()
    root.model.language_model.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
    embedding = nn.Embedding(16, 8)
    root.model.language_model.embed_tokens = embedding
    original_weight = embedding.weight.detach().clone()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    apply = hooks.apply_group_offloading

    def apply_without_cuda(module, **kw):
        assert "language_model.embed_tokens.weight" not in dict(module.named_parameters())
        return apply(module, **dict(kw, onload_device=device, use_stream=False))

    monkeypatch.setattr(hooks, "apply_group_offloading", apply_without_cuda)
    install_group(root, "text_encoder", "disk", tmp_path)
    ids = torch.tensor([2, 7, 3], device=device)
    try:
        assert torch.equal(embedding(ids).cpu(), original_weight[ids.cpu()])
    finally:
        remove_group(root.model, discard=True)
    assert "forward" not in vars(embedding)


def test_portable_int8_bounds_storage_and_weight_error():
    torch = pytest.importorskip("torch")
    from torch import nn
    from draw_studio.colab.h3_execution import quantize_linear_weights, parameter_bytes
    torch.manual_seed(7)
    block = nn.Module()
    block.ff = nn.Sequential(nn.Linear(32, 64, bias=False), nn.SiLU(), nn.Linear(64, 32, bias=False))
    m = nn.Module()
    m.transformer_blocks = nn.ModuleList([block])
    m.to(dtype=torch.bfloat16).requires_grad_(False)
    x = torch.randn(3, 9, 32, dtype=torch.bfloat16)
    with torch.inference_mode():
        base, size = block.ff(x), parameter_bytes(m)
        assert quantize_linear_weights(m, "transformer_ref", torch) == 2
        assert parameter_bytes(m) < size * .6
        assert (base.float() - block.ff(x).float()).norm() / base.float().norm() < .03


def test_checkpoint_headers_predict_the_portable_runtime_layout(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from torch import nn
    from draw_studio.colab.h3_execution import checkpoint_profiles, parameter_bytes, quantize_linear_weights

    encoder = nn.Module()
    encoder.model = nn.Module()
    encoder.model.language_model = nn.Module()
    encoder.model.language_model.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    for layer in encoder.model.language_model.layers:
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(16, 12)
    encoder.lm_head = nn.Linear(16, 32, bias=False)
    denoiser = nn.Module()
    denoiser.transformer_blocks = nn.ModuleList([nn.Module() for _ in range(2)])
    for block in denoiser.transformer_blocks:
        block.attn = nn.Module()
        block.attn.to_q = nn.Linear(16, 12)
        block.modulation = nn.Linear(16, 48)
    for folder_name, model in [("text_encoder", encoder), ("transformer_ref", denoiser)]:
        folder = tmp_path / folder_name
        folder.mkdir()
        tensors = model.to(torch.bfloat16).state_dict()
        safetensors.save_file(tensors, str(folder / "weights.safetensors"))
        (folder / "weights.safetensors.index.json").write_text(json.dumps(
            {"weight_map": dict.fromkeys(tensors, "weights.safetensors")}))

    gib = 1024 ** 3
    predicted = checkpoint_profiles(tmp_path, "ref2va", "pytorch_int8", last_encoder_layer=1)
    conservative = checkpoint_profiles(tmp_path, "ref2va", "torchao", last_encoder_layer=1)
    del encoder.model.language_model.layers[2:]
    encoder.lm_head = nn.Identity()
    assert predicted["bf16"]["text_encoder"] * gib == parameter_bytes(encoder)
    assert predicted["bf16"]["denoiser"] * gib == parameter_bytes(denoiser)
    assert conservative["int8_both"] == predicted["bf16"]
    quantize_linear_weights(encoder, "text_encoder", torch)
    quantize_linear_weights(denoiser, "transformer_ref", torch)
    assert predicted["int8_encoder"]["text_encoder"] * gib == parameter_bytes(encoder)
    assert predicted["int8_denoiser"]["denoiser"] * gib == parameter_bytes(denoiser)
    assert predicted["int8_both"]["block"] * gib == parameter_bytes(denoiser.transformer_blocks[0])
    assert checkpoint_profiles(tmp_path / "missing", "ref2va", "pytorch_int8") == {}


def test_stage_tracking_wraps_executed_graph_and_restores_on_error():
    from contextlib import contextmanager
    from copy import deepcopy
    from draw_studio.colab.h3_telemetry import trace_pipeline
    class Pipe:
        def __init__(self):
            self._blocks = SimpleNamespace(sub_blocks={"encode": lambda p, s: (p, s)})
        @property
        def blocks(self):
            return deepcopy(self._blocks)
    seen = []
    @contextmanager
    def stage(name):
        seen.append(name)
        yield
    trace = SimpleNamespace(stage=stage, torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    pipe = Pipe()
    original = pipe._blocks.sub_blocks["encode"]
    with pytest.raises(ValueError):
        with trace_pipeline(pipe, trace, None):
            assert pipe._blocks.sub_blocks["encode"](pipe, 4) == (pipe, 4)
            assert pipe.blocks.sub_blocks["encode"] == original
            raise ValueError
    assert seen == ["encode"]
    assert pipe._blocks.sub_blocks["encode"] is original


def test_feedback_separates_failures_and_cold_setup(tmp_path):
    from draw_studio.colab.h3_telemetry import calibration, calibration_for, summarize
    path = tmp_path / "j101.jsonl"
    sig = "bf16/full/full/50/0"
    for i, ev in enumerate([
        dict(event="plan", signature=sig, bucket="a", cache="checkpoint", stage_gib={"encode": 50}),
        dict(event="stage_end", stage="text_encoder", seconds=20, allocated=53, ok=True),
        dict(event="finish", status="ok", gpu_peak=53),
    ]):
        append_event(path, {"v": 2, "attempt": "ok", "seq": i, **ev})
    for i, ev in enumerate([
        dict(event="plan", signature="bad", bucket="a", cache="checkpoint", stage_gib={"encode": 50}),
        dict(event="oom", stage="text_encoder", signature="bad"),
        dict(event="finish", status="error", gpu_peak=70),
    ]):
        append_event(path, {"v": 2, "attempt": "err", "seq": i, **ev})
    history = calibration(tmp_path)
    cold, failures = calibration_for(history, "a", {})
    warm, _ = calibration_for(history, "a", {"precision": "bf16"})
    assert cold[sig]["seconds"] == 20 and cold[sig]["excess"] == 3
    assert not warm and failures == {"bad"}
    assert [r["status"] for r in summarize(path)] == ["ok", "error"]


def test_failure_during_load_retains_the_admitted_signature(tmp_path):
    from draw_studio.colab.h3_telemetry import calibration, calibration_for, summarize
    path = tmp_path / "j102.jsonl"
    for i, event in enumerate([
        dict(event="admission", bucket="same-device", signature="candidate", stage_gib={"encode": 40}),
        dict(event="stage_start", stage="load"),
        dict(event="oom", stage="load", signature="candidate"),
        dict(event="finish", status="error"),
    ]):
        append_event(path, dict(v=2, attempt="first", seq=i, **event))
    feedback, failures = calibration_for(calibration(tmp_path), "same-device", {})
    assert not feedback and failures == {"candidate"}
    assert summarize(path)[0]["admission"]["signature"] == "candidate"


def test_actual_shape_keeps_the_stage_error_margin(monkeypatch):
    torch = pytest.importorskip("torch")
    from draw_studio.colab.h3_runner import Attempt, ShapeReplan
    gib = 1024 ** 3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (94 * gib, 95 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    attempt = Attempt(None, {}, None, 0, set(), {}, {})
    attempt.external_used = 0.
    attempt.plan = dict(features={"enc": 1000, "den": 4000}, placement={"chunk": 0}, capture=True,
                        stage_upper_gib={"encode": 94.5}, resources={"gpu": 95.})
    with pytest.raises(ShapeReplan):
        attempt.check_shape("text_encoder", 1001)


def test_runner_completes_an_alternative_after_denoise_oom():
    torch = pytest.importorskip("torch")
    from draw_studio.colab.h3_runner import run
    shape = H3Shape(1280, 768, 345, 30, video=(1280, 768, 345, 24))
    cache = dict(h3_failed={"case": set()}, h3_observations=[], h3_layout=SimpleNamespace(swap=None))
    executions, releases = [], []

    def invoke(job, token, *, attempt):
        attempt.bucket, attempt.step_bucket, attempt.cache_state = "case", "steps", "checkpoint"
        plan = choose_plan(shape, G4, retry=attempt.index, rejected=attempt.rejected, stage_limits=attempt.stage_limits)
        attempt.plan = plan
        executions.append((job["seed"], plan))
        with attempt.trace.stage("denoise.denoise"):
            if attempt.index == 0:
                raise torch.OutOfMemoryError("injected at denoiser boundary")

    worker = SimpleNamespace(_run_video_job=invoke, _CACHE=cache, _clear_cache=lambda: releases.append(True))
    run(worker, {"offload_mode": "auto", "seed": 731}, None)
    assert len(executions) == 2 and releases == [True]
    (seed1, first), (seed2, second) = executions
    assert seed1 == seed2 == 731 and first["signature"] != second["signature"]
    assert second["stage_gib"]["denoise"] < first["stage_gib"]["denoise"]
    assert cache["h3_failed"]["case"] == {first["signature"]}
    assert [item["signature"] for item in cache["h3_observations"]] == [second["signature"]]


def test_checkpoint_mmap_full_value_check_and_shared_shard(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from draw_studio.colab.h3_execution import bind_checkpoint_pages, parameter_bytes
    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 8)).eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    safetensors.save_file(initial, str(tmp_path / "part.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(initial, "part.safetensors")}))
    assert bind_checkpoint_pages(model, tmp_path)
    assert parameter_bytes(model) == sum(t.numel() * t.element_size() for t in initial.values())
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    with torch.no_grad():
        model[0].weight.add_(1)
        assert not bind_checkpoint_pages(model, tmp_path)
        assert torch.equal(model[0].weight, initial["0.weight"] + 1)


def test_cgroup_v1_malformed_lines_do_not_raise_index_error(tmp_path, monkeypatch):
    from pathlib import Path
    from draw_studio.colab import h3_telemetry

    bad_cgroup = tmp_path / "cgroup"
    bad_cgroup.write_text("malformed-no-colons\n1:onlyonecolon\n", encoding="utf-8")
    orig_path = h3_telemetry.Path
    monkeypatch.setattr(h3_telemetry, "Path", lambda p: bad_cgroup if str(p) == "/proc/self/cgroup" else orig_path(p))
    assert h3_telemetry.cgroup_snapshot() == (None, None)


def test_group_files_disk_backing_treats_signature_change_as_cold_reload():
    from draw_studio.colab import h3_telemetry

    sig_old = "int8_encoder/cpu/disk/0/0"
    sig_new = "int8_encoder/cpu/full/50/0"
    old_grouped = {"precision": "int8_encoder", "signature": sig_old, "disk_backing": {"denoiser": "group_files"}}
    old_mmap = {"precision": "int8_encoder", "signature": sig_old, "disk_backing": {"denoiser": "checkpoint_mmap"}}
    cold_row = dict(attempt="c1", bucket="b", step_bucket="sb", signature=sig_new, cache="checkpoint",
                    seconds=42., excess=0.5, stage_seconds={"load": 12.})
    warm_row = dict(attempt="w1", bucket="b", step_bucket="sb", signature=sig_new, cache="weights",
                    seconds=10., excess=0.2, stage_seconds={"load": 1.})

    stats_grouped, _ = h3_telemetry.calibration_for([cold_row, warm_row], "b", old_grouped)
    assert stats_grouped[sig_new]["seconds"] == 42.
    stats_mmap, _ = h3_telemetry.calibration_for([cold_row, warm_row], "b", old_mmap)
    assert stats_mmap[sig_new]["seconds"] == 10.

    # Same signature with group_files remains warm
    same_warm = dict(attempt="w2", bucket="b", step_bucket="sb", signature=sig_old, cache="weights",
                     seconds=15., excess=0.1, stage_seconds={"load": 0.5})
    stats_same, _ = h3_telemetry.calibration_for([same_warm], "b", old_grouped)
    assert stats_same[sig_old]["seconds"] == 15.

    # Planner charges conversion peak RAM when reloading a group_files-backed precision to a new signature
    shape = H3Shape(768, 512, 124, 20, workflow="t2va")
    sig_both_old = "int8_both/cpu/full/50/0"
    sig_both_new = "int8_both/full/full/50/0"
    both_grouped = {"precision": "int8_both", "signature": sig_both_old, "disk_backing": {"denoiser": "group_files"}}
    both_mmap = {"precision": "int8_both", "signature": sig_both_old, "disk_backing": {"denoiser": "checkpoint_mmap"}}
    tight = Resources(94.3, 120.0, 320.0)
    plan_warm_mmap = choose_plan(shape, tight, precision="int8_both", cached=both_mmap, mode="component")
    assert plan_warm_mmap["signature"] == sig_both_new
    # Reloading int8_both from group_files to a different signature needs convert_peak (~141.4 GiB) + room > 120 GiB RAM
    with pytest.raises(ValueError, match="主存或落盘空间不足"):
        choose_plan(shape, tight, precision="int8_both", cached=both_grouped, mode="component")


def test_colab_diffusion_estimate_alignment():
    from draw_studio.colab.diffusion_estimate import EstimateInput, Metadata, estimate_from_metadata
    from draw_studio.colab.memory_planner import GIB, H3Shape, h3_activation

    # 1. Image VAE spatial_compression_ratio & QwenImage21 extra component (<= check)
    meta_img = Metadata(
        revision="a" * 40,
        pipeline="QwenImage21Pipeline",
        roles={"text_encoder": "encode", "transformer": "denoise", "vae": "vae", "extra_refiner": "other"},
        configs={
            "text_encoder": {"hidden_size": 4096, "num_hidden_layers": 36},
            "transformer": {"hidden_size": 4096, "num_layers": 32},
            "vae": {"spatial_compression_ratio": 16},
            "extra_refiner": {},
        },
        sizes={"text_encoder": 16 * GIB, "transformer": 14 * GIB, "vae": GIB, "extra_refiner": GIB},
        notes=(),
    )
    est_img = estimate_from_metadata(
        EstimateInput(model="qwen-2.1-bf16", mode="image", width=1024, height=1024),
        "Qwen/Qwen-Image-2.1",
        meta_img,
    )
    assert est_img.scope == "image_stages"
    assert est_img.resident_gib is not None and est_img.component_gib is not None

    # 2. Explicit JSON null for patch_size_t on LTXVideo & transformer config
    meta_ltx = Metadata(
        revision="b" * 40,
        pipeline="LTXPipeline",
        roles={"transformer": "denoise", "vae": "vae"},
        configs={
            "transformer": {"_class_name": "LTXVideoTransformer3DModel", "hidden_size": 1024, "patch_size": 1, "patch_size_t": None},
            "vae": {"_class_name": "AutoencoderKLLTXVideo", "patch_size": 4, "patch_size_t": None,
                    "spatio_temporal_scaling": [True, True, True, False]},
        },
        sizes={"transformer": 2 * GIB, "vae": GIB},
        notes=(),
    )
    est_ltx = estimate_from_metadata(
        EstimateInput(model="Lightricks/LTX-Video", mode="video", width=768, height=512, frames=25),
        "Lightricks/LTX-Video",
        meta_ltx,
    )
    assert est_ltx.scope == "video_denoise" and est_ltx.resident_gib is not None

    # 3. MiniMax-H3 video estimate reuses memory_planner.H3Shape + h3_activation()
    meta_h3 = Metadata(
        revision="c" * 40,
        pipeline="MiniMaxH3ModularPipeline",
        roles={"text_encoder": "encode", "transformer": "denoise", "vae": "vae", "audio_vae": "vae"},
        configs={
            "text_encoder": {"hidden_size": 5120},
            "transformer": {"_class_name": "MiniMaxH3Transformer3DModel", "hidden_size": 5376},
            "vae": {},
            "audio_vae": {},
        },
        sizes={"text_encoder": 62 * GIB, "transformer": 61 * GIB, "vae": 4 * GIB, "audio_vae": 2 * GIB},
        notes=(),
    )
    est_h3 = estimate_from_metadata(
        EstimateInput(model="minimax-h3", mode="video", width=768, height=1280, frames=121),
        "MiniMaxAI/MiniMax-H3",
        meta_h3,
    )
    feats = H3Shape(768, 1280, 121, steps=30, workflow="t2va").features()
    _, expected_den_act = h3_activation(feats["enc"], feats["den"], chunk=0, capture=True)
    assert est_h3.scope == "video_denoise"
    assert est_h3.resident_gib == pytest.approx(129.0 + expected_den_act)
    assert est_h3.component_gib == pytest.approx(61.0 + expected_den_act)


def test_checkpoint_last_encoder_layer_uses_contract_not_hardcoded_shas(tmp_path):
    from draw_studio.colab import h3_runner

    (tmp_path / "modular_model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}), encoding="utf-8"
    )
    te_dir = tmp_path / "text_encoder"
    te_dir.mkdir()
    (te_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3VLForConditionalGeneration"], "text_config": {"num_hidden_layers": 64}}),
        encoding="utf-8",
    )
    assert h3_runner._checkpoint_last_encoder_layer(tmp_path) == 50

    # Unknown architecture falls back safely to None (full encoder estimate)
    (te_dir / "config.json").write_text(
        json.dumps({"architectures": ["UnknownEncoder"], "text_config": {"num_hidden_layers": 64}}),
        encoding="utf-8",
    )
    assert h3_runner._checkpoint_last_encoder_layer(tmp_path) is None
