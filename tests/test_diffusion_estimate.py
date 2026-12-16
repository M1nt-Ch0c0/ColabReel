"""Previews use pinned, local HTTP metadata fixtures. The server never loads model tensors."""
import pytest

from draw_studio.generation import diffusion_estimate as preview
from draw_studio.generation.diffusion_estimate import EstimateInput, estimate
from test_lora_compat import SHA, hub  # noqa: F401


QWEN = "Qwen/Qwen-Image-2.1"
WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
SHARD1 = "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
SHARD2 = SHARD1.replace("00001", "00002")
VAE = "vae/diffusion_pytorch_model.safetensors"
ENCODER = "text_encoder/model.safetensors"


def pipeline(hub, repo=QWEN, video=False):
    preview._CACHE.clear()
    files = [INDEX, SHARD1, SHARD2, ENCODER, VAE, "model_index.json", "checkpoint.safetensors",
             "text_encoder/model.fp16.safetensors", "vae_1_0/diffusion_pytorch_model.safetensors"]
    files += ["text_encoder/config.json", "transformer/config.json", "vae/config.json"]
    hub.repo(repo, files=files)
    root = f"{repo}/resolve/{SHA}/"
    hub.docs[root + "model_index.json"] = {
        "_class_name": "WanPipeline" if video else "QwenImage21Pipeline",
        "scheduler": ["diffusers", "ExampleScheduler"], "processor": [None, None],
        "text_encoder": ["transformers", "ExampleEncoder"], "vae": ["diffusers", "ExampleVAE"],
        "transformer": ["diffusers", "ExampleTransformer"],
    }
    hub.docs[root + "text_encoder/config.json"] = {"hidden_size": 4096}
    hub.docs[root + INDEX] = {"weight_map": {"x": SHARD1.split("/")[1], "y": SHARD2.split("/")[1]}}
    hub.docs[root + "transformer/config.json"] = {
        "_class_name": "WanTransformer3DModel" if video else "QwenImage21Transformer2DModel",
        "num_attention_heads": 16, "attention_head_dim": 64, "num_layers": 32,
        "patch_size": [1, 2, 2] if video else 1,
    }
    hub.docs[root + "vae/config.json"] = (
        {"_class_name": "AutoencoderKLWan", "temperal_downsample": [False, True, True]} if video
        else {"scale_factor_spatial": 16, "scale_factor_temporal": 8})
    for file, dtype in [(SHARD1, "F32"), (SHARD2, "BF16"), (ENCODER, "F16"), (VAE, "F32")]:
        hub.headers[root + file] = {"__metadata__": {"format": "pt"},
                                     ("y" if file == SHARD2 else "x"): {"dtype": dtype, "shape": [1024, 524288],
                                           "data_offsets": [0, 2**31 if dtype == "F32" else 2**30]}}
    return root


def image(**kwargs):
    return EstimateInput(**dict({"mode": "image", "model": "qwen-2.1-bf16", "width": 768, "height": 768}, **kwargs))


def test_exact_files_shards_and_bf16_shape_estimate(hub):
    pipeline(hub)
    first = estimate(image())
    assert first.components_gib == {"text_encoder": 1, "transformer": 2, "vae": 1}
    assert first.weights_gib == 4 and first.resident_gib > first.component_gib > 2
    assert first.revision == SHA and first.repo == QWEN
    reads = [(name, part) for name, part in hub.calls if name.endswith(".safetensors")]
    assert len(reads) == 4 and all(part and SHA in name for name, part in reads)
    assert not any("fp16" in name or "checkpoint" in name or "vae_1_0" in name for name, _ in reads)
    count = len(hub.calls)
    large = estimate(image(width=1536))
    assert len(hub.calls) == count and large.resident_gib > first.resident_gib
    estimate(image(), "other-user")
    assert len(hub.calls) > count


@pytest.mark.parametrize("mode", ["missing", "range", "packed", "corrupt", "mismatched", "unsafe"])
def test_incomplete_components_never_become_an_optimistic_peak(hub, mode):
    root = pipeline(hub)
    if mode == "missing":
        hub.docs[f"api/models/{QWEN}/revision/main"]["siblings"].remove({"rfilename": SHARD2})
    elif mode == "mismatched":
        hub.docs[root + INDEX]["weight_map"]["unexpected"] = SHARD1.split("/")[1]
    elif mode == "unsafe":
        hub.docs[root + INDEX]["weight_map"]["x"] = "../bad.safetensors"
    elif mode == "range":
        hub.headers[root + SHARD2] = "ignores-range"
    elif mode == "packed":
        hub.headers[root + SHARD2]["y"]["dtype"] = "U8"
    else:
        hub.headers[root + SHARD2]["y"]["data_offsets"][1] -= 1
    result = estimate(image())
    assert result.weights_gib is result.resident_gib is result.component_gib is None
    assert set(result.components_gib) == {"text_encoder", "vae"} and "transformer" in result.notes[0]


def test_gguf_replaces_transformer_only(hub):
    pipeline(hub)
    hub.repo("demo/gguf", files=("chosen.gguf",))
    hub.docs["api/models/demo/gguf/revision/main"]["siblings"][0]["size"] = 3 * 2**30
    result = estimate(image(model="qwen-2.1-q5", gguf_repo="demo/gguf", gguf_file="chosen.gguf"))
    assert result.weights_gib == 5 and result.components_gib["transformer"] == 3
    assert not any("transformer/diffusion" in name for name, _ in hub.calls)
    assert "chosen.gguf" in result.notes[0]


def test_video_cost_scales_with_latent_frames_and_unknown_geometry_falls_back(hub):
    root = pipeline(hub, WAN, True)
    short = image(mode="video", model=WAN, frames=17)
    a, b = estimate(short), estimate(short.model_copy(update={"frames": 81}))
    assert a.weights_gib == b.weights_gib == 4 and a.resident_gib < b.resident_gib
    assert b.resident_gib - b.component_gib == pytest.approx(2)
    hub.docs[root + "vae/config.json"] = {}
    preview._CACHE.clear()
    unknown = estimate(short)
    assert unknown.weights_gib == 4 and unknown.resident_gib is unknown.component_gib is None


def test_invalid_input_and_language_models(hub):
    preview._CACHE.clear()
    for name in ("../evil", "https://example.org", "one/.."):
        with pytest.raises(ValueError):
            estimate(image(model=name))
    assert not hub.calls
    hub.repo("demo/llm", files=("model.safetensors", "config.json"))
    with pytest.raises(ValueError, match="扩散管线"):
        estimate(image(model="demo/llm"))
    assert len(hub.calls) == 1


def test_estimator_rejects_standalone_llm_even_if_named_transformer(hub):
    root = pipeline(hub)
    hub.docs[root + "model_index.json"]["transformer"] = ["transformers", "ExampleForCausalLM"]
    with pytest.raises(ValueError, match="去噪器"):
        estimate(image())
    assert not any(part for _, part in hub.calls)


def test_retry_after_range_failure_does_not_cache_partial_result(hub):
    root = pipeline(hub)
    encoder = hub.headers[root + ENCODER]
    hub.headers[root + ENCODER] = "ignores-range"
    assert estimate(image()).weights_gib is None
    hub.headers[root + ENCODER] = encoder
    assert estimate(image()).weights_gib == 4


def test_sdxl_unet_and_second_encoder_are_counted_once(hub):
    repo = "demo/sdxl"
    root = pipeline(hub, repo)
    index = hub.docs[root + "model_index.json"]
    index["_class_name"] = "StableDiffusionXLPipeline"
    del index["transformer"]
    index.update(unet=["diffusers", "UNet2DConditionModel"], text_encoder_2=["transformers", "CLIPTextModel"])
    hub.docs[root + "vae/config.json"] = {"block_out_channels": [128, 256, 512, 512]}
    for name, filename in [("unet", "diffusion_pytorch_model"), ("text_encoder_2", "model")]:
        file = f"{name}/{filename}.safetensors"
        hub.docs[f"api/models/{repo}/revision/main"]["siblings"].extend(
            {"rfilename": x} for x in [file, name + "/config.json"])
        hub.headers[root + file] = hub.headers[root + ENCODER]
        hub.docs[root + name + "/config.json"] = {"hidden_size": 768}
    data = estimate(image(model=repo))
    assert data.weights_gib == 4 and data.component_gib < data.resident_gib
    assert data.components_gib == dict(unet=1, text_encoder=1, text_encoder_2=1, vae=1)


def test_ltx_video_compression(hub):
    root = pipeline(hub, WAN, True)
    hub.docs[root + "vae/config.json"] = {
        "_class_name": "AutoencoderKLLTXVideo", "patch_size": 4,
        "spatio_temporal_scaling": [True, True, True, False],
    }
    hub.docs[root + "transformer/config.json"]["patch_size"] = 1
    data = estimate(image(model=WAN, mode="video", width=1280, height=768, frames=81))
    assert data.component_gib == pytest.approx(2 + 2 + (40 * 24 * 11 + 256) * 1024 * 2 * 16 * 2 / 2**30)


def test_budget_is_optional_signed_and_does_not_require_another_lookup(hub):
    pipeline(hub)
    base = estimate(image())
    assert base.scope == "image_stages" and base.resident_headroom_gib is None
    count = len(hub.calls)
    budget = (base.component_gib + base.resident_gib) / 2
    result = estimate(image(available_gib=budget))
    assert result.resident_headroom_gib == budget - base.resident_gib < 0
    assert result.component_headroom_gib == budget - base.component_gib > 0
    assert len(hub.calls) == count


def test_ao_estimator_from_metadata_without_the_hub(hub):
    from draw_studio.colab.diffusion_estimate import Metadata, estimate_from_metadata
    model = Metadata(SHA, "WanPipeline", {"transformer": "denoise"}, {}, {"transformer": 2**30}, ())
    params = image(mode="video", model=WAN, frames=81, available_gib=0)
    result = estimate_from_metadata(params, WAN, model)
    assert result.weights_gib == 1 and result.scope == "weights_only"
    assert result.resident_headroom_gib is result.component_headroom_gib is None
    assert not hub.calls


def test_authenticated_backend_estimates_without_queue_or_gpu(hub, tmp_path, monkeypatch):
    from unittest.mock import patch
    import requests
    from draw_studio.application import create_app
    from http_fixture import serving

    pipeline(hub, WAN, True)
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    app = create_app(root=tmp_path)
    with serving(app) as url, requests.Session() as client:
        client.trust_env = False
        endpoint = url + "/api/offload/estimate"
        body = dict(model=WAN, mode="video", width=1280, height=768, frames=81, available_gib=24)
        runtime = app.state.runtime
        with patch.object(runtime.colab, "ensure_session") as acquire, patch.object(runtime.studio, "enqueue") as submit:
            assert client.post(endpoint, json=body, timeout=5).status_code == 401
            client.headers["Authorization"] = "Bearer fixture-token"
            for invalid in ({"frames": None}, {"available_gib": -1}, {"mode": "llm"}, {"prompt": "unused"}):
                assert client.post(endpoint, json=body | invalid, timeout=5).status_code == 400
            assert not hub.calls
            response = client.post(endpoint, json=body, timeout=5)
            assert response.status_code == 200
            data = response.json()
            assert data["scope"] == "video_denoise" and data["weights_gib"] == 4
            assert data["component_headroom_gib"] == 24 - data["component_gib"]
            acquire.assert_not_called()
            submit.assert_not_called()


def test_modular_minimax_h3_index_and_ref2va_transformer_selection(hub):
    preview._CACHE.clear()
    repo = "MiniMaxAI/MiniMax-H3"
    root = f"{repo}/resolve/{SHA}/"
    files = [
        "modular_model_index.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "transformer_ref/config.json",
        "transformer_ref/diffusion_pytorch_model.safetensors",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "audio_vae/config.json",
        "audio_vae/diffusion_pytorch_model.safetensors",
    ]
    hub.repo(repo, files=files)
    hub.docs[root + "modular_model_index.json"] = {
        "_class_name": "MiniMaxH3ModularPipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler", {"subfolder": "scheduler"}],
        "tokenizer": ["transformers", "Qwen2Tokenizer", {"subfolder": "tokenizer"}],
        "text_encoder": ["transformers", "Qwen3Model", {"subfolder": "text_encoder"}],
        "vae": ["diffusers", "AutoencoderKLWan", {"subfolder": "vae"}],
        "audio_vae": ["diffusers", "AutoencoderOobleck", {"subfolder": "audio_vae"}],
        "transformer": ["diffusers", "MiniMaxH3Transformer3DModel", {"subfolder": "transformer"}],
        "transformer_ref": ["diffusers", "MiniMaxH3Transformer3DModel", {"subfolder": "transformer_ref"}],
    }
    hub.docs[root + "text_encoder/config.json"] = {"hidden_size": 4096}
    hub.docs[root + "vae/config.json"] = {"_class_name": "AutoencoderKLWan", "temperal_downsample": [False, True, True]}
    hub.docs[root + "audio_vae/config.json"] = {"hidden_size": 512}
    hub.docs[root + "transformer/config.json"] = {
        "_class_name": "MiniMaxH3Transformer3DModel",
        "hidden_size": 5376,
        "patch_size": [1, 2, 2],
    }
    hub.docs[root + "transformer_ref/config.json"] = {
        "_class_name": "MiniMaxH3Transformer3DModel",
        "hidden_size": 5376,
        "patch_size": [1, 2, 2],
    }

    def header_gib(gib: int, dtype: str = "BF16"):
        bpe = {"BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1}[dtype]
        elems = gib * (2**30) // bpe
        return {"__metadata__": {"format": "pt"}, "w": {"dtype": dtype, "shape": [1024, elems // 1024], "data_offsets": [0, gib * (2**30)]}}

    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = header_gib(2, "BF16")
    hub.headers[root + "transformer_ref/diffusion_pytorch_model.safetensors"] = header_gib(3, "BF16")
    hub.headers[root + "text_encoder/model.safetensors"] = header_gib(1, "F8_E4M3")
    hub.headers[root + "vae/diffusion_pytorch_model.safetensors"] = header_gib(1, "BF16")
    hub.headers[root + "audio_vae/diffusion_pytorch_model.safetensors"] = header_gib(1, "I8")

    # Built-in alias minimax-h3 resolves to MiniMaxAI/MiniMax-H3 and selects transformer for t2va.
    t2va = estimate(image(mode="video", model="minimax-h3", width=1280, height=768, frames=124), workflow="t2va")
    assert t2va.repo == repo and t2va.pipeline == "MiniMaxH3ModularPipeline"
    assert set(t2va.components_gib) == {"transformer", "text_encoder", "vae", "audio_vae"}
    assert t2va.weights_gib == pytest.approx(5.0)
    assert t2va.scope == "video_denoise" and t2va.resident_gib is not None

    # ref2va selects transformer_ref instead of transformer (via explicit kwarg AND via EstimateInput.workflow).
    ref2va = estimate(image(mode="video", model="minimax-h3", width=1280, height=768, frames=124), workflow="ref2va")
    assert set(ref2va.components_gib) == {"transformer_ref", "text_encoder", "vae", "audio_vae"}
    assert ref2va.components_gib["transformer_ref"] == pytest.approx(3.0)
    assert ref2va.weights_gib == pytest.approx(6.0)

    body_ref2va = EstimateInput(
        model="minimax-h3",
        mode="video",
        width=1280,
        height=768,
        frames=124,
        workflow="ref2va",
    )
    from_body = estimate(body_ref2va)
    assert set(from_body.components_gib) == {"transformer_ref", "text_encoder", "vae", "audio_vae"}
    assert from_body.weights_gib == pytest.approx(6.0)

    # W2A-P2-03: Canonical VIDEO_WORKFLOWS IDs (t2va, fl2va, ref2va) AND legacy aliases (t2v, i2v, flf2v) all validate.
    from draw_studio.colab.diffusion_estimate import canonical_video_workflow

    assert canonical_video_workflow("t2va") == "t2va"
    assert canonical_video_workflow("fl2va") == "fl2va"
    assert canonical_video_workflow("ref2va") == "ref2va"
    assert canonical_video_workflow("t2v") == "t2va"
    assert canonical_video_workflow("i2v") == "fl2va"
    assert canonical_video_workflow("flf2v") == "fl2va"

    for wf in ("t2va", "fl2va", "t2v", "i2v", "flf2v"):
        est = estimate(
            EstimateInput(
                model="minimax-h3",
                mode="video",
                width=1280,
                height=768,
                frames=124,
                workflow=wf,
            )
        )
        assert set(est.components_gib) == {"transformer", "text_encoder", "vae", "audio_vae"}
        assert est.weights_gib == pytest.approx(5.0)
        assert est.scope == "video_denoise"

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        EstimateInput(model="minimax-h3", mode="video", width=1280, height=768, frames=124, workflow="invalid")


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2", "I8", "U8"])
def test_one_byte_quantized_dtypes_succeed_when_offsets_exact(hub, dtype):
    root = pipeline(hub)
    # Replace SHARD2 with exact 1-byte offsets (512 MiB = 2**29 elements * 1 byte).
    hub.headers[root + SHARD2] = {
        "__metadata__": {"format": "pt"},
        "y": {"dtype": dtype, "shape": [1024, 524288], "data_offsets": [0, 2**29]},
    }
    res = estimate(image())
    assert res.components_gib["transformer"] == pytest.approx(1.5)
    assert res.weights_gib == pytest.approx(3.5)
    assert res.resident_gib is not None


def test_estimate_http_endpoint_accepts_ref2va_workflow(tmp_path, monkeypatch, hub):
    import requests
    from draw_studio.application import create_app
    from tests.http_fixture import serving

    preview._CACHE.clear()
    repo = "MiniMaxAI/MiniMax-H3"
    root = f"{repo}/resolve/{SHA}/"
    hub.repo(
        repo,
        files=[
            "modular_model_index.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "transformer_ref/config.json",
            "transformer_ref/diffusion_pytorch_model.safetensors",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "audio_vae/config.json",
            "audio_vae/diffusion_pytorch_model.safetensors",
        ],
    )
    hub.docs[root + "modular_model_index.json"] = {
        "_class_name": "MiniMaxH3ModularPipeline",
        "text_encoder": ["transformers", "Qwen3Model", {"subfolder": "text_encoder"}],
        "vae": ["diffusers", "AutoencoderKLWan", {"subfolder": "vae"}],
        "audio_vae": ["diffusers", "AutoencoderOobleck", {"subfolder": "audio_vae"}],
        "transformer": ["diffusers", "MiniMaxH3Transformer3DModel", {"subfolder": "transformer"}],
        "transformer_ref": ["diffusers", "MiniMaxH3Transformer3DModel", {"subfolder": "transformer_ref"}],
    }
    hub.docs[root + "text_encoder/config.json"] = {"hidden_size": 4096}
    hub.docs[root + "vae/config.json"] = {"_class_name": "AutoencoderKLWan", "temperal_downsample": [False, True, True]}
    hub.docs[root + "audio_vae/config.json"] = {"hidden_size": 512}
    hub.docs[root + "transformer/config.json"] = {"_class_name": "MiniMaxH3Transformer3DModel", "hidden_size": 5376, "patch_size": [1, 2, 2]}
    hub.docs[root + "transformer_ref/config.json"] = {"_class_name": "MiniMaxH3Transformer3DModel", "hidden_size": 5376, "patch_size": [1, 2, 2]}

    def header_gib(gib: int):
        elems = gib * (2**30) // 2
        return {"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [1024, elems // 1024], "data_offsets": [0, gib * (2**30)]}}

    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = header_gib(2)
    hub.headers[root + "transformer_ref/diffusion_pytorch_model.safetensors"] = header_gib(3)
    hub.headers[root + "text_encoder/model.safetensors"] = header_gib(1)
    hub.headers[root + "vae/diffusion_pytorch_model.safetensors"] = header_gib(1)
    hub.headers[root + "audio_vae/diffusion_pytorch_model.safetensors"] = header_gib(1)

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=test-only\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    app = create_app(root=tmp_path)
    with serving(app) as url, requests.Session() as client:
        client.headers["Authorization"] = "Bearer test-only"
        resp = client.post(
            url + "/api/offload/estimate",
            json={
                "model": "minimax-h3",
                "mode": "video",
                "width": 1280,
                "height": 768,
                "frames": 124,
                "workflow": "ref2va",
            },
            timeout=8,
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "transformer_ref" in data["components_gib"]
        assert data["weights_gib"] == pytest.approx(6.0)

        # W2A-P2-03: HTTP endpoint also accepts canonical t2va and fl2va workflow IDs.
        for wf in ("t2va", "fl2va"):
            r_wf = client.post(
                url + "/api/offload/estimate",
                json={
                    "model": "minimax-h3",
                    "mode": "video",
                    "width": 1280,
                    "height": 768,
                    "frames": 124,
                    "workflow": wf,
                },
                timeout=8,
            )
            assert r_wf.status_code == 200, r_wf.text
            d_wf = r_wf.json()
            assert "transformer" in d_wf["components_gib"]
            assert d_wf["weights_gib"] == pytest.approx(5.0)


def test_submit_bounded_timeout_cancellation_releases_all_semaphore_permits():
    import threading
    import time

    started = threading.Event()
    release_workers = threading.Event()
    running = {"n": 0}
    lock = threading.Lock()

    def slow_job():
        with lock:
            running["n"] += 1
            if running["n"] >= preview._MAX_WORKERS:
                started.set()
        release_workers.wait(5.0)
        return "ok"

    deadline = time.monotonic() + 5.0
    tasks = [preview._submit_bounded(deadline, slow_job) for _ in range(preview._MAX_PENDING)]
    try:
        assert started.wait(3.0)
        with pytest.raises(ValueError, match="超时"):
            preview._resolve(tasks, time.monotonic() - 1.0)
    finally:
        release_workers.set()
        for t in tasks:
            if not t.cancelled():
                t.result(timeout=5.0)

    # Drain any done callbacks and verify ALL _MAX_PENDING permits were restored.
    acquired = 0
    for _ in range(preview._MAX_PENDING):
        if preview._PENDING.acquire(blocking=False):
            acquired += 1
    try:
        assert acquired == preview._MAX_PENDING, f"Leaked permits: only {acquired}/{preview._MAX_PENDING} available"
    finally:
        for _ in range(acquired):
            preview._PENDING.release()


def test_real_minimax_h3_dual_index_audio_scheduler_and_cache(hub):
    """Reproduces the live MiniMaxAI/MiniMax-H3 repo where both model_index.json and modular_model_index.json
    exist with 3-element modular declarations, _blocks_class_name, processor, and audio_scheduler."""
    preview._CACHE.clear()
    repo = "MiniMaxAI/MiniMax-H3"
    root = f"{repo}/resolve/{SHA}/"
    files = [
        "model_index.json",
        "modular_model_index.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "audio_vae/config.json",
        "audio_vae/diffusion_pytorch_model.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "transformer_ref/config.json",
        "transformer_ref/diffusion_pytorch_model.safetensors",
        "scheduler/scheduler_config.json",
        "audio_scheduler/scheduler_config.json",
    ]
    hub.repo(repo, files=files)

    def mod_decl(lib: str, cls_name: str, sub: str):
        return [
            lib,
            cls_name,
            {
                "type_hint": [lib, cls_name],
                "pretrained_model_name_or_path": repo,
                "subfolder": sub,
                "variant": None,
                "revision": None,
            },
        ]

    index_doc = {
        "_class_name": "MiniMaxH3ModularPipeline",
        "_diffusers_version": "0.36.0.dev0",
        "_blocks_class_name": "MiniMaxH3Blocks",
        "text_encoder": mod_decl("transformers", "Qwen3VLForConditionalGeneration", "text_encoder"),
        "tokenizer": mod_decl("transformers", "Qwen2TokenizerFast", "tokenizer"),
        "processor": mod_decl("transformers", "Qwen3VLProcessor", "processor"),
        "vae": mod_decl("diffusers", "AutoencoderKLMiniMaxH3", "vae"),
        "audio_vae": mod_decl("diffusers", "AutoencoderKLMiniMaxH3Audio", "audio_vae"),
        "transformer": mod_decl("diffusers", "MiniMaxH3Transformer3DModel", "transformer"),
        "transformer_ref": mod_decl("diffusers", "MiniMaxH3Transformer3DModel", "transformer_ref"),
        "scheduler": mod_decl("diffusers", "MiniMaxH3Scheduler", "scheduler"),
        "audio_scheduler": mod_decl("diffusers", "MiniMaxH3Scheduler", "audio_scheduler"),
    }
    hub.docs[root + "model_index.json"] = index_doc
    hub.docs[root + "modular_model_index.json"] = dict(index_doc)
    hub.docs[root + "text_encoder/config.json"] = {"hidden_size": 4096}
    hub.docs[root + "vae/config.json"] = {"_class_name": "AutoencoderKLMiniMaxH3"}
    hub.docs[root + "audio_vae/config.json"] = {"_class_name": "AutoencoderKLMiniMaxH3Audio"}
    hub.docs[root + "transformer/config.json"] = {"_class_name": "MiniMaxH3Transformer3DModel", "hidden_size": 5376}
    hub.docs[root + "transformer_ref/config.json"] = {"_class_name": "MiniMaxH3Transformer3DModel", "hidden_size": 5376}

    def header_gib(gib: int):
        elems = gib * (2**30) // 2
        return {"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [1024, elems // 1024], "data_offsets": [0, gib * (2**30)]}}

    hub.headers[root + "text_encoder/model.safetensors"] = header_gib(1)
    hub.headers[root + "vae/diffusion_pytorch_model.safetensors"] = header_gib(1)
    hub.headers[root + "audio_vae/diffusion_pytorch_model.safetensors"] = header_gib(1)
    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = header_gib(2)
    hub.headers[root + "transformer_ref/diffusion_pytorch_model.safetensors"] = header_gib(3)

    t2va = estimate(EstimateInput(model="minimax-h3", mode="video", width=768, height=432, frames=121, workflow="t2va"))
    assert t2va.pipeline == "MiniMaxH3ModularPipeline"
    assert set(t2va.components_gib) == {"text_encoder", "vae", "audio_vae", "transformer"}
    assert t2va.weights_gib == pytest.approx(5.0)
    assert t2va.resident_gib is not None and t2va.component_gib is not None
    assert not any("缺少" in n or "audio_scheduler" in n for n in t2va.notes), t2va.notes
    assert len(preview._CACHE) == 1
    # Resolved on first candidate (model_index.json) without fetching modular_model_index.json.
    assert not any(name.endswith("modular_model_index.json") for name, _ in hub.calls)

    # Canonical workflow cache key: None and legacy t2v share cache with t2va (zero extra hub calls).
    calls_after_t2va = len(hub.calls)
    t2v_cached = estimate(EstimateInput(model="minimax-h3", mode="video", width=768, height=432, frames=121, workflow="t2v"))
    default_cached = estimate(EstimateInput(model="minimax-h3", mode="video", width=768, height=432, frames=121))
    assert len(hub.calls) == calls_after_t2va
    assert t2v_cached.weights_gib == pytest.approx(5.0)
    assert default_cached.weights_gib == pytest.approx(5.0)

    # fl2va and ref2va both succeed with zero missing-weight notes; ref2va stays cache-isolated and picks transformer_ref.
    fl2va = estimate(EstimateInput(model="minimax-h3", mode="video", width=768, height=432, frames=121, workflow="fl2va"))
    assert set(fl2va.components_gib) == {"text_encoder", "vae", "audio_vae", "transformer"}
    assert fl2va.weights_gib == pytest.approx(5.0)
    assert not any("缺少" in n or "audio_scheduler" in n for n in fl2va.notes), fl2va.notes

    ref2va = estimate(EstimateInput(model="minimax-h3", mode="video", width=768, height=432, frames=121, workflow="ref2va"))
    assert set(ref2va.components_gib) == {"text_encoder", "vae", "audio_vae", "transformer_ref"}
    assert ref2va.weights_gib == pytest.approx(6.0)
    assert ref2va.resident_gib is not None and ref2va.component_gib is not None
    assert not any("缺少" in n or "audio_scheduler" in n for n in ref2va.notes), ref2va.notes


def test_dual_index_classic_diffusers_preserves_canonical_pipeline(hub):
    """When a classic Diffusers repo also ships an optional modular_model_index.json, model_index.json wins."""
    root = pipeline(hub)
    hub.docs[f"api/models/{QWEN}/revision/main"]["siblings"].append({"rfilename": "modular_model_index.json"})
    hub.docs[root + "modular_model_index.json"] = {
        "_class_name": "QwenImage21ModularPipeline",
        "_blocks_class_name": "QwenImage21Blocks",
        "transformer": ["diffusers", "ExampleTransformer", {"subfolder": "transformer"}],
    }
    result = estimate(image())
    assert result.pipeline == "QwenImage21Pipeline"
    assert result.weights_gib == 4
    assert not any(name.endswith("modular_model_index.json") for name, _ in hub.calls)


def test_stub_model_index_falls_back_to_modular_model_index(hub):
    """When model_index.json is a stub/invalid, _inspect cleanly falls back to modular_model_index.json."""
    preview._CACHE.clear()
    repo = "demo/stub-dual"
    root = f"{repo}/resolve/{SHA}/"
    hub.repo(
        repo,
        files=[
            "model_index.json",
            "modular_model_index.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    )
    hub.docs[root + "model_index.json"] = {"_diffusers_version": "0.36.0"}
    hub.docs[root + "modular_model_index.json"] = {
        "_class_name": "DemoModularPipeline",
        "_blocks_class_name": "DemoBlocks",
        "transformer": ["diffusers", "DemoTransformer", {"subfolder": "transformer"}],
        "vae": ["diffusers", "DemoVAE", {"subfolder": "vae"}],
        "guider": ["diffusers", "ClassifierFreeGuider", {"subfolder": "guider"}],
    }
    hub.docs[root + "transformer/config.json"] = {"num_attention_heads": 16, "attention_head_dim": 64, "num_layers": 16}
    hub.docs[root + "vae/config.json"] = {"scale_factor_spatial": 8}
    header = {
        "__metadata__": {"format": "pt"},
        "w": {"dtype": "BF16", "shape": [1024, 524288], "data_offsets": [0, 2**30]},
    }
    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = header
    hub.headers[root + "vae/diffusion_pytorch_model.safetensors"] = header

    result = estimate(image(model=repo))
    assert result.pipeline == "DemoModularPipeline"
    assert set(result.components_gib) == {"transformer", "vae"}
    assert result.weights_gib == pytest.approx(2.0)
    assert result.notes == []


def test_non_weight_skip_guardrail_keeps_weighted_tokenizer_and_skips_weightless_guider(hub):
    """Weight-bearing components (e.g. speech_tokenizer with .safetensors) are never skipped,
    while weightless audio_scheduler / guider components are skipped cleanly."""
    preview._CACHE.clear()
    repo = "demo/codec-guardrail"
    root = f"{repo}/resolve/{SHA}/"
    hub.repo(
        repo,
        files=[
            "model_index.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "speech_tokenizer/config.json",
            "speech_tokenizer/model.safetensors",
            "audio_scheduler/scheduler_config.json",
            "guider/config.json",
        ],
    )
    hub.docs[root + "model_index.json"] = {
        "_class_name": "CodecModularPipeline",
        "_blocks_class_name": "CodecBlocks",
        "transformer": ["diffusers", "CodecTransformer", {"subfolder": "transformer"}],
        "speech_tokenizer": ["transformers", "NeuralSpeechTokenizer", {"subfolder": "speech_tokenizer"}],
        "audio_scheduler": ["diffusers", "FlowScheduler", {"subfolder": "audio_scheduler"}],
        "guider": ["diffusers", "AdaptiveGuider", {"subfolder": "guider"}],
    }
    hub.docs[root + "transformer/config.json"] = {"num_attention_heads": 8, "attention_head_dim": 64, "num_layers": 8}
    hub.docs[root + "speech_tokenizer/config.json"] = {"hidden_size": 1024}
    header = {
        "__metadata__": {"format": "pt"},
        "w": {"dtype": "BF16", "shape": [1024, 524288], "data_offsets": [0, 2**30]},
    }
    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = header
    hub.headers[root + "speech_tokenizer/model.safetensors"] = header

    result = estimate(image(model=repo))
    assert set(result.components_gib) == {"transformer", "speech_tokenizer"}
    assert result.weights_gib == pytest.approx(2.0)
    assert not any("缺少" in n or "audio_scheduler" in n or "guider" in n for n in result.notes), result.notes
    assert len(preview._CACHE) == 1


def test_non_safetensors_neural_component_withholds_aggregate_estimate(hub):
    """A suffix-matched neural component backed by non-safetensors weights (e.g. pytorch_model.bin)
    must not be silently skipped and must withhold aggregate totals and cache population."""
    preview._CACHE.clear()
    repo = "demo/bin-tokenizer"
    root = f"{repo}/resolve/{SHA}/"
    hub.repo(
        repo,
        files=[
            "model_index.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "speech_tokenizer/config.json",
            "speech_tokenizer/pytorch_model.bin",
            "audio_scheduler/scheduler_config.json",
        ],
    )
    hub.docs[root + "model_index.json"] = {
        "_class_name": "CodecModularPipeline",
        "_blocks_class_name": "CodecBlocks",
        "transformer": ["diffusers", "CodecTransformer", {"subfolder": "transformer"}],
        "speech_tokenizer": ["transformers", "NeuralSpeechTokenizer", {"subfolder": "speech_tokenizer"}],
        "audio_scheduler": ["diffusers", "FlowScheduler", {"subfolder": "audio_scheduler"}],
    }
    hub.docs[root + "transformer/config.json"] = {"num_attention_heads": 8, "attention_head_dim": 64, "num_layers": 8}
    hub.docs[root + "speech_tokenizer/config.json"] = {"hidden_size": 1024}
    hub.headers[root + "transformer/diffusion_pytorch_model.safetensors"] = {
        "__metadata__": {"format": "pt"},
        "w": {"dtype": "BF16", "shape": [1024, 524288], "data_offsets": [0, 2**30]},
    }

    result = estimate(image(model=repo))
    assert set(result.components_gib) == {"transformer"}
    assert result.weights_gib is result.resident_gib is result.component_gib is None
    assert any("speech_tokenizer" in n for n in result.notes), result.notes
    assert not any("audio_scheduler" in n for n in result.notes), result.notes
    assert len(preview._CACHE) == 0


def test_excessive_skipped_index_entries_rejected_and_nested_weights_indexed(hub):
    """Oversized model_index.json declarations fail fast before component scanning, and
    _weighted_subfolders pre-indexes nested weight paths in O(F)."""
    preview._CACHE.clear()
    repo = "demo/oversized-index"
    root = f"{repo}/resolve/{SHA}/"
    hub.repo(repo, files=["model_index.json", "transformer/diffusion_pytorch_model.safetensors"])
    index_doc = {
        "_class_name": "DemoModularPipeline",
        "transformer": ["diffusers", "DemoTransformer", {"subfolder": "transformer"}],
    }
    for i in range(preview._MAX_INDEX_ENTRIES + 5):
        index_doc[f"extra_scheduler_{i}"] = ["diffusers", "FlowScheduler", {"subfolder": f"s{i}"}]
    hub.docs[root + "model_index.json"] = index_doc
    with pytest.raises(ValueError, match="超出预估范围"):
        estimate(image(model=repo))

    indexed = preview._weighted_subfolders(
        {
            "speech_tokenizer/sub/pytorch_model.bin": 100,
            "audio_scheduler/scheduler_config.json": 10,
            "root.safetensors": 10,
        }
    )
    assert "speech_tokenizer/sub" in indexed
    assert "speech_tokenizer" in indexed
    assert "audio_scheduler" not in indexed


def test_safetensors_header_1rtt_large_2rtt_fallback_and_small_file_clamping(hub):
    from draw_studio.generation import hub_metadata

    repo = "demo/range-modes"
    root = f"{repo}/resolve/{SHA}/"
    # 1. Standard <128 KiB header resolves in 1 RTT.
    small_hdr = {"x": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 512]}}
    # 2. >128 KiB header triggers exactly 2 RTTs (0..131071 then 131072..needed-1).
    big_hdr = {
        f"layer_{i:04d}.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [i * 32, (i + 1) * 32]}
        for i in range(2500)
    }
    big_encoded_len = len(__import__("json").dumps(big_hdr).encode())
    assert big_encoded_len > hub_metadata.PREFETCH_HEADER_BYTES
    # 3. Tiny file (<128 KiB total size) with RFC 9110 clamped Content-Range resolves in 1 RTT.
    tiny_hdr = {"tiny": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
    tiny_total = 8 + len(__import__("json").dumps(tiny_hdr).encode()) + 8
    assert tiny_total < hub_metadata.PREFETCH_HEADER_BYTES

    hub.headers[root + "small.safetensors"] = small_hdr
    hub.headers[root + "big.safetensors"] = big_hdr
    hub.headers[root + "tiny.safetensors"] = (tiny_hdr, tiny_total)

    with hub_metadata.session_pool() as pool:
        got_small, res_small = hub_metadata.safetensors_header_detailed(repo, SHA, "small.safetensors", "", session_pool=pool)
        assert got_small == small_hdr and res_small.ok
        assert [r for p, r in hub.calls if p.endswith("small.safetensors")] == [
            f"bytes=0-{hub_metadata.PREFETCH_HEADER_BYTES - 1}"
        ]

        got_big, res_big = hub_metadata.safetensors_header_detailed(repo, SHA, "big.safetensors", "", session_pool=pool)
        assert got_big == big_hdr and res_big.ok
        assert [r for p, r in hub.calls if p.endswith("big.safetensors")] == [
            f"bytes=0-{hub_metadata.PREFETCH_HEADER_BYTES - 1}",
            f"bytes={hub_metadata.PREFETCH_HEADER_BYTES}-{7 + big_encoded_len}",
        ]

        got_tiny, res_tiny = hub_metadata.safetensors_header_detailed(repo, SHA, "tiny.safetensors", "", session_pool=pool)
        assert got_tiny == tiny_hdr and res_tiny.ok
        assert [r for p, r in hub.calls if p.endswith("tiny.safetensors")] == [
            f"bytes=0-{hub_metadata.PREFETCH_HEADER_BYTES - 1}"
        ]


def test_200_ok_range_unsupported_does_not_stream_body_or_retry(monkeypatch):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from draw_studio.generation import hub_metadata
    from http_fixture import serving

    app = FastAPI()
    chunks_yielded = 0
    hits = 0

    @app.get("/{path:path}")
    def giant_200(path: str):
        nonlocal hits
        hits += 1

        def gen():
            nonlocal chunks_yielded
            for _ in range(1000):
                chunks_yielded += 1
                yield b"X" * (64 * 1024)

        return StreamingResponse(gen(), status_code=200)

    with serving(app) as url:
        monkeypatch.setattr(hub_metadata, "HUB", url)
        hdr, res = hub_metadata.safetensors_header_detailed("demo/mirror", SHA, "model.safetensors", "")
        assert hdr == {}
        assert not res.ok and res.status == 200 and res.error == "range_unsupported" and res.transient is False
        assert hits == 1
        # Must not stream the 64 MiB response body when rejecting a 200 OK range-ignoring server.
        assert chunks_yielded <= 4


def test_session_pool_reuse_close_late_release_and_cookie_blocking(monkeypatch):
    from fastapi import FastAPI, Request, Response
    from draw_studio.generation import hub_metadata
    from http_fixture import serving

    app = FastAPI()
    seen_cookies = []

    @app.get("/cookie-test")
    def cookie_test(request: Request):
        seen_cookies.append(request.headers.get("cookie"))
        resp = Response(b'{"ok": true}', media_type="application/json")
        resp.set_cookie("session_id", "should-never-replay")
        return resp

    closed_sessions = []

    with serving(app) as url:
        monkeypatch.setattr(hub_metadata, "HUB", url)
        pool = hub_metadata.session_pool()
        s1 = pool.acquire()
        orig_close_1 = s1.close
        s1.close = lambda: (closed_sessions.append("s1"), orig_close_1())  # type: ignore[method-assign]
        pool.release(s1)
        # Re-acquiring returns the exact pooled session instance.
        s1_again = pool.acquire()
        assert s1_again is s1
        # Second concurrent checkout gets a distinct session instance (never shared across threads).
        s2 = pool.acquire()
        assert s2 is not s1
        orig_close_2 = s2.close
        s2.close = lambda: (closed_sessions.append("s2"), orig_close_2())  # type: ignore[method-assign]

        # Return s1 so it is idle; keep s2 checked out while closing the pool.
        pool.release(s1_again)
        r1 = hub_metadata.read_detailed("/cookie-test", "", session_pool=pool)
        r2 = hub_metadata.read_detailed("/cookie-test", "", session_pool=pool)
        assert r1.ok and r2.ok
        assert seen_cookies == [None, None]
        assert len(s1.cookies) == 0

        pool.close()
        assert "s1" in closed_sessions
        assert "s2" not in closed_sessions  # still in use; must not close underneath active worker
        pool.release(s2)
        assert "s2" in closed_sessions  # closed cleanly on late release after pool close


def test_cross_host_redirect_strips_authorization_header(monkeypatch):
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import RedirectResponse
    from draw_studio.generation import hub_metadata
    from http_fixture import serving

    cdn_app = FastAPI()
    cdn_auth = []
    hdr_obj = {"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}}
    encoded = __import__("json").dumps(hdr_obj).encode()
    payload = len(encoded).to_bytes(8, "little") + encoded
    total = len(payload)

    @cdn_app.get("/cdn-blob")
    def cdn_blob(request: Request):
        cdn_auth.append(request.headers.get("authorization"))
        return Response(payload, status_code=206, headers={"Content-Range": f"bytes 0-{total - 1}/{total}"})

    with serving(cdn_app) as cdn_url:
        # Force a distinct host name (localhost vs 127.0.0.1) so requests cross-host auth stripping triggers.
        cdn_target = cdn_url.replace("127.0.0.1", "localhost") + "/cdn-blob"
        hub_app = FastAPI()
        hub_auth = []

        @hub_app.get("/{path:path}")
        def hub_redirect(path: str, request: Request):
            hub_auth.append(request.headers.get("authorization"))
            return RedirectResponse(url=cdn_target, status_code=302)

        with serving(hub_app) as hub_url:
            monkeypatch.setattr(hub_metadata, "HUB", hub_url)
            with hub_metadata.session_pool() as pool:
                got, res = hub_metadata.safetensors_header_detailed(
                    "demo/private", SHA, "model.safetensors", "hf_super_secret_token", session_pool=pool
                )
                assert res.ok and got == hdr_obj
                assert hub_auth == ["Bearer hf_super_secret_token"]
                assert cdn_auth == [None]


def test_blocked_route_handled_without_raising_proxy_blocked_error(hub):
    from draw_studio.generation import hub_metadata
    from draw_studio.network.routes import RouteSnapshot

    preview._CACHE.clear()
    blocked = RouteSnapshot(profile_id="broken", revision=1, blocked=True)

    r_read = hub_metadata.read_detailed("/api/models/demo/repo/revision/main", "", route=blocked)
    assert not r_read.ok and r_read.error == "network" and r_read.transient is True

    hdr_single, r_single = hub_metadata.safetensors_header_detailed("demo/repo", SHA, "model.safetensors", "", route=blocked)
    assert hdr_single == {} and not r_single.ok and r_single.error == "network" and r_single.transient is True

    with hub_metadata.session_pool(route=blocked) as pool:
        hdr_pooled, r_pooled = hub_metadata.safetensors_header_detailed(
            "demo/repo", SHA, "model.safetensors", "", route=blocked, session_pool=pool
        )
        assert hdr_pooled == {} and not r_pooled.ok and r_pooled.error == "network" and r_pooled.transient is True

    with pytest.raises(ValueError, match="无法读取仓库元数据"):
        estimate(image(model="demo/repo"), route=blocked)
    assert not hub.calls
