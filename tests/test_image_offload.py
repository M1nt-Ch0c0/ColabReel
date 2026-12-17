import weakref
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from draw_studio.colab import image_offload as planner, worker
from draw_studio.colab.memory_planner import Resources


SIZES = {"text_encoder": 16.3, "transformer": 13.3, "vae": .6}
REFS = ((1344, 768),) * 2
PROFILE = planner.Profile({
    "text_encoder": planner.Component("text_encoder", 16.3, "encode", "leaf_level", 1.4, 4096, 36, True),
    "transformer": planner.Component("transformer", 13.3, "denoise", "block_level", .8, 4096, 32),
    "vae": planner.Component("vae", .6, "vae", "", .6),
}, ("text_encoder", "transformer", "vae"), frozenset(), 16, planner.qwen_image, ("kv-1", "kv-0"), False)


def test_qwen_task_budgets_ref_cache_and_decoder():
    small = planner.ImageShape(768, 768, (), 250, 28, True)
    edit = planner.ImageShape(1152, 768, REFS, 250, 28, True)
    hw = Resources(39.1, 83.5, 100)
    assert planner.choose(small, hw, PROFILE).placement.mode == "resident"
    planned = planner.choose(edit, hw, PROFILE)
    assert planned.placement.mode == "component"
    assert planned.gpu + max(2.5, hw.gpu * .08) <= hw.gpu
    assert PROFILE.adapter.stages(edit, PROFILE, "kv-1")[-1].activation > PROFILE.adapter.stages(edit, PROFILE, "kv-0")[-1].activation
    assert planner.choose(edit, Resources(80, 150, 100), PROFILE).placement.mode == "resident"
    disk = planner.choose(edit, Resources(18, 25, 100), PROFILE)
    assert disk.placement.mode == "group_disk" and disk.disk == SIZES["text_encoder"]
    with pytest.raises(planner.NoImagePlan):
        planner.choose(edit, Resources(18, 25, 1), PROFILE)
    with pytest.raises(planner.NoImagePlan):
        planner.choose(edit, Resources(3, 150, 100), PROFILE)


@torch.no_grad()
def test_qwen_gguf_edit_decodes_norms_and_preserves_q5_weights(tmp_path, monkeypatch):
    import gguf
    import huggingface_hub
    import numpy as np
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

    reference = QwenImage21Transformer2DModel(
        num_layers=1, num_attention_heads=1, attention_head_dim=32,
        axes_dims_rope=(8, 12, 12), in_channels=256, context_in_dim=4096,
    ).eval()
    # Match the loader's BF16 weights and keep the model's timestep frequencies in FP32.
    reference.load_state_dict({name: value.bfloat16() for name, value in reference.state_dict().items()}, assign=True)
    reference.save_config(tmp_path / "Qwen-Image-2.1" / "transformer")
    reference.txt_in.text_norm.weight.copy_(torch.linspace(-0.875, 0.875, 4096))
    reference.img_in.weight.zero_()
    checkpoint = tmp_path / "edit.gguf"
    writer = gguf.GGUFWriter(checkpoint, "qwen-image")
    types = gguf.GGMLQuantizationType
    for name, weight in reference.state_dict().items():
        if name == "img_in.weight":
            kind = types.Q5_K
            data = np.zeros(gguf.quant_shape_to_byte_shape(weight.shape, kind), dtype=np.uint8)
        else:
            kind = types.BF16 if name.endswith(("text_norm.weight", "norm_q.weight")) else types.F32
            data = gguf.quantize(weight.float().numpy(), kind)
        writer.add_tensor(f"model.diffusion_model.{name}", data, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    monkeypatch.setattr(worker, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(checkpoint))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: None)
    monkeypatch.setattr(QwenImage21Pipeline, "from_pretrained", lambda *a, transformer, **kw: transformer)
    loaded = worker._read_image_pipeline("qwen-2.1-q5", {}, None)
    assert loaded.img_in.weight.quant_type == types.Q5_K
    inputs = dict(
        hidden_states=torch.ones(1, 8, 256, dtype=torch.bfloat16),
        encoder_hidden_states=torch.ones(1, 3, 4096, dtype=torch.bfloat16),
        timestep=torch.tensor([0.5]), img_shapes=[[(1, 2, 2), (1, 2, 2)]],
        img_mask=torch.tensor([[False, True, False, True]]),
    )
    torch.testing.assert_close(loaded(**inputs).sample, reference(**inputs).sample, rtol=0, atol=0)
    torch.testing.assert_close(loaded.txt_in.text_norm.weight, reference.txt_in.text_norm.weight, rtol=0, atol=0)


def test_group_spool_round_trip_preserves_output(tmp_path, monkeypatch):
    class Blocks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    pipe = SimpleNamespace(text_encoder=torch.nn.Sequential(torch.nn.Linear(4, 4)),
                           transformer=Blocks(), vae=torch.nn.Identity())
    monkeypatch.setattr(planner, "SPOOL", tmp_path / "spool")
    stale = planner.SPOOL / "text_encoder"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "stale_artifact.safetensors").write_bytes(b"corrupt")
    with torch.inference_mode():
        x = torch.ones(1, 4)
        expected = pipe.transformer(pipe.text_encoder(x))
        planner._apply(pipe, PROFILE, "group_disk", device="cpu")
        assert not (stale / "stale_artifact.safetensors").exists()
        assert list((planner.SPOOL / "text_encoder").glob("*.safetensors"))
        for _ in range(2):
            torch.testing.assert_close(pipe.transformer(pipe.text_encoder(x)), expected)


@pytest.mark.parametrize("mode", ["component", "sequential"])
def test_resources_credit_only_owned_weights(monkeypatch, tmp_path, mode):
    snap = dict(gpu_total=40., gpu_free=6., allocated=34., reserved=34., host_free=20., host_total=84.)
    monkeypatch.setattr(planner.h3_telemetry, "sample", lambda torch: snap)
    monkeypatch.setattr(planner, "_anonymous_gib", lambda: 12.)
    monkeypatch.setattr(planner, "SPOOL", tmp_path)
    state = dict(profile=PROFILE, mode=mode, anon_before=10.)
    pipe = SimpleNamespace(**{name: name for name in SIZES})
    gpu_storage = {}
    monkeypatch.setattr(planner, "_storages", lambda module, *, device: gpu_storage.get(module, {}))
    hw = planner._resources(state, pipe)
    assert hw.gpu == 6. and hw.ram == 22.
    # The hooks keep a 5 GiB excluded weight on CUDA, visible from two components.
    gpu_storage.update(text_encoder={"shared": 5 * 1024**3}, transformer={"shared": 5 * 1024**3})
    snap.update(gpu_free=17., gpu_total=22., allocated=5., reserved=5.)
    assert planner._resources(state, pipe).gpu == 22.


@pytest.mark.parametrize("model", ["qwen-2.1-bf16", "qwen-2.1-q5", "Qwen/Qwen-Image-2.1"])
def test_qwen_worker_releases_failed_frames_and_preserves_the_job(model, tmp_path, monkeypatch):
    cache = dict(key=None, pipe=None, plan=None, manager=None, loras=[])
    monkeypatch.setattr(worker, "_CACHE", cache)
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(39.1, 83.5, 100))
    monkeypatch.setattr(planner, "describe_component", lambda name, module: PROFILE.components[name])
    layouts, calls, released = [], [], []
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, mode: layouts.append(mode))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device: generator("cpu"))
    ref = tmp_path / "ref.png"
    Image.new("RGB", REFS[0]).save(ref)
    monkeypatch.setattr(worker, "_load_ref_paths", lambda job: [ref, ref])
    monkeypatch.setattr(worker, "_save_thumb", lambda image: None)
    job = dict(model=model, width=1152, height=768, seed=0, steps=28, cfg=3,
               prompt="test", negative=" ", custom_transformer_file="chosen.gguf")
    loads = []

    class Pipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, *, use_kv_cache, **kwargs):
            calls.append((kwargs["width"], kwargs["height"], kwargs["generator"].initial_seed(),
                          [i.size for i in kwargs["image"]], use_kv_cache))
            self.transformer(torch.zeros(1))
            if len(calls) == 1:
                activation = torch.ones(5)
                released.append(weakref.ref(activation))
                raise torch.OutOfMemoryError("injected OOM")
            assert released[0]() is None
            image = SimpleNamespace(size=(kwargs["width"], kwargs["height"]), save=lambda path: None)
            return SimpleNamespace(images=[image])

    def load(key, payload, token):
        loads.append((key, payload["custom_transformer_file"]))
        return Pipe()

    monkeypatch.setattr(worker, "_read_image_pipeline", load)
    worker._run_image_job(job, None)
    assert len(calls) == 2 and calls[0][:4] == calls[1][:4] == (1152, 768, 0, list(REFS))
    assert calls[0][4] != calls[1][4] or layouts[0] != layouts[1]
    assert loads == [(model, "chosen.gguf")] * 2
    worker._run_image_job(job, None)
    assert len(calls) == 3 and len(loads) == 2  # Skip the known failing plan and reuse the good layout.
    worker._run_image_job(dict(job, width=2048, height=1536), None)
    assert calls[-1][:2] == (2048, 1536)


def test_terminal_oom_does_not_retain_pipeline_or_traceback_tensor(monkeypatch):
    marker = []
    cache = dict(key=None, pipe=None, plan=None, manager=None, loras=[])
    monkeypatch.setattr(worker, "_CACHE", cache)

    def fail(*args):
        scratch = torch.zeros(1)
        marker.append(weakref.ref(scratch))
        cache.update(pipe=torch.nn.Identity(), plan={"adapter": "image_v2"})
        raise torch.OutOfMemoryError("OOM during CPU pipeline setup")

    monkeypatch.setattr(planner, "_attempt", fail)
    with pytest.raises(torch.OutOfMemoryError, match="OOM during CPU pipeline setup"):
        planner.run(worker, "qwen-2.1-bf16", {}, None, None, None)
    assert cache["pipe"] is None and cache["plan"] is None and marker[0]() is None


def test_unregistered_pipeline_discovers_blocks_and_replans_from_observed_peaks(monkeypatch):
    class Mixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(4))
            self.config = SimpleNamespace(hidden_size=128)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class UnregisteredPipeline:
        model_cpu_offload_seq = "conditioning->paint"

        def __init__(self):
            self.conditioning = torch.nn.Linear(4, 4)
            self.paint = Mixer()
            self.components = {"conditioning": self.conditioning, "paint": self.paint}

        def enable_model_cpu_offload(self, device):
            pass

        def __call__(self, x):
            return self.paint(self.conditioning(x))

    # Scale tiny real parameter storages to represent GiB without allocating a large model.
    measure = planner._storages
    monkeypatch.setattr(planner, "_storages",
                        lambda module, **kw: {k: n * 2**24 for k, n in measure(module, **kw).items()})
    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: UnregisteredPipeline())
    hw = Resources(20., 60., 80.)
    monkeypatch.setattr(planner, "_resources", lambda *args: hw)
    installed = []
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, mode: installed.append(mode))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 19 * 1024**3)
    shape = planner.ImageShape(512, 512, (), 64, 2, False)
    pipe = UnregisteredPipeline()
    profile = planner.Profile.inspect(worker, pipe, "example/unregistered")
    assert profile.adapter is planner.DEFAULT_ADAPTER and profile.variants == ("default",)
    assert profile.components["paint"].layers == 4
    assert profile.components["paint"].working == pytest.approx(profile.components["paint"].size / 4)
    assert {s.name for s in profile.adapter.stages(shape, profile, "default")} == set(pipe.components)

    def generate(pipe, width, height, variant, adapter):
        assert (width, height) == (512, 512) and adapter is planner.DEFAULT_ADAPTER
        return pipe(torch.ones(1, 4))

    for _ in range(2):
        planner.run(worker, "example/unregistered", {}, None, shape, generate)
    assert installed == ["resident", "component"]
    assert worker._CACHE["plan"]["stage_peaks_gib"]["paint"] == 19.
    # A tighter device rejects full components and emits a different per-block layout.
    stages = planner.choose(shape, Resources(7.8, 60., 80.), profile)
    assert stages.placement.mode == "group_cpu"

    def install(pipe, profile, mode):
        installed.append(mode)
        if mode == "component":
            raise NotImplementedError("checkpoint does not implement the advertised hook")

    monkeypatch.setattr(planner, "_apply", install)
    hw = Resources(10., 60., 80.)
    worker._clear_cache()
    planner.run(worker, "example/unregistered", {}, None, shape, generate)
    assert installed[-2:] == ["component", "group_cpu"]


def test_tied_storage_is_counted_once_and_kept_in_the_group_budget():
    mixer = torch.nn.Module()
    mixer.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8, bias=False) for _ in range(2)])
    mixer.layers[1].weight = mixer.layers[0].weight
    mixer.register_buffer("view", mixer.layers[0].weight.detach()[1:])
    component = planner.describe_component("unregistered", mixer)
    assert component.size * 1024**3 == 8 * 8 * 4
    assert component.working == component.size


def test_registering_workload_knowledge_does_not_change_the_planner(monkeypatch):
    class CustomAdapter(planner.DefaultImageAdapter):
        def matches(self, pipe, model, components):
            return "mixer" in components

        def variants(self, pipe):
            return ("cached", "recompute")

        def stages(self, shape, profile, variant):
            return [planner.Stage("mix", "mixer", 20. if variant == "cached" else 3.)]

    pipe = SimpleNamespace(components={"mixer": torch.nn.Linear(4, 4)})
    adapter = CustomAdapter()
    monkeypatch.setattr(planner, "IMAGE_ADAPTERS", (adapter,))
    profile = planner.Profile.inspect(worker, pipe, "another/unregistered-checkpoint")
    shape = planner.ImageShape(512, 512, (), 64, 4, False)
    assert planner.choose(shape, Resources(32, 32, 20), profile).placement.variant == "cached"
    assert planner.choose(shape, Resources(12, 32, 20), profile).placement.variant == "recompute"


def test_real_diffusers_pipeline_without_a_model_adapter(monkeypatch):
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[], model_max_length=8)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=2, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                       num_attention_heads=2, max_position_embeddings=8, bos_token_id=0, eos_token_id=1))
    vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=4, latent_channels=4)
    unet = UNet2DConditionModel(sample_size=32, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(8,), down_block_types=("CrossAttnDownBlock2D",),
                                up_block_types=("CrossAttnUpBlock2D",), cross_attention_dim=8,
                                attention_head_dim=4, norm_num_groups=4)
    pipe = StableDiffusionPipeline(vae, text, tokenizer, unet, DDIMScheduler(steps_offset=1, clip_sample=False),
                                  None, None, requires_safety_checker=False)
    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: pipe)
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(32, 32, 32))
    apply = planner._apply
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, mode: apply(pipe, profile, mode, device="cpu"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    shape = planner.ImageShape(32, 32, (), 72, 2, False)
    def generate(pipe, w, h, variant, adapter):
        assert adapter is planner.DEFAULT_ADAPTER
        return pipe(prompt="tiles", width=w, height=h, num_inference_steps=2,
                    guidance_scale=1., generator=torch.Generator().manual_seed(57)).images[0]

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        image = planner.run(worker, "unlisted/stable-diffusion", {}, None, shape, generate)
    finally:
        torch.set_num_threads(threads)
    state = worker._CACHE["plan"]
    assert image.size == (32, 32) and state["mode"] == "resident"
    assert {"text_encoder", "unet", "vae"} <= state["stage_peaks_gib"].keys()


def test_qwen_3_refs_on_40gb_prefers_component_over_group_cpu():
    shape = planner.ImageShape(1280, 768, ((1280, 778), (1280, 853), (768, 768)), 400, 28, True)
    hw = Resources(39.1, 83.5, 100)
    planned = planner.choose(shape, hw, PROFILE)
    assert planned.placement.mode == "component"
    assert planned.placement.variant == "kv-0"
    assert planned.gpu + max(2.5, hw.gpu * .08) <= hw.gpu


def test_image_job_emits_step_progress_via_callback(tmp_path, monkeypatch, capsys):
    import json as _json

    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(39.1, 83.5, 100))
    monkeypatch.setattr(planner, "describe_component", lambda name, module: PROFILE.components[name])
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, mode: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device: generator("cpu"))
    monkeypatch.setattr(worker, "_save_thumb", lambda image: None)
    out_file = tmp_path / "generated.png"
    orig_path = worker.Path
    monkeypatch.setattr(worker, "Path", lambda p: out_file if p == "/content/generated.png" else orig_path(p))

    class StepPipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, *, prompt, width, height, num_inference_steps, generator,
                     negative_prompt=" ", true_cfg_scale=5.0, callback_on_step_end=None, **_kw):
            assert callable(callback_on_step_end)
            state = {"latents": torch.zeros(1)}
            for i in range(num_inference_steps):
                state = callback_on_step_end(self, i, i, state)
                assert "latents" in state
            return SimpleNamespace(images=[Image.new("RGB", (width, height))])

    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: StepPipe())
    worker._run_image_job(dict(model="qwen-2.1-bf16", width=768, height=768, seed=1, steps=4, cfg=5.0, prompt="test"), None)
    out = capsys.readouterr().out
    events = [_json.loads(line[12:]) for line in out.splitlines() if line.startswith("IMGPROGRESS ")]
    assert len(events) == 4
    assert [e["pct"] for e in events] == [25, 50, 75, 100]
    assert [e["detail"] for e in events] == ["1/4", "2/4", "3/4", "4/4"]
    assert events[0]["label"] == "图像去噪" and events[0]["rate"] == ""
    assert all(e["label"] == "图像去噪" and ("s/step" in e["rate"] or "step/s" in e["rate"]) for e in events[1:])


def test_image_step_rate_skips_step1_encoding_and_uses_rolling_median(tmp_path, monkeypatch, capsys):
    import json as _json

    # Simulate 82.1s encoding+prefill on step 1, early warmup spikes, then steady 7.3s steps.
    deltas = [82.1, 25.0, 18.0, 12.0, 7.3, 7.3, 7.3, 7.3, 7.3, 7.3]
    clock = [100.0]
    calls = [0]

    def fake_monotonic():
        # First call sets initial last_t before pipe(); each subsequent call advances by deltas[i].
        if calls[0] == 0:
            calls[0] += 1
            return clock[0]
        idx = min(calls[0] - 1, len(deltas) - 1)
        clock[0] += deltas[idx]
        calls[0] += 1
        return clock[0]

    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(39.1, 83.5, 100))
    monkeypatch.setattr(planner, "describe_component", lambda name, module: PROFILE.components[name])
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, mode: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device: generator("cpu"))
    monkeypatch.setattr(worker, "_save_thumb", lambda image: None)
    monkeypatch.setattr(worker.time, "monotonic", fake_monotonic)
    out_file = tmp_path / "generated.png"
    orig_path = worker.Path
    monkeypatch.setattr(worker, "Path", lambda p: out_file if p == "/content/generated.png" else orig_path(p))

    class StepPipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, *, prompt, width, height, num_inference_steps, generator,
                     negative_prompt=" ", true_cfg_scale=5.0, callback_on_step_end=None, **_kw):
            state = {"latents": torch.zeros(1)}
            for i in range(num_inference_steps):
                state = callback_on_step_end(self, i, i, state)
            return SimpleNamespace(images=[Image.new("RGB", (width, height))])

    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: StepPipe())
    worker._run_image_job(
        dict(model="qwen-2.1-bf16", width=768, height=768, seed=1, steps=len(deltas), cfg=5.0, prompt="test"), None
    )
    events = [_json.loads(line[12:]) for line in capsys.readouterr().out.splitlines() if line.startswith("IMGPROGRESS ")]
    assert len(events) == len(deltas)
    assert events[0]["rate"] == ""
    assert events[-1]["rate"] == "7.3s/step"

    # torch.cuda.synchronize() OOM must propagate (never be swallowed by step-rate timing).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(worker, "_gpu_vram_gb", lambda: (39.1, 39.1))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: (_ for _ in ()).throw(torch.OutOfMemoryError("sync oom")))
    with pytest.raises(torch.OutOfMemoryError, match="sync oom"):
        worker._run_image_job(
            dict(model="qwen-2.1-bf16", width=768, height=768, seed=1, steps=2, cfg=5.0, prompt="test"), None
        )


def test_worker_caches_and_reuses_ref_hashes(tmp_path, monkeypatch):
    import hashlib

    content_dir = tmp_path / "content"
    content_dir.mkdir()
    ref_cache = content_dir / "ref_cache"
    monkeypatch.setattr(worker, "REF_CACHE_DIR", ref_cache)
    orig_path = worker.Path
    monkeypatch.setattr(worker, "Path", lambda p: content_dir / p[len("/content/"):] if str(p).startswith("/content/") else orig_path(p))

    blob0 = b"ref-image-0-bytes"
    blob_last = b"last-frame-bytes"
    h0 = hashlib.sha256(blob0).hexdigest()
    h_last = hashlib.sha256(blob_last).hexdigest()
    (content_dir / "reference_0.bin").write_bytes(blob0)
    (content_dir / "last_frame.bin").write_bytes(blob_last)

    job = {"has_image": True, "ref_count": 1, "ref_hashes": [h0], "has_last_image": True, "last_ref_hash": h_last}
    paths1 = worker._load_ref_paths(job)
    last1 = worker._load_last_ref_path(job)
    assert paths1 == [ref_cache / f"{h0}.bin"] and paths1[0].read_bytes() == blob0
    assert last1 == ref_cache / f"{h_last}.bin" and last1.read_bytes() == blob_last

    # Remove per-job uploads; second job must still resolve via /content/ref_cache/<sha256>.bin.
    (content_dir / "reference_0.bin").unlink()
    (content_dir / "last_frame.bin").unlink()
    paths2 = worker._load_ref_paths(job)
    last2 = worker._load_last_ref_path(job)
    assert paths2 == [ref_cache / f"{h0}.bin"] and paths2[0].read_bytes() == blob0
    assert last2 == ref_cache / f"{h_last}.bin" and last2.read_bytes() == blob_last
