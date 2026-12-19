import weakref
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from draw_studio.colab import image_offload as planner, worker, worker_events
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
    # Exercise actual Hub cache lookup using disposable offline snapshots.
    from functools import partial
    from huggingface_hub.file_download import repo_folder_name
    from draw_studio.colab import model_registry

    spec = model_registry.resolve_model_spec("qwen-2.1-q5", mode="image")

    def snapshot(repo_id):
        repo = tmp_path / repo_folder_name(repo_id=repo_id, repo_type="model")
        commit = "a" * 40
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs/main").write_text(commit)
        return repo / "snapshots" / commit

    reference.save_config(snapshot(spec.repo) / "transformer")
    reference.txt_in.text_norm.weight.copy_(torch.linspace(-0.875, 0.875, 4096))
    reference.img_in.weight.zero_()
    checkpoint = snapshot(spec.gguf_default_repo) / spec.gguf_default_file
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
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
    for name in ("hf_hub_download", "snapshot_download"):
        monkeypatch.setattr(huggingface_hub, name, partial(getattr(huggingface_hub, name), local_files_only=True))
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
    worker.dispatch_job(job, None)
    assert len(calls) == 2 and calls[0][:4] == calls[1][:4] == (1152, 768, 0, list(REFS))
    assert calls[0][4] != calls[1][4] or layouts[0] != layouts[1]
    assert loads == [(model, "chosen.gguf")] * 2
    worker.dispatch_job(job, None)
    assert len(calls) == 3 and len(loads) == 2  # Skip the known failing plan and reuse the good layout.
    worker.dispatch_job(dict(job, width=2048, height=1536), None)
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
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, placement: installed.append(placement.mode))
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

    def install(pipe, profile, placement):
        installed.append(placement.mode)
        if placement.mode == "component":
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
    monkeypatch.setattr(worker, "IMAGE_PATH", out_file)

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
    worker.dispatch_job(dict(model="qwen-2.1-bf16", width=768, height=768, seed=1, steps=4, cfg=5.0, prompt="test"), None)
    out = capsys.readouterr().out
    events = [_json.loads(line.removeprefix(worker_events.PREFIX))["data"] for line in out.splitlines() if line.startswith(worker_events.PREFIX)]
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
    monkeypatch.setattr(worker, "IMAGE_PATH", out_file)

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
    worker.dispatch_job(
        dict(model="qwen-2.1-bf16", width=768, height=768, seed=1, steps=len(deltas), cfg=5.0, prompt="test"), None
    )
    events = [_json.loads(line.removeprefix(worker_events.PREFIX))["data"] for line in capsys.readouterr().out.splitlines() if line.startswith(worker_events.PREFIX)]
    assert len(events) == len(deltas)
    assert all(e["stage"] == "image_denoise" and e["label"] == "图像去噪" for e in events)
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
        worker.dispatch_job(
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


def _q5_profile():
    return planner.Profile(
        {
            "text_encoder": planner.Component("text_encoder", 16.33, "encode", "leaf_level", 1.4, 4096, 36, True, True, 2.34, 372),
            "transformer": planner.Component("transformer", 5.02, "denoise", "block_level", 0.37, 4096, 32, False, False, 0.52, 32),
            "vae": planner.Component("vae", 0.63, "vae", "", 0.63, 0, 0, False, True, 0.63, 0),
        },
        ("text_encoder", "transformer", "vae"),
        frozenset(),
        16,
        planner.qwen_image,
        ("kv-1", "kv-0"),
        False,
    )


def test_l4_and_t4_hybrid_planning_eliminates_group_cpu_cliff():
    q5 = _q5_profile()
    l4 = Resources(21.8, 53.0, 100.0)
    t4 = Resources(14.7, 53.0, 100.0)

    # L4 + qwen-2.1-q5 + 0 ref -> component/kv-1 (full speed).
    s0 = planner.ImageShape(1280, 768, (), 200, 35, True, neg_text=65)
    p0 = planner.choose(s0, l4, q5)
    assert p0.placement.mode == "component" and p0.placement.variant == "kv-1"

    # L4 + qwen-2.1-q5 + 1 ref (normal prompt) -> no text_encoder/vae_encode overlap, full speed!
    s1 = planner.ImageShape(1280, 768, ((1280, 768),), 200, 35, True, neg_text=65)
    p1 = planner.choose(s1, l4, q5)
    assert p1.placement.variant == "kv-1"
    assert p1.placement.policy_map()["transformer"] == "full"
    assert p1.stage_gib["vae_encode"] < 10.0  # No 16.33 GiB text_encoder overlap.
    assert p1.gpu + max(2.5, l4.gpu * 0.08) <= l4.gpu

    # L4 + qwen-2.1-q5 + 1 ref (very long prompt pushing encode over 19.3 GiB) -> hybrid keeps transformer=full!
    s1_long = planner.ImageShape(1280, 768, ((1280, 768),), 1400, 35, True, neg_text=65)
    p1_long = planner.choose(s1_long, l4, q5)
    assert p1_long.placement.mode == "hybrid(text_encoder=group_cpu)"
    assert p1_long.placement.variant == "kv-1"
    assert p1_long.placement.policy_map()["transformer"] == "full"
    assert p1_long.gpu + max(2.5, l4.gpu * 0.08) <= l4.gpu

    # L4 + qwen-2.1-q5 + 2 refs -> hybrid(text_encoder=group_cpu)/kv-0, transformer still full!
    s2 = planner.ImageShape(1280, 768, ((1280, 768), (1280, 768)), 200, 35, True, neg_text=65)
    p2 = planner.choose(s2, l4, q5)
    assert p2.placement.mode == "hybrid(text_encoder=group_cpu)"
    assert p2.placement.variant == "kv-0"
    assert p2.placement.policy_map()["transformer"] == "full"

    # L4 + qwen-2.1-bf16 (13.3 GiB transformer):
    # - 1 ref fits full component/kv-0 (stage-exclusive hooks eliminated vae_encode overlap);
    # - 2 refs overflows encode -> hybrid(text_encoder=group_cpu)/kv-0 still keeps BF16 transformer=full!
    p_bf16_1 = planner.choose(s1, l4, PROFILE)
    assert p_bf16_1.placement.mode == "component" and p_bf16_1.placement.variant == "kv-0"
    assert p_bf16_1.placement.policy_map()["transformer"] == "full"
    p_bf16_2 = planner.choose(s2, l4, PROFILE)
    assert p_bf16_2.placement.mode == "hybrid(text_encoder=group_cpu)"
    assert p_bf16_2.placement.variant == "kv-0"
    assert p_bf16_2.placement.policy_map()["transformer"] == "full"

    # T4 (14.7 GiB) + qwen-2.1-q5 + 0 ref and 1 ref -> hybrid keeps Q5 transformer=full even on 15 GiB GPU!
    p_t4_0 = planner.choose(s0, t4, q5)
    assert p_t4_0.placement.mode == "hybrid(text_encoder=group_cpu)" and p_t4_0.placement.variant == "kv-1"
    assert p_t4_0.placement.policy_map()["transformer"] == "full"
    p_t4_1 = planner.choose(s1, t4, q5)
    assert p_t4_1.placement.mode == "hybrid(text_encoder=group_cpu)" and p_t4_1.placement.variant == "kv-0"
    assert p_t4_1.placement.policy_map()["transformer"] == "full"


def test_generic_unseen_big_encoder_small_denoiser_pipeline_gets_hybrid_without_adapter():
    # Purely generic pipeline using DEFAULT_ADAPTER (no model-specific adapter at all).
    comps = {
        "text_encoder": planner.Component("text_encoder", 19.0, "encode", "leaf_level", 1.2, 4096, 36, True, True, 2.0, 200),
        "text_encoder_2": planner.Component("text_encoder_2", 0.4, "encode", "leaf_level", 0.1, 768, 12, True, True, 0.2, 50),
        "transformer": planner.Component("transformer", 5.5, "denoise", "block_level", 0.4, 3072, 24, False, True, 0.7, 24),
        "vae": planner.Component("vae", 0.5, "vae", "", 0.5, 0, 0, False, True, 0.5, 0),
    }
    profile = planner.Profile(
        comps,
        ("text_encoder", "text_encoder_2", "transformer", "vae"),
        frozenset(),
        16,
        planner.DEFAULT_ADAPTER,
        ("default",),
        True,
    )
    shape = planner.ImageShape(1024, 1024, ((1024, 1024),), 180, 28, True)
    planned = planner.choose(shape, Resources(21.8, 53.0, 100.0), profile)
    pmap = planned.placement.policy_map()
    assert pmap["text_encoder"] == "group_cpu"
    assert pmap["transformer"] == "full"
    assert pmap["vae"] == "full"
    assert planned.placement.mode.startswith("hybrid(")


def test_many_component_pipeline_bounds_combinatorial_search():
    comps = {
        f"text_encoder_{i}": planner.Component(f"text_encoder_{i}", 6.0, "encode", "leaf_level", 0.5, 1024, 12, True, True, 0.9, 40)
        for i in range(6)
    }
    comps["transformer"] = planner.Component("transformer", 5.0, "denoise", "block_level", 0.4, 2048, 16, False, True, 0.7, 16)
    comps["vae"] = planner.Component("vae", 0.5, "vae", "", 0.5)
    profile = planner.Profile(
        comps, tuple(comps), frozenset(), 16, planner.DEFAULT_ADAPTER, ("default",), False
    )
    shape = planner.ImageShape(512, 512, (), 80, 10, False)
    planned = planner.choose(shape, Resources(14.0, 60.0, 100.0), profile)
    assert planned.placement.policy_map()["transformer"] == "full"


def test_stage_exclusive_layout_evicts_out_of_order_and_isolates_stage_peaks(monkeypatch):
    from diffusers.utils.accelerate_utils import apply_forward_hook
    from diffusers.utils.torch_utils import get_module_execution_device

    class FakeVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.decoder = torch.nn.Linear(4, 4)

        @apply_forward_hook
        def encode(self, x):
            return self.encoder(x)

        @apply_forward_hook
        def decode(self, z):
            return self.decoder(z)

    class FakeDenoiser(torch.nn.Module):
        _skip_keys = ["mutable_cache"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward(self, x, mutable_cache=None):
            assert mutable_cache is not None
            mutable_cache.append("step")
            for b in self.blocks:
                x = b(x)
            return x

    class EditPipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self, device=None: None

        def __init__(self):
            self.text_encoder = torch.nn.Sequential(torch.nn.Linear(4, 4))
            self.transformer = FakeDenoiser()
            self.vae = FakeVAE()
            self.components = {
                "text_encoder": self.text_encoder,
                "transformer": self.transformer,
                "vae": self.vae,
            }

        def to(self, device):
            for m in self.components.values():
                m.to(device)
            return self

    pipe = EditPipe()
    profile = planner.Profile.inspect(worker, pipe, "example/edit")
    placement = planner.ImagePlacement(
        "hybrid(text_encoder=group_cpu)",
        "default",
        (("text_encoder", "group_cpu"), ("transformer", "full"), ("vae", "full")),
    )
    layout = planner.ImageLayout(pipe, profile, placement, device="cpu")
    events = []
    orig_activate = layout.activate
    orig_release = layout.release

    def tracked_activate(name):
        events.append(("activate", name, layout.active))
        return orig_activate(name)

    def tracked_release(*, all_groups=False):
        if layout.active is not None:
            events.append(("release", layout.active))
        return orig_release(all_groups=all_groups)

    monkeypatch.setattr(layout, "activate", tracked_activate)
    monkeypatch.setattr(layout, "release", tracked_release)

    # Simulate realistic GPU peak telemetry across stages: encode=16.5 GiB, vae_encode=8.4 GiB, denoise=7.6 GiB.
    mem = {"current": 0.0, "peak": 0.0}

    def set_mem(gib):
        mem["current"] = gib
        mem["peak"] = max(mem["peak"], gib)

    def reset_peak():
        mem["peak"] = mem["current"]

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: int(mem["peak"] * 1024**3))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_peak)

    trace = planner.StagePeaks()
    layout.bind_trace(trace)
    handles = []
    trace.hooks(pipe, profile, handles)
    # Emulate VRAM allocation per stage & eviction back to 0 GiB on release.
    pipe.text_encoder.register_forward_pre_hook(lambda *_: set_mem(16.5))
    pipe.vae.encoder.register_forward_pre_hook(lambda *_: set_mem(8.4))
    pipe.transformer.register_forward_pre_hook(lambda *_: set_mem(7.6))
    pipe.vae.decoder.register_forward_pre_hook(lambda *_: set_mem(5.8))

    orig_evict = trace.on_component_evicted

    def on_evict_reset():
        mem["current"] = 0.0
        orig_evict()

    monkeypatch.setattr(trace, "on_component_evicted", on_evict_reset)

    cache_obj = []
    x = torch.ones(1, 4)
    try:
        # Out-of-order edit path: text_encoder -> vae.encode -> transformer x3 -> vae.decode
        assert get_module_execution_device(pipe.vae) == torch.device("cpu")
        h = pipe.text_encoder(x)
        h = pipe.vae.encode(h)
        for _ in range(3):
            h = pipe.transformer(h, mutable_cache=cache_obj)
        h = pipe.vae.decode(h)
        trace.finish()
    finally:
        for hdl in handles:
            hdl.remove()
        layout.bind_trace(None)
        layout.close(discard=False)

    # Mutable skip_keys cache kept exact object identity across all 3 steps.
    assert cache_obj == ["step", "step", "step"]
    # text_encoder was released before vae.encode, vae released before transformer,
    # transformer stayed hot for 3 consecutive steps, and transformer released before vae.decode.
    assert ("release", "text_encoder") in events
    assert ("release", "vae") in events
    assert ("release", "transformer") in events
    assert events.count(("release", "transformer")) == 1
    # Zero cross-stage peak contamination: denoise did NOT inherit text_encoder's 16.5 GiB!
    assert trace.peaks["text_encoder"] == pytest.approx(16.5, abs=0.05)
    assert trace.peaks["transformer"] == pytest.approx(7.6, abs=0.05)


def test_in_place_reconfiguration_reuses_weights_across_modes_and_reloads_only_from_disk(tmp_path, monkeypatch, capsys):
    from accelerate import cpu_offload
    from accelerate.hooks import remove_hook_from_module

    class Blocks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    class ReusablePipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"

        def __init__(self):
            torch.manual_seed(7)
            self.text_encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
            self.transformer = Blocks()
            self.vae = torch.nn.Linear(4, 4)
            self.components = {
                "text_encoder": self.text_encoder,
                "transformer": self.transformer,
                "vae": self.vae,
            }

        def enable_model_cpu_offload(self, device=None):
            pass

        def enable_sequential_cpu_offload(self, device="cpu"):
            for mod in self.components.values():
                cpu_offload(mod, execution_device=torch.device(device))

        def remove_all_hooks(self):
            for mod in self.components.values():
                remove_hook_from_module(mod, recurse=True)

        def to(self, device):
            for m in self.components.values():
                m.to(device)
            return self

        def __call__(self, x):
            return self.vae(self.transformer(self.text_encoder(x)))

    loads = []
    real_pipe = ReusablePipe()
    with torch.inference_mode():
        x = torch.ones(1, 4)
        expected = real_pipe(x).clone()

    def load_pipe(*args):
        loads.append(1)
        return ReusablePipe()

    fake_components = {
        "text_encoder": planner.Component("text_encoder", 16.3, "encode", "leaf_level", 1.4, 4096, 36, True, True, 2.3, 2),
        "transformer": planner.Component("transformer", 5.0, "denoise", "block_level", 0.4, 4096, 2, False, True, 0.6, 2),
        "vae": planner.Component("vae", 0.6, "vae", "", 0.6, 0, 0, False, True, 0.6, 0),
    }
    monkeypatch.setattr(planner, "SPOOL", tmp_path / "spool")
    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(worker, "_read_image_pipeline", load_pipe)
    monkeypatch.setattr(planner, "describe_component", lambda name, mod: fake_components[name])
    orig_apply = planner._apply
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, placement: orig_apply(pipe, profile, placement, device="cpu"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    current_hw = {"hw": Resources(40.0, 60.0, 100.0)}
    monkeypatch.setattr(planner, "_resources", lambda *args: current_hw["hw"])

    def run_once(shape):
        with torch.inference_mode():
            return planner.run(
                worker,
                "example/reusable",
                {},
                None,
                shape,
                lambda pipe, w, h, variant, adapter: pipe(x),
            )

    s_small = planner.ImageShape(512, 512, (), 64, 10, False)
    s_ref = planner.ImageShape(1024, 1024, ((1024, 1024),), 200, 10, True)

    transitions = [
        (Resources(40.0, 60.0, 100.0), s_small, "resident"),
        (Resources(23.0, 60.0, 100.0), s_small, "component"),
        (Resources(15.0, 60.0, 100.0), s_small, "hybrid(text_encoder=group_cpu)"),
        (Resources(9.5, 60.0, 100.0), s_small, "group_cpu"),
        (Resources(23.0, 60.0, 100.0), s_small, "component"),
        (Resources(40.0, 60.0, 100.0), s_small, "resident"),
    ]
    for hw, shp, expected_mode in transitions:
        current_hw["hw"] = hw
        out = run_once(shp)
        torch.testing.assert_close(out, expected)
        assert worker._CACHE["plan"]["mode"] == expected_mode
        assert len(loads) == 1, f"Expected zero pipeline reloads on transition to {expected_mode}"

    # Verify sequential -> component in-place teardown restores meta weights back to CPU without reloading.
    profile = worker._CACHE["plan"]["profile"]
    worker._CACHE["plan"]["layout"].close(discard=False)
    seq_layout = planner.ImageLayout(worker._CACHE["pipe"], profile, "sequential", device="cpu")
    worker._CACHE["plan"].update(layout=seq_layout, mode="sequential", placement_key=seq_layout.placement_key)
    with torch.inference_mode():
        torch.testing.assert_close(worker._CACHE["pipe"](x), expected)
    current_hw["hw"] = Resources(23.0, 60.0, 100.0)
    out = run_once(s_small)
    torch.testing.assert_close(out, expected)
    assert worker._CACHE["plan"]["mode"] == "component"
    assert len(loads) == 1

    logs = capsys.readouterr().out
    assert "同模型切换显存放置：resident → component（复用已加载权重）" in logs
    assert "同模型切换显存放置：component → hybrid(text_encoder=group_cpu)（复用已加载权重）" in logs
    assert "同模型切换显存放置：sequential → component（复用已加载权重）" in logs
    assert "切换模型/工作流，释放旧显存…" not in logs

    # Switch to group_disk (tight RAM) -> reuses RAM weights in-place when ENTERING group_disk!
    current_hw["hw"] = Resources(15.0, 14.0, 100.0)
    out = run_once(s_small)
    torch.testing.assert_close(out, expected)
    assert worker._CACHE["plan"]["mode"] == "hybrid(text_encoder=group_disk)"
    assert len(loads) == 1

    # Leaving group_disk -> component MUST reload pipeline safely (weights were emptied to disk).
    current_hw["hw"] = Resources(23.0, 60.0, 100.0)
    out = run_once(s_ref)
    torch.testing.assert_close(out, expected)
    assert len(loads) == 2
    reload_logs = capsys.readouterr().out
    assert "原放置含磁盘卸载" in reload_logs
    assert "切换模型/工作流，释放旧显存…" not in reload_logs

    # Injected error in layout.close(discard=False) falls back cleanly to _clear_cache() reload.
    bad_layout = worker._CACHE["plan"]["layout"]
    monkeypatch.setattr(
        bad_layout,
        "close",
        lambda *, discard=False: (_ for _ in ()).throw(RuntimeError("boom")) if not discard else None,
    )
    current_hw["hw"] = Resources(40.0, 60.0, 100.0)
    out = run_once(s_small)
    torch.testing.assert_close(out, expected)
    assert len(loads) == 3
    err_logs = capsys.readouterr().out
    assert "原地切换显存放置回退重载" in err_logs


def test_encode_oom_surgically_falls_back_to_hybrid_keeping_transformer_full(monkeypatch):
    q5 = _q5_profile()
    cache = dict(key=None, pipe=None, plan=None, manager=None, loras=[])
    monkeypatch.setattr(worker, "_CACHE", cache)
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(21.8, 53.0, 100.0))
    monkeypatch.setattr(planner, "describe_component", lambda name, mod: q5.components[name])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    applied = []
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, placement: applied.append(placement.signature))

    class FakePipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self, device=None: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, *, use_kv_cache=True, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (64, 64))])

    loads = []
    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: (loads.append(1), FakePipe())[1])
    calls = []

    def generate(pipe, w, h, variant, adapter):
        calls.append(variant)
        pipe.text_encoder(torch.zeros(1))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("OOM in encode")
        pipe.transformer(torch.zeros(1))
        return Image.new("RGB", (w, h))

    shape = planner.ImageShape(1280, 768, ((1280, 768),), 200, 35, True, neg_text=65)
    planner.run(worker, "qwen-2.1-q5", {}, None, shape, generate)
    # First attempt tried component/kv-1, OOMed in encode; retry kept transformer=full AND kv-1!
    assert applied == ["component/kv-1", "hybrid(text_encoder=group_cpu)/kv-1"]
    assert calls == ["kv-1", "kv-1"]

    # Second run in the same bucket remembers encode limit and immediately reuses hybrid/kv-1 without reload.
    planner.run(worker, "qwen-2.1-q5", {}, None, shape, generate)
    assert len(loads) == 2
    assert applied == ["component/kv-1", "hybrid(text_encoder=group_cpu)/kv-1"]


def test_worker_token_estimate_uses_char_bound_and_separate_neg_text(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_CACHE", dict(key=None, pipe=None, plan=None, manager=None, loras=[]))
    monkeypatch.setattr(planner, "_resources", lambda *args: Resources(39.1, 83.5, 100))
    monkeypatch.setattr(planner, "describe_component", lambda name, mod: _q5_profile().components[name])
    monkeypatch.setattr(planner, "_apply", lambda pipe, profile, placement: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    gen = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device: gen("cpu"))
    monkeypatch.setattr(worker, "_save_thumb", lambda image: None)
    out_file = tmp_path / "generated.png"
    monkeypatch.setattr(worker, "IMAGE_PATH", out_file)

    seen_shapes = []
    orig_run = planner.run

    def capture_run(w, model, job, token, shape, generate):
        seen_shapes.append(shape)
        return orig_run(w, model, job, token, shape, generate)

    monkeypatch.setattr(planner, "run", capture_run)

    class SimplePipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self, device=None: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, *, prompt, width, height, num_inference_steps, generator, **_kw):
            return SimpleNamespace(images=[Image.new("RGB", (width, height))])

    monkeypatch.setattr(worker, "_read_image_pipeline", lambda *args: SimplePipe())
    cjk_prompt = "水墨江南烟雨朦胧" * 25  # 200 chars = 600 UTF-8 bytes
    worker.dispatch_job(
        dict(model="qwen-2.1-q5", width=768, height=768, seed=1, steps=2, cfg=5.0, prompt=cjk_prompt, negative=" "),
        None,
    )
    assert seen_shapes[0].text == 64 + len(cjk_prompt)  # 264, NOT 664!
    assert seen_shapes[0].neg_text == 65


def test_component_scoped_unsupported_policy_preserves_other_hybrid_options():
    q5 = _q5_profile()
    # Suppose transformer rejects group_cpu on some custom quantized backend;
    # hybrid(text_encoder=group_cpu) with transformer=full must still remain selectable!
    shape = planner.ImageShape(1280, 768, ((1280, 768),), 200, 35, True, neg_text=65)
    t4 = Resources(14.7, 53.0, 100.0)
    planned = planner.choose(shape, t4, q5, unsupported={("transformer", "group_cpu")})
    assert planned.placement.mode == "hybrid(text_encoder=group_cpu)"
    assert planned.placement.policy_map()["transformer"] == "full"


def test_shape_bucket_shares_image_history_across_minor_prompt_edits(monkeypatch):
    s1 = planner.ImageShape(1024, 1024, ((512, 512),), text=180, steps=28, guidance=True, neg_text=65)
    s2 = planner.ImageShape(1024, 1024, ((512, 512),), text=181, steps=28, guidance=True, neg_text=65)
    s3 = planner.ImageShape(1024, 1024, ((512, 512),), text=250, steps=31, guidance=True, neg_text=70)
    assert planner.shape_bucket(s1) == planner.shape_bucket(s2) == planner.shape_bucket(s3)
    # Distinct ref count or much larger prompt/resolution produces a distinct bucket.
    s_more_refs = planner.ImageShape(1024, 1024, ((512, 512), (512, 512)), text=180, steps=28, guidance=True, neg_text=65)
    s_huge_text = planner.ImageShape(1024, 1024, ((512, 512),), text=900, steps=28, guidance=True, neg_text=65)
    assert planner.shape_bucket(s_more_refs) != planner.shape_bucket(s1)
    assert planner.shape_bucket(s_huge_text) != planner.shape_bucket(s1)

    # End-to-end via planner.run: minor prompt edits hit the SAME image_history bucket.
    cache = dict(key=None, pipe=None, plan=None, manager=None, loras=[])

    class FakePipe:
        model_cpu_offload_seq = "text_encoder->transformer->vae"
        enable_model_cpu_offload = lambda self, device=None: None

        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = torch.nn.Module()
            self.vae.encoder, self.vae.decoder = torch.nn.Identity(), torch.nn.Identity()

        def __call__(self, **_kw):
            return None

    fake_worker = SimpleNamespace(
        _CACHE=cache,
        _normalize_loras=lambda raw: list(raw or ()),
        _clear_cache=lambda: cache.update(key=None, pipe=None, plan=None, manager=None, loras=[]),
        _read_image_pipeline=lambda *a: FakePipe(),
        _apply_loras=lambda *a: None,
        _iter_pipeline_modules=worker._iter_pipeline_modules,
    )
    monkeypatch.setattr(planner, "_resources", lambda *a: Resources(39.1, 83.5, 100.0))
    monkeypatch.setattr(planner, "describe_component", lambda name, _m: _q5_profile().components[name])
    monkeypatch.setattr(planner, "_apply", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    for text_len in (180, 181, 185, 240):
        shape = planner.ImageShape(1024, 1024, (), text=text_len, steps=28, guidance=True, neg_text=65)
        planner.run(fake_worker, "qwen-2.1-q5", {"model": "qwen-2.1-q5"}, None, shape, lambda *a: "ok")
    assert len(cache["image_history"]) == 1
