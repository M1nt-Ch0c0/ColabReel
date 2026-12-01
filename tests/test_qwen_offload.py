import weakref
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from draw_studio.colab import qwen_image as qwen, worker
from draw_studio.colab.memory_planner import Resources


SIZES = {"text_encoder": 16.3, "transformer": 13.3, "vae": .6}
REFS = ((1344, 768),) * 2


def test_qwen_task_budgets_ref_cache_and_decoder():
    small = qwen.ImageShape(768, 768, (), 250, 28, True)
    edit = qwen.ImageShape(1152, 768, REFS, 250, 28, True)
    hw = Resources(39.1, 83.5, 100)
    assert qwen.choose(small, hw, SIZES).placement.mode == "resident"
    planned = qwen.choose(edit, hw, SIZES)
    assert planned.placement.mode == "component"
    assert planned.gpu + max(2.5, hw.gpu * .08) <= hw.gpu
    assert edit.stages(True)["decode"] > edit.stages(False)["decode"]
    assert qwen.choose(edit, Resources(80, 150, 100), SIZES).placement.mode == "resident"
    disk = qwen.choose(edit, Resources(18, 25, 100), SIZES)
    assert disk.placement.mode == "group_disk" and disk.disk == SIZES["text_encoder"]
    with pytest.raises(qwen.NoImagePlan):
        qwen.choose(edit, Resources(18, 25, 1), SIZES)
    with pytest.raises(qwen.NoImagePlan):
        qwen.choose(edit, Resources(3, 150, 100), SIZES)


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
    monkeypatch.setattr(qwen, "SPOOL", tmp_path / "encoder")
    with torch.inference_mode():
        x = torch.ones(1, 4)
        expected = pipe.transformer(pipe.text_encoder(x))
        qwen._apply(pipe, "group_disk", device="cpu")
        assert list(qwen.SPOOL.glob("*.safetensors"))
        for _ in range(2):
            torch.testing.assert_close(pipe.transformer(pipe.text_encoder(x)), expected)


def test_resources_credit_only_owned_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_gpu_vram_gb", lambda: (40., 6.))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 34 * 1024**3)
    monkeypatch.setattr(qwen, "host_snapshot", lambda: {"host_free": 20.})
    monkeypatch.setattr(qwen, "_anonymous_gib", lambda: 12.)
    monkeypatch.setattr(qwen, "SPOOL", tmp_path)
    state = dict(sizes=SIZES, mode="component", anon_before=10.)
    hw = qwen._resources(worker, state)
    assert hw.gpu == 6. and hw.ram == 22.
    hw = qwen._resources(worker, dict(state, mode="resident"))
    assert hw.gpu == pytest.approx(6. + sum(SIZES.values())) and hw.ram == 20.


@pytest.mark.parametrize("model", ["qwen-2.1-bf16", "qwen-2.1-q5", "Qwen/Qwen-Image-2.1"])
def test_qwen_worker_releases_failed_frames_and_preserves_the_job(model, tmp_path, monkeypatch):
    cache = dict(key=None, pipe=None, plan=None, manager=None, loras=[])
    monkeypatch.setattr(worker, "_CACHE", cache)
    monkeypatch.setattr(qwen, "_resources", lambda *args: Resources(39.1, 83.5, 100))
    monkeypatch.setattr(worker, "_measure_pipeline_components", lambda pipe: SIZES)
    layouts, calls, released = [], [], []
    monkeypatch.setattr(qwen, "_apply", lambda pipe, mode: layouts.append(mode))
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
        def __init__(self):
            self.text_encoder = torch.nn.Identity()
            self.transformer = torch.nn.Identity()
            self.vae = SimpleNamespace(encoder=torch.nn.Identity(), decoder=torch.nn.Identity())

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
        cache.update(pipe=torch.nn.Identity(), plan={"adapter": "qwen-2.1"})
        raise torch.OutOfMemoryError("OOM during CPU pipeline setup")

    monkeypatch.setattr(qwen, "_attempt", fail)
    with pytest.raises(torch.OutOfMemoryError, match="OOM during CPU pipeline setup"):
        qwen.run(worker, "qwen-2.1-bf16", {}, None, None, None)
    assert cache["pipe"] is None and cache["plan"] is None and marker[0]() is None
