"""Tests for the decomposed Colab worker bundle, flat remote imports, LoRA rollback, ComfyUI IDs, and H3 prepare."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

_REAL_MKDTEMP = tempfile.mkdtemp

import pytest
import torch

from draw_studio.colab import (
    WORKER_SCRIPT,
    h3_execution,
    h3_runner,
    worker,
    worker_module_names_for,
    worker_modules_for,
)
from draw_studio.generation.worker_bundle import build_runner_code, worker_rev


def test_worker_bundle_manifest_and_compile():
    all_paths = [WORKER_SCRIPT, *worker_modules_for(None)]
    assert len(all_paths) == len(set(all_paths))
    for path in all_paths:
        assert path.is_file(), f"Missing worker bundle file: {path}"
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")

    # Every extracted worker_*.py and model_registry.py must be in the manifest.
    colab_dir = WORKER_SCRIPT.parent
    extracted = {p.stem for p in colab_dir.glob("worker_*.py")} | {"model_registry"}
    all_names = set(worker_module_names_for(None))
    assert extracted <= all_names

    # Mode/engine manifest invariants.
    comfy_names = set(worker_module_names_for("image", "comfyui"))
    assert {"model_registry", "worker_cache", "worker_loras", "worker_media", "worker_comfy"} <= comfy_names

    img_names = set(worker_module_names_for("image", "diffusers"))
    assert {"model_registry", "worker_cache", "worker_loras", "worker_media", "worker_comfy",
            "memory_planner", "h3_telemetry", "image_offload", "qwen_image"} <= img_names
    assert "h3_execution" not in img_names and "h3_runner" not in img_names

    vid_names = set(worker_module_names_for("video", "diffusers"))
    assert {"model_registry", "worker_cache", "worker_loras", "worker_media", "worker_comfy",
            "memory_planner", "h3_telemetry", "h3_execution", "h3_runner"} <= vid_names
    assert "image_offload" not in vid_names and "qwen_image" not in vid_names

    # Deprecated H3 v1 / shadow planner symbols must be completely absent.
    for retired in ("plan_memory_strategy", "_load_minimax_h3", "_apply_universal_offload", "_measure_module_gb"):
        assert not hasattr(worker, retired), f"Retired v1 symbol still present: {retired}"
    assert not hasattr(h3_runner, "shadow")


@pytest.mark.parametrize(
    ("mode", "engine", "probe_code"),
    [
        (
            "image",
            "comfyui",
            """
import colab_worker
assert colab_worker.__package__ == ""
job = {
    "prompt": "sunlit harbor",
    "width": 1024,
    "height": 1024,
    "steps": 8,
    "cfg": 1.0,
    "seed": 7,
    "comfy": {"template": "qwen-image-2.1", "clip_type": "qwen_image"},
}
files = {"diffusion": "d.safetensors", "text_encoder": "t.safetensors", "vae": "v.safetensors", "loras": []}
graph, labels = colab_worker._build_comfy_prompt(job, files, has_ref=False)
assert graph["20"]["class_type"] == "QwenImage21Cache"
assert colab_worker._normalize_loras([{"repo_id": "a/b", "scale": 0.8}])[0]["repo_id"] == "a/b"
colab_worker._clear_cache()
print("FLAT_COMFY_OK")
""",
        ),
        (
            "image",
            "diffusers",
            """
import colab_worker, image_offload, qwen_image, model_registry
assert colab_worker.__package__ == ""
assert image_offload.__package__ == ""
assert qwen_image.__package__ == ""
assert model_registry.__package__ == ""
assert colab_worker._worker_module("model_registry") is model_registry
assert colab_worker._worker_module("image_offload") is image_offload
spec = model_registry.resolve_model_spec("qwen-2.1-bf16", mode="image")
assert spec is not None and spec.repo == "Qwen/Qwen-Image-2.1"
colab_worker._clear_cache()
print("FLAT_DIFFUSERS_IMAGE_OK")
""",
        ),
        (
            "video",
            "diffusers",
            """
import colab_worker, h3_runner, h3_execution, h3_telemetry, memory_planner, model_registry
assert colab_worker.__package__ == ""
assert h3_runner.__package__ == ""
assert h3_execution.__package__ == ""
assert colab_worker._resolve_video_repo("minimax-h3") == "MiniMaxAI/MiniMax-H3"
shape = memory_planner.H3Shape(768, 512, 124, 20, workflow="t2va")
plan = memory_planner.choose_plan(shape, memory_planner.Resources(94.3, 164.0, 320.0))
assert plan["precision"] == "bf16"
colab_worker._clear_cache()
print("FLAT_DIFFUSERS_VIDEO_OK")
""",
        ),
    ],
    ids=["flat-comfyui", "flat-diffusers-image", "flat-diffusers-video"],
)
def test_flat_content_isolated_import_simulation(tmp_path, mode, engine, probe_code):
    """Simulate Colab's flat /content/ directory with zero host package on sys.path."""
    flat = tmp_path / "content"
    flat.mkdir()
    shutil.copy2(WORKER_SCRIPT, flat / "colab_worker.py")
    for mod_path in worker_modules_for(mode, engine):
        shutil.copy2(mod_path, flat / mod_path.name)

    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(flat)!r}); {probe_code}"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "FLAT_" in proc.stdout


def test_flat_content_mode_transitions_and_helper_reload(tmp_path):
    """Execute real build_runner_code() across image -> video -> comfyui mode/helper updates."""
    flat = tmp_path / "content"
    flat.mkdir()

    def stage_bundle(mode: str, engine: str, tag: str) -> tuple[str, tuple[str, ...]]:
        worker_src = WORKER_SCRIPT.read_text(encoding="utf-8") + (
            "\n\ndef run_job(job_path: str) -> None:\n"
            "    print('RUNNER_TAG=' + _worker_module('worker_media')._TEST_RELOAD_TAG + '|JOB=' + job_path)\n"
        )
        worker_file = flat / "colab_worker.py"
        worker_file.write_text(worker_src, encoding="utf-8")
        mod_paths = []
        for mod_path in worker_modules_for(mode, engine):
            dest = flat / mod_path.name
            src = mod_path.read_text(encoding="utf-8")
            if mod_path.name == "worker_media.py":
                src += f"\n_TEST_RELOAD_TAG = {tag!r}\n"
            dest.write_text(src, encoding="utf-8")
            mod_paths.append(dest)
        rev = worker_rev(worker_file, mod_paths)
        return rev, worker_module_names_for(mode, engine)

    rev_img, mods_img = stage_bundle("image", "diffusers", "img-v1")
    code_img = build_runner_code("hf_tok1", rev_img, mods_img)

    # Stage inside a single isolated Python interpreter so build_runner_code's reload path actually executes.
    script = f"""
import pathlib, sys
flat = pathlib.Path({str(flat)!r})
sys.path.insert(0, str(flat))
ns = {{}}
exec({code_img!r}, ns)
import colab_worker
assert colab_worker._LOADED_REV == {rev_img!r}
assert colab_worker._worker_module("image_offload").__package__ == ""
"""
    # Compute stage 2 artifacts in another temp dir so stage 1 runs first, then overwrite in-process.
    stage2_dir = tmp_path / "stage2"
    stage2_dir.mkdir()
    worker_src2 = WORKER_SCRIPT.read_text(encoding="utf-8") + (
        "\n\ndef run_job(job_path: str) -> None:\n"
        "    print('RUNNER_TAG=' + _worker_module('worker_media')._TEST_RELOAD_TAG + '|JOB=' + job_path)\n"
    )
    (stage2_dir / "colab_worker.py").write_text(worker_src2, encoding="utf-8")
    mod_paths2 = []
    for mod_path in worker_modules_for("video", "diffusers"):
        dest = stage2_dir / mod_path.name
        src = mod_path.read_text(encoding="utf-8")
        if mod_path.name == "worker_media.py":
            src += "\n_TEST_RELOAD_TAG = 'vid-v2'\n"
        dest.write_text(src, encoding="utf-8")
        mod_paths2.append(dest)
    rev_vid = worker_rev(stage2_dir / "colab_worker.py", mod_paths2)
    assert rev_vid != rev_img
    code_vid = build_runner_code("hf_tok2", rev_vid, worker_module_names_for("video", "diffusers"))

    script += f"""
import os, shutil
for p in pathlib.Path({str(stage2_dir)!r}).iterdir():
    # Colab can replace equally long modules inside a single timestamp tick.
    dest = flat / p.name
    mtime = dest.stat().st_mtime if dest.exists() else p.stat().st_mtime
    shutil.copyfile(p, dest)
    os.utime(dest, (mtime, mtime))
exec({code_vid!r}, {{}})
import colab_worker as cw2
assert cw2._LOADED_REV == {rev_vid!r}
assert cw2._worker_module("h3_runner").__package__ == ""
assert cw2._resolve_video_repo("minimax-h3") == "MiniMaxAI/MiniMax-H3"
print("TRANSITION_RELOAD_OK")
"""
    proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "RUNNER_TAG=img-v1|JOB=/content/job.json" in proc.stdout
    assert "RUNNER_TAG=vid-v2|JOB=/content/job.json" in proc.stdout
    assert "TRANSITION_RELOAD_OK" in proc.stdout


def test_apply_loras_download_failure_leaves_existing_loras_untouched(tmp_path, monkeypatch):
    import huggingface_hub

    existing = [{"repo_id": "owner/prev", "weight_name": "prev.safetensors", "scale": 1.0}]
    cache = dict(key="img", pipe=object(), manager=None, plan=None, loras=list(existing), comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache)
    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path / "loras")

    class Pipe:
        def __init__(self):
            self.unloaded = False
            self.loaded = []

        def unload_lora_weights(self):
            self.unloaded = True

        def load_lora_weights(self, *args, **kwargs):
            self.loaded.append((args, kwargs))

    def fake_download(repo_id, filename, **kwargs):
        if repo_id == "owner/bad":
            raise RuntimeError("404 not found")
        p = tmp_path / "loras" / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    pipe = Pipe()
    new_loras = [
        {"repo_id": "owner/good", "weight_name": "good.safetensors", "scale": 1.0},
        {"repo_id": "owner/bad", "weight_name": "bad.safetensors", "scale": 1.0},
    ]
    with pytest.raises(RuntimeError, match="404 not found"):
        worker._apply_loras(pipe, new_loras, None)

    assert pipe.unloaded is False
    assert pipe.loaded == []
    assert cache["loras"] == existing


def test_apply_loras_partial_failure_rolls_back_or_evicts_cache(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_download(repo_id, filename, **kwargs):
        p = tmp_path / "loras" / repo_id.replace("/", "__") / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path / "loras")

    # Case 1: Clean rollback via delete_adapters leaves pipe cached and unpolluted.
    class CleanRollbackPipe:
        def __init__(self):
            self.active = []
            self.deleted = []

        def load_lora_weights(self, _dir, weight_name, adapter_name=None):
            if weight_name == "second.safetensors":
                raise RuntimeError("shape mismatch")
            self.active.append(adapter_name)

        def delete_adapters(self, names):
            self.deleted.extend(names)
            for n in names:
                if n in self.active:
                    self.active.remove(n)

    pipe1 = CleanRollbackPipe()
    cache1 = dict(key="img", pipe=pipe1, manager=None, plan=None, loras=[], comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache1)
    cleared1 = []
    monkeypatch.setattr(worker, "_clear_cache", lambda: cleared1.append(True))

    loras = [
        {"repo_id": "owner/a", "weight_name": "first.safetensors", "scale": 1.0},
        {"repo_id": "owner/b", "weight_name": "second.safetensors", "scale": 0.8},
    ]
    with pytest.raises(RuntimeError, match="shape mismatch"):
        worker._apply_loras(pipe1, loras, None)
    assert pipe1.deleted == ["lora_0", "lora_1"]  # failed loads may already have mutated the target
    assert pipe1.active == []
    assert cache1["loras"] == []
    assert cleared1 == []

    # Case 2: Rollback failure MUST evict the entire pipeline via _clear_cache().
    class BrokenRollbackPipe:
        def load_lora_weights(self, _dir, weight_name, adapter_name=None):
            if weight_name == "second.safetensors":
                raise RuntimeError("broken adapter")

        def delete_adapters(self, _names):
            raise RuntimeError("cannot delete")

        def unload_lora_weights(self):
            raise RuntimeError("cannot unload")

    pipe2 = BrokenRollbackPipe()
    cache2 = dict(key="img", pipe=pipe2, manager=None, plan=None, loras=[], comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache2)
    cleared2 = []
    monkeypatch.setattr(worker, "_clear_cache", lambda: (cleared2.append(True), cache2.update(pipe=None, loras=[])))

    with pytest.raises(RuntimeError, match="broken adapter"):
        worker._apply_loras(pipe2, loras, None)
    assert cleared2 == [True]
    assert cache2["pipe"] is None


def test_apply_loras_multifile_h3_repo_resolves_and_converts_comfy_keys(tmp_path, monkeypatch):
    import huggingface_hub
    from safetensors.torch import save_file

    # Create a real ComfyUI-format MiniMax-H3 LoRA safetensors file.
    lora_file = tmp_path / "alt_variant.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.ones((2, 4), dtype=torch.float32),
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.arange(12, dtype=torch.float32).reshape(6, 2),
            "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": torch.ones((2, 4), dtype=torch.float32),
            "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": torch.tensor(
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=torch.float32
            ),
        },
        str(lora_file),
    )

    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path / "loras")
    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda repo_id, revision="main", token=None: [
            "README.md",
            "checkpoint_step100.safetensors",
            "h3_style.safetensors",
            "alt_variant.safetensors",
        ],
    )
    downloaded = []

    def fake_download(repo_id, filename, **kwargs):
        downloaded.append(filename)
        assert filename == "alt_variant.safetensors"
        return str(lora_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    class WrappedDenoiser:
        def __init__(self):
            self.received = []
            self.set_calls = []

        def named_modules(self):
            return [
                ("", self),
                ("transformer_blocks.0.attn.to_q", object()),
                ("transformer_blocks.0.attn.to_k", object()),
                ("transformer_blocks.0.attn.to_v", object()),
                ("transformer_blocks.0.ff.net.0.proj", object()),
            ]

        def load_lora_adapter(self, sd, prefix=None, adapter_name=None):
            self.received.append((sd, prefix, adapter_name))

        def set_adapters(self, names, adapter_weights=None):
            self.set_calls.append((names, adapter_weights))

    tr = WrappedDenoiser()
    pipe = SimpleNamespace(transformer=tr)
    cache = dict(key="h3", pipe=pipe, manager=None, plan=None, loras=[], comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache)

    # weight_name omitted on a multi-file H3 repo -> must still download & convert ComfyUI keys!
    loras = [{"repo_id": "owner/h3-multifile", "weight_name": "", "scale": 0.9}]
    from draw_studio.colab import h3_loras
    worker._apply_loras(tr, loras, None, safetensors_loader=h3_loras.load_safetensors)

    assert downloaded == ["alt_variant.safetensors"]
    assert len(tr.received) == 1
    conv_sd, prefix, adapter_name = tr.received[0]
    assert prefix == "transformer" and adapter_name == "lora_0"
    assert isinstance(conv_sd, dict)
    assert "transformer.transformer_blocks.0.attn.to_q.lora_B.weight" in conv_sd
    assert "transformer.transformer_blocks.0.attn.to_k.lora_B.weight" in conv_sd
    assert "transformer.transformer_blocks.0.attn.to_v.lora_B.weight" in conv_sd
    # SwiGLU [gate; value] -> [value; gate] swap preserved
    assert torch.equal(
        conv_sd["transformer.transformer_blocks.0.ff.net.0.proj.lora_B.weight"],
        torch.tensor([[3.0, 3.0], [4.0, 4.0], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float32),
    )
    assert tr.set_calls == [(["lora_0"], [0.9])]
    assert cache["loras"] == loras


@pytest.mark.parametrize("template", ["qwen-image-2.1", "flux", "sd-generic"])
def test_comfy_prompt_12_plus_loras_and_multi_refs_have_zero_node_collisions(template):
    loras = [{"filename": f"lora_{i}.safetensors", "scale": 0.5} for i in range(14)]
    refs = [f"ref_{i}.png" for i in range(4)]
    job = {
        "prompt": "editorial portrait",
        "negative": "blurry",
        "width": 1024,
        "height": 1536,
        "steps": 12,
        "cfg": 3.5,
        "seed": 99,
        "comfy": {"template": template, "clip_type": "qwen_image", "sampler": "euler", "scheduler": "simple"},
    }
    files = {"diffusion": "d.safetensors", "text_encoder": "t.safetensors", "vae": "v.safetensors", "loras": loras}
    graph, labels = worker._build_comfy_prompt(job, files, has_ref=True, ref_image_names=refs)

    # All 14 LoRA nodes must exist and NONE may overwrite static node "20".."28".
    lora_nodes = [nid for nid, node in graph.items() if node["class_type"] == "LoraLoaderModelOnly"]
    assert len(lora_nodes) == 14
    assert len(set(lora_nodes)) == 14
    assert not (set(lora_nodes) & {"1", "2", "3", "20", "21", "22", "23", "24", "25", "26", "27", "28"})

    # Verify the LoRA chain starts from ["1", 0] and ends at the template's model consumer.
    expected_prev = ["1", 0]
    for nid in lora_nodes:
        assert graph[nid]["inputs"]["model"] == expected_prev
        expected_prev = [nid, 0]
    if template == "qwen-image-2.1":
        assert graph["20"]["class_type"] == "QwenImage21Cache"
        assert graph["20"]["inputs"]["model"] == expected_prev
        # All 4 reference images must have distinct LoadImage & JoinImageWithAlpha nodes
        load_nodes = [nid for nid, node in graph.items() if node["class_type"] == "LoadImage"]
        join_nodes = [nid for nid, node in graph.items() if node["class_type"] == "JoinImageWithAlpha"]
        assert len(load_nodes) == 4 and len(join_nodes) == 4
        assert not (set(load_nodes) & set(lora_nodes))
        assert not (set(join_nodes) & set(lora_nodes))
        for idx in range(4):
            assert f"images.image_{idx + 1}" in graph["25"]["inputs"]
    else:
        assert graph["20"]["class_type"] == "CLIPTextEncode"
        assert graph["26"]["inputs"]["model"] == expected_prev
    assert set(labels.keys()) == set(graph.keys())


def _build_h3_prepare_fixture(monkeypatch, tmp_path, *, hw_gpu=66.0, hw_ram=164.0, precision="bf16"):
    """Helper constructing a deterministic CPU-only Attempt.prepare() test harness."""
    events = []

    class FakeTrace:
        host_floor = 0.0
        shape_check = None

        def stage(self, _name):
            from contextlib import nullcontext
            return nullcontext()

        def cost(self, _name):
            from contextlib import nullcontext
            return nullcontext()

        def emit(self, event, **fields):
            events.append((event, fields))

    spools_created = []

    def tracking_mkdtemp(prefix="h3-groups-", **kwargs):
        d = _REAL_MKDTEMP(prefix=prefix, dir=str(tmp_path))
        spools_created.append(Path(d))
        return d

    monkeypatch.setattr(h3_runner.tempfile, "mkdtemp", tracking_mkdtemp)
    monkeypatch.setattr(h3_runner.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(h3_runner, "_OFFLOAD_CACHE_DIR", tmp_path / "offload_cache")
    monkeypatch.setattr(h3_runner, "reclaim_host", lambda _torch: None)
    monkeypatch.setattr(h3_runner, "versions", lambda _torch, repo="": {
        "torch": "2.6", "cuda": "12.4", "gpu": "TestGPU", "cc": [9, 0],
        "repo": repo, "checkpoint_revision": "rev1", "diffusers_revision": "diff1",
    })
    monkeypatch.setattr(h3_runner, "checkpoint_files", lambda wf, repo="": ("missing", None))
    monkeypatch.setattr(h3_runner, "measure_h2d", lambda _torch: {"h2d": 16.0, "pageable_h2d": 9.0, "host_copy": 12.0})
    monkeypatch.setattr(h3_runner, "measure_compute", lambda _torch: (300.0, 250.0))
    monkeypatch.setattr(h3_runner, "prepare_precision", lambda _req, _tr: "pytorch_int8")
    monkeypatch.setattr(h3_runner, "_anonymous", lambda: 10.0)
    monkeypatch.setattr(h3_execution, "verify_block_swap", lambda _torch: False)
    monkeypatch.setattr(
        h3_runner.h3_telemetry,
        "sample",
        lambda _torch: {
            "gpu_total": hw_gpu, "gpu_free": hw_gpu, "allocated": 0.0, "reserved": 0.0,
            "host_total": hw_ram, "host_free": hw_ram,
        },
    )
    job = {
        "workflow": "t2va",
        "width": 768,
        "height": 512,
        "num_frames": 124,
        "steps": 20,
        "prompt": "quiet harbor",
        "offload_mode": "component",
        "h3_precision": precision,
    }
    return FakeTrace(), job, events, spools_created


def test_h3_prepare_cleans_spool_and_cache_on_mid_prepare_error(tmp_path, monkeypatch):
    trace, job, events, spools = _build_h3_prepare_fixture(monkeypatch, tmp_path, hw_gpu=80.0, precision="bf16")
    cache = dict(key=None, pipe=None, manager=None, plan=None, loras=[])

    class FakePipe:
        def __init__(self):
            self.text_encoder = SimpleNamespace(name="te")
            self.transformer = SimpleNamespace(name="tr", transformer_blocks=[SimpleNamespace(name="b0")])
            self.vae = SimpleNamespace(name="vae")
            self.audio_vae = SimpleNamespace(name="avae")
            self.components = {"text_encoder": self.text_encoder, "transformer": self.transformer,
                               "vae": self.vae, "audio_vae": self.audio_vae}

    fake_worker = SimpleNamespace(
        _CACHE=cache,
        _LOADED_REV="revtest",
        _clear_cache=lambda: cache.update(key=None, pipe=None, manager=None, plan=None, loras=[]),
        _read_h3_components=lambda *a, **kw: (FakePipe(), SimpleNamespace(_components={})),
        _apply_loras=lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        h3_execution,
        "parameter_bytes",
        lambda mod: int(50 * 1024**3) if getattr(mod, "name", "") in ("te", "tr") else int(1 * 1024**3),
    )

    def boom_layout(*args, **kwargs):
        raise RuntimeError("layout install failed")

    monkeypatch.setattr(h3_execution, "Layout", boom_layout)
    attempt = h3_runner.Attempt(fake_worker, job, trace, 0, set(), {}, {})
    with pytest.raises(RuntimeError, match="layout install failed"):
        attempt.prepare([], None, tmp_path / "missing_last.bin", None, [])

    assert len(spools) == 1
    assert not spools[0].exists(), "Spool directory leaked on mid-prepare error!"
    assert cache["pipe"] is None
    assert "h3_layout" not in cache
    assert cache["loras"] == []


def test_h3_prepare_second_select_value_error_and_auto_int8_bounded_reload(tmp_path, monkeypatch):
    GIB = 1024 ** 3

    # Case 1: Explicit bf16 -> first select fits on 75 GiB GPU with prior (~62.1 GiB),
    # measured weights are 72 GiB (infeasible on 75 GiB GPU) -> emits infeasible & cleans spool!
    trace1, job1, events1, spools1 = _build_h3_prepare_fixture(monkeypatch, tmp_path, hw_gpu=75.0, precision="bf16")
    cache1 = dict(key=None, pipe=None, manager=None, plan=None, loras=[])

    class MeasuredPipe:
        def __init__(self, prec):
            self.precision_tag = prec
            self.text_encoder = SimpleNamespace(tag=(prec, "te"), model=SimpleNamespace())
            self.transformer = SimpleNamespace(tag=(prec, "tr"), transformer_blocks=[SimpleNamespace(tag=(prec, "blk"))])
            self.vae = SimpleNamespace(tag=(prec, "vae"))
            self.audio_vae = SimpleNamespace(tag=(prec, "avae"))
            self.components = {"text_encoder": self.text_encoder, "transformer": self.transformer,
                               "vae": self.vae, "audio_vae": self.audio_vae}

    def measure_bytes(mod):
        prec, role = mod.tag
        if prec == "bf16":
            return int({"te": 72.0, "tr": 72.0, "vae": 3.0, "avae": 2.0, "blk": 1.4}[role] * GIB)
        return int({"te": 35.0, "tr": 44.0, "vae": 3.0, "avae": 2.0, "blk": 0.9}[role] * GIB)

    monkeypatch.setattr(h3_execution, "parameter_bytes", measure_bytes)
    fake_worker1 = SimpleNamespace(
        _CACHE=cache1,
        _LOADED_REV="revtest",
        _clear_cache=lambda: cache1.update(key=None, pipe=None, manager=None, plan=None, loras=[]),
        _read_h3_components=lambda wf, tok, prec, *a, **kw: (MeasuredPipe(prec), SimpleNamespace(_components={})),
        _apply_loras=lambda *a, **kw: None,
    )
    attempt1 = h3_runner.Attempt(fake_worker1, job1, trace1, 0, set(), {}, {})
    with pytest.raises(ValueError, match="H3 无可行计划"):
        attempt1.prepare([], None, tmp_path / "missing.bin", None, [])
    assert any(ev == "infeasible" for ev, _ in events1)
    assert spools1 and all(not s.exists() for s in spools1)
    assert cache1["pipe"] is None

    # Case 2: auto_int8 -> first select picks bf16; measured BF16 weights (72 GiB) fail second select;
    # replan with auto_int8 switches to int8_both, discards BF16 pipe & spool, reloads ONCE with int8,
    # and NEVER installs INT8 layout onto BF16 weights!
    trace2, job2, events2, spools2 = _build_h3_prepare_fixture(monkeypatch, tmp_path, hw_gpu=75.0, precision="auto_int8")
    cache2 = dict(key=None, pipe=None, manager=None, plan=None, loras=[])
    loads = []
    layout_installs = []
    first_pipe_ref = None
    first_alive_before_second_load = []

    def fake_read(wf, tok, prec, *a, **kw):
        nonlocal first_pipe_ref
        if len(loads) == 1 and first_pipe_ref is not None:
            first_alive_before_second_load.append(first_pipe_ref() is not None)
        loads.append(prec)
        pipe_obj = MeasuredPipe(prec)
        if len(loads) == 1:
            first_pipe_ref = weakref.ref(pipe_obj)
        return pipe_obj, SimpleNamespace(_components={})

    class FakeLayout:
        def __init__(self, pipe, den, plan, spool, early):
            # Assert INT8 placement is NEVER applied to BF16 weights!
            assert pipe.precision_tag == plan["precision"], (pipe.precision_tag, plan["precision"])
            layout_installs.append((pipe.precision_tag, plan["precision"], Path(spool)))
            self.swap = None
            self.spool = Path(spool)

        def close(self, discard=False):
            shutil.rmtree(self.spool, ignore_errors=True)

    monkeypatch.setattr(h3_execution, "Layout", FakeLayout)
    fake_worker2 = SimpleNamespace(
        _CACHE=cache2,
        _LOADED_REV="revtest",
        _clear_cache=lambda: cache2.update(key=None, pipe=None, manager=None, plan=None, loras=[]),
        _read_h3_components=fake_read,
        _apply_loras=lambda *a, **kw: None,
    )
    attempt2 = h3_runner.Attempt(fake_worker2, job2, trace2, 0, set(), {}, {})
    pipe_out, plan_out = attempt2.prepare([], None, tmp_path / "missing.bin", None, [])

    assert len(loads) == 2 and loads[0] == "bf16" and loads[1] != "bf16"
    assert first_alive_before_second_load == [False], "BF16 pipeline remained strongly referenced before INT8 reload!"
    assert pipe_out.precision_tag == plan_out["precision"] == loads[1]
    assert len(layout_installs) == 1 and layout_installs[0][0] == layout_installs[0][1] == loads[1]
    assert any(ev == "replan" and fields.get("reason") == "measured_weights_precision_change" for ev, fields in events2)
    # First provisional BF16 spool must be deleted; second committed spool belongs to active Layout.
    assert len(spools2) == 2
    assert not spools2[0].exists()
    assert cache2["pipe"] is pipe_out and cache2["plan"] is plan_out and cache2["h3_layout"] is not None
    # Clean up committed spool
    cache2["h3_layout"].close(discard=True)


def test_worker_media_rejects_mismatched_and_missing_ref_sha256(tmp_path, monkeypatch):
    content_dir = tmp_path / "content"
    content_dir.mkdir()
    ref_cache = content_dir / "ref_cache"
    monkeypatch.setattr(worker, "REF_CACHE_DIR", ref_cache)
    orig_path = worker.Path
    monkeypatch.setattr(
        worker,
        "Path",
        lambda p: content_dir / p[len("/content/"):] if str(p).startswith("/content/") else orig_path(p),
    )

    good_bytes = b"expected-reference-image"
    stale_bytes = b"stale-previous-job-image"
    good_h = hashlib.sha256(good_bytes).hexdigest()

    # Fallback reference_0.bin has stale bytes -> must reject with REF_HASH_MISMATCH.
    (content_dir / "reference_0.bin").write_bytes(stale_bytes)
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        worker._load_ref_paths({"has_image": True, "ref_count": 1, "ref_hashes": [good_h]})

    # Missing reference file when digest expected -> must also reject with REF_HASH_MISMATCH.
    (content_dir / "reference_0.bin").unlink()
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        worker._load_ref_paths({"has_image": True, "ref_count": 1, "ref_hashes": [good_h]})

    # Fallback last_frame.bin has stale bytes -> must reject with REF_HASH_MISMATCH.
    (content_dir / "last_frame.bin").write_bytes(stale_bytes)
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        worker._load_last_ref_path({"has_last_image": True, "last_ref_hash": good_h})

    # Missing last_frame.bin when digest expected -> must reject with REF_HASH_MISMATCH.
    (content_dir / "last_frame.bin").unlink()
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        worker._load_last_ref_path({"has_last_image": True, "last_ref_hash": good_h})

    # Corrupted cached file under ref_cache/<hash>.bin is detected, removed, and rejected.
    ref_cache.mkdir(parents=True, exist_ok=True)
    corrupt_cached = ref_cache / f"{good_h}.bin"
    corrupt_cached.write_bytes(stale_bytes)
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        worker._load_ref_paths({"has_image": True, "ref_count": 1, "ref_hashes": [good_h]})
    assert not corrupt_cached.exists()


def test_apply_loras_requires_set_adapters_for_non_unit_scale_and_multi_adapter(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_download(repo_id, filename, **kwargs):
        p = tmp_path / "loras" / repo_id.replace("/", "_") / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"weights")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path / "loras")

    # Pipeline with load_lora_weights + unload_lora_weights but NO set_adapters.
    class NoScalePipe:
        def __init__(self):
            self.loaded = []
            self.unloaded = 0

        def load_lora_weights(self, *args, **kwargs):
            self.loaded.append((args, kwargs))

        def unload_lora_weights(self):
            self.unloaded += 1

    cache = dict(key="img", pipe=NoScalePipe(), manager=None, plan=None, loras=[], comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache)

    # Non-unit scale (0.25) without set_adapters must fail, roll back, and NOT pollute cache["loras"].
    with pytest.raises(RuntimeError, match="set_adapters|权重"):
        worker._apply_loras(cache["pipe"], [{"repo_id": "owner/a", "weight_name": "a.safetensors", "scale": 0.25}], None)
    assert cache["loras"] == []
    assert cache["pipe"].unloaded == 1

    # Multiple adapters (even at scale=1.0) without set_adapters must also fail and roll back.
    with pytest.raises(RuntimeError, match="set_adapters|权重"):
        worker._apply_loras(
            cache["pipe"],
            [
                {"repo_id": "owner/a", "weight_name": "a.safetensors", "scale": 1.0},
                {"repo_id": "owner/b", "weight_name": "b.safetensors", "scale": 1.0},
            ],
            None,
        )
    assert cache["loras"] == []
    assert cache["pipe"].unloaded == 2

    # Pipeline with neither set_adapters nor unload/delete must clear the cached pipeline on failure.
    class UnrollbackablePipe:
        def load_lora_weights(self, *args, **kwargs):
            return None

    cleared = []
    cache2 = dict(key="img", pipe=UnrollbackablePipe(), manager=None, plan=None, loras=[], comfy_sig=None)
    monkeypatch.setattr(worker, "_CACHE", cache2)
    monkeypatch.setattr(worker, "_clear_cache", lambda: (cleared.append(True), cache2.update(pipe=None, loras=[])))
    with pytest.raises(RuntimeError, match="set_adapters|权重"):
        worker._apply_loras(cache2["pipe"], [{"repo_id": "owner/a", "weight_name": "a.safetensors", "scale": 0.5}], None)
    assert cleared == [True]
    assert cache2["pipe"] is None and cache2["loras"] == []


def test_worker_media_cache_ref_blob_never_reuses_corrupt_file_when_unlink_fails(tmp_path, monkeypatch):
    import os

    content_dir = tmp_path / "content"
    content_dir.mkdir()
    ref_cache = content_dir / "ref_cache"
    ref_cache.mkdir()
    monkeypatch.setattr(worker, "REF_CACHE_DIR", ref_cache)
    orig_path = worker.Path
    monkeypatch.setattr(
        worker,
        "Path",
        lambda p: content_dir / p[len("/content/"):] if str(p).startswith("/content/") else orig_path(p),
    )

    good_bytes = b"verified-good-reference-bytes"
    corrupt_bytes = b"corrupt-nonempty-cached-bytes"
    good_h = hashlib.sha256(good_bytes).hexdigest()

    cached = ref_cache / f"{good_h}.bin"
    cached.write_bytes(corrupt_bytes)
    uploaded_ref = content_dir / "reference_0.bin"
    uploaded_ref.write_bytes(good_bytes)
    uploaded_last = content_dir / "last_frame.bin"
    uploaded_last.write_bytes(good_bytes)

    # Case 1: unlink fails with PermissionError, os.replace succeeds -> corrupt cache entry MUST be replaced.
    orig_unlink = Path.unlink

    def fail_unlink_on_cached(self, missing_ok=False):
        if self == cached:
            raise PermissionError("cannot unlink corrupt cache")
        return orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_unlink_on_cached)
    resolved_refs = worker._load_ref_paths({"has_image": True, "ref_count": 1, "ref_hashes": [good_h]})
    assert len(resolved_refs) == 1
    assert resolved_refs[0].read_bytes() == good_bytes
    assert cached.read_bytes() == good_bytes

    # Case 2: Both unlink AND os.replace fail -> MUST return verified uploaded path directly (never corrupt cache!).
    cached.write_bytes(corrupt_bytes)
    orig_replace = os.replace

    def fail_replace_on_cached(src_p, dst_p):
        if Path(dst_p) == cached:
            raise PermissionError("cannot replace corrupt cache")
        return orig_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", fail_replace_on_cached)
    resolved_refs2 = worker._load_ref_paths({"has_image": True, "ref_count": 1, "ref_hashes": [good_h]})
    assert resolved_refs2 == [uploaded_ref]
    assert resolved_refs2[0].read_bytes() == good_bytes
    resolved_last = worker._load_last_ref_path({"has_last_image": True, "last_ref_hash": good_h})
    assert resolved_last == uploaded_last
    assert resolved_last.read_bytes() == good_bytes
    assert not list(ref_cache.glob("*.tmp"))


def test_failed_loader_is_not_retried_with_a_different_signature_or_left_active(tmp_path, monkeypatch):
    import huggingface_hub

    calls, active = [], []
    class Loader:
        def load_lora_weights(self, path, *, weight_name, adapter_name=None):
            calls.append(adapter_name)
            active.append(adapter_name)
            raise TypeError("adapter state update failed")

        def delete_adapters(self, names):
            for name in names:
                active.remove(name)

    cache = dict(pipe=Loader(), loras=[])
    monkeypatch.setattr(worker, "_CACHE", cache)
    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(tmp_path / kw["filename"]))
    with pytest.raises(RuntimeError, match="adapter state update failed"):
        worker._apply_loras(cache["pipe"], [{"repo_id": "demo/a", "weight_name": "a.safetensors", "scale": 1.0}], None)
    assert calls == ["lora_0"]
    assert active == []
    assert cache["loras"] == []


def test_no_implicit_remote_fallback_after_preflight_could_not_select_a_weight(monkeypatch):
    from draw_studio.colab import worker_loras
    import huggingface_hub

    versions = []
    def files(repo, *, revision, token):
        versions.append(revision)
        return ["scheduler.safetensors", "optimizer.safetensors"]

    monkeypatch.setattr(huggingface_hub, "list_repo_files", files)
    item = {"repo_id": "demo/state", "weight_name": "", "revision": "f" * 40}
    with pytest.raises(RuntimeError, match="指定文件"):
        worker_loras.resolve_lora_weight(item, None)
    assert worker_loras.resolve_lora_weight({**item, "weight_name": "picked.safetensors"}, None) == "picked.safetensors"
    assert versions == [item["revision"]]


def test_weight_downloads_use_repo_and_revision_aware_hub_snapshots(tmp_path, monkeypatch):
    """The Hub chooses snapshot paths. Two repos can use the same file and repo basename."""
    import huggingface_hub
    from draw_studio.colab import model_registry, worker_loras

    downloads = []

    def cached(repo_id, filename="", *, cache_dir=None, revision="main", **kwargs):
        assert cache_dir and "local_dir" not in kwargs
        result = Path(cache_dir) / repo_id / revision / filename
        downloads.append(result)
        return str(result)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cached)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached)
    monkeypatch.setattr(worker, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(worker, "LORAS_DIR", tmp_path)
    spec = model_registry.resolve_model_spec("qwen-2.1-q5", mode="image")
    api = SimpleNamespace(
        GGUFQuantizationConfig=lambda **_: SimpleNamespace(),
        **{spec.pipeline_class: SimpleNamespace(from_pretrained=lambda path, **kwargs: (path, kwargs)),
           spec.transformer_class: SimpleNamespace(from_single_file=lambda path, **kwargs: (path, kwargs))},
    )
    monkeypatch.setitem(sys.modules, "diffusers", api)
    for owner in ("first", "second"):
        job = {"custom_transformer_repo": f"{owner}/shared", "custom_transformer_file": "weights.gguf"}
        path, args = worker._read_image_pipeline(spec.id, job, None)
        assert path == str(downloads[-1])
        assert args["transformer"][1]["config"] == path
        assert args["transformer"][0] == str(downloads[-2])
    assert downloads[0] != downloads[2]
    items = [dict(repo_id=repo, weight_name="style.safetensors", revision=rev, scale=1.0)
             for repo, rev in [("a/b__c", "main"), ("a__b/c", "main"), ("a/b__c", "v2")]]
    local = worker_loras._resolve_and_download_all(worker, items, None)
    assert len({item["local_file"] for item in local}) == len(items)


def test_image_callback_type_error_never_invokes_inference_again(monkeypatch):
    from draw_studio.colab import image_offload

    calls = []

    def pipe(*, callback_on_step_end=None, **kwargs):
        calls.append(callback_on_step_end)
        raise TypeError("callback_on_step_end failed inside an extension")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device: generator("cpu"))
    adapter = SimpleNamespace(inputs=lambda *args: {})
    monkeypatch.setattr(image_offload, "run", lambda *args: args[-1](pipe, 128, 128, "default", adapter))
    with pytest.raises(TypeError, match="inside an extension"):
        worker.dispatch_job(dict(prompt="test", model="qwen-2.1-bf16"), "")
    assert len(calls) == 1 and callable(calls[0])
