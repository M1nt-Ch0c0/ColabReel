#!/usr/bin/env python3
"""Unit tests for ComfyUI mode: link parsing, job normalization, preset persistence, and workflow graph building."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from draw_studio.colab import worker
from draw_studio.gallery import Store
from draw_studio.generation.catalog import STUDIO_BUILTIN_PRESETS
from draw_studio.generation.parameters import normalize_job, parse_model_link, validate_image_model
from draw_studio.generation.studio import Studio
from draw_studio.logs import LogBuffer


class DummyColab:
    def has_credentials(self):
        return False

    def status_report(self, force=False, blocking=False):
        return {"authed": False, "eligible_gpus": [], "gpu_health": {}}


def test_parse_model_link():
    u1 = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors"
    s1 = parse_model_link(u1, "扩散模型")
    assert s1["source"] == "hf"
    assert s1["repo_id"] == "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
    assert s1["filename"] == "qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors"
    assert s1["format"] == "BF16"
    assert s1["basename"] == "diffusion_pytorch_model.safetensors"

    u2 = "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/resolve/main/qwen-image-2.1-step90000-NVFP4-comfy.safetensors?download=true"
    s2 = parse_model_link(u2)
    assert s2["format"] == "NVFP4"
    assert s2["filename"] == "qwen-image-2.1-step90000-NVFP4-comfy.safetensors"

    u3 = "Comfy-Org/Qwen-Image-2.1 :: text_encoders/qwen3vl_8b_bf16.safetensors"
    s3 = parse_model_link(u3)
    assert s3["repo_id"] == "Comfy-Org/Qwen-Image-2.1"
    assert s3["filename"] == "text_encoders/qwen3vl_8b_bf16.safetensors"

    u4 = "Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors"
    s4 = parse_model_link(u4)
    assert s4["repo_id"] == "Comfy-Org/Qwen-Image-2.1"
    assert s4["filename"] == "vae/qwen_image_2.1_vae_bf16.safetensors"

    u5 = "https://example.com/weights/custom-q5.gguf"
    s5 = parse_model_link(u5)
    assert s5["source"] == "url"
    assert s5["ext"] == ".gguf"

    # Reject bad inputs
    for bad in [
        "",
        "file:///etc/passwd.safetensors",
        "owner/repo :: ../secret.safetensors",
        "https://huggingface.co/owner/repo/blob/main/README.md",
        "https://huggingface.co/owner/repo",
    ]:
        try:
            parse_model_link(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_validate_image_model_and_studio_presets():
    assert validate_image_model("") == "qwen-2.1-bf16"
    assert validate_image_model("qwen-2.1-bf16") == "qwen-2.1-bf16"
    assert validate_image_model("qwen-2.1-q5") == "qwen-2.1-q5"
    assert validate_image_model("flux2-dev") == "flux2-dev"
    assert validate_image_model("black-forest-labs/FLUX.1-dev") == "black-forest-labs/FLUX.1-dev"
    assert validate_image_model("https://huggingface.co/black-forest-labs/FLUX.1-dev") == "black-forest-labs/FLUX.1-dev"
    assert validate_image_model("https://hf.co/Qwen/Qwen-Image-2.1/tree/main") == "Qwen/Qwen-Image-2.1"

    for bad, fragment in [
        ("https://huggingface.co/owner/repo/blob/main/model.safetensors", "ComfyUI"),
        ("https://huggingface.co/owner/repo/resolve/main/model.gguf", "ComfyUI"),
        ("https://example.com/owner/repo", "huggingface.co"),
        ("not-a-valid-model", "owner/repo"),
    ]:
        try:
            validate_image_model(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError as exc:
            assert fragment in str(exc), f"Expected {fragment!r} in {exc!r}"

    preset_models = {p.get("model") for p in STUDIO_BUILTIN_PRESETS if p.get("mode") == "image"}
    assert {"qwen-2.1-bf16", "qwen-2.1-q5", "flux2-dev"}.issubset(preset_models)


def test_normalize_job_comfy_and_loras():
    j = normalize_job({
        "mode": "image",
        "engine": "comfyui",
        "gpu": "G4",
        "prompt": "a portrait in warm sunlight",
        "width": 1024,
        "height": 1536,
        "steps": 8,
        "cfg": 1.0,
        "comfy": {
            "template": "qwen-image-2.1",
            "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-NVFP4-comfy.safetensors",
            "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
            "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
        },
        "loras": [
            {
                "repo_id": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/blob/main/chatrlabs-omni-turbo-8step-fp32.safetensors",
                "scale": 1.0,
            }
        ],
    })
    assert j["engine"] == "comfyui"
    assert j["comfy"]["diffusion"]["format"] == "NVFP4"
    assert j["loras"][0]["repo_id"] == "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
    assert j["loras"][0]["weight_name"] == "chatrlabs-omni-turbo-8step-fp32.safetensors"

    # Backward-compatible diffusers job still works identically
    j2 = normalize_job({"mode": "image", "prompt": "hello"})
    assert j2["engine"] == "diffusers"
    assert j2["model"] == "qwen-2.1-bf16"


def test_comfy_presets_persistence():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        log = LogBuffer()
        store = Store(root / "out", log)
        studio = Studio(root, {}, DummyColab(), store, log, 600)

        saved, all_p = studio.save_comfy_preset({
            "name": "测试组合 NVFP4",
            "template": "qwen-image-2.1",
            "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-NVFP4-comfy.safetensors",
            "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
            "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
            "steps": 35,
            "cfg": 5.0,
            "width": 1024,
            "height": 1536,
        })
        assert len(all_p) == 1
        pid = saved["id"]

        # Recover into a fresh Studio instance
        studio2 = Studio(root, {}, DummyColab(), store, log, 600)
        studio2.recover()
        assert len(studio2.comfy_presets()) == 1
        assert studio2.comfy_presets()[0]["id"] == pid

        removed, after = studio2.delete_comfy_preset(pid)
        assert removed and after == []


def test_build_comfy_prompt_graphs():
    base_job = normalize_job({
        "mode": "image",
        "engine": "comfyui",
        "prompt": "a smiling girl",
        "negative": "blurry",
        "width": 1024,
        "height": 1536,
        "steps": 8,
        "cfg": 1.0,
        "seed": 12345,
        "comfy": {
            "template": "qwen-image-2.1",
            "diffusion": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized :: qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
            "text_encoder": "Comfy-Org/Qwen-Image-2.1 :: text_encoders/qwen3vl_8b_bf16.safetensors",
            "vae": "Comfy-Org/Qwen-Image-2.1 :: vae/qwen_image_2.1_vae_bf16.safetensors",
        },
    })
    files = {
        "diffusion": "diff.safetensors",
        "text_encoder": "te.safetensors",
        "vae": "vae.safetensors",
        "loras": [{"filename": "turbo.safetensors", "scale": 1.0}],
    }
    # 1. Qwen-Image 2.1 t2i + Turbo LoRA
    g, _ = worker._build_comfy_prompt(base_job, files, has_ref=False)
    assert g["1"]["class_type"] == "UNETLoader"
    assert g["2"]["inputs"]["type"] == "qwen_image"
    assert g["10"]["class_type"] == "LoraLoaderModelOnly"
    assert g["20"]["class_type"] == "QwenImage21Cache"
    assert g["20"]["inputs"]["model"] == ["10", 0]
    assert g["25"]["class_type"] == "TextEncodeQwenImage21"
    assert "images.image_1" not in g["25"]["inputs"]
    assert g["26"]["inputs"]["steps"] == 8 and g["26"]["inputs"]["cfg"] == 1.0

    # 2. Qwen-Image 2.1 i2i + GGUF
    files_gguf = dict(files, diffusion="model.gguf", loras=[])
    g2, _ = worker._build_comfy_prompt(base_job, files_gguf, has_ref=True, ref_image_name="ref1.png")
    assert g2["1"]["class_type"] == "UnetLoaderGGUF"
    assert g2["23"]["class_type"] == "LoadImage"
    assert g2["24"]["class_type"] == "JoinImageWithAlpha"
    assert g2["25"]["inputs"]["images.image_1"] == ["24", 0]
    assert g2["25"]["inputs"]["vae"] == ["3", 0]

    # 2b. Qwen-Image 2.1 multi-ref i2i (3 images -> images.image_1..3)
    g_multi, _ = worker._build_comfy_prompt(
        base_job,
        files_gguf,
        has_ref=True,
        ref_image_names=["r0.png", "r1.png", "r2.png"],
    )
    assert g_multi["25"]["inputs"]["images.image_1"] == ["24", 0]
    assert g_multi["25"]["inputs"]["images.image_2"] == ["33", 0]
    assert g_multi["25"]["inputs"]["images.image_3"] == ["35", 0]
    assert g_multi["32"]["inputs"]["image"] == "r1.png"
    assert g_multi["34"]["inputs"]["image"] == "r2.png"

    # 3. Flux & sd-generic templates
    for tpl in ("flux", "sd-generic"):
        j_tpl = json.loads(json.dumps(base_job))
        j_tpl["comfy"]["template"] = tpl
        gt, _ = worker._build_comfy_prompt(j_tpl, files, has_ref=False)
        assert gt["26"]["class_type"] == "KSampler"
        assert gt["27"]["class_type"] == "VAEDecode"
        assert gt["28"]["class_type"] == "SaveImage"


def test_minimax_h3_comfy_lora_conversion():
    class TinyArr:
        """Minimal array wrapper so unit tests run with zero numpy/torch dependency."""

        def __init__(self, rows: list[list[float]]):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def __getitem__(self, slc):
            return TinyArr(self.rows[slc])

        def __mul__(self, scalar: float):
            return TinyArr([[x * scalar for x in r] for r in self.rows])

    orig_cat = worker._cat_dim0
    worker._cat_dim0 = lambda parts: TinyArr([r for p in parts for r in p.rows])
    try:
        sd = {
            "diffusion_model.audio_patch_proj.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.audio_patch_proj.lora_B.weight": TinyArr([[2.0, 3.0] for _ in range(6)]),
            "diffusion_model.final_layer.audio_out.lora_A.weight": TinyArr([[1.0] * 6 for _ in range(2)]),
            "diffusion_model.final_layer.audio_out.lora_B.weight": TinyArr([[4.0, 5.0] for _ in range(4)]),
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": TinyArr(
                [[10.0, 10.0], [11.0, 11.0], [20.0, 20.0], [21.0, 21.0], [30.0, 30.0], [31.0, 31.0]]
            ),
            "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": TinyArr([[7.0, 8.0] for _ in range(4)]),
            "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": TinyArr(
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]  # [gate; value]
            ),
            "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.blocks.0.mlp.fc2.lora_B.weight": TinyArr([[9.0, 9.0] for _ in range(4)]),
            "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_A.weight": TinyArr([[1.0] * 4 for _ in range(2)]),
            "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_B.weight": TinyArr(
                [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
            ),
        }
        assert worker._is_minimax_h3_comfy_lora(sd.keys()) is True
        conv = worker._convert_minimax_h3_comfy_lora(sd)
        assert conv["transformer.audio_proj_in.lora_A.weight"].shape == (2, 4)
        assert conv["transformer.audio_proj_out.lora_B.weight"].shape == (4, 2)
        # QKV split exact check
        assert conv["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"].rows == [[10.0, 10.0], [11.0, 11.0]]
        assert conv["transformer.transformer_blocks.0.attn.to_k.lora_B.weight"].rows == [[20.0, 20.0], [21.0, 21.0]]
        assert conv["transformer.transformer_blocks.0.attn.to_v.lora_B.weight"].rows == [[30.0, 30.0], [31.0, 31.0]]
        assert conv["transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight"].shape == (4, 2)
        # SwiGLU [gate; value] -> [value; gate] exact swap check
        assert conv["transformer.transformer_blocks.0.ff.net.0.proj.lora_B.weight"].rows == [
            [3.0, 3.0], [4.0, 4.0], [1.0, 1.0], [2.0, 2.0]
        ]
        assert conv["transformer.transformer_blocks.0.ff.net.2.lora_B.weight"].shape == (4, 2)
        assert conv["transformer.token_refiner.refiner_blocks.1.attn.to_k.lora_B.weight"].rows == [[2.0, 0.0]]
    finally:
        worker._cat_dim0 = orig_cat


def test_stop_comfy_server_terminates_process_and_cleans_pidfile():
    with tempfile.TemporaryDirectory() as td:
        pid_path = Path(td) / "comfyui.pid"
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")

        http_calls = []
        orig_pid_path = worker.COMFY_PID_PATH
        orig_is_up = worker._comfy_is_up
        orig_http = worker._comfy_http
        orig_proc = worker._COMFY_PROC
        orig_sig = worker._CACHE.get("comfy_sig")
        try:
            worker.COMFY_PID_PATH = pid_path
            worker._COMFY_PROC = proc
            worker._CACHE["comfy_sig"] = ("d", "t", "v", ())
            worker._comfy_is_up = lambda: proc.poll() is None

            def fake_http(path, data=None, timeout=20.0):
                http_calls.append((path, data))
                return {}

            worker._comfy_http = fake_http
            worker._comfy_free_vram()

            assert any(p == "/free" for p, _ in http_calls), http_calls
            assert proc.poll() is not None, "ComfyUI process should have terminated"
            assert not worker._pid_alive(proc.pid)
            assert not pid_path.exists()
            assert worker._COMFY_PROC is None
            assert worker._CACHE["comfy_sig"] is None

            # W2A-P1-15: stop_comfy_server must return False if ComfyUI remains up (e.g. unknown PID).
            worker._comfy_is_up = lambda: True
            assert worker._stop_comfy_server(reason="verify-still-up", wait_s=0.2) is False
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            worker.COMFY_PID_PATH = orig_pid_path
            worker._comfy_is_up = orig_is_up
            worker._comfy_http = orig_http
            worker._COMFY_PROC = orig_proc
            worker._CACHE["comfy_sig"] = orig_sig


def test_clear_cache_detaches_hooks_and_clears_last_exc():
    class DummyMod:
        def __init__(self):
            self.moved_to = []

        def parameters(self):
            return []

        def to(self, dev):
            self.moved_to.append(dev)
            return self

    class DummyPipe:
        def __init__(self):
            self.freed = False
            self.mod = DummyMod()
            self.components = {"transformer": self.mod}

        def maybe_free_model_hooks(self):
            self.freed = True

    class DummyManager:
        def __init__(self):
            self.disabled = False
            self.removed = False
            self._components = {"transformer": object()}

        def disable_auto_cpu_offload(self):
            self.disabled = True

        def remove_all(self):
            self.removed = True

    pipe = DummyPipe()
    mod = pipe.mod
    manager = DummyManager()

    orig_cache = dict(worker._CACHE)
    orig_torch = sys.modules.get("torch")
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
    )
    sys.modules["torch"] = fake_torch

    try:
        try:
            raise RuntimeError("boom")
        except RuntimeError as exc:
            sys.last_type = type(exc)
            sys.last_value = exc
            sys.last_traceback = exc.__traceback__

        worker._CACHE.update({
            "key": "k1",
            "pipe": pipe,
            "manager": manager,
            "plan": {"mode": "component"},
            "loras": [{"repo_id": "a/b", "weight_name": "", "scale": 1.0}],
        })
        worker._clear_cache()

        assert pipe.freed is True
        assert mod.moved_to == ["cpu"]
        assert pipe.components == {}
        assert manager.disabled is True
        assert manager.removed is True
        assert manager._components == {}
        assert worker._CACHE["pipe"] is None
        assert worker._CACHE["manager"] is None
        assert worker._CACHE["key"] is None
        assert worker._CACHE["plan"] is None
        assert worker._CACHE["loras"] == []
        assert getattr(sys, "last_traceback", None) is None
        assert getattr(sys, "last_value", None) is None

        # Calling again with empty cache must remain safe and no-op cleanly
        worker._clear_cache()
    finally:
        worker._CACHE.update(orig_cache)
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch


def test_ensure_comfy_env_preserves_conservative_hf_xet_policy(tmp_path, monkeypatch):
    import os

    marker = tmp_path / ".comfy_env_v1"
    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    (comfy_dir / "main.py").write_text("# stub\n", encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")

    monkeypatch.setattr(worker, "COMFY_ENV_MARKER", marker)
    monkeypatch.setattr(worker, "COMFY_DIR", comfy_dir)
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
    monkeypatch.delenv("HF_XET_NUM_CONCURRENT_RANGE_GETS", raising=False)

    worker.ensure_comfy_env()
    assert "HF_XET_HIGH_PERFORMANCE" not in os.environ
    assert os.environ.get("HF_XET_NUM_CONCURRENT_RANGE_GETS") == "8"


def test_clear_cache_skips_cpu_move_for_h3_v2_and_cleans_spool(tmp_path):
    class DummyMod:
        def __init__(self):
            self.moved_to = []

        def parameters(self):
            return []

        def to(self, dev):
            self.moved_to.append(dev)
            return self

    class DummyPipe:
        def __init__(self):
            self.freed = False
            self.mod = DummyMod()
            self.components = {"transformer": self.mod}

        def maybe_free_model_hooks(self):
            self.freed = True

    spool = tmp_path / "h3-groups-stray"
    spool.mkdir()
    (spool / "stale.bin").write_bytes(b"123")
    pipe = DummyPipe()
    orig_cache = dict(worker._CACHE)
    orig_torch = sys.modules.get("torch")
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False)
    sys.modules["torch"] = fake_torch
    try:
        worker._CACHE.update({
            "key": "video:h3:v2:MiniMaxAI/MiniMax-H3:t2va:bf16:rev",
            "pipe": pipe,
            "manager": None,
            "plan": None,
            "loras": [],
            "h3_owner": True,
            "h3_spool": spool,
        })
        worker._clear_cache()
        assert pipe.freed is False
        assert pipe.mod.moved_to == []
        assert not spool.exists()
        assert worker._CACHE["pipe"] is None
    finally:
        worker._CACHE.update(orig_cache)
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch


def test_stop_comfy_server_ignores_reused_unrelated_pid_in_pidfile():
    with tempfile.TemporaryDirectory() as td:
        pid_path = Path(td) / "comfyui.pid"
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )

        orig_pid_path = worker.COMFY_PID_PATH
        orig_is_up = worker._comfy_is_up
        orig_proc = worker._COMFY_PROC
        orig_sig = worker._CACHE.get("comfy_sig")
        orig_alive = worker._pid_alive
        orig_cmd = worker._pid_cmdline
        orig_ticks = worker._pid_start_ticks
        try:
            worker.COMFY_PID_PATH = pid_path
            worker._COMFY_PROC = None
            worker._comfy_is_up = lambda: False

            # 1. JSON PID file pointing to an unrelated sleeping process
            pid_path.write_text(json.dumps({"pid": proc.pid, "start_ticks": 12345}), encoding="utf-8")
            worker._comfy_free_vram()
            assert proc.poll() is None, "unrelated process must not be killed"
            assert worker._pid_alive(proc.pid)
            assert not pid_path.exists(), "stale PID file should be removed"

            # 2. Legacy plain-integer PID file pointing to an unrelated process
            pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
            worker._comfy_free_vram()
            assert proc.poll() is None, "unrelated process must not be killed for legacy PID file"
            assert worker._pid_alive(proc.pid)
            assert not pid_path.exists()

            # 3. Direct identity check: cmdline + start_ticks
            worker._pid_alive = lambda _pid: True
            worker._pid_cmdline = lambda _pid: "/usr/bin/python3 /content/ComfyUI/main.py --port 8188"
            worker._pid_start_ticks = lambda _pid: 98765
            assert worker._pid_matches_comfy(4242, 98765) is True
            assert worker._pid_matches_comfy(4242, 11111) is False
            worker._pid_cmdline = lambda _pid: "/usr/bin/python3 -m ipykernel_launcher"
            assert worker._pid_matches_comfy(4242, 98765) is False
        finally:
            worker._pid_alive = orig_alive
            worker._pid_cmdline = orig_cmd
            worker._pid_start_ticks = orig_ticks
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            worker.COMFY_PID_PATH = orig_pid_path
            worker._comfy_is_up = orig_is_up
            worker._COMFY_PROC = orig_proc
            worker._CACHE["comfy_sig"] = orig_sig


def test_comfy_asset_name_prevents_slash_underscore_collisions():
    a = {"source": "hf", "repo_id": "demo/model", "revision": "main", "filename": "styles/a.safetensors"}
    b = {"source": "hf", "repo_id": "demo/model", "revision": "main", "filename": "styles__a.safetensors"}
    name_a = worker._comfy_asset_name(a)
    name_b = worker._comfy_asset_name(b)
    assert name_a != name_b
    assert name_a.endswith(".safetensors") and name_b.endswith(".safetensors")

    r1 = {"source": "hf", "repo_id": "a/b__c", "revision": "main", "filename": "m.gguf"}
    r2 = {"source": "hf", "repo_id": "a__b/c", "revision": "main", "filename": "m.gguf"}
    name_r1 = worker._comfy_asset_name(r1)
    name_r2 = worker._comfy_asset_name(r2)
    assert name_r1 != name_r2
    assert name_r1.endswith(".gguf") and name_r2.endswith(".gguf")


def test_comfy_gguf_marker_separated_from_core_marker(tmp_path, monkeypatch):
    core_marker = tmp_path / ".comfy_env_v1"
    gguf_marker = tmp_path / ".comfy_gguf_v1"
    comfy_dir = tmp_path / "ComfyUI"
    req_filtered = tmp_path / ".comfy_requirements_filtered.txt"

    monkeypatch.setattr(worker, "COMFY_ENV_MARKER", core_marker)
    monkeypatch.setattr(worker, "COMFY_GGUF_MARKER", gguf_marker)
    monkeypatch.setattr(worker, "COMFY_DIR", comfy_dir)
    orig_path = worker.Path
    monkeypatch.setattr(
        worker,
        "Path",
        lambda p: req_filtered if str(p) == "/content/.comfy_requirements_filtered.txt" else orig_path(p),
    )

    calls = []
    gguf_attempts = {"n": 0}
    stopped_reasons = []
    server_state = {"up": True, "has_gguf_node": False, "can_stop": False}

    def fake_sh(cmd):
        calls.append(cmd)
        if "ComfyUI.git" in " ".join(cmd):
            comfy_dir.mkdir(parents=True, exist_ok=True)
            (comfy_dir / "main.py").write_text("# comfy\n", encoding="utf-8")
        elif "ComfyUI-GGUF.git" in " ".join(cmd):
            gguf_attempts["n"] += 1
            if gguf_attempts["n"] == 1:
                raise RuntimeError("transient git clone error")
            target = Path(cmd[-1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "__init__.py").write_text("# gguf nodes\n", encoding="utf-8")

    def fake_stop(reason="", wait_s=8.0):
        stopped_reasons.append(reason)
        if server_state["can_stop"]:
            server_state["up"] = False
            return True
        return False

    def fake_http(path, data=None, timeout=20.0):
        if path == "/object_info/UnetLoaderGGUF":
            return {"UnetLoaderGGUF": {"input": {}}} if server_state["has_gguf_node"] else {}
        return {}

    monkeypatch.setattr(worker, "_sh", fake_sh)
    monkeypatch.setattr(worker, "_comfy_is_up", lambda: server_state["up"])
    monkeypatch.setattr(worker, "_stop_comfy_server", fake_stop)
    monkeypatch.setattr(worker, "_comfy_http", fake_http)
    monkeypatch.setattr(worker, "COMFY_LOG_PATH", tmp_path / "comfy.log")
    monkeypatch.setattr(worker, "COMFY_PID_PATH", tmp_path / "comfy.pid")

    # 1. Initial install: core succeeds, GGUF fails -> core marker written, GGUF marker absent.
    worker.ensure_comfy_env(require_gguf=False)
    assert core_marker.exists()
    assert not gguf_marker.exists()
    assert gguf_attempts["n"] == 1

    # 2. Subsequent safetensors call skips everything without re-cloning GGUF.
    prev_calls = len(calls)
    worker.ensure_comfy_env(require_gguf=False)
    assert len(calls) == prev_calls

    # 3. W2A-P1-15: GGUF call clones files, but if old ComfyUI server refuses to stop,
    #    ensure_comfy_env MUST raise and MUST NOT write COMFY_GGUF_MARKER!
    try:
        worker.ensure_comfy_env(require_gguf=True)
        raise AssertionError("Expected RuntimeError when old ComfyUI server fails to stop")
    except RuntimeError as exc:
        assert "未能停止" in str(exc)
    assert not gguf_marker.exists()
    assert gguf_attempts["n"] == 2
    assert len(stopped_reasons) == 1

    # 4. Once old ComfyUI server actually stops, ensure_comfy_env succeeds without re-cloning,
    #    and STILL waits to write COMFY_GGUF_MARKER until the restarted server exposes UnetLoaderGGUF.
    server_state["can_stop"] = True
    worker.ensure_comfy_env(require_gguf=True)
    assert not server_state["up"]
    assert not gguf_marker.exists()
    assert gguf_attempts["n"] == 2
    assert len(stopped_reasons) == 2

    # 5. Restarting ComfyUI without UnetLoaderGGUF available MUST fail and keep COMFY_GGUF_MARKER absent.
    from draw_studio.colab import worker_comfy

    class FakePopen:
        pid = 999999
        returncode = None

        def __init__(self, *_a, **_kw):
            server_state["up"] = True

        def poll(self):
            return None

    monkeypatch.setattr(worker_comfy.subprocess, "Popen", FakePopen)
    try:
        worker_comfy.ensure_comfy_server(worker, 24.0, require_gguf=True)
        raise AssertionError("Expected RuntimeError when UnetLoaderGGUF node is unavailable")
    except RuntimeError as exc:
        assert "UnetLoaderGGUF" in str(exc)
    assert not gguf_marker.exists()

    # 6. Once restarted server exposes UnetLoaderGGUF, COMFY_GGUF_MARKER is written!
    server_state["up"] = False
    server_state["has_gguf_node"] = True
    worker_comfy.ensure_comfy_server(worker, 24.0, require_gguf=True)
    assert gguf_marker.exists()

    # 7. Once GGUF marker + node exist and running server exposes UnetLoaderGGUF, GGUF call is a fast no-op.
    prev_calls2 = len(calls)
    prev_stops = len(stopped_reasons)
    worker.ensure_comfy_env(require_gguf=True)
    assert len(calls) == prev_calls2
    assert len(stopped_reasons) == prev_stops


def test_download_comfy_asset_strips_query_string_from_logs(tmp_path, monkeypatch, capsys):
    import urllib.error
    from draw_studio.colab import worker_comfy

    comfy_dir = tmp_path / "ComfyUI"
    monkeypatch.setattr(worker, "COMFY_DIR", comfy_dir)

    class FakeResp:
        headers = {"Content-Length": "2048"}

        def __init__(self):
            self._sent = False

        def read(self, _n=-1):
            if self._sent:
                return b""
            self._sent = True
            return b"A" * 2048

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(worker_comfy.urllib.request, "urlopen", lambda req, timeout=300: FakeResp())
    spec = {
        "source": "url",
        "url": "https://cdn.example.com/weights/model.gguf?apiKey=SECRET_KEY_123&token=SECRET_TOK#frag",
        "basename": "model.gguf",
    }
    name = worker._download_comfy_asset(spec, "diffusion_models", "扩散模型", None)
    assert name.endswith(".gguf")
    out = capsys.readouterr().out
    assert "https://cdn.example.com/weights/model.gguf" in out
    assert "SECRET_KEY_123" not in out
    assert "SECRET_TOK" not in out
    assert "apiKey" not in out

    # Also verify HTTP errors strip query strings and clean up .part files.
    def fail_open(req, timeout=300):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(worker_comfy.urllib.request, "urlopen", fail_open)
    spec2 = {
        "source": "url",
        "url": "https://cdn.example.com/weights/other.gguf?apiKey=LEAK_ME_NOT",
        "basename": "other.gguf",
    }
    try:
        worker._download_comfy_asset(spec2, "diffusion_models", "扩散模型", None)
        raise AssertionError("Expected RuntimeError on HTTP 403")
    except RuntimeError as exc:
        assert "HTTP 403" in str(exc)
        assert "LEAK_ME_NOT" not in str(exc)
        assert "https://cdn.example.com/weights/other.gguf" in str(exc)
    assert not list((comfy_dir / "models" / "diffusion_models").glob("*.part"))


if __name__ == "__main__":
    test_parse_model_link()
    test_normalize_job_comfy_and_loras()
    test_comfy_presets_persistence()
    test_build_comfy_prompt_graphs()
    test_minimax_h3_comfy_lora_conversion()
    test_stop_comfy_server_terminates_process_and_cleans_pidfile()
    test_clear_cache_detaches_hooks_and_clears_last_exc()
    test_stop_comfy_server_ignores_reused_unrelated_pid_in_pidfile()
    print("ALL_COMFY_UNIT_TESTS_PASSED")
