"""Header-only inspection, persistent mounts and the actual generation queue boundaries."""
import json
import re
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from fastapi import FastAPI, Request, Response

from draw_studio.application import create_app
from draw_studio.colab import h3_loras, worker_comfy
from draw_studio.generation import hub_metadata, lora_compat as compat
from draw_studio.generation.catalog import COMFY_BUILTIN_PRESETS
from draw_studio.generation.parameters import normalize_job, normalize_loras
from draw_studio.workflows.creative_service import generation
from draw_studio.workflows.harness_errors import HarnessError
from http_fixture import serving

SHA = "a" * 40
FILE = "misleading-flux-name.safetensors"
QWEN_BASE = "Qwen/Qwen-Image-2.1"
ROW = {"repo_id": "demo/style", "weight_name": FILE, "scale": 0.65}


def tensor_pair(module, width, output, suffix=""):
    return {f"{module}.lora_{side}{suffix}.weight": {"shape": dims, "dtype": "BF16"}
            for side, dims in [("A", [8, width]), ("B", [output, 8])]}


@pytest.fixture
def hub(monkeypatch):
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(key, "127.0.0.1,localhost,::1")
    app = FastAPI()
    docs = {}
    headers = {}
    calls = []
    for cache in (compat._repo_info, compat._adapter, compat._custom_target, compat._comfy_target):
        cache.cache_clear()

    def repo(name="demo/style", *, files=(FILE,), base=None, head=None, rev="main"):
        docs[f"api/models/{name}/revision/{rev}"] = {"sha": SHA, "cardData": {"base_model": base},
                                                    "siblings": [{"rfilename": f} for f in files]}
        docs[f"api/models/{name}/revision/{SHA}"] = docs[f"api/models/{name}/revision/{rev}"]
        if head is not None:
            headers[f"{name}/resolve/{SHA}/{files[0]}"] = head

    @app.get("/{path:path}")
    def endpoint(path: str, request: Request):
        byte_range = request.headers.get("Range")
        calls.append((path, byte_range))
        if path in docs:
            return docs[path]
        head = headers.get(path)
        if head == "ignores-range":
            return Response(b"", status_code=200)
        if head is None:
            return Response(status_code=404)
        if not byte_range:
            return Response(status_code=416)
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", byte_range).groups())
        assert end < hub_metadata.MAX_HEADER + 8 and end - start + 1 <= hub_metadata.MAX_HEADER + 8, (
            "attempted an unbounded range read"
        )
        total_size = 987654321
        if isinstance(head, tuple):
            head_obj, total_size = head
            encoded = json.dumps(head_obj).encode()
            data = len(encoded).to_bytes(8, "little") + encoded
            assert total_size >= len(data)
        elif isinstance(head, int):
            data = head.to_bytes(8, "little")
        else:
            encoded = json.dumps(head).encode()
            data = len(encoded).to_bytes(8, "little") + encoded
        assert start < len(data), "attempted to read past safetensors header into tensor body"
        actual_end = min(end, total_size - 1)
        expected_len = actual_end - start + 1
        chunk = data[start : actual_end + 1]
        if len(chunk) < expected_len:
            chunk += b"\x00" * (expected_len - len(chunk))
        return Response(chunk, status_code=206, headers={"Content-Range": f"bytes {start}-{actual_end}/{total_size}"})

    with serving(app) as url:
        monkeypatch.setattr(hub_metadata, "HUB", url)
        yield SimpleNamespace(repo=repo, docs=docs, headers=headers, calls=calls)
    for cache in (compat._repo_info, compat._adapter, compat._custom_target, compat._comfy_target):
        cache.cache_clear()


def test_metadata_ranges_target_family_and_mixed_repositories(hub):
    qwen = tensor_pair("transformer.transformer_blocks.0.img_mlp.gate_layer", 4096, 12288)
    qwen.update(tensor_pair("transformer.transformer_blocks.0.attn.to_q", 4096, 4096))
    hub.repo(files=(FILE, "generic.safetensors"), base="black-forest-labs/FLUX.2-dev", head=qwen)
    hub.headers[f"demo/style/resolve/{SHA}/generic.safetensors"] = {"x.lora_A.weight": {"shape": [8, 4096]}}
    hub.repo("demo/h3", head=tensor_pair("blocks.0.attn.qkv_proj", 5376, 21504, ".default"))
    hub.repo("demo/file", files=("adapter_model.safetensors", "adapter_config.json"))
    hub.docs[f"demo/file/resolve/{SHA}/adapter_config.json"] = {"base_model_name_or_path": QWEN_BASE}
    hub.docs["demo/custom/resolve/main/transformer/config.json"] = {
        "_class_name": "QwenImage21Transformer2DModel", "num_attention_heads": 32, "attention_head_dim": 128,
    }
    hub.repo("demo/card", base=QWEN_BASE)
    hub.repo("demo/conflict", base=QWEN_BASE, head={"__metadata__": {"ss_base_model_version": "flux1"}})
    hub.repo("demo/klein", base="black-forest-labs/FLUX.2-klein-4B")
    hub.repo("demo/te", base=QWEN_BASE, head=tensor_pair("text_encoder.foo", 128, 128))
    comfy = {"engine": "comfyui", "comfy": COMFY_BUILTIN_PRESETS[0]}
    def check(target=None, **change):
        return compat.inspect_loras({"mode": "image", **(target or {}), "loras": [{**ROW, **change}]}, "")[0]

    assert check()["status"] == check({"model": "qwen-2.1-q5"})["status"] == "compatible"
    assert check({"model": "demo/custom"})["status"] == "compatible"
    assert check(comfy)["status"] == "compatible"
    custom_qwen = {"engine": "comfyui", "comfy": {"template": "qwen-image-2.1", "diffusion": "https://example.com/any.gguf"}}
    assert check(custom_qwen)["status"] == "unknown"
    assert check(custom_qwen, repo_id="demo/h3")["status"] == "mismatch"
    assert check({"model": "flux2-dev"})["status"] == check({"mode": "video"})["status"] == "mismatch"
    assert "4096" in check({"mode": "video"})["reason"]
    assert check({"engine": "comfyui", "comfy": {"template": "sd-generic", "diffusion": "https://example.com/qwen.safetensors"}})["status"] == "unknown"
    assert check(comfy, repo_id="demo/te")["status"] == "mismatch"
    assert check({"comfy": comfy["comfy"]}, repo_id="demo/te")["status"] == "mismatch"
    assert check({"model": "flux2-dev"}, repo_id="demo/klein")["status"] == "mismatch"
    hub.headers["demo/unet/resolve/release/test.safetensors"] = {
        "diffusion_model.blocks.0.attn.qkv_proj.weight": {"shape": [21504, 5376]}}
    assert check({"engine": "comfyui", "comfy": {"template": "sd-generic", "diffusion":
                  "https://huggingface.co/demo/unet/blob/release/test.safetensors"}})["status"] == "mismatch"
    assert check(weight_name="generic.safetensors")["status"] == "unknown"
    # The mixed repository lists a misleading file first. Only the selected
    # file's evidence participates, never the unrelated card or its sibling.
    implicit = check({"mode": "video"}, weight_name="")
    assert implicit["weight_name"] == "generic.safetensors" and implicit["status"] == "unknown"
    assert check({"mode": "video"}, weight_name=FILE)["status"] == "mismatch"
    assert check(repo_id="demo/h3")["status"] == "mismatch"
    assert check({"mode": "video"}, repo_id="demo/h3")["status"] == "compatible"
    assert check({"mode": "video"}, repo_id="demo/card")["status"] == "mismatch"
    assert check(repo_id="demo/file", weight_name="adapter_model.safetensors")["status"] == "compatible"
    assert check(repo_id="demo/conflict")["status"] == "unknown"
    reads = [r for p, r in hub.calls if p == f"demo/style/resolve/{SHA}/{FILE}"]
    assert reads == [f"bytes=0-{hub_metadata.PREFETCH_HEADER_BYTES - 1}"]  # same file shared across engines
    assert all(byte_range for path, byte_range in hub.calls if path.endswith(".safetensors"))


@pytest.mark.parametrize("header", ["ignores-range", hub_metadata.MAX_HEADER + 1])
def test_does_not_read_weight_if_ranges_unavailable_or_header_too_large(hub, header):
    hub.repo(head=header)
    result, = compat.inspect_loras({"loras": [ROW]}, "")
    assert result["status"] == "unknown"
    assert [r for p, r in hub.calls if p.endswith(FILE)] == [f"bytes=0-{hub_metadata.PREFETCH_HEADER_BYTES - 1}"]


def test_h3_peft_default_suffix_and_comfy_revision_cache():
    import numpy as np
    sd = {k: np.zeros((2, 5) if "lora_A" in k else (12, 2))
          for k in tensor_pair("blocks.0.attn.qkv_proj", 5, 12, ".default")}
    converted = h3_loras.convert_minimax_h3_comfy_lora(sd)
    assert converted["transformer.transformer_blocks.0.attn.to_v.lora_B.weight"].shape == (4, 2)
    spec = {"source": "hf", "repo_id": "demo/style", "filename": FILE}
    assert worker_comfy.comfy_asset_name(spec) != worker_comfy.comfy_asset_name({**spec, "revision": SHA})
    assert normalize_loras([f"https://huggingface.co/demo/style/blob/v3/{FILE}"])[0]["revision"] == "v3"
    with pytest.raises(ValueError):
        normalize_loras([{**ROW, "weight_name": "../elsewhere.safetensors"}])


def test_generate_workflow_and_agent_approval_share_atomic_gate(tmp_path, monkeypatch, hub):
    hub.repo(base=QWEN_BASE)
    hub.repo("demo/unknown", head={"unknown.lora_A.weight": {"shape": [8, 4096]}})
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=test-only\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    app = create_app(root=tmp_path)
    with serving(app) as url, requests.Session() as client:
        rt = app.state.runtime
        monkeypatch.setattr(rt.colab, "has_credentials", lambda: True)
        monkeypatch.setattr(rt.studio, "_runner", SimpleNamespace(is_alive=lambda: True))
        client.headers["Authorization"] = "Bearer test-only"
        def post(path, data, code=200):
            response = client.post(url + "/api/" + path, json=data, timeout=8)
            assert response.status_code == code, response.text
            return response.json()

        video = {"mode": "video", "loras": [ROW], "prompt": "mount", "workflow": "t2va"}
        post("loras/check", {**video, "status": "compatible"}, 400)
        checks = post("loras/check", {"mode": "video", "loras": [ROW]})["checks"]
        assert checks[0]["status"] == "mismatch"
        assert "不匹配" in post("generate", {**video, "count": 2}, 400)["error"]
        hub.repo("demo/video", base="MiniMaxAI/MiniMax-H3")
        comfy_cfg = {
            k: v for k, v in COMFY_BUILTIN_PRESETS[0].items()
            if k in ("template", "clip_type", "diffusion", "text_encoder", "vae", "sampler", "scheduler", "denoise")
        }
        comfy = {"mode": "image", "engine": "comfyui", "comfy": comfy_cfg, "prompt": "model only"}
        assert "不匹配" in post("generate", {**comfy, "loras": [{**ROW, "repo_id": "demo/video"}]}, 400)["error"]
        assert rt.studio.recent_loras() == []
        create = post("workflows/runs", {"topic": "scene", "workflow": {"steps": [
            {"id": "frame", "type": "image_gen", "config": {"model": "flux2-dev", "loras": [ROW], "ref_sources": []}}
        ]}}, 201)["run"]
        path = "workflows/runs/" + create["id"]
        post(path + "/start", {}, 202)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            run = rt.workflows.get_run(create["id"])
            if run["status"] == "error":
                break
            time.sleep(.025)
        assert "不匹配" in run["error"], run
        # Stored operations can predate preflight or get a new manifest between draft and approval.
        editor = SimpleNamespace(runtime=rt, scope="cr_" + "a" * 32, workspace="video", composer={},
                                 composer_patch=None, operation_ids=[])
        intent = {"op": "submit_video", "idempotency_key": "fixture", "spec": {**video, "count": 2}}
        assert generation(editor, {"op": "prepare", "spec": video})["lora_checks"][0]["status"] == "mismatch"
        with pytest.raises(HarnessError, match="不匹配"):
            generation(editor, intent)
        unavailable = {**checks[0], "status": "unknown", "reason": "暂时无法读取"}
        with patch.object(rt.studio, "check_loras", return_value=[unavailable]):
            op = generation(editor, intent)["operation"]
        rejected = post("workflows/agent/operations/" + op["operation_id"] + "/approve", {}, 400)
        assert rejected["code"] == "invalid_argument" and "不匹配" in rejected["error"]
        items = rt.operations.get(op["operation_id"])["items"]
        assert all(i["state"] == "awaiting_approval" and not i["job_id"] for i in items)
        assert not rt.studio._queue
        # Even a heterogeneous internal batch is all-or-nothing.
        with pytest.raises(compat.LoraMismatch):
            rt.studio.enqueue_frozen([("j1", normalize_job({**video, "loras": []})), ("j2", normalize_job(video))], [], None, None)
        assert not rt.studio._queue
        post("generate", {**comfy, "loras": [{**ROW, "weight_name": ""}]}, 202)
        assert rt.studio.recent_loras() == [ROW]
        post("generate", {"prompt": "qwen", "loras": [ROW]}, 202)
        saved = rt.studio._queue[0]["payload"]["loras"][0]
        assert saved == {**ROW, "revision": SHA}
        unknown = {**ROW, "repo_id": "demo/unknown"}
        assert post("loras/check", {"mode": "video", "loras": [unknown]})["checks"][0]["status"] == "unknown"
        post("generate", {**video, "loras": [unknown]}, 202)
        data = post("loras/recent", {**ROW, "scale": 0})
        assert data["recent_loras"] == [{**ROW, "scale": 0}, unknown]
        assert client.get(url + "/api/loras/recent", timeout=3).json() == data
        # Verify history recovery separately from queue execution.
        rt.studio.clear_queue()
        rt.studio._recent_loras = []
        rt.studio.recover()
        assert rt.studio.recent_loras() == data["recent_loras"]


def test_p1_04_token_hashing_transient_no_cache_unet_sd3_flux2_and_comfy_filter(hub, monkeypatch):
    # 1. Plaintext token must never appear in cache keys.
    secret_token = "hf_super_secret_token_value_12345"
    hub.repo("demo/secret-check", base=QWEN_BASE)
    res = compat.inspect_loras({"mode": "image", "loras": [{"repo_id": "demo/secret-check", "weight_name": FILE}]}, secret_token)
    assert res[0]["status"] == "compatible"
    for cached_fn in (compat._repo_info, compat._adapter, compat._custom_target, compat._comfy_target):
        keys = cached_fn._cache.keys_snapshot()
        assert all(secret_token not in repr(k) for k in keys)

    # 2. Transient timeout/error is never cached; subsequent call succeeds immediately.
    attempts = {"n": 0}
    orig_read = hub_metadata.read_detailed

    def flaky_read(path, token, *args, **kwargs):
        if "demo/flaky" in path and attempts["n"] == 0:
            attempts["n"] += 1
            return hub_metadata.ReadResult(None, status=None, error="timeout", transient=True)
        return orig_read(path, token, *args, **kwargs)

    hub.repo("demo/flaky", base=QWEN_BASE)
    monkeypatch.setattr(hub_metadata, "read_detailed", flaky_read)
    first = compat.inspect_loras({"mode": "image", "loras": [{"repo_id": "demo/flaky", "weight_name": FILE}]}, "")
    assert first[0]["status"] == "unknown"
    second = compat.inspect_loras({"mode": "image", "loras": [{"repo_id": "demo/flaky", "weight_name": FILE}]}, "")
    assert second[0]["status"] == "compatible"
    monkeypatch.setattr(hub_metadata, "read_detailed", orig_read)

    # 3. _custom_target inspects unet/config.json (SDXL & SD 1.x) and SD3Transformer2DModel.
    hub.docs["demo/sdxl-custom/resolve/main/unet/config.json"] = {
        "_class_name": "UNet2DConditionModel",
        "cross_attention_dim": 2048,
        "addition_embed_type": "text_time",
    }
    hub.docs["demo/sd3-custom/resolve/main/transformer/config.json"] = {
        "_class_name": "SD3Transformer2DModel",
        "num_attention_heads": 24,
        "attention_head_dim": 64,
    }
    hub.repo("demo/sdxl-lora", base="stabilityai/stable-diffusion-xl-base-1.0")
    hub.repo("demo/sd3-lora", head={"__metadata__": {"modelspec.architecture": "sd3.5"}})
    assert compat.inspect_loras(
        {"mode": "image", "model": "demo/sdxl-custom", "loras": [{"repo_id": "demo/sdxl-lora", "weight_name": FILE}]}, ""
    )[0]["status"] == "compatible"
    assert compat.inspect_loras(
        {"mode": "image", "model": "demo/sdxl-custom", "loras": [{"repo_id": "demo/sd3-lora", "weight_name": FILE}]}, ""
    )[0]["status"] == "mismatch"
    assert compat.inspect_loras(
        {"mode": "image", "model": "demo/sd3-custom", "loras": [{"repo_id": "demo/sd3-lora", "weight_name": FILE}]}, ""
    )[0]["status"] == "compatible"

    # 4. FLUX.2: generic "FLUX.2" + explicit Klein 4B (3072) must report mismatch against FLUX.2-dev (6144).
    hub.repo(
        "demo/flux2-mixed",
        head={"__metadata__": {"modelspec.architecture": "flux.2", "base_model": "black-forest-labs/FLUX.2-klein-4B"}},
    )
    flux_res = compat.inspect_loras(
        {"mode": "image", "model": "flux2-dev", "loras": [{"repo_id": "demo/flux2-mixed", "weight_name": FILE}]}, ""
    )[0]
    assert flux_res["status"] == "mismatch", flux_res

    # 5. ComfyUI auto-selection skips non-LoRA files (scheduler/optimizer/checkpoint).
    hub.repo(
        "demo/comfy-multi",
        files=("optimizer.safetensors", "checkpoint-100.safetensors", "real_style.safetensors"),
    )
    hub.headers[f"demo/comfy-multi/resolve/{SHA}/real_style.safetensors"] = tensor_pair(
        "transformer.transformer_blocks.0.img_mlp.gate_layer", 4096, 12288
    )
    comfy_res = compat.inspect_loras(
        {
            "mode": "image",
            "engine": "comfyui",
            "comfy": {"template": "qwen-image-2.1", "diffusion": COMFY_BUILTIN_PRESETS[0]["diffusion"]},
            "loras": [{"repo_id": "demo/comfy-multi", "weight_name": ""}],
        },
        "",
    )[0]
    assert comfy_res["weight_name"] == "real_style.safetensors"
    assert comfy_res["status"] == "compatible"

    # 6. Custom video repo resolves via _custom_target instead of forcing MiniMax-H3.
    hub.docs["demo/custom-video/resolve/main/transformer/config.json"] = {
        "_class_name": "QwenImage21Transformer2DModel",
        "hidden_size": 4096,
    }
    hub.repo("demo/qwen-card", base=QWEN_BASE)
    custom_vid = compat.inspect_loras(
        {"mode": "video", "model": "demo/custom-video", "loras": [{"repo_id": "demo/qwen-card", "weight_name": FILE}]}, ""
    )[0]
    assert custom_vid["status"] == "compatible"

    # 7. ModelSpec SSOT widths are wired into memory_planner and lora_compat (no unused residue).
    from draw_studio.colab import memory_planner, model_registry

    h3_spec = model_registry.MODEL_SPECS_BY_ID[model_registry.DEFAULT_VIDEO_MODEL_ID]
    qwen_spec = model_registry.MODEL_SPECS_BY_ID[model_registry.DEFAULT_IMAGE_MODEL_ID]
    assert memory_planner._H3_QUERY_WIDTH == h3_spec.query_width == 5376
    assert memory_planner._H3_ATTN_WIDTH == h3_spec.attention_width == 7168
    assert memory_planner._H3_FFN_WIDTH == h3_spec.ffn_width == 14336
    assert compat._QWEN21_WIDTH == qwen_spec.query_width == 4096
    assert compat._QWEN21_GATE_OUT == qwen_spec.gate_output_width == 12288
    assert compat._H3_WIDTH == h3_spec.query_width == 5376
    assert compat._H3_FUSED_QKV == h3_spec.fused_qkv_width == 21504
    assert not hasattr(model_registry, "resolve_builtin_repo")
    assert not hasattr(qwen_spec, "encoder_width")


@pytest.mark.parametrize(("files", "expected"), [
    (["portrait.safetensors", "pytorch_lora_weights.safetensors"], "pytorch_lora_weights.safetensors"),
    (["zeta.safetensors", "alpha.safetensors"], "alpha.safetensors"),
    (["optimizer.safetensors", "checkpoint-12.safetensors"], ""),
    (["checkpoint-1/pytorch_lora_weights.safetensors", "scheduler.safetensors"],
     "checkpoint-1/pytorch_lora_weights.safetensors"),
    (["optimizer.safetensors"], ""),
])
def test_one_weight_choice_for_every_engine_and_listing_order(hub, files, expected):
    from draw_studio.colab.worker_loras import select_lora_weight_file

    for i, listing in enumerate([files, list(reversed(files))]):
        repo_id = f"demo/mixed-{i}"
        hub.repo(repo_id, files=listing)
        row = {"repo_id": repo_id, "weight_name": ""}
        for engine in ("comfyui", "diffusers"):
            job = {"mode": "image", "engine": engine, "loras": [row]}
            actual = compat.inspect_loras(job, "")[0]
            assert actual["weight_name"] == expected, (engine, listing, actual)
            assert actual["revision"] == SHA
            assert actual["status"] == "unknown"
        assert select_lora_weight_file(listing) == expected
        explicit = {**row, "weight_name": files[0]}
        assert compat.inspect_loras({"mode": "image", "loras": [explicit]}, "")[0]["weight_name"] == files[0]
