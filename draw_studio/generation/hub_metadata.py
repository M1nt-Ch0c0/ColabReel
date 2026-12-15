"""Bounded, non-executing Hugging Face metadata reads for Studio previews and LoRA checks."""
import json
import re
import struct
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError as TransportError

HUB = "https://huggingface.co"
MAX_JSON = 512 * 1024
MAX_HEADER = 2 * 1024 * 1024
GGUF_PROBE_BYTES = 65536

# Architectures currently recognized by city96/ComfyUI-GGUF UnetLoaderGGUF.
COMFY_GGUF_SUPPORTED_ARCHS = frozenset({
    "flux", "sd1", "sdxl", "sd3", "aura", "ltxv", "hyvid", "wan",
    "cosmos", "lumina2", "hidream", "chroma", "omnigen2", "qwen_image", "zimage",
})
# Known Diffusers pipelines whose __call__ does not accept image conditioning.
DIFFUSERS_T2I_ONLY_CLASSES = frozenset({
    "FluxPipeline", "StableDiffusionXLPipeline", "StableDiffusion3Pipeline", "ZImagePipeline",
})
DIFFUSERS_REF_CAPABLE_CLASSES = frozenset({
    "QwenImage21Pipeline", "QwenImageEditPipeline", "Flux2Pipeline",
    "FluxKontextPipeline", "StableDiffusionImg2ImgPipeline", "StableDiffusionXLImg2ImgPipeline",
})

_GGUF_SCALAR_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


def read(path, token, start=None, end=None):
    """A range-ignoring mirror or an oversized header must not trigger a full download."""
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = None
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
        # Keep differently signed CDN range redirects out of the same HTTP cache entry.
        params = {"range": f"{start}-{end}"}
    try:
        with requests.get(HUB + path, headers=headers, params=params, stream=True, timeout=(2, 4)) as r:
            if start is not None:
                if (r.status_code != 206 or r.headers.get("Content-Encoding", "identity") != "identity"
                        or not re.fullmatch(rf"bytes {start}-\d+/\d+", r.headers.get("Content-Range", ""))):
                    return None
                expected = end - start + 1
                data = r.raw.read(expected)
                return data if data else None
            if r.status_code != 200:
                return None
            data = r.raw.read(MAX_JSON + 1, decode_content=True)
            return data if len(data) <= MAX_JSON else None
    except (requests.RequestException, TransportError, OSError, EOFError):
        return None


def parse_object(data):
    try:
        value = json.loads(data) if data else None
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError, UnicodeError):
        return {}


def file_url(repo, revision, file):
    return f"/{quote(repo, safe='/')}/resolve/{quote(revision, safe='')}/{quote(file, safe='/')}"


def safetensors_header(repo, revision, file, token):
    path = file_url(repo, revision, file)
    prefix = read(path, token, 0, 7)
    size = int.from_bytes(prefix, "little") if prefix and len(prefix) == 8 else 0
    if 2 <= size <= MAX_HEADER:
        return parse_object(read(path, token, 8, 7 + size))
    return {}


def _skip_gguf_value(data: bytes, offset: int, vtype: int) -> tuple[int, object]:
    n = len(data)
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        if offset + size > n:
            return -1, None
        val = None
        if vtype == 4:
            val = struct.unpack_from("<I", data, offset)[0]
        elif vtype == 5:
            val = struct.unpack_from("<i", data, offset)[0]
        elif vtype == 7:
            val = bool(data[offset])
        return offset + size, val
    if vtype == 8:  # string
        if offset + 8 > n:
            return -1, None
        slen = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if slen > n - offset:
            return -1, None
        return offset + slen, data[offset:offset + slen].decode("utf-8", "replace")
    if vtype == 9:  # array
        if offset + 12 > n:
            return -1, None
        elem_type, count = struct.unpack_from("<IQ", data, offset)
        offset += 12
        if elem_type in _GGUF_SCALAR_SIZES:
            total = _GGUF_SCALAR_SIZES[elem_type] * count
            if total > n - offset:
                return -1, None
            return offset + total, None
        if count > 4096:
            return -1, None
        for _ in range(count):
            offset, _ = _skip_gguf_value(data, offset, elem_type)
            if offset < 0:
                return -1, None
        return offset, None
    return -1, None


def parse_gguf_header(data: bytes | None) -> dict:
    """Parse key metadata fields from a bounded GGUF v2/v3 header prefix."""
    if not data or len(data) < 24 or data[:4] != b"GGUF":
        return {}
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
    if version not in (2, 3):
        return {"version": version}
    meta: dict[str, object] = {"version": version, "tensor_count": tensor_count, "kv_count": kv_count}
    offset = 24
    wanted = {"general.architecture", "general.file_type", "general.name"}
    for _ in range(min(kv_count, 256)):
        if offset + 8 > len(data):
            break
        klen = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if klen > 256 or offset + klen + 4 > len(data):
            break
        key = data[offset:offset + klen].decode("utf-8", "replace")
        offset += klen
        vtype = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        offset, val = _skip_gguf_value(data, offset, vtype)
        if offset < 0:
            break
        if key in wanted and val is not None:
            meta[key] = val
            if "general.architecture" in meta and "general.file_type" in meta:
                break
    return meta


def gguf_header(repo: str, revision: str, file: str, token: str | None) -> dict:
    path = file_url(repo, revision or "main", file)
    raw = read(path, token, 0, GGUF_PROBE_BYTES - 1)
    return parse_gguf_header(raw)


def probe_backend_loadability(payload: dict, token: str | None = None) -> dict:
    """Probe whether the selected backend loader can actually load the configured weights."""
    mode = payload.get("mode", "image")
    if mode == "video":
        return {
            "can_load": True,
            "arch": "minimax_h3",
            "loader": "MiniMaxH3Pipeline",
            "model": payload.get("model") or "minimax-h3",
        }
    engine = payload.get("engine", "diffusers")
    if engine == "comfyui":
        comfy = payload.get("comfy") or {}
        diff = comfy.get("diffusion") or {}
        ext = str(diff.get("ext") or "").lower()
        if ext == ".gguf":
            loader = "UnetLoaderGGUF"
            if diff.get("source") == "hf" and diff.get("repo_id") and diff.get("filename"):
                meta = gguf_header(diff["repo_id"], diff.get("revision") or "main", diff["filename"], token)
                arch = str(meta.get("general.architecture") or "").strip()
                if arch:
                    supported = arch.lower() in COMFY_GGUF_SUPPORTED_ARCHS
                    probe = {"can_load": supported, "arch": arch, "loader": loader}
                    if not supported:
                        probe["reason"] = (
                            f"ComfyUI {loader} 不支持 GGUF 架构 '{arch}'；"
                            "请改用 .safetensors 权重，或切换到 Diffusers 引擎（如 qwen-2.1-q5）"
                        )
                    return probe
                return {
                    "can_load": True,
                    "arch": "",
                    "loader": loader,
                    "probed": False,
                    "reason": "未能读取远程 GGUF 文件头（可能是私有仓库未配置 HF_TOKEN 或网络不可达）",
                }
            return {"can_load": True, "arch": "", "loader": loader, "probed": False}
        return {"can_load": True, "arch": str(comfy.get("clip_type") or comfy.get("template") or ""), "loader": "UNETLoader"}

    model = str(payload.get("model") or "qwen-2.1-bf16")
    if model == "qwen-2.1-q5":
        gguf_repo = payload.get("custom_transformer_repo") or "unsloth/Qwen-Image-2.1-GGUF"
        gguf_file = payload.get("custom_transformer_file") or "qwen-image-2.1-Q5_K_M.gguf"
        if payload.get("custom_transformer_repo") or payload.get("custom_transformer_file"):
            meta = gguf_header(gguf_repo, "main", gguf_file, token)
            arch = str(meta.get("general.architecture") or "").strip()
            if arch:
                ok = arch.lower() in {"qwen_image", "qwen_image21", "qwen2"}
                probe = {"can_load": ok, "arch": arch, "loader": "QwenImage21Transformer2DModel"}
                if not ok:
                    probe["reason"] = f"Diffusers qwen-2.1-q5 加载器与 GGUF 架构 '{arch}' 不匹配"
                return probe
        return {"can_load": True, "arch": "qwen_image21", "loader": "QwenImage21Transformer2DModel"}
    if model == "qwen-2.1-bf16":
        return {"can_load": True, "arch": "qwen_image21", "loader": "QwenImage21Pipeline"}
    if model == "flux2-dev":
        return {"can_load": True, "arch": "flux2", "loader": "Flux2Pipeline"}
    # Custom Diffusers repo: check model_index.json when reachable.
    if "/" in model:
        index = parse_object(read(file_url(model, "main", "model_index.json"), token))
        cls = str(index.get("_class_name") or "").strip()
        if cls:
            return {"can_load": True, "arch": cls, "loader": cls}
    return {"can_load": True, "arch": "", "loader": "DiffusionPipeline", "probed": False}


def assess_reference_support(payload: dict, ref_count: int, token: str | None = None) -> dict:
    """Assess whether submitted image references actually affect the chosen backend pipeline."""
    warnings: list[dict] = []
    mode = payload.get("mode", "image")
    if ref_count <= 0:
        return {"ref_applied": False, "ref_mode": "none", "warnings": warnings}
    if mode == "video":
        return {"ref_applied": True, "ref_mode": payload.get("workflow") or "fl2va", "warnings": warnings}
    engine = payload.get("engine", "diffusers")
    if engine == "comfyui":
        comfy = payload.get("comfy") or {}
        template = str(comfy.get("template") or "")
        if template == "qwen-image-2.1":
            return {"ref_applied": True, "ref_mode": "multiref_conditioning", "warnings": warnings}
        denoise = float(comfy.get("denoise", 1.0))
        if denoise >= 1.0:
            warnings.append({
                "code": "comfy_denoise_ignores_ref",
                "severity": "warn",
                "message": (
                    f"ComfyUI 模板 '{template}' 当前 denoise={denoise}，重噪强度为 1.0 会完全覆盖参考图；"
                    "请调低 comfy.denoise（如 0.55–0.8）或改用 qwen-image-2.1 模板"
                ),
            })
            return {"ref_applied": False, "ref_mode": "ignored_denoise_1", "warnings": warnings}
        return {"ref_applied": True, "ref_mode": "img2img_latent", "warnings": warnings}
    model = str(payload.get("model") or "qwen-2.1-bf16")
    if model in {"qwen-2.1-bf16", "qwen-2.1-q5", "flux2-dev"}:
        return {"ref_applied": True, "ref_mode": "multiref_conditioning", "warnings": warnings}
    if "/" in model:
        index = parse_object(read(file_url(model, "main", "model_index.json"), token))
        cls = str(index.get("_class_name") or "").strip()
        if cls in DIFFUSERS_T2I_ONLY_CLASSES:
            warnings.append({
                "code": "diffusers_t2i_ignores_ref",
                "severity": "warn",
                "message": f"自定义 Diffusers 管线 '{cls}' 不支持参考图输入，参考图可能报错或被忽略",
            })
            return {"ref_applied": False, "ref_mode": "unsupported_pipeline", "warnings": warnings}
        if cls in DIFFUSERS_REF_CAPABLE_CLASSES:
            return {"ref_applied": True, "ref_mode": "pipeline_image", "warnings": warnings}
    return {"ref_applied": True, "ref_mode": "unknown", "warnings": warnings}
