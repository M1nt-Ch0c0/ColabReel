"""Read-only, pre-allocation estimates for Diffusers pipelines. No CUDA, model imports or queue writes."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import math
import re
from threading import Lock
import time

from ..colab.diffusion_estimate import DiffusionEstimate, EstimateInput, Metadata, estimate_from_metadata
from . import hub_metadata as hub
from .parameters import REPO_RE


BUILTINS = {"qwen-2.1-bf16": "Qwen/Qwen-Image-2.1", "qwen-2.1-q5": "Qwen/Qwen-Image-2.1",
            "flux2-dev": "black-forest-labs/FLUX.2-dev"}
# Bound both the number of network requests per preview and concurrent reads across all callers.
_READERS = ThreadPoolExecutor(max_workers=5, thread_name_prefix="diffusion-metadata")
_MAX_FILES = 48
_ROLE = {"transformer": "denoise", "unet": "denoise", "denoiser": "denoise", "vae": "vae",
         "text_encoder": "encode", "image_encoder": "encode", "audio_encoder": "encode"}


def _repository(name):
    if not REPO_RE.fullmatch(name) or any(p in {".", ".."} for p in name.split("/")):
        raise ValueError("请输入 Hugging Face 扩散模型仓库名（owner/repo）")
    return name


def _weights(header, expected):
    """Dense floating parameters are cast to 16 bits by our loader. Reject opaque/packed layouts."""
    if expected is not None and set(header).difference({"__metadata__"}) != expected:
        return None
    total = 0
    intervals = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict):
            return None
        shape, offsets, dtype = tensor.get("shape"), tensor.get("data_offsets"), tensor.get("dtype")
        if (not isinstance(shape, list) or len(shape) > 12 or
                not all(type(n) is int and 0 <= n <= 2**32 for n in shape) or
                not isinstance(offsets, list) or len(offsets) != 2 or
                not all(type(n) is int and n >= 0 for n in offsets)):
            return None
        if dtype not in ("F16", "BF16", "F32", "I64", "I32", "BOOL"):
            return None
        elements = math.prod(shape)
        size = {"F16": 2, "BF16": 2, "F32": 4, "I64": 8, "I32": 4, "BOOL": 1}[dtype]
        if offsets[1] - offsets[0] != elements * size:
            return None
        intervals.append(offsets)
        total += elements * (2 if dtype in ("F16", "BF16", "F32") else size)
    end = 0
    for start, stop in sorted(intervals):
        if start != end:
            return None
        end = stop
    return total or None


def _files(files, name, library, config):
    """Only the default checkpoint is selected. Tie every sharded tensor to its declared file."""
    prefix = name + "/"
    stem = prefix + ("diffusion_pytorch_model" if library == "diffusers" else "model")
    direct, index = stem + ".safetensors", stem + ".safetensors.index.json"
    if direct in files:
        return {direct: None}
    if index not in files:
        return {}
    mapping = config(index).get("weight_map")
    if not isinstance(mapping, dict):
        return {}
    shards = {}
    for tensor, part in mapping.items():
        if (not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}\.safetensors", part)
                or prefix + part not in files):
            return {}
        shards.setdefault(prefix + part, set()).add(tensor)
    return shards


def _resolve(tasks, deadline):
    if tasks:
        _, pending = wait(tasks, timeout=max(0, deadline - time.monotonic()))
        if pending:
            for task in pending:
                task.cancel()
            raise ValueError("读取模型元数据超时，请稍后重试")
    return [task.result() for task in tasks]


def _info(repo, token):
    info = hub.parse_object(hub.read(f"/api/models/{repo}/revision/main?blobs=true", token))
    sha = info.get("sha")
    if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha) or not isinstance(info.get("siblings"), list):
        raise ValueError("无法读取仓库元数据，请检查仓库名、访问权限或稍后重试")
    return sha, {s["rfilename"]: s.get("size") for s in info["siblings"]
                 if isinstance(s, dict) and isinstance(s.get("rfilename"), str)}


_CACHE: OrderedDict[tuple, tuple[float, Metadata]] = OrderedDict()
_CACHE_LOCK = Lock()


def _metadata(repo, gguf_repo, gguf_file, token):
    # Never retain a credential, and allow immediate retry of missing headers and configs.
    key = (repo, gguf_repo, gguf_file, hashlib.sha256(token.encode()).digest())
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and hit[0] > time.monotonic():
            _CACHE.move_to_end(key)
            return hit[1]
    data = _inspect(repo, gguf_repo, gguf_file, token)
    if data.sizes.keys() == data.roles.keys() and all(data.configs.values()):
        with _CACHE_LOCK:
            _CACHE[key] = (time.monotonic() + 180, data)
            if len(_CACHE) > 32:
                _CACHE.popitem(last=False)
    return data


def _inspect(repo, gguf_repo, gguf_file, token):
    revision, files = _info(repo, token)

    def config(name):
        path = hub.file_url(repo, revision, name)
        if name not in files:
            return {}
        return hub.parse_object(hub.read(path, token) or hub.read(path, token))

    if "model_index.json" not in files:
        raise ValueError("需要包含 model_index.json 的 Diffusers 扩散管线，单文件或独立语言模型暂不支持")
    index = config("model_index.json")
    pipeline = index.get("_class_name")
    if not isinstance(pipeline, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,120}Pipeline", pipeline):
        raise ValueError("无法识别 Diffusers 管线，请检查仓库权限或模型索引")
    roles, libraries, notes = {}, {}, []
    for name, declaration in index.items():
        if name.startswith("_") or not isinstance(declaration, list) or len(declaration) != 2 or not declaration[1]:
            continue
        base = re.sub(r"_\d+$", "", name)
        if base in ("scheduler", "tokenizer", "processor", "feature_extractor", "image_processor", "video_processor"):
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_]{1,64}", name) or len(roles) >= 12:
            raise ValueError("模型组件超出预估范围")
        roles[name] = _ROLE.get(base, "other")
        if roles[name] == "denoise" and declaration[0] != "diffusers":
            raise ValueError("需要由 Diffusers 声明的扩散去噪器")
        libraries[name] = declaration[0]
    if "denoise" not in roles.values():
        raise ValueError("未找到扩散去噪器，无法预估该仓库")
    sizes = {}
    if gguf_repo:
        if "transformer" not in libraries:
            raise ValueError("该管线没有可替换的去噪器")
        gguf_rev, ggufs = _info(gguf_repo, token)
        size = ggufs.get(gguf_file)
        if not gguf_file.endswith(".gguf") or type(size) is not int or size <= 0:
            raise ValueError("未找到所选 GGUF 文件的大小，无法预估")
        sizes["transformer"] = size
        del libraries["transformer"]
        notes.append(f"去噪器按 {gguf_repo}@{gguf_rev[:8]} 的 {gguf_file} 文件大小近似，未计解量化缓冲。")
    deadline = time.monotonic() + 30
    config_tasks = [_READERS.submit(config, name + "/config.json") for name in roles]
    file_tasks = [_READERS.submit(_files, files, name, lib, config) for name, lib in libraries.items()]
    configs = dict(zip(roles, _resolve(config_tasks, deadline)))
    parts = dict(zip(libraries, _resolve(file_tasks, deadline)))
    if sum(map(len, parts.values())) > _MAX_FILES:
        raise ValueError("分片过多，无法在元数据读取预算内完成预估")

    def measure(file, expected):
        header = hub.safetensors_header(repo, revision, file, token)
        if not header and time.monotonic() < deadline:
            header = hub.safetensors_header(repo, revision, file, token)
        return _weights(header, expected)

    tasks = {file: _READERS.submit(measure, file, expected)
             for group in parts.values() for file, expected in group.items()}
    measured = dict(zip(tasks, _resolve(list(tasks.values()), deadline)))
    for name, group in parts.items():
        values = [measured[f] for f in group]
        if values and all(values):
            sizes[name] = sum(values)
        else:
            notes.append(f"{name} 缺少完整的默认权重头，或使用了暂不支持的精度。")
    return Metadata(revision, pipeline, roles, configs, sizes, tuple(notes))


def estimate(params: EstimateInput, token: str = "") -> DiffusionEstimate:
    repo = _repository(BUILTINS.get(params.model, params.model))
    gguf = params.model == "qwen-2.1-q5"
    gguf_repo = _repository(params.gguf_repo or "unsloth/Qwen-Image-2.1-GGUF") if gguf else ""
    gguf_file = (params.gguf_file or "qwen-image-2.1-Q5_K_M.gguf") if gguf else ""
    meta = _metadata(repo, gguf_repo, gguf_file, token)
    return estimate_from_metadata(params, repo, meta)
