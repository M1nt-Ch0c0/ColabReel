"""Read-only, pre-allocation estimates for Diffusers pipelines. No CUDA, model imports or queue writes."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
import hashlib
import math
import re
from threading import BoundedSemaphore, Lock
import time

from ..colab.diffusion_estimate import (
    DiffusionEstimate,
    EstimateInput,
    Metadata,
    canonical_video_workflow,
    estimate_from_metadata,
)
from ..colab.model_registry import (
    BUILTIN_MODEL_SPECS,
    MODEL_SPECS_BY_ID,
    resolve_model_spec,
    resolve_video_repo,
)
from ..network.routes import ProxyTransport, RouteSnapshot
from . import hub_metadata as hub
from .hf_links import is_repository_id

BUILTINS: dict[str, str] = {spec.id: spec.repo for spec in BUILTIN_MODEL_SPECS}
# Bound both worker concurrency and total queued pending submissions across all callers.
_MAX_WORKERS = 12
_MAX_PENDING = 48
_READERS = ThreadPoolExecutor(max_workers=_MAX_WORKERS, thread_name_prefix="diffusion-metadata")
_PENDING = BoundedSemaphore(_MAX_PENDING)
_MAX_FILES = 48
_MAX_INDEX_ENTRIES = 64
_ESTIMATE_DEADLINE_S = 45.0

_ROLE = {
    "transformer": "denoise",
    "transformer_ref": "denoise",
    "unet": "denoise",
    "denoiser": "denoise",
    "vae": "vae",
    "audio_vae": "vae",
    "text_encoder": "encode",
    "image_encoder": "encode",
    "audio_encoder": "encode",
}
_SKIP_COMPONENTS = frozenset({
    "scheduler",
    "tokenizer",
    "processor",
    "feature_extractor",
    "image_processor",
    "video_processor",
    "guider",
})
_SKIP_COMPONENT_SUFFIXES = (
    "_scheduler",
    "_tokenizer",
    "_processor",
    "_feature_extractor",
    "_guider",
)
_SKIP_CLASS_SUFFIXES = (
    "Scheduler",
    "Tokenizer",
    "TokenizerFast",
    "ImageProcessor",
    "VideoProcessor",
    "FeatureExtractor",
    "Guider",
)
_WEIGHT_FILE_SUFFIXES = (
    ".safetensors",
    ".safetensors.index.json",
    ".bin",
    ".bin.index.json",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".gguf",
    ".msgpack",
    ".h5",
)
_DTYPE_BYTES: dict[str, int] = {
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "BOOL": 1,
}
_SUBFOLDER_SEG_RE = re.compile(r"[A-Za-z0-9_.-]{1,80}")


def _repository(name: str) -> str:
    clean = str(name or "").strip()
    if not is_repository_id(clean):
        raise ValueError("请输入 Hugging Face 扩散模型仓库名（owner/repo）")
    return clean


def _validate_subfolder(raw: str) -> str:
    clean = str(raw or "").strip().strip("/")
    if not clean or "\\" in clean or len(clean) > 160:
        raise ValueError("模型组件路径无效")
    parts = clean.split("/")
    if any(p in {"", ".", ".."} or not _SUBFOLDER_SEG_RE.fullmatch(p) for p in parts):
        raise ValueError("模型组件路径无效")
    return "/".join(parts)


def _weights(header: dict, expected: set[str] | None) -> int | None:
    """Validate safetensors header geometry, exact byte offsets, and supported dtypes."""
    if expected is not None and set(header).difference({"__metadata__"}) != expected:
        return None
    total = 0
    intervals: list[list[int]] = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict):
            return None
        shape, offsets, dtype = tensor.get("shape"), tensor.get("data_offsets"), tensor.get("dtype")
        if (
            not isinstance(shape, list)
            or len(shape) > 12
            or not all(type(n) is int and 0 <= n <= 2**32 for n in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(n) is int and n >= 0 for n in offsets)
        ):
            return None
        size = _DTYPE_BYTES.get(dtype)
        if size is None:
            return None
        elements = math.prod(shape)
        if offsets[1] - offsets[0] != elements * size:
            return None
        intervals.append(offsets)
        # Dense floating weights (F32/F16/BF16) run at 16 bits in our loader; 1-byte quantized
        # weights (F8_E4M3/F8_E5M2/I8/U8) and integer/bool buffers count at stored byte width.
        total += elements * (2 if dtype in ("F16", "BF16", "F32") else size)
    end = 0
    for start, stop in sorted(intervals):
        if start != end:
            return None
        end = stop
    return total or None


def _files_for_stem(files: dict[str, int | None], prefix: str, stem_name: str, config) -> dict[str, set[str] | None]:
    stem = prefix + stem_name
    direct, index = stem + ".safetensors", stem + ".safetensors.index.json"
    if direct in files:
        return {direct: None}
    if index not in files:
        return {}
    mapping = config(index).get("weight_map")
    if not isinstance(mapping, dict):
        return {}
    shards: dict[str, set[str]] = {}
    for tensor, part in mapping.items():
        if (
            not isinstance(part, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}\.safetensors", part)
            or prefix + part not in files
        ):
            return {}
        shards.setdefault(prefix + part, set()).add(tensor)
    return shards


def _files(
    files: dict[str, int | None],
    subfolder: str,
    library: str,
    config,
    modular: bool = False,
) -> dict[str, set[str] | None]:
    """Only the default checkpoint is selected. Tie every sharded tensor to its declared file."""
    prefix = subfolder + "/"
    primary = "diffusion_pytorch_model" if library == "diffusers" else "model"
    found = _files_for_stem(files, prefix, primary, config)
    if found or not modular:
        return found
    fallback = "model" if primary == "diffusion_pytorch_model" else "diffusion_pytorch_model"
    return _files_for_stem(files, prefix, fallback, config)


def _submit_bounded(deadline: float, fn, *args) -> Future:
    remaining = max(0.0, deadline - time.monotonic())
    if not _PENDING.acquire(timeout=remaining):
        raise ValueError("读取模型元数据超时，请稍后重试")

    released = False
    release_lock = Lock()

    def _release_once(_fut: Future | None = None) -> None:
        nonlocal released
        with release_lock:
            if released:
                return
            released = True
        _PENDING.release()

    try:
        fut = _READERS.submit(fn, *args)
    except Exception:
        _release_once()
        raise
    fut.add_done_callback(_release_once)
    return fut


def _resolve(tasks: list[Future], deadline: float) -> list:
    if tasks:
        _, pending = wait(tasks, timeout=max(0.0, deadline - time.monotonic()))
        if pending:
            for task in pending:
                task.cancel()
            raise ValueError("读取模型元数据超时，请稍后重试")
    return [task.result() for task in tasks]


def _info(
    repo: str,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    session_pool: hub.SessionPool | None = None,
    deadline: float | None = None,
) -> tuple[str, dict[str, int | None]]:
    info = hub.parse_object(
        hub.read(
            f"/api/models/{repo}/revision/main?blobs=true",
            token,
            route=route,
            transport=transport,
            session_pool=session_pool,
            deadline=deadline,
        )
    )
    sha = info.get("sha")
    if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}", sha) or not isinstance(info.get("siblings"), list):
        raise ValueError("无法读取仓库元数据，请检查仓库名、访问权限或稍后重试")
    return sha, {
        s["rfilename"]: s.get("size")
        for s in info["siblings"]
        if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
    }


_CACHE: OrderedDict[tuple, tuple[float, Metadata]] = OrderedDict()
_CACHE_LOCK = Lock()


def _metadata(
    repo: str,
    gguf_repo: str,
    gguf_file: str,
    token: str,
    *,
    workflow: str = "",
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Metadata:
    # Never retain a credential, and allow immediate retry of missing headers and configs.
    key = (repo, gguf_repo, gguf_file, workflow, hashlib.sha256(token.encode()).digest())
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and hit[0] > time.monotonic():
            _CACHE.move_to_end(key)
            return hit[1]
    data = _inspect(repo, gguf_repo, gguf_file, token, workflow=workflow, route=route, transport=transport)
    if data.sizes.keys() == data.roles.keys() and all(data.configs.values()):
        with _CACHE_LOCK:
            _CACHE[key] = (time.monotonic() + 180, data)
            if len(_CACHE) > 32:
                _CACHE.popitem(last=False)
    return data


def _is_modular_index(index_name: str, index: dict, pipeline: str) -> bool:
    if index_name == "modular_model_index.json" or pipeline.endswith("ModularPipeline"):
        return True
    blocks_class = index.get("_blocks_class_name")
    if isinstance(blocks_class, str) and blocks_class.strip():
        return True
    return any(
        not name.startswith("_")
        and isinstance(declaration, list)
        and len(declaration) == 3
        and isinstance(declaration[2], dict)
        for name, declaration in index.items()
    )


def _weighted_subfolders(files: dict[str, int | None]) -> frozenset[str]:
    weighted: set[str] = set()
    for path in files:
        if "/" not in path or not path.lower().endswith(_WEIGHT_FILE_SUFFIXES):
            continue
        parent = path.rsplit("/", 1)[0]
        while parent and parent not in weighted:
            weighted.add(parent)
            if "/" not in parent:
                break
            parent = parent.rsplit("/", 1)[0]
    return frozenset(weighted)


def _is_non_weight_component(
    base: str,
    cls_name: str,
    subfolder: str,
    weighted_subfolders: frozenset[str],
) -> bool:
    if subfolder.rstrip("/") in weighted_subfolders:
        return False
    return (
        base in _SKIP_COMPONENTS
        or base.endswith(_SKIP_COMPONENT_SUFFIXES)
        or cls_name.endswith(_SKIP_CLASS_SUFFIXES)
    )


def _parse_component_declaration(name: str, declaration, *, modular: bool) -> tuple[str, str, str] | None:
    if name.startswith("_") or not isinstance(declaration, list):
        return None
    if modular:
        if len(declaration) not in (2, 3) or not declaration[1]:
            return None
        lib = str(declaration[0] or "")
        cls_name = str(declaration[1] or "")
        extra = declaration[2] if len(declaration) == 3 and isinstance(declaration[2], dict) else {}
        raw_sub = extra.get("subfolder")
        subfolder = _validate_subfolder(str(raw_sub)) if isinstance(raw_sub, str) and raw_sub.strip() else name
        return lib, cls_name, subfolder
    if len(declaration) != 2 or not declaration[1]:
        return None
    return str(declaration[0] or ""), str(declaration[1] or ""), name


def _parse_index(
    index_name: str,
    index: dict,
    weighted_subfolders: frozenset[str],
    workflow: str,
) -> tuple[str, bool, dict[str, str], dict[str, str], dict[str, str]]:
    if len(index) > _MAX_INDEX_ENTRIES:
        raise ValueError("模型组件超出预估范围")
    pipeline = index.get("_class_name")
    if not isinstance(pipeline, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,120}(?:Modular)?Pipeline", pipeline):
        raise ValueError("无法识别 Diffusers 管线，请检查仓库权限或模型索引")

    modular = _is_modular_index(index_name, index, pipeline)
    has_both_h3_denoisers = "transformer" in index and "transformer_ref" in index
    preferred_h3_denoiser = "transformer_ref" if workflow == "ref2va" else "transformer"

    roles: dict[str, str] = {}
    libraries: dict[str, str] = {}
    subfolders: dict[str, str] = {}

    for name, declaration in index.items():
        parsed = _parse_component_declaration(name, declaration, modular=modular)
        if parsed is None:
            continue
        lib, cls_name, subfolder = parsed
        base = re.sub(r"_\d+$", "", name)
        if _is_non_weight_component(base, cls_name, subfolder, weighted_subfolders):
            continue
        if has_both_h3_denoisers and name in ("transformer", "transformer_ref") and name != preferred_h3_denoiser:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_]{1,64}", name) or len(roles) >= 12:
            raise ValueError("模型组件超出预估范围")
        role = _ROLE.get(base, "other")
        if role == "denoise":
            if lib == "transformers" or (not modular and lib != "diffusers"):
                raise ValueError("需要由 Diffusers 声明的扩散去噪器")
            if modular and lib != "diffusers" and "transformer" not in cls_name.lower() and "unet" not in cls_name.lower():
                raise ValueError("需要由 Diffusers 声明的扩散去噪器")
        roles[name] = role
        libraries[name] = lib
        subfolders[name] = subfolder

    if "denoise" not in roles.values():
        raise ValueError("未找到扩散去噪器，无法预估该仓库")
    return pipeline, modular, roles, libraries, subfolders


def _inspect(
    repo: str,
    gguf_repo: str,
    gguf_file: str,
    token: str,
    *,
    workflow: str = "",
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Metadata:
    active_route = hub.resolve_route(route=route, transport=transport)
    with hub.session_pool(route=active_route) as pool:
        read_deadline: float | None = None
        revision, files = _info(repo, token, route=active_route, session_pool=pool)

        def config(name: str) -> dict:
            path = hub.file_url(repo, revision, name)
            if name not in files:
                return {}
            first = hub.read_detailed(
                path,
                token,
                route=active_route,
                session_pool=pool,
                deadline=read_deadline,
            )
            if first.ok:
                return hub.parse_object(first.data)
            if first.transient and (read_deadline is None or time.monotonic() < read_deadline):
                retry = hub.read_detailed(
                    path,
                    token,
                    route=active_route,
                    session_pool=pool,
                    deadline=read_deadline,
                )
                return hub.parse_object(retry.data)
            return {}

        candidates = [name for name in ("model_index.json", "modular_model_index.json") if name in files]
        if not candidates:
            raise ValueError(
                "需要包含 model_index.json 或 modular_model_index.json 的 Diffusers 扩散管线，单文件或独立语言模型暂不支持"
            )

        weighted_subfolders = _weighted_subfolders(files)
        parsed_index: tuple[str, bool, dict[str, str], dict[str, str], dict[str, str]] | None = None
        last_error: ValueError | None = None
        for index_name in candidates:
            try:
                parsed_index = _parse_index(index_name, config(index_name), weighted_subfolders, workflow)
                break
            except ValueError as exc:
                last_error = exc
        if parsed_index is None:
            assert last_error is not None
            raise last_error

        pipeline, modular, roles, libraries, subfolders = parsed_index
        notes: list[str] = []

        sizes: dict[str, int] = {}
        if gguf_repo:
            if "transformer" not in libraries:
                raise ValueError("该管线没有可替换的去噪器")
            gguf_rev, ggufs = _info(gguf_repo, token, route=active_route, session_pool=pool)
            size = ggufs.get(gguf_file)
            if not gguf_file.endswith(".gguf") or type(size) is not int or size <= 0:
                raise ValueError("未找到所选 GGUF 文件的大小，无法预估")
            sizes["transformer"] = size
            del libraries["transformer"]
            notes.append(f"去噪器按 {gguf_repo}@{gguf_rev[:8]} 的 {gguf_file} 文件大小近似，未计解量化缓冲。")

        deadline = time.monotonic() + _ESTIMATE_DEADLINE_S
        read_deadline = deadline
        config_tasks = [_submit_bounded(deadline, config, subfolders[name] + "/config.json") for name in roles]
        file_tasks = [
            _submit_bounded(deadline, _files, files, subfolders[name], lib, config, modular)
            for name, lib in libraries.items()
        ]
        configs = dict(zip(roles, _resolve(config_tasks, deadline)))
        parts = dict(zip(libraries, _resolve(file_tasks, deadline)))
        if sum(map(len, parts.values())) > _MAX_FILES:
            raise ValueError("分片过多，无法在元数据读取预算内完成预估")

        def measure(file: str, expected: set[str] | None) -> int | None:
            header, res = hub.safetensors_header_detailed(
                repo,
                revision,
                file,
                token,
                route=active_route,
                session_pool=pool,
                deadline=deadline,
            )
            if not header and res.transient and time.monotonic() < deadline:
                header, _ = hub.safetensors_header_detailed(
                    repo,
                    revision,
                    file,
                    token,
                    route=active_route,
                    session_pool=pool,
                    deadline=deadline,
                )
            return _weights(header, expected)

        tasks = {
            file: _submit_bounded(deadline, measure, file, expected)
            for group in parts.values()
            for file, expected in group.items()
        }
        measured = dict(zip(tasks, _resolve(list(tasks.values()), deadline)))
        for name, group in parts.items():
            values = [measured[f] for f in group]
            if values and all(values):
                sizes[name] = sum(values)
            else:
                notes.append(f"{name} 缺少完整的默认权重头，或使用了暂不支持的精度。")
        return Metadata(revision, pipeline, roles, configs, sizes, tuple(notes))


def estimate(
    params: EstimateInput,
    token: str = "",
    *,
    workflow: str | None = None,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> DiffusionEstimate:
    if params.mode == "video":
        repo = _repository(resolve_video_repo(params.model))
        gguf = False
        gguf_repo = ""
        gguf_file = ""
    else:
        spec = resolve_model_spec(params.model, mode="image")
        repo = _repository(spec.repo if spec is not None else params.model)
        gguf = params.model == "qwen-2.1-q5"
        q5 = MODEL_SPECS_BY_ID["qwen-2.1-q5"]
        gguf_repo = _repository(params.gguf_repo or q5.gguf_default_repo) if gguf else ""
        gguf_file = (params.gguf_file or q5.gguf_default_file) if gguf else ""
    active_workflow = (
        canonical_video_workflow(workflow or params.workflow)
        if params.mode == "video"
        else ""
    )
    meta = _metadata(
        repo,
        gguf_repo,
        gguf_file,
        token,
        workflow=active_workflow,
        route=route,
        transport=transport,
    )
    return estimate_from_metadata(params, repo, meta)
