"""Compare adapter metadata with the selected denoiser without reading any tensor data."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import re
import time
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError as TransportError

from .catalog import COMFY_BUILTIN_PRESETS
from .parameters import image_engine, normalize_loras, parse_model_link, validate_image_model


HUB = "https://huggingface.co"
MAX_JSON = 512 * 1024
MAX_HEADER = 2 * 1024 * 1024
QWEN21 = "Qwen-Image 2.1"
QWEN = "Qwen-Image"
FLUX1 = "FLUX.1"
FLUX2 = "FLUX.2"
H3 = "MiniMax-H3"
# The last number is the input width of the denoiser's double-stream attn.to_q.
MODELS = {
    "qwen/qwen-image-2.1": (QWEN21, 4096),
    "qwen/qwen-image": (QWEN, 3072),
    "qwen/qwen-image-edit": (QWEN, 3072),
    "black-forest-labs/flux.1-dev": (FLUX1, 3072),
    "black-forest-labs/flux.1-schnell": (FLUX1, 3072),
    "black-forest-labs/flux.2-dev": (FLUX2, 6144),
    "black-forest-labs/flux.2-klein-4b": (FLUX2, 3072),
    "minimaxai/minimax-h3": (H3, 5376),
    "stabilityai/stable-diffusion-xl-base-1.0": ("SDXL", None),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": ("SD 1.x", None),
    "runwayml/stable-diffusion-v1-5": ("SD 1.x", None),
}
BUILTINS = {"qwen-2.1-bf16": "qwen/qwen-image-2.1", "qwen-2.1-q5": "qwen/qwen-image-2.1",
            "flux2-dev": "black-forest-labs/flux.2-dev"}
QWEN_COMFY_DENOISERS = {parse_model_link(p["diffusion"])["url"] for p in COMFY_BUILTIN_PRESETS
                        if p["template"] == "qwen-image-2.1"}
ARCHITECTURES = {
    "QwenImage21Transformer2DModel": QWEN21, "QwenImageTransformer2DModel": QWEN,
    "FluxTransformer2DModel": FLUX1, "Flux2Transformer2DModel": FLUX2, "MiniMaxH3Transformer3DModel": H3,
}
# Exact values of structured architecture/training fields, never fragments of filenames.
DECLARATIONS = {
    "qwen-image-2.1": QWEN21, "qwen_image_2.1": QWEN21, "qwen_image": QWEN,
    "qwen-image": QWEN, "flux-1-dev": FLUX1, "flux-1-schnell": FLUX1, "flux.1-dev": FLUX1, "flux.1-schnell": FLUX1, "flux1": FLUX1,
    "flux.2-dev": FLUX2, "minimax-h3": H3, "sdxl_base_v1-0": "SDXL",
    "stable-diffusion-xl-v1-base": "SDXL", "sd_v1": "SD 1.x", "stable-diffusion-v1": "SD 1.x",
}
QUERY_A = re.compile(r"(?:transformer\.)?transformer_blocks\.\d+\.attn\.to_q\.(?:lora_A|lora_down)\.weight")
QWEN_GATE = re.compile(r"(?:transformer\.)?transformer_blocks\.\d+\.img_mlp\.gate_layer")
H3_QKV = re.compile(r"(?:(?:model\.)?diffusion_model\.)?blocks\.\d+\.attn\.qkv_proj")
LORA_A = re.compile(r"(.+)\.(lora_A|lora_down)(\.default)?\.weight")


class LoraMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    repo: str = ""
    family: str = ""
    width: int | None = None
    template_only: bool = False


@dataclass(frozen=True)
class Adapter:
    file: str
    revision: str
    # Pairs of (source field, declared base model or architecture)
    bases: tuple[tuple[str, str], ...] = ()
    signatures: tuple[tuple[str, str], ...] = ()
    query_widths: tuple[int, ...] = ()
    note: str = ""
    text_only: bool = False


def _read(path, token, start=None, end=None):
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
                        or not re.fullmatch(rf"bytes {start}-{end}/\d+", r.headers.get("Content-Range", ""))):
                    return None
                data = r.raw.read(end - start + 1)
                return data if len(data) == end - start + 1 else None
            if r.status_code != 200:
                return None
            data = r.raw.read(MAX_JSON + 1, decode_content=True)
            return data if len(data) <= MAX_JSON else None
    except (requests.RequestException, TransportError, OSError, EOFError):
        return None


def _object(data):
    try:
        value = json.loads(data) if data else None
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError, UnicodeError):
        return {}


def _file_url(repo, revision, file):
    return f"/{quote(repo, safe='/')}/resolve/{quote(revision, safe='')}/{quote(file, safe='/')}"


def _header(repo, revision, file, token):
    path = _file_url(repo, revision, file)
    prefix = _read(path, token, 0, 7)
    size = int.from_bytes(prefix, "little") if prefix else 0
    if 2 <= size <= MAX_HEADER:
        return _object(_read(path, token, 8, 7 + size))
    return {}


def _family(base):
    value = base.lower().removesuffix("/lora")
    return MODELS.get(value, ("", None))[0] or DECLARATIONS.get(value, "") or ARCHITECTURES.get(base, "")


def _strings(value):
    values = value if isinstance(value, list) else [value]
    return [s.strip() for s in values if isinstance(s, str) and 0 < len(s.strip()) <= 160]


@lru_cache(maxsize=64)
def _repo_info(repo, revision, token, epoch):
    return _object(_read(f"/api/models/{quote(repo, safe='/')}/revision/{quote(revision, safe='')}", token))


def _files(info):
    return [s["rfilename"] for s in info.get("siblings") or []
            if isinstance(s, dict) and isinstance(s.get("rfilename"), str)]


def list_files(row, token):
    info = _repo_info(row["repo_id"], row.get("revision", "main"), token, int(time.monotonic() // 180))
    if not info:
        raise ValueError("无法读取 Hugging Face 权重列表，请检查仓库、分支和访问权限")
    return sorted(f for f in _files(info) if f.endswith(".safetensors"))


def _tensor_evidence(head):
    keys = [k for k in head if k != "__metadata__"]
    widths = set()
    signatures = set()
    for k in keys:
        props = head[k]
        shape = props.get("shape") if isinstance(props, dict) else None
        if not isinstance(shape, list) or len(shape) != 2 or not all(type(n) is int and n > 0 for n in shape):
            continue
        if QUERY_A.fullmatch(k):
            widths.add(shape[1])
        # A fused QKV name alone is shared by many transformers. Both matrices
        # must describe this architecture's specific input, output and rank.
        match = LORA_A.fullmatch(k)
        if match:
            mod, down, adapter_name = match.groups()
            up = "lora_B" if down == "lora_A" else "lora_up"
            partner = head.get(f"{mod}.{up}{adapter_name or ''}.weight")
            out = partner.get("shape") if isinstance(partner, dict) else None
            if QWEN_GATE.fullmatch(mod) and shape[1] == 4096 and out == [12288, shape[0]]:
                signatures.add(("img_mlp.gate_layer 4096→12288", "qwen/qwen-image-2.1"))
            if H3_QKV.fullmatch(mod) and shape[1] == 5376 and out == [21504, shape[0]]:
                signatures.add(("blocks.attn.qkv_proj 5376→21504", "minimaxai/minimax-h3"))
    text_only = bool(keys) and all(k.startswith(("text_encoder.", "text_encoder_2.", "lora_te_", "lora_te1_", "lora_te2_")) for k in keys)
    return tuple(sorted(signatures)), tuple(sorted(widths)), text_only


@lru_cache(maxsize=128)
def _adapter(repo, revision, file, comfy, token, epoch):
    info = _repo_info(repo, revision, token, epoch)
    sha = info.get("sha")
    pin = sha if isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) else revision
    files = _files(info)
    weights = [f for f in files if f.endswith(".safetensors")]
    if not file:
        candidates = weights
        if len(weights) > 1 and not comfy:
            # Mirror Diffusers' _best_guess_weight_name before pinning the actual
            # file. Names select a file here; its own metadata supplies the verdict.
            candidates = [f for f in weights if not any(tag in f for tag in ("scheduler", "optimizer", "checkpoint"))]
            standard = [f for f in candidates if f.endswith("pytorch_lora_weights.safetensors")]
            candidates = standard or candidates
        if not candidates:
            return Adapter("", pin, note="无法确认仓库中的默认权重文件")
        file = candidates[0]
    head = _header(repo, pin, file, token) if file.endswith(".safetensors") else {}
    meta = head.get("__metadata__") or {}
    bases = []
    if isinstance(meta, dict):
        for field in ("modelspec.architecture", "ss_base_model_version", "base_model", "base_model_name_or_path"):
            bases.extend((field, s) for s in _strings(meta.get(field)))
    signatures, widths, text_only = _tensor_evidence(head)
    folder, _, name = file.rpartition("/")
    config = (folder + "/" if folder else "") + "adapter_config.json"
    if config in files and name in {"adapter_model.safetensors", "adapter_model.bin"}:
        cfg = _object(_read(_file_url(repo, pin, config), token))
        bases.extend(("adapter_config.base_model_name_or_path", s) for s in _strings(cfg.get("base_model_name_or_path")))
    # A repository card describes the repository as a whole. A multi-model collection
    # can contain unrelated files, so only use card evidence for a single weight.
    card = info.get("cardData")
    if weights == [file] and isinstance(card, dict):
        bases.extend(("模型卡 base_model", s) for s in _strings(card.get("base_model")))
    note = "权重头与基础模型声明不足" if head else "无法取得可核对的权重头或基础模型声明"
    return Adapter(file, pin, tuple(dict.fromkeys(bases)), signatures, widths, note, text_only)


@lru_cache(maxsize=64)
def _custom_target(repo, rev, token, epoch):
    cfg = _object(_read(_file_url(repo, rev, "transformer/config.json"), token))
    family = ARCHITECTURES.get(str(cfg.get("_class_name")), "")
    width = cfg.get("hidden_size")
    if not width and all(type(cfg.get(k)) is int for k in ("num_attention_heads", "attention_head_dim")):
        width = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    return Target(repo, family, width if family and type(width) is int and width > 0 else None)


@lru_cache(maxsize=64)
def _comfy_target(repo, revision, file, token, epoch):
    if not file.endswith(".safetensors"):
        return Target()
    head = _header(repo, revision, file, token)
    metadata = head.get("__metadata__")
    if isinstance(metadata, dict):
        family = _family(str(metadata.get("modelspec.architecture", "")))
        if family:
            return Target("", family)
    for prefix in ("", "model.diffusion_model.", "diffusion_model.", "transformer."):
        for layer, shape, family in (("transformer_blocks.0.img_mlp.gate_layer.weight", [12288, 4096], QWEN21),
                                     ("blocks.0.attn.qkv_proj.weight", [21504, 5376], H3)):
            tensor = head.get(prefix + layer)
            if isinstance(tensor, dict) and tensor.get("shape") == shape:
                return Target("", family, shape[1])
    return Target()


def _target(job, token, epoch):
    if job.get("mode") == "video":
        repo = "minimaxai/minimax-h3"
    elif image_engine(job) == "comfyui":
        comfy = job["comfy"] if isinstance(job.get("comfy"), dict) else {}
        try:
            spec = parse_model_link(comfy.get("diffusion") or job.get("diffusion"))
        except ValueError:
            spec = {}
        repo = str(spec.get("repo_id") or "").lower()
        if repo in MODELS:
            return Target(repo, *MODELS[repo])
        if spec.get("url") in QWEN_COMFY_DENOISERS:
            return Target("", QWEN21, 4096)
        if repo:
            selected = _comfy_target(spec["repo_id"], spec["revision"], spec["filename"], token, epoch)
            if selected.family:
                return selected
        # QwenImage21Cache requires Qwen 2.1. This can rule out another family,
        # but selecting the template cannot certify the user's custom denoiser.
        if (comfy.get("template") or job.get("comfy_template") or "qwen-image-2.1") == "qwen-image-2.1":
            return Target("", QWEN21, 4096, template_only=True)
        return Target()
    else:
        repo = validate_image_model(job.get("model"))
    repo = BUILTINS.get(repo, repo)
    if repo.lower() in MODELS:
        return Target(repo.lower(), *MODELS[repo.lower()])
    return _custom_target(repo, "main", token, epoch)


def _verdict(target, adapter, comfy):
    if comfy and adapter.text_only:
        return "mismatch", "所选权重只包含文本编码器层，ComfyUI 的 LoRA 节点只挂载扩散模型"
    selected = target.family + (" 模板" if target.template_only else "")
    if target.width and any(w != target.width for w in adapter.query_widths):
        return "mismatch", f"attn.to_q 输入维度为 {', '.join(map(str, adapter.query_widths))}，当前 {selected} 需要 {target.width}"
    for layer, base in adapter.signatures:
        family = _family(base)
        if target.family and family != target.family:
            return "mismatch", f"{layer} 对应 {family} 的层结构，当前选择为 {selected}"
    claims = [(src, base, _family(base)) for src, base in (*adapter.signatures, *adapter.bases)]
    families = {family for _, _, family in claims if family}
    if len(families) > 1:
        return "unknown", "基础模型声明相互冲突：" + "、".join(sorted(families))
    exact = next(((src, base) for src, base, _ in claims if target.repo and base.lower() == target.repo.lower()), None)
    if exact:
        return "compatible", f"{exact[0]} 指向当前基础模型 {exact[1]}"
    if not target.family:
        return "unknown", "无法确定所选扩散模型的架构"
    known = next(((src, base, family) for src, base, family in claims if family), None)
    if known:
        src, base, family = known
        # Ambiguous lists can also include an unrecognized but compatible base.
        if family != target.family and all(f for _, _, f in claims):
            return "mismatch", f"{src} 指向 {family}，当前选择为 {selected}"
        if family == target.family:
            if target.template_only:
                return "unknown", f"LoRA 声明与 {selected} 一致，所选扩散权重的架构尚未确认"
            if family == FLUX2:
                declared_widths = {MODELS.get(b.lower(), ("", None))[1] for _, b, _ in claims}
                if target.width and None not in declared_widths and target.width not in declared_widths:
                    return "mismatch", f"{src} 声明的 FLUX.2 变体与当前模型的 {target.width} 维查询层不匹配"
                if not (target.width and adapter.query_widths == (target.width,)):
                    return "unknown", "同属 FLUX.2，尚未确认当前变体的层维度"
            return "compatible", f"{src} 与当前 {target.family} 架构匹配"
    return "unknown", adapter.note or "缺少可核对的架构证据"


def inspect_loras(job, token):
    rows = normalize_loras(job.get("loras"))
    if not rows:
        return []
    epoch = int(time.monotonic() // 180)
    target = _target(job, token, epoch)
    comfy = job.get("mode") != "video" and image_engine(job) == "comfyui"
    checks = []
    for row in rows:
        adapter = _adapter(row["repo_id"], row.get("revision", "main"), row["weight_name"], comfy, token, epoch)
        state, reason = _verdict(target, adapter, comfy)
        checks.append({"status": state, "reason": reason, "repo_id": row["repo_id"],
                       "weight_name": adapter.file, "revision": adapter.revision})
    return checks
