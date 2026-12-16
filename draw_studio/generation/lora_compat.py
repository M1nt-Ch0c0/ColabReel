"""Compare adapter metadata with the selected denoiser without reading any tensor data."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import re
from threading import Lock
import time
from typing import Any
from urllib.parse import quote

from ..colab.model_registry import (
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_VIDEO_MODEL_ID,
    FLUX1_FAMILY,
    FLUX2_FAMILY,
    H3_FAMILY,
    IMAGE_MODEL_SPECS,
    KNOWN_REPO_ARCHITECTURES,
    MODEL_SPECS_BY_ID,
    QWEN21_FAMILY,
    QWEN_FAMILY,
    SD1_FAMILY,
    SDXL_FAMILY,
    TRANSFORMER_CLASS_FAMILIES,
    resolve_video_repo,
)
from ..network.routes import ProxyTransport, RouteSnapshot
from . import hub_metadata as hub
from .catalog import COMFY_BUILTIN_PRESETS
from .parameters import image_engine, normalize_loras, parse_model_link, validate_image_model

QWEN21 = QWEN21_FAMILY
QWEN = QWEN_FAMILY
FLUX1 = FLUX1_FAMILY
FLUX2 = FLUX2_FAMILY
H3 = H3_FAMILY
SD3 = "SD 3"

_QWEN21_SPEC = MODEL_SPECS_BY_ID[DEFAULT_IMAGE_MODEL_ID]
_H3_SPEC = MODEL_SPECS_BY_ID[DEFAULT_VIDEO_MODEL_ID]
_QWEN21_WIDTH = _QWEN21_SPEC.query_width or 4096
_QWEN21_GATE_OUT = _QWEN21_SPEC.gate_output_width or 12288
_H3_WIDTH = _H3_SPEC.query_width or 5376
_H3_FUSED_QKV = _H3_SPEC.fused_qkv_width or 21504

MODELS: dict[str, tuple[str, int | None]] = dict(KNOWN_REPO_ARCHITECTURES)
BUILTINS: dict[str, str] = {spec.id: spec.repo.lower() for spec in IMAGE_MODEL_SPECS}
QWEN_COMFY_DENOISERS = {
    parse_model_link(p["diffusion"])["url"]
    for p in COMFY_BUILTIN_PRESETS
    if p["template"] == "qwen-image-2.1"
}
ARCHITECTURES: dict[str, str] = {
    **TRANSFORMER_CLASS_FAMILIES,
    "SD3Transformer2DModel": SD3,
}
# Exact values of structured architecture/training fields, never fragments of filenames.
DECLARATIONS = {
    "qwen-image-2.1": QWEN21,
    "qwen_image_2.1": QWEN21,
    "qwen_image": QWEN,
    "qwen-image": QWEN,
    "flux-1-dev": FLUX1,
    "flux-1-schnell": FLUX1,
    "flux.1-dev": FLUX1,
    "flux.1-schnell": FLUX1,
    "flux1": FLUX1,
    "flux.2": FLUX2,
    "flux2": FLUX2,
    "flux.2-dev": FLUX2,
    "flux.2-klein-4b": FLUX2,
    "minimax-h3": H3,
    "sd3": SD3,
    "sd3.5": SD3,
    "stable-diffusion-3": SD3,
    "sdxl_base_v1-0": SDXL_FAMILY,
    "stable-diffusion-xl-v1-base": SDXL_FAMILY,
    "sd_v1": SD1_FAMILY,
    "stable-diffusion-v1": SD1_FAMILY,
}
QUERY_A = re.compile(r"(?:transformer\.)?transformer_blocks\.\d+\.attn\.to_q\.(?:lora_A|lora_down)\.weight")
QWEN_GATE = re.compile(r"(?:transformer\.)?transformer_blocks\.\d+\.img_mlp\.gate_layer")
H3_QKV = re.compile(r"(?:(?:model\.)?diffusion_model\.)?blocks\.\d+\.attn\.qkv_proj")
LORA_A = re.compile(r"(.+)\.(lora_A|lora_down)(\.default)?\.weight")
_NON_LORA_TAGS = ("scheduler", "optimizer", "checkpoint")
_CACHE_TTL_S = 180.0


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


def _token_digest(token: str) -> bytes:
    return hashlib.sha256((token or "").encode("utf-8")).digest()


class _TTLCache:
    """Bounded thread-safe TTL cache storing SHA-256 credential digests, never plaintext tokens."""

    def __init__(self, maxsize: int, ttl_s: float = _CACHE_TTL_S) -> None:
        self._maxsize = maxsize
        self._ttl_s = ttl_s
        self._lock = Lock()
        self._entries: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False, None
            expires_at, value = entry
            if expires_at <= now:
                self._entries.pop(key, None)
                return False, None
            self._entries.move_to_end(key)
            return True, value

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl_s, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def keys_snapshot(self) -> list[tuple[Any, ...]]:
        with self._lock:
            return list(self._entries.keys())


class _CachedCall:
    def __init__(self, fn, maxsize: int, ttl_s: float = _CACHE_TTL_S) -> None:
        self._fn = fn
        self._cache = _TTLCache(maxsize, ttl_s)

    def __call__(self, *args, **kwargs):
        return self._fn(self._cache, *args, **kwargs)

    def cache_clear(self) -> None:
        self._cache.clear()


def _family(base: str) -> str:
    value = base.lower().removesuffix("/lora")
    return MODELS.get(value, ("", None))[0] or DECLARATIONS.get(value, "") or ARCHITECTURES.get(base, "")


def _strings(value) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [s.strip() for s in values if isinstance(s, str) and 0 < len(s.strip()) <= 160]


def _repo_info_impl(
    cache: _TTLCache,
    repo: str,
    revision: str,
    token: str,
    _epoch: int = 0,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> dict:
    key = (repo, revision, _token_digest(token))
    hit, value = cache.get(key)
    if hit:
        return value
    res = hub.read_detailed(
        f"/api/models/{quote(repo, safe='/')}/revision/{quote(revision, safe='')}",
        token,
        route=route,
        transport=transport,
    )
    info = hub.parse_object(res.data)
    # Never cache transient failures, timeouts, or empty unavailable responses.
    if res.ok and info and not res.transient:
        cache.set(key, info)
    return info


_repo_info = _CachedCall(_repo_info_impl, maxsize=64)


def _files(info: dict) -> list[str]:
    return [
        s["rfilename"]
        for s in info.get("siblings") or []
        if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
    ]


def list_files(
    row: dict,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> list[str]:
    info = _repo_info(row["repo_id"], row.get("revision", "main"), token, route=route, transport=transport)
    if not info:
        raise ValueError("无法读取 Hugging Face 权重列表，请检查仓库、分支和访问权限")
    return sorted(f for f in _files(info) if f.endswith(".safetensors"))


def _tensor_evidence(head: dict):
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
            if QWEN_GATE.fullmatch(mod) and shape[1] == _QWEN21_WIDTH and out == [_QWEN21_GATE_OUT, shape[0]]:
                signatures.add((f"img_mlp.gate_layer {_QWEN21_WIDTH}→{_QWEN21_GATE_OUT}", "qwen/qwen-image-2.1"))
            if H3_QKV.fullmatch(mod) and shape[1] == _H3_WIDTH and out == [_H3_FUSED_QKV, shape[0]]:
                signatures.add((f"blocks.attn.qkv_proj {_H3_WIDTH}→{_H3_FUSED_QKV}", "minimaxai/minimax-h3"))
    text_only = bool(keys) and all(
        k.startswith(("text_encoder.", "text_encoder_2.", "lora_te_", "lora_te1_", "lora_te2_")) for k in keys
    )
    return tuple(sorted(signatures)), tuple(sorted(widths)), text_only


def _select_weight_file(weights: list[str], *, comfy: bool) -> str:
    candidates = weights
    if len(weights) > 1:
        # Apply non-LoRA file filtering consistently for both Diffusers and ComfyUI auto-selection.
        candidates = [f for f in weights if not any(tag in f.lower() for tag in _NON_LORA_TAGS)]
        if not comfy:
            standard = [f for f in candidates if f.endswith("pytorch_lora_weights.safetensors")]
            candidates = standard or candidates
    return candidates[0] if candidates else ""


def _adapter_impl(
    cache: _TTLCache,
    repo: str,
    revision: str,
    file: str,
    comfy: bool,
    token: str,
    _epoch: int = 0,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Adapter:
    key = (repo, revision, file, bool(comfy), _token_digest(token))
    hit, value = cache.get(key)
    if hit:
        return value

    info = _repo_info(repo, revision, token, route=route, transport=transport)
    if not info:
        return Adapter(file, revision, note="暂时无法读取 Hugging Face 仓库元数据")

    sha = info.get("sha")
    pin = sha if isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) else revision
    files = _files(info)
    weights = [f for f in files if f.endswith(".safetensors")]
    selected_file = file
    if not selected_file:
        selected_file = _select_weight_file(weights, comfy=comfy)
        if not selected_file:
            result = Adapter("", pin, note="无法确认仓库中的默认权重文件")
            cache.set(key, result)
            return result

    transient_failure = False
    head: dict = {}
    if selected_file.endswith(".safetensors"):
        head, head_res = hub.safetensors_header_detailed(
            repo, pin, selected_file, token, route=route, transport=transport
        )
        transient_failure = head_res.transient

    meta = head.get("__metadata__") or {}
    bases: list[tuple[str, str]] = []
    if isinstance(meta, dict):
        for field_name in ("modelspec.architecture", "ss_base_model_version", "base_model", "base_model_name_or_path"):
            bases.extend((field_name, s) for s in _strings(meta.get(field_name)))
    signatures, widths, text_only = _tensor_evidence(head)
    folder, _, name = selected_file.rpartition("/")
    config = (folder + "/" if folder else "") + "adapter_config.json"
    if config in files and name in {"adapter_model.safetensors", "adapter_model.bin"}:
        cfg_res = hub.read_detailed(hub.file_url(repo, pin, config), token, route=route, transport=transport)
        transient_failure = transient_failure or cfg_res.transient
        cfg = hub.parse_object(cfg_res.data)
        bases.extend(("adapter_config.base_model_name_or_path", s) for s in _strings(cfg.get("base_model_name_or_path")))

    # A repository card describes the repository as a whole. A multi-model collection
    # can contain unrelated files, so only use card evidence for a single weight.
    card = info.get("cardData")
    if weights == [selected_file] and isinstance(card, dict):
        bases.extend(("模型卡 base_model", s) for s in _strings(card.get("base_model")))

    note = "权重头与基础模型声明不足" if head else "无法取得可核对的权重头或基础模型声明"
    result = Adapter(selected_file, pin, tuple(dict.fromkeys(bases)), signatures, widths, note, text_only)
    if not transient_failure:
        cache.set(key, result)
    return result


_adapter = _CachedCall(_adapter_impl, maxsize=128)


def _infer_unet_family(cfg: dict) -> str:
    cls_name = str(cfg.get("_class_name") or "")
    if cls_name in ARCHITECTURES:
        return ARCHITECTURES[cls_name]
    if cls_name == "UNet2DConditionModel":
        cross_dim = cfg.get("cross_attention_dim")
        addition = str(cfg.get("addition_embed_type") or "")
        if cross_dim == 2048 or addition == "text_time":
            return SDXL_FAMILY
        if cross_dim == 768 and not addition:
            return SD1_FAMILY
    return ""


def _custom_target_impl(
    cache: _TTLCache,
    repo: str,
    rev: str,
    token: str,
    _epoch: int = 0,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Target:
    key = (repo, rev, _token_digest(token))
    hit, value = cache.get(key)
    if hit:
        return value

    res = hub.read_detailed(hub.file_url(repo, rev, "transformer/config.json"), token, route=route, transport=transport)
    if res.transient:
        return Target(repo)
    cfg = hub.parse_object(res.data)
    if cfg:
        family = ARCHITECTURES.get(str(cfg.get("_class_name") or ""), "")
        width = cfg.get("hidden_size")
        if not width and all(type(cfg.get(k)) is int for k in ("num_attention_heads", "attention_head_dim")):
            width = cfg["num_attention_heads"] * cfg["attention_head_dim"]
        target = Target(repo, family, width if family and type(width) is int and width > 0 else None)
        cache.set(key, target)
        return target

    unet_res = hub.read_detailed(hub.file_url(repo, rev, "unet/config.json"), token, route=route, transport=transport)
    if unet_res.transient:
        return Target(repo)
    ucfg = hub.parse_object(unet_res.data)
    family = _infer_unet_family(ucfg) if ucfg else ""
    target = Target(repo, family, None)
    if unet_res.ok or res.status == 404 or unet_res.status == 404:
        cache.set(key, target)
    return target


_custom_target = _CachedCall(_custom_target_impl, maxsize=64)


def _comfy_target_impl(
    cache: _TTLCache,
    repo: str,
    revision: str,
    file: str,
    token: str,
    _epoch: int = 0,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Target:
    key = (repo, revision, file, _token_digest(token))
    hit, value = cache.get(key)
    if hit:
        return value
    if not file.endswith(".safetensors"):
        return Target()
    head, head_res = hub.safetensors_header_detailed(repo, revision, file, token, route=route, transport=transport)
    if head_res.transient:
        return Target()
    metadata = head.get("__metadata__")
    if isinstance(metadata, dict):
        family = _family(str(metadata.get("modelspec.architecture", "")))
        if family:
            target = Target("", family)
            cache.set(key, target)
            return target
    for prefix in ("", "model.diffusion_model.", "diffusion_model.", "transformer."):
        for layer, shape, family in (
            ("transformer_blocks.0.img_mlp.gate_layer.weight", [_QWEN21_GATE_OUT, _QWEN21_WIDTH], QWEN21),
            ("blocks.0.attn.qkv_proj.weight", [_H3_FUSED_QKV, _H3_WIDTH], H3),
        ):
            tensor = head.get(prefix + layer)
            if isinstance(tensor, dict) and tensor.get("shape") == shape:
                target = Target("", family, shape[1])
                cache.set(key, target)
                return target
    target = Target()
    cache.set(key, target)
    return target


_comfy_target = _CachedCall(_comfy_target_impl, maxsize=64)


def _target(
    job: dict,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> Target:
    if job.get("mode") == "video":
        repo = resolve_video_repo(job.get("model"))
        if repo.lower() in MODELS:
            return Target(repo.lower(), *MODELS[repo.lower()])
        return _custom_target(repo, "main", token, route=route, transport=transport)
    if image_engine(job) == "comfyui":
        comfy = job["comfy"] if isinstance(job.get("comfy"), dict) else {}
        try:
            spec = parse_model_link(comfy.get("diffusion") or job.get("diffusion"))
        except ValueError:
            spec = {}
        repo = str(spec.get("repo_id") or "").lower()
        if repo in MODELS:
            return Target(repo, *MODELS[repo])
        if spec.get("url") in QWEN_COMFY_DENOISERS:
            return Target("", QWEN21, _QWEN21_WIDTH)
        if repo:
            selected = _comfy_target(
                spec["repo_id"], spec["revision"], spec["filename"], token, route=route, transport=transport
            )
            if selected.family:
                return selected
        # QwenImage21Cache requires Qwen 2.1. This can rule out another family,
        # but selecting the template cannot certify the user's custom denoiser.
        if (comfy.get("template") or job.get("comfy_template") or "qwen-image-2.1") == "qwen-image-2.1":
            return Target("", QWEN21, _QWEN21_WIDTH, template_only=True)
        return Target()

    repo = validate_image_model(job.get("model"))
    repo = BUILTINS.get(repo, repo)
    if repo.lower() in MODELS:
        return Target(repo.lower(), *MODELS[repo.lower()])
    return _custom_target(repo, "main", token, route=route, transport=transport)


def _verdict(target: Target, adapter: Adapter, comfy: bool) -> tuple[str, str]:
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
                # Ignore None widths from generic FLUX.2 declarations so explicit variant widths still catch mismatches.
                declared_widths = {
                    width
                    for _, b, f in claims
                    if f == FLUX2 and (width := MODELS.get(b.lower(), ("", None))[1]) is not None
                }
                if target.width and declared_widths and target.width not in declared_widths:
                    return "mismatch", f"{src} 声明的 FLUX.2 变体与当前模型的 {target.width} 维查询层不匹配"
                if not (target.width and adapter.query_widths == (target.width,)):
                    return "unknown", "同属 FLUX.2，尚未确认当前变体的层维度"
            return "compatible", f"{src} 与当前 {target.family} 架构匹配"
    return "unknown", adapter.note or "缺少可核对的架构证据"


def inspect_loras(
    job: dict,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> list[dict]:
    rows = normalize_loras(job.get("loras"))
    if not rows:
        return []
    target = _target(job, token, route=route, transport=transport)
    comfy = job.get("mode") != "video" and image_engine(job) == "comfyui"
    checks = []
    for row in rows:
        adapter = _adapter(
            row["repo_id"],
            row.get("revision", "main"),
            row["weight_name"],
            comfy,
            token,
            route=route,
            transport=transport,
        )
        state, reason = _verdict(target, adapter, comfy)
        checks.append({
            "status": state,
            "reason": reason,
            "repo_id": row["repo_id"],
            "weight_name": adapter.file,
            "revision": adapter.revision,
        })
    return checks
