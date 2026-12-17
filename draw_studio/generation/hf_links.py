"""Canonical Hugging Face repository, weight link, and format parsing."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from ..colab.model_registry import (
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_VIDEO_MODEL_ID,
    IMAGE_MODEL_SPECS,
    VIDEO_MODEL_SPECS,
    canonical_video_model_id,
)

HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co", "hf-mirror.com"})
REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
REVISION_RE = re.compile(r"[A-Za-z0-9._/-]{1,80}")
ALLOWED_MODEL_EXTS = frozenset({".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin"})

_BUILTIN_IMAGE_IDS = frozenset(spec.id for spec in IMAGE_MODEL_SPECS)
_BUILTIN_VIDEO_IDS = frozenset(spec.id for spec in VIDEO_MODEL_SPECS)

_GGUF_QUANT_TAGS: tuple[tuple[str, str], ...] = (
    ("q8_0", "Q8_0"),
    ("q6_k", "Q6_K"),
    ("q5_k_m", "Q5_K_M"),
    ("q4_k_m", "Q4_K_M"),
    ("q4_0", "Q4_0"),
)

_PRECISION_TAGS: tuple[tuple[str, str], ...] = (
    ("nvfp4", "NVFP4"),
    ("fp8", "FP8"),
    ("int8", "INT8"),
    ("nf4", "NF4"),
    ("bf16", "BF16"),
    ("fp16", "FP16"),
    ("fp32", "FP32"),
)

_FORMAT_TAGS: tuple[tuple[str, str], ...] = (*_PRECISION_TAGS, *_GGUF_QUANT_TAGS)


def _match_format_tags(text: str, tags: tuple[tuple[str, str], ...]) -> str | None:
    for tag, label in tags:
        if tag in text:
            return label
    return None


def detect_weight_format(path_text: str) -> str:
    low = str(path_text or "").replace("\\", "/").lower()
    base = low.rsplit("/", 1)[-1]
    if base.endswith(".gguf"):
        return _match_format_tags(base, _GGUF_QUANT_TAGS) or _match_format_tags(low, _GGUF_QUANT_TAGS) or "GGUF"
    matched = _match_format_tags(base, _FORMAT_TAGS) or _match_format_tags(low, _FORMAT_TAGS)
    if matched:
        return matched
    if base.endswith(".safetensors"):
        return "SAFETENSORS"
    return "WEIGHT"


def is_repository_id(value: str) -> bool:
    if not isinstance(value, str):
        return False
    if not value or len(value) > 160 or "\\" in value:
        return False
    if not REPO_RE.fullmatch(value):
        return False
    return not any(part in {".", ".."} for part in value.split("/"))


def validate_repo_id(repo: str, label: str = "仓库") -> str:
    clean = str(repo or "").strip().strip("/")
    if not is_repository_id(clean):
        raise ValueError(f"{label}仓库格式无效：{clean}")
    return clean


def validate_revision(revision: Any, label: str = "分支名") -> str:
    raw = str(revision or "main").strip() or "main"
    decoded = unquote(raw)
    for candidate in (raw, decoded):
        if (
            "\\" in candidate
            or ".." in candidate
            or not REVISION_RE.fullmatch(candidate)
            or any(part in {"", ".", ".."} for part in candidate.split("/"))
        ):
            raise ValueError(f"{label}分支名无效：{raw}")
    return decoded


def validate_rel_filename(
    filename: str,
    label: str = "模型链接",
    *,
    check_extension: bool = True,
) -> tuple[str, str]:
    raw = str(filename or "")
    if "\\" in raw:
        raise ValueError(f"{label}路径非法：{raw.strip()}")
    raw_parts = [p for p in raw.strip().lstrip("/").split("/") if p]
    if any(p in {".", ".."} for p in raw_parts):
        raise ValueError(f"{label}路径非法：{raw.strip()}")
    clean = unquote(raw).strip().lstrip("/")
    if not clean or len(clean) > 360:
        raise ValueError(f"{label}缺少具体文件路径")
    if "\\" in clean:
        raise ValueError(f"{label}路径非法：{clean}")
    parts = [p for p in clean.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ValueError(f"{label}路径非法：{clean}")
    # Guard against double-encoded traversal segments such as %252e%252e.
    second_pass = unquote(clean)
    if "\\" in second_pass or any(p in {".", ".."} for p in second_pass.split("/") if p):
        raise ValueError(f"{label}路径非法：{clean}")
    clean = "/".join(parts)
    ext = Path(clean).suffix.lower()
    if check_extension and ext not in ALLOWED_MODEL_EXTS:
        raise ValueError(
            f"{label}需指向具体的模型权重文件（如 .safetensors / .gguf），当前：{parts[-1]}"
        )
    return clean, ext


def _hf_spec(raw: str, repo: str, rev: str, fn: str, ext: str) -> dict[str, Any]:
    base = fn.rsplit("/", 1)[-1]
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"
    return {
        "raw": raw or url,
        "source": "hf",
        "repo_id": repo,
        "filename": fn,
        "revision": rev,
        "url": url,
        "basename": base,
        "ext": ext,
        "format": detect_weight_format(fn),
    }


def _split_url_path_strict(path: str, label: str) -> list[str]:
    if "\\" in path:
        raise ValueError(f"{label}路径非法")
    raw_parts = [p for p in path.split("/") if p]
    if any(p in {".", ".."} for p in raw_parts):
        raise ValueError(f"{label}路径非法")
    decoded = [unquote(p) for p in raw_parts]
    if any("\\" in p or "/" in p or p in {".", ".."} for p in decoded):
        raise ValueError(f"{label}路径非法")
    return decoded


def parse_model_link(raw: Any, label: str = "模型链接") -> dict[str, Any]:
    """Parse a Hugging Face file URL, shorthand `owner/repo :: path/file`, or direct HTTPS URL."""
    if isinstance(raw, dict):
        if raw.get("repo_id") and raw.get("filename"):
            repo = validate_repo_id(str(raw["repo_id"]), label)
            rev = validate_revision(raw.get("revision"), label)
            fn, ext = validate_rel_filename(str(raw["filename"]), label)
            return _hf_spec(str(raw.get("raw") or ""), repo, rev, fn, ext)
        raw = raw.get("url") or raw.get("raw") or ""

    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"请填写{label}")
    if len(text) > 500:
        raise ValueError(f"{label}过长（最多 500 字符）")

    # 1. HTTP(S) URL
    if text.startswith(("http://", "https://")):
        u = urlsplit(text)
        if u.scheme not in {"http", "https"} or not u.netloc:
            raise ValueError(f"{label} URL 格式无效")
        host = u.hostname.lower() if u.hostname else ""
        path_parts = _split_url_path_strict(u.path, label)
        if host in HF_HOSTS:
            # /owner/repo/(blob|resolve|raw)/rev/path/to/file.safetensors
            if len(path_parts) >= 5 and path_parts[2] in {"blob", "resolve", "raw"}:
                repo = validate_repo_id(f"{path_parts[0]}/{path_parts[1]}", f"{label} Hugging Face ")
                rev = validate_revision(path_parts[3], label)
                rel = "/".join(path_parts[4:])
                fn, ext = validate_rel_filename(rel, label)
                return _hf_spec(text, repo, rev, fn, ext)
            raise ValueError(
                f"{label}请粘贴到具体文件页的 Hugging Face 链接（包含 /blob/main/... 或 /resolve/main/...）"
            )
        if not path_parts:
            raise ValueError(f"{label} URL 缺少文件名")
        fn, ext = validate_rel_filename(path_parts[-1], label)
        return {
            "raw": text,
            "source": "url",
            "repo_id": "",
            "filename": fn,
            "revision": "",
            "url": text,
            "basename": fn,
            "ext": ext,
            "format": detect_weight_format(u.path),
        }

    # 2. Shorthand: `owner/repo :: path/file.safetensors` or `owner/repo:path/file.safetensors`
    if "::" in text:
        repo_part, file_part = text.split("::", 1)
        repo = validate_repo_id(repo_part, label)
        fn, ext = validate_rel_filename(file_part, label)
        return _hf_spec(text, repo, "main", fn, ext)
    if ":" in text and not text.startswith("/"):
        repo_part, file_part = text.split(":", 1)
        repo_candidate = repo_part.strip().strip("/")
        if is_repository_id(repo_candidate):
            fn, ext = validate_rel_filename(file_part, label)
            return _hf_spec(text, repo_candidate, "main", fn, ext)

    # 3. Path shorthand: `owner/repo/path/to/file.safetensors`
    if "\\" not in text:
        segs = [p for p in text.strip("/").split("/") if p]
        if len(segs) >= 3:
            repo_candidate = f"{segs[0]}/{segs[1]}"
            if is_repository_id(repo_candidate):
                fn, ext = validate_rel_filename("/".join(segs[2:]), label)
                return _hf_spec(text, repo_candidate, "main", fn, ext)

    raise ValueError(
        f"{label}格式无法识别，请粘贴 Hugging Face 文件链接或填写 owner/repo :: 路径/文件名"
    )


def parse_model_repository(
    raw: Any,
    *,
    mode: str = "image",
    builtin_ids: frozenset[str] | set[str] | None = None,
    default_model: str | None = None,
) -> str:
    """Validate a built-in model ID, Hugging Face repo ID (`owner/repo`), or HF repo URL."""
    is_video = mode == "video"
    valid_builtins = (
        builtin_ids
        if builtin_ids is not None
        else (_BUILTIN_VIDEO_IDS if is_video else _BUILTIN_IMAGE_IDS)
    )
    fallback = (
        default_model
        if default_model is not None
        else (DEFAULT_VIDEO_MODEL_ID if is_video else DEFAULT_IMAGE_MODEL_ID)
    )
    model = str(raw or "").strip()
    if not model:
        return fallback

    if model.startswith(("http://", "https://")):
        parsed = urlsplit(model)
        host = (parsed.hostname or "").lower()
        if host not in HF_HOSTS:
            if is_video:
                raise ValueError("视频模型请填内置简称、Hugging Face 仓库 ID（owner/repo）或 huggingface.co 仓库链接")
            raise ValueError("Diffusers 生图模型请填 Hugging Face 仓库 ID（owner/repo）或 huggingface.co 仓库链接")
        parts = _split_url_path_strict(parsed.path, "视频模型" if is_video else "生图模型")
        if len(parts) >= 3 and parts[2] in {"blob", "resolve", "raw"}:
            if is_video:
                raise ValueError("Hugging Face 视频模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）")
            raise ValueError("Diffusers 请填模型仓库 ID（owner/repo），单个权重文件链接请切到 ComfyUI 引擎")
        if len(parts) >= 2 and (len(parts) == 2 or parts[2] in {"tree", "files"}):
            candidate = f"{parts[0]}/{parts[1]}"
            if is_repository_id(candidate):
                return canonical_video_model_id(candidate) if is_video else candidate
        if is_video:
            raise ValueError("Hugging Face 视频模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）")
        raise ValueError("Hugging Face 模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）")

    model = model.strip("/")
    if not model:
        return fallback
    if model in valid_builtins:
        return model
    if is_video:
        canonical = canonical_video_model_id(model)
        if canonical in valid_builtins:
            return canonical
    if is_repository_id(model):
        return model
    if is_video:
        raise ValueError("视频模型应填写内置简称（如 minimax-h3）或 Hugging Face 仓库 ID（owner/repo）")
    raise ValueError("生图模型应填写内置简称、Hugging Face 仓库 ID（owner/repo）或仓库链接")
