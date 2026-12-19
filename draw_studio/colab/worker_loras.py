"""Transactional LoRA resolution, loading and rollback for Diffusers pipelines.

Safe to import both as ``draw_studio.colab.worker_loras`` and as a flat ``worker_loras``
module under ``/content`` on Colab GPU kernels.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable


if __package__:
    from .worker_weights import select_lora_weight_file
else:
    from worker_weights import select_lora_weight_file


def normalize_loras(raw_loras: list[dict] | None) -> list[dict]:
    items = []
    for item in raw_loras or []:
        repo = str(item.get("repo_id") or "").strip()
        weight = str(item.get("weight_name") or "").strip()
        if not repo:
            continue
        try:
            scale = float(item.get("scale", 1.0))
        except (TypeError, ValueError):
            scale = 1.0
        scale = max(0.0, min(2.5, scale))
        items.append(
            {
                "repo_id": repo,
                "weight_name": weight,
                "scale": scale,
                **({"revision": item["revision"]} if item.get("revision") else {}),
            }
        )
    return items


def resolve_lora_weight(item: dict, hf_token: str | None) -> str:
    """Honor a frozen file and revision, including user-selected non-default formats."""
    if item.get("weight_name"):
        return item["weight_name"]
    from huggingface_hub import list_repo_files

    repo = item["repo_id"]
    files = list_repo_files(repo, revision=item.get("revision") or "main", token=hf_token or None)
    name = select_lora_weight_file(files)
    if not name:
        raise RuntimeError(f"LoRA 仓库 {repo} 中没有可自动选择的权重，请明确指定文件")
    return name


def lora_targets(pipe: Any) -> list[Any]:
    targets = [pipe]
    for attr in ("transformer", "transformer_ref", "unet"):
        comp = getattr(pipe, attr, None)
        if comp is not None:
            targets.append(comp)
    components = getattr(pipe, "components", None)
    if isinstance(components, dict):
        for key in ("transformer", "transformer_ref", "unet"):
            comp = components.get(key)
            if comp is not None and comp not in targets:
                targets.append(comp)
    return targets


def _unload_targets(targets: list[Any]) -> bool:
    """Unload existing LoRAs from all targets; return True only if every target succeeded cleanly."""
    clean = True
    for target in targets:
        if hasattr(target, "unload_lora_weights"):
            try:
                target.unload_lora_weights()
            except (RuntimeError, TypeError, ValueError, AttributeError):
                clean = False
        elif hasattr(target, "delete_adapters"):
            try:
                existing = list(getattr(target, "peft_config", {}).keys())
                if existing:
                    target.delete_adapters(existing)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                clean = False
    return clean


def _rollback_touched(touched: list[tuple[Any, str]]) -> bool:
    """Unload/delete every adapter touched during a failed transaction."""
    clean = True
    by_target: dict[int, tuple[Any, list[str]]] = {}
    for target, adapter_name in touched:
        entry = by_target.get(id(target))
        if entry is None:
            by_target[id(target)] = (target, [adapter_name])
        else:
            entry[1].append(adapter_name)

    for target, names in by_target.values():
        if hasattr(target, "delete_adapters"):
            try:
                target.delete_adapters(names)
                continue
            except (RuntimeError, TypeError, ValueError, AttributeError):
                pass
        if hasattr(target, "unload_lora_weights"):
            try:
                target.unload_lora_weights()
                continue
            except (RuntimeError, TypeError, ValueError, AttributeError):
                clean = False
                continue
        clean = False
    return clean


def _resolve_and_download_all(
    worker: Any, loras: list[dict], hf_token: str | None
) -> list[dict[str, Any]]:
    """Resolve filenames & download every LoRA file BEFORE mutating the pipeline."""
    from huggingface_hub import hf_hub_download

    worker.LORAS_DIR.mkdir(parents=True, exist_ok=True)
    resolved: list[dict[str, Any]] = []
    for idx, item in enumerate(loras):
        repo_id = item["repo_id"]
        weight_name = resolve_lora_weight(item, hf_token)
        revision = item.get("revision") or "main"
        scale = float(item["scale"])
        local_dir = worker.LORAS_DIR / repo_id.replace("/", "__")
        if revision != "main":
            local_dir = local_dir / hashlib.sha256(revision.encode("utf-8")).hexdigest()[:12]
        local_dir.mkdir(parents=True, exist_ok=True)
        local_file = hf_hub_download(
            repo_id=repo_id, filename=weight_name, revision=revision,
            local_dir=str(local_dir), token=hf_token or None,
        )
        resolved.append(
            {
                "index": idx,
                "repo_id": repo_id,
                "weight_name": weight_name,
                "revision": revision,
                "scale": scale,
                "adapter_name": f"lora_{idx}",
                "local_file": local_file,
            }
        )
    return resolved


def apply_loras(
    worker: Any, pipe: Any, loras: list[dict], hf_token: str | None,
    *, safetensors_loader: Callable | None = None,
) -> None:
    """Atomically resolve, download, and apply LoRAs; roll back or invalidate cache on any failure."""
    cache = worker._CACHE
    if loras == cache["loras"]:
        return

    # Phase 1: Download & resolve all requested LoRAs BEFORE mutating the live pipeline.
    resolved_items = _resolve_and_download_all(worker, loras, hf_token) if loras else []

    targets = worker._lora_targets(pipe)

    # Phase 2: Cleanly unload any previously applied LoRAs before loading new ones.
    if cache["loras"]:
        print("卸载上一轮 LoRA 权重…", flush=True)
        if not _unload_targets(targets):
            worker._clear_cache()
            raise RuntimeError("卸载上一轮 LoRA 失败，已清空缓存管线以防止权重污染")
        if not loras:
            cache["loras"] = []
            return

    if not resolved_items:
        cache["loras"] = []
        return

    # Phase 3: Apply all LoRAs transactionally; roll back touched adapters on partial failure.
    touched: list[tuple[Any, str]] = []
    loaded_names: list[str] = []
    loaded_scales: list[float] = []
    try:
        for entry in resolved_items:
            idx = entry["index"]
            repo_id = entry["repo_id"]
            weight_name = entry["weight_name"]
            scale = entry["scale"]
            adapter_name = entry["adapter_name"]
            local_file = entry["local_file"]
            print(
                f"加载 LoRA [{idx + 1}/{len(resolved_items)}]: {repo_id}"
                + (f" :: {weight_name}" if weight_name else "")
                + f" (scale={scale})",
                flush=True,
            )

            # Pick a destination before the first mutation. Any load can attach
            # modules and then raise, including TypeError inside the loader.
            target = next((t for t in targets if hasattr(t, "load_lora_weights")
                           or hasattr(t, "load_lora_adapter")), None)
            if target is None:
                raise RuntimeError(f"当前管线没有 LoRA 加载接口：{repo_id}")
            touched.append((target, adapter_name))
            path = Path(local_file)
            try:
                if safetensors_loader is not None and path.suffix == ".safetensors":
                    safetensors_loader(target, local_file, adapter_name)
                elif hasattr(target, "load_lora_weights"):
                    target.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=adapter_name)
                else:
                    target.load_lora_adapter(str(path.parent), weight_name=path.name, adapter_name=adapter_name)
            except Exception as exc:
                raise RuntimeError(
                    f"LoRA 加载失败（{repo_id} / {weight_name}）：{exc}. "
                    "请确认该权重与当前模型架构及 Diffusers/PEFT 格式兼容。"
                ) from exc
            loaded_names.append(adapter_name)
            loaded_scales.append(scale)

        # Apply adapter weights; fail loudly if multi-adapter or non-unit scales cannot be set.
        set_applied = False
        needs_explicit_scale = len(loaded_names) > 1 or any(abs(s - 1.0) > 1e-6 for s in loaded_scales)
        last_scale_err: Exception | None = None
        for target in targets:
            if hasattr(target, "set_adapters") and loaded_names:
                try:
                    target.set_adapters(loaded_names, adapter_weights=loaded_scales)
                    print(
                        "已启用 LoRA adapters: "
                        + ", ".join(f"{n}={s}" for n, s in zip(loaded_names, loaded_scales)),
                        flush=True,
                    )
                    set_applied = True
                    break
                except Exception as exc:
                    last_scale_err = exc
        if not set_applied:
            if needs_explicit_scale:
                detail = (
                    f"：{last_scale_err}"
                    if last_scale_err is not None
                    else "（当前管线未提供 set_adapters 接口，无法应用多 LoRA 或非 1.0 权重）"
                )
                raise RuntimeError(f"设置 LoRA adapter 权重失败{detail}") from last_scale_err
            if last_scale_err is not None:
                print(f"提示：set_adapters 跳过（{last_scale_err}），使用默认权重", flush=True)
    except BaseException:
        if touched and not _rollback_touched(touched):
            worker._clear_cache()
        else:
            cache["loras"] = []
        raise

    cache["loras"] = list(loras)
