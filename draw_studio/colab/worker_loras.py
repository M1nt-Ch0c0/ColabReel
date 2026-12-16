"""Transactional LoRA resolution, ComfyUI->Diffusers H3 conversion, and atomic rollback.

Safe to import both as ``draw_studio.colab.worker_loras`` and as a flat ``worker_loras``
module under ``/content`` on Colab GPU kernels.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable


_NON_LORA_TAGS = ("scheduler", "optimizer", "checkpoint")

_MINIMAX_H3_COMFY_RENAME = (
    ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
    ("video_patch_proj.", "proj_in."),
    ("audio_patch_proj.", "audio_proj_in."),
    ("condition_proj.", "context_embedder."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    ("final_layer.video_out.", "proj_out."),
    ("final_layer.audio_out.", "audio_proj_out."),
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc1.", ".ff.net.0.proj."),
    (".mlp.fc2.", ".ff.net.2."),
)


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


def select_lora_weight_file(files: list[str]) -> str:
    """Deterministic safetensors selector aligned with host preflight ``lora_compat``."""
    weights = [f for f in files if isinstance(f, str) and f.endswith(".safetensors")]
    if not weights:
        return ""
    if len(weights) == 1:
        return weights[0]
    candidates = [
        f for f in weights if not any(tag in f.lower() for tag in _NON_LORA_TAGS)
    ]
    standard = [f for f in candidates if f.endswith("pytorch_lora_weights.safetensors")]
    picked = standard or candidates or weights
    return picked[0]


def split_dim0(tensor: Any, chunks: int) -> list[Any]:
    size = tensor.shape[0]
    if size % chunks != 0:
        raise ValueError(f"tensor dim0 {size} not divisible by {chunks}")
    step = size // chunks
    return [tensor[i * step : (i + 1) * step] for i in range(chunks)]


def cat_dim0(parts: list[Any]) -> Any:
    try:
        import torch

        if isinstance(parts[0], torch.Tensor):
            return torch.cat(parts, dim=0)
    except ImportError:
        pass
    import numpy as np

    return np.concatenate(parts, axis=0)


def is_minimax_h3_comfy_lora(keys: Any) -> bool:
    for k in keys:
        s = str(k)
        if any(
            marker in s
            for marker in (
                "diffusion_model.blocks.",
                "diffusion_model.token_refiner.blocks.",
                "diffusion_model.audio_patch_proj.",
                ".attn.qkv_proj.",
                ".mlp.fc1.",
                ".mlp.fc2.",
            )
        ):
            return True
        if s.startswith(("blocks.", "token_refiner.blocks.", "audio_patch_proj.")):
            return True
    return False


def convert_minimax_h3_comfy_lora(
    state_dict: dict[str, Any],
    valid_modules: set[str] | None = None,
    *,
    cat_fn: Callable[[list[Any]], Any] | None = None,
) -> dict[str, Any]:
    """Losslessly convert ComfyUI / native MiniMax-H3 LoRA tensors to Diffusers PEFT layout."""
    join_fn = cat_fn or cat_dim0
    grouped: dict[str, dict[str, Any]] = {}
    for raw_key, val in state_dict.items():
        k = re.sub(r"(\.lora_[AB])\.default\.weight$", r"\1.weight", str(raw_key))
        for pref in ("model.diffusion_model.", "diffusion_model.", "transformer."):
            if k.startswith(pref):
                k = k[len(pref) :]
                break
        if k.endswith(".lora_A.weight"):
            mod, kind = k[: -len(".lora_A.weight")], "A"
        elif k.endswith(".lora_B.weight"):
            mod, kind = k[: -len(".lora_B.weight")], "B"
        elif k.endswith(".lora_down.weight"):
            mod, kind = k[: -len(".lora_down.weight")], "A"
        elif k.endswith(".lora_up.weight"):
            mod, kind = k[: -len(".lora_up.weight")], "B"
        elif k.endswith(".alpha"):
            mod, kind = k[: -len(".alpha")], "alpha"
        else:
            continue
        grouped.setdefault(mod, {})[kind] = val

    converted: dict[str, Any] = {}
    for raw_mod, entry in grouped.items():
        a_t = entry.get("A")
        b_t = entry.get("B")
        if a_t is None or b_t is None:
            continue
        alpha_t = entry.get("alpha")
        if alpha_t is not None:
            rank = int(a_t.shape[0])
            alpha_val = float(alpha_t.item() if hasattr(alpha_t, "item") else alpha_t)
            if rank > 0 and abs(alpha_val - rank) > 1e-6:
                b_t = b_t * (alpha_val / rank)

        mod_dot = raw_mod + "."
        if mod_dot.startswith("blocks."):
            mod_dot = "transformer_blocks." + mod_dot[len("blocks.") :]
        for old, new in _MINIMAX_H3_COMFY_RENAME:
            mod_dot = mod_dot.replace(old, new)
        mod = mod_dot[:-1]

        if mod.endswith(".attn.qkv_proj"):
            base_mod = mod[: -len("qkv_proj")]
            bq, bk, bv = split_dim0(b_t, 3)
            for proj, b_part in (("to_q", bq), ("to_k", bk), ("to_v", bv)):
                target_mod = base_mod + proj
                if valid_modules is not None and target_mod not in valid_modules:
                    continue
                converted[f"transformer.{target_mod}.lora_A.weight"] = a_t
                converted[f"transformer.{target_mod}.lora_B.weight"] = b_part
        elif mod.endswith(".ff.net.0.proj"):
            gate_b, val_b = split_dim0(b_t, 2)
            b_swapped = join_fn([val_b, gate_b])
            if valid_modules is not None and mod not in valid_modules:
                continue
            converted[f"transformer.{mod}.lora_A.weight"] = a_t
            converted[f"transformer.{mod}.lora_B.weight"] = b_swapped
        else:
            if valid_modules is not None and mod not in valid_modules:
                continue
            converted[f"transformer.{mod}.lora_A.weight"] = a_t
            converted[f"transformer.{mod}.lora_B.weight"] = b_t

    return converted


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
            except (RuntimeError, ValueError, AttributeError):
                clean = False
        elif hasattr(target, "delete_adapters"):
            try:
                existing = list(getattr(target, "peft_config", {}).keys())
                if existing:
                    target.delete_adapters(existing)
            except (RuntimeError, ValueError, AttributeError):
                clean = False
    return clean


def _rollback_touched(touched: list[tuple[Any, str, bool]]) -> bool:
    """Unload/delete every adapter touched during a failed transaction."""
    clean = True
    by_target: dict[int, tuple[Any, list[str], bool]] = {}
    for target, adapter_name, used_named in touched:
        entry = by_target.get(id(target))
        if entry is None:
            by_target[id(target)] = (target, [adapter_name], used_named)
        else:
            entry[1].append(adapter_name)
            by_target[id(target)] = (target, entry[1], entry[2] and used_named)

    for target, names, all_named in by_target.values():
        if all_named and hasattr(target, "delete_adapters"):
            try:
                target.delete_adapters(names)
                continue
            except (RuntimeError, ValueError, AttributeError):
                pass
        if hasattr(target, "unload_lora_weights"):
            try:
                target.unload_lora_weights()
                continue
            except (RuntimeError, ValueError, AttributeError):
                clean = False
                continue
        clean = False
    return clean


def _resolve_and_download_all(
    worker: Any, loras: list[dict], hf_token: str | None
) -> list[dict[str, Any]]:
    """Resolve filenames & download every LoRA file BEFORE mutating the pipeline."""
    from huggingface_hub import hf_hub_download, list_repo_files

    worker.LORAS_DIR.mkdir(parents=True, exist_ok=True)
    resolved: list[dict[str, Any]] = []
    for idx, item in enumerate(loras):
        repo_id = item["repo_id"]
        weight_name = item["weight_name"]
        revision = item.get("revision") or "main"
        scale = float(item["scale"])
        if not weight_name:
            files = list_repo_files(repo_id, revision=revision, token=hf_token or None)
            weight_name = select_lora_weight_file(list(files))
        local_dir = worker.LORAS_DIR / repo_id.replace("/", "__")
        if revision != "main":
            local_dir = local_dir / hashlib.sha256(revision.encode("utf-8")).hexdigest()[:12]
        local_dir.mkdir(parents=True, exist_ok=True)
        local_file: str | None = None
        if weight_name:
            local_file = hf_hub_download(
                repo_id=repo_id,
                filename=weight_name,
                revision=revision,
                local_dir=str(local_dir),
                token=hf_token or None,
            )
        resolved.append(
            {
                "index": idx,
                "repo_id": repo_id,
                "weight_name": weight_name,
                "revision": revision,
                "revision_args": {"revision": item["revision"]} if item.get("revision") else {},
                "scale": scale,
                "adapter_name": f"lora_{idx}",
                "local_file": local_file,
            }
        )
    return resolved


def _load_h3_safetensors(
    worker: Any,
    target: Any,
    local_file: str,
    adapter_name: str,
) -> bool:
    """Inspect keys of a resolved MiniMax-H3 safetensors LoRA and convert ComfyUI layout if needed."""
    from safetensors.torch import load_file as _st_load

    raw_sd = _st_load(local_file)
    if worker._is_minimax_h3_comfy_lora(raw_sd.keys()):
        valid_mods = {name for name, _ in target.named_modules() if name}
        conv_sd = worker._convert_minimax_h3_comfy_lora(raw_sd, valid_modules=valid_mods)
        if not conv_sd:
            raise RuntimeError("未能将 ComfyUI MiniMax-H3 LoRA 映射到当前 transformer 模块")
        print(
            f"检测到 ComfyUI 格式 MiniMax-H3 LoRA，已无损转换 {len(conv_sd) // 2} 个目标层权重",
            flush=True,
        )
        target.load_lora_adapter(conv_sd, prefix="transformer", adapter_name=adapter_name)
        return True
    has_pref = any(k.startswith("transformer.") for k in raw_sd)
    target.load_lora_adapter(
        raw_sd,
        prefix="transformer" if has_pref else None,
        adapter_name=adapter_name,
    )
    return True


def apply_loras(worker: Any, pipe: Any, loras: list[dict], hf_token: str | None) -> None:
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
    touched: list[tuple[Any, str, bool]] = []
    loaded_names: list[str] = []
    loaded_scales: list[float] = []
    try:
        for entry in resolved_items:
            idx = entry["index"]
            repo_id = entry["repo_id"]
            weight_name = entry["weight_name"]
            scale = entry["scale"]
            adapter_name = entry["adapter_name"]
            revision_args = entry["revision_args"]
            local_file = entry["local_file"]
            print(
                f"加载 LoRA [{idx + 1}/{len(resolved_items)}]: {repo_id}"
                + (f" :: {weight_name}" if weight_name else "")
                + f" (scale={scale})",
                flush=True,
            )

            loaded = False
            last_err: Exception | None = None
            for target in targets:
                if hasattr(target, "load_lora_weights"):
                    try:
                        if local_file:
                            p = Path(local_file)
                            target.load_lora_weights(
                                str(p.parent), weight_name=p.name, adapter_name=adapter_name
                            )
                        else:
                            target.load_lora_weights(
                                repo_id,
                                token=hf_token or None,
                                adapter_name=adapter_name,
                                **revision_args,
                            )
                        touched.append((target, adapter_name, True))
                        loaded = True
                        break
                    except TypeError:
                        try:
                            if local_file:
                                p = Path(local_file)
                                target.load_lora_weights(str(p.parent), weight_name=p.name)
                            else:
                                target.load_lora_weights(
                                    repo_id, token=hf_token or None, **revision_args
                                )
                            touched.append((target, adapter_name, False))
                            loaded = True
                            break
                        except Exception as exc:
                            last_err = exc
                    except Exception as exc:
                        last_err = exc
                elif hasattr(target, "load_lora_adapter"):
                    try:
                        if (
                            local_file
                            and local_file.endswith(".safetensors")
                            and "MiniMaxH3" in type(target).__name__
                        ):
                            _load_h3_safetensors(worker, target, local_file, adapter_name)
                            touched.append((target, adapter_name, True))
                            loaded = True
                            break
                        if local_file:
                            p = Path(local_file)
                            target.load_lora_adapter(
                                str(p.parent), weight_name=p.name, adapter_name=adapter_name
                            )
                        else:
                            target.load_lora_adapter(
                                repo_id,
                                token=hf_token or None,
                                adapter_name=adapter_name,
                                **revision_args,
                            )
                        touched.append((target, adapter_name, True))
                        loaded = True
                        break
                    except Exception as exc:
                        last_err = exc

            if not loaded:
                raise RuntimeError(
                    f"LoRA 加载失败（{repo_id} / {weight_name}）：{last_err}. "
                    "请确认该权重与当前模型架构及 Diffusers/PEFT 格式兼容。"
                )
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
