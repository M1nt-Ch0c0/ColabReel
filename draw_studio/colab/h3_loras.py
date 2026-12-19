"""H3 LoRA tensor conversion for the active video denoiser."""
from __future__ import annotations

import re
from typing import Any, Callable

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


def load_safetensors(
    target: Any,
    local_file: str,
    adapter_name: str,
) -> bool:
    """Inspect keys of a resolved MiniMax-H3 safetensors LoRA and convert ComfyUI layout if needed."""
    from safetensors.torch import load_file as _st_load

    raw_sd = _st_load(local_file)
    if is_minimax_h3_comfy_lora(raw_sd.keys()):
        valid_mods = {name for name, _ in target.named_modules() if name}
        conv_sd = convert_minimax_h3_comfy_lora(raw_sd, valid_modules=valid_mods)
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
