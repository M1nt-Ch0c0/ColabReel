"""Qwen-specific execution geometry for the shared Diffusers image planner."""
from __future__ import annotations

import math
import inspect

if __package__:
    from . import model_registry
    from .memory_planner import GIB, Stage
else:
    import model_registry
    from memory_planner import GIB, Stage


_QWEN21_SPEC = model_registry.MODEL_SPECS_BY_ID[model_registry.DEFAULT_IMAGE_MODEL_ID]
_QWEN21_ROLES = frozenset(_QWEN21_SPEC.component_roles)
_QWEN21_WIDTH = _QWEN21_SPEC.query_width or 4096


def matches(pipe, model, components):
    known = any(cls.__name__ == "QwenImage21Pipeline" for cls in type(pipe).__mro__)
    spec = model_registry.resolve_model_spec(model, mode="image")
    alias = spec is not None and spec.family == model_registry.QWEN21_FAMILY
    return (known or alias) and _QWEN21_ROLES <= components.keys()


def variants(pipe):
    # Upstream documents different BF16 rounding with recomputation. Try it only
    # when every placement with the default cache behavior has been exhausted.
    return ("kv-1", "kv-0") if "use_kv_cache" in inspect.signature(pipe.__call__).parameters else ("default",)


def stages(shape, profile, variant):
    components = profile.components
    # Diffusers resizes each condition to output_resolution² and rounds axes to
    # 32. Its unpatched DiT sees one token per 16×16 pixels.
    ref_pixels = []
    for w, h in shape.refs:
        scale = max(shape.width, shape.height) / math.sqrt(w * h)
        ref_pixels.append(max(32, round(w * scale / 32) * 32) * max(32, round(h * scale / 32) * 32))
    pixels = shape.width * shape.height
    vision = sum(ref_pixels) // 1024
    ref_latents = sum(ref_pixels) // 256
    # `repeat_interleave` expands each vision slot in place into 4 latent tokens rather than concatenating.
    prefix = shape.text + ref_latents
    neg_text = shape.text if shape.neg_text is None else shape.neg_text
    neg_prefix = neg_text + ref_latents
    denoiser = components["transformer"]
    hidden, layers = denoiser.hidden or _QWEN21_WIDTH, denoiser.layers or 32
    kv_tokens = prefix + (neg_prefix if shape.guidance else 0)
    kv = layers * 2 * kv_tokens * hidden * 2 / GIB if variant != "kv-0" else 0.
    encoder = components["text_encoder"]
    enc_temp = 2. + (shape.text + vision) * (encoder.hidden or _QWEN21_WIDTH) * 2 * ((encoder.layers or 36) + 13) / GIB
    stages = [Stage("encode", "text_encoder", enc_temp)]
    if shape.refs:
        stages.append(Stage("vae_encode", "vae", 1.5 + max(ref_pixels) * 4096 / GIB))
    rows = prefix + math.ceil(pixels / 256)
    stages.append(Stage("denoise", "transformer", 2. + rows * hidden * 2 * 16 / GIB + kv))
    # The upstream pipeline retains both CFG caches through the final VAE decode.
    stages.append(Stage("decode", "vae", 1.5 + pixels * 4096 / GIB + kv))
    return stages


def targets(component, module):
    names = {"text_encoder": "encode", "transformer": "denoise", "vae": "decode"}
    yield names.get(component.name, component.name), module
    if component.name == "vae":
        for attr, stage in (("encoder", "vae_encode"), ("decoder", "decode")):
            part = getattr(module, attr, None)
            if callable(getattr(part, "register_forward_pre_hook", None)):
                yield stage, part


def inputs(params, var_kw, refs, width, height, cfg, negative, variant):
    kwargs = {"negative_prompt": negative, "true_cfg_scale": cfg}
    if "use_kv_cache" in params or var_kw:
        kwargs["use_kv_cache"] = variant != "kv-0"
    if refs:
        kwargs["image"] = [im if im.mode == "RGBA" else im.convert("RGBA") for im in refs]
        if "output_resolution" in params or var_kw:
            kwargs["output_resolution"] = max(width, height)
    return kwargs
