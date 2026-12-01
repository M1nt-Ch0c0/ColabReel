"""Qwen-specific execution geometry for the shared Diffusers image planner."""
from __future__ import annotations

import math

if __package__:
    from .memory_planner import GIB, Stage
else:
    from memory_planner import GIB, Stage


def matches(pipe, model):
    return (any(cls.__name__ == "QwenImage21Pipeline" for cls in type(pipe).__mro__)
            or model.lower() in {"qwen-2.1-bf16", "qwen-2.1-q5", "qwen/qwen-image-2.1"})


def stages(shape, components, cache):
    # Diffusers resizes each condition to output_resolution² and rounds axes to
    # 32. Its unpatched DiT sees one token per 16×16 pixels.
    ref_pixels = []
    for w, h in shape.refs:
        scale = max(shape.width, shape.height) / math.sqrt(w * h)
        ref_pixels.append(max(32, round(w * scale / 32) * 32) * max(32, round(h * scale / 32) * 32))
    pixels = shape.width * shape.height
    vision = sum(ref_pixels) // 1024
    prefix = shape.text + vision + sum(ref_pixels) // 256
    denoiser = components["transformer"]
    hidden, layers = denoiser.hidden or 4096, denoiser.layers or 32
    kv = (1 + shape.guidance) * layers * 2 * prefix * hidden * 2 / GIB if cache else 0.
    encoder = components["text_encoder"]
    enc_temp = 2. + (shape.text + vision) * (encoder.hidden or 4096) * 2 * ((encoder.layers or 36) + 13) / GIB
    stages = [Stage("encode", "text_encoder", enc_temp)]
    if shape.refs:
        stages.append(Stage("vae_encode", "vae", 1.5 + max(ref_pixels) * 4096 / GIB, ("text_encoder",)))
    rows = prefix + math.ceil(pixels / 256)
    stages.append(Stage("denoise", "transformer", 2. + rows * hidden * 2 * 16 / GIB + kv,
                        ("vae",) if shape.refs else ()))
    # The upstream pipeline retains both CFG caches through the final VAE decode.
    stages.append(Stage("decode", "vae", 1.5 + pixels * 4096 / GIB + kv))
    return stages
