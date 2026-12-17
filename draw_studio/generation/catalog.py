"""Models, GPU choices, built-in presets, defaults and limits exposed by /api/config."""

from ..colab.model_registry import DEFAULT_IMAGE_MODEL_ID, DEFAULT_VIDEO_MODEL_ID, catalog_entries

QUEUE_MAX = 12
RECENT_MODELS_MAX = 16
COMFY_PRESETS_MAX = 32
STUDIO_PRESETS_MAX = 32


STUDIO_BUILTIN_PRESETS = [
    {
        "id": "builtin:img-portrait-qwen",
        "builtin": True,
        "name": "写实人像 2:3 · Qwen BF16",
        "mode": "image",
        "engine": "diffusers",
        "model": "qwen-2.1-bf16",
        "gpu": "A100",
        "width": 768,
        "height": 1152,
        "steps": 35,
        "cfg": 5.0,
        "hint": "人像/角色立绘默认最佳比例与步数",
    },
    {
        "id": "builtin:img-cinematic-169",
        "builtin": True,
        "name": "电影分镜 16:9 · 关键帧",
        "mode": "image",
        "engine": "diffusers",
        "model": "qwen-2.1-bf16",
        "gpu": "A100",
        "width": 1280,
        "height": 768,
        "steps": 35,
        "cfg": 5.0,
        "hint": "对齐 MiniMax-H3 横屏视频比例，出图可直接转首帧",
    },
    {
        "id": "builtin:img-hd-portrait",
        "builtin": True,
        "name": "高清精绘 2:3 · 1024×1536",
        "mode": "image",
        "engine": "diffusers",
        "model": "qwen-2.1-bf16",
        "gpu": "A100",
        "width": 1024,
        "height": 1536,
        "steps": 40,
        "cfg": 5.0,
        "hint": "1.57 MP 高细节精绘",
    },
    {
        "id": "builtin:img-q5-portrait",
        "builtin": True,
        "name": "轻量人像 2:3 · Qwen Q5 GGUF",
        "mode": "image",
        "engine": "diffusers",
        "model": "qwen-2.1-q5",
        "gpu": "L4",
        "width": 768,
        "height": 1152,
        "steps": 35,
        "cfg": 5.0,
        "hint": "Q5_K_M 量化权重，适合 L4 等中小显存卡",
    },
    {
        "id": "builtin:img-flux2-square",
        "builtin": True,
        "name": "FLUX.2 [dev] · 1:1 精绘",
        "mode": "image",
        "engine": "diffusers",
        "model": "flux2-dev",
        "gpu": "H100",
        "width": 1024,
        "height": 1024,
        "steps": 28,
        "cfg": 3.5,
        "hint": "32B 满血模型，推荐 H100 / G4",
    },
    {
        "id": "builtin:vid-h3-fl2va-5s",
        "builtin": True,
        "name": "H3 首帧动态 · 5.2s 电影感",
        "mode": "video",
        "workflow": "fl2va",
        "gpu": "H100",
        "width": 1280,
        "height": 768,
        "num_frames": 124,
        "steps": 30,
        "cfg": 5.0,
        "auto_offload": True,
        "hint": "单张关键帧驱动 5.2 秒音画同步镜头",
    },
    {
        "id": "builtin:vid-h3-ref2va-7s",
        "builtin": True,
        "name": "H3 多图角色参考 · 7.3s",
        "mode": "video",
        "workflow": "ref2va",
        "gpu": "H100",
        "width": 1280,
        "height": 768,
        "num_frames": 175,
        "steps": 30,
        "cfg": 5.0,
        "auto_offload": True,
        "hint": "锁定多张人设/场景图保持角色一致性",
    },
]

COMFY_TEMPLATES = [
    {
        "id": "qwen-image-2.1",
        "label": "Qwen-Image 2.1（文生图 / 修图）",
        "clip_type": "qwen_image",
        "defaults": {
            "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
            "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
            "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
            "sampler": "euler",
            "scheduler": "simple",
            "steps": 35,
            "cfg": 5.0,
            "width": 1024,
            "height": 1536,
        },
    },
    {
        "id": "flux",
        "label": "FLUX（单文本编码器 + UNET + VAE）",
        "clip_type": "flux",
        "defaults": {
            "diffusion": "",
            "text_encoder": "",
            "vae": "",
            "sampler": "euler",
            "scheduler": "simple",
            "steps": 28,
            "cfg": 3.5,
            "width": 1024,
            "height": 1024,
        },
    },
    {
        "id": "sd-generic",
        "label": "通用三件套（UNET + CLIP + VAE）",
        "clip_type": "stable_diffusion",
        "defaults": {
            "diffusion": "",
            "text_encoder": "",
            "vae": "",
            "sampler": "euler",
            "scheduler": "normal",
            "steps": 28,
            "cfg": 5.0,
            "width": 1024,
            "height": 1024,
        },
    },
]
COMFY_SAMPLERS = [
    "euler",
    "er_sde",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_3m_sde",
    "uni_pc",
    "heun",
    "res_multistep",
]
COMFY_SCHEDULERS = [
    "simple",
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "beta",
    "ddim_uniform",
]
COMFY_CLIP_TYPES = [
    "qwen_image",
    "flux",
    "flux2",
    "sd3",
    "stable_diffusion",
    "lumina2",
    "wan",
    "chroma",
    "hidream",
]
COMFY_BUILTIN_PRESETS = [
    {
        "id": "builtin:omni-bf16-35",
        "builtin": True,
        "name": "Omni BF16 · 35步精细",
        "template": "qwen-image-2.1",
        "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
        "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
        "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
        "loras": [],
        "sampler": "euler",
        "scheduler": "simple",
        "steps": 35,
        "cfg": 5.0,
        "width": 1024,
        "height": 1536,
    },
    {
        "id": "builtin:omni-nvfp4-35",
        "builtin": True,
        "name": "Omni NVFP4 · Blackwell 极速",
        "template": "qwen-image-2.1",
        "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-NVFP4-comfy.safetensors",
        "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
        "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
        "loras": [],
        "sampler": "euler",
        "scheduler": "simple",
        "steps": 35,
        "cfg": 5.0,
        "width": 1024,
        "height": 1536,
    },
    {
        "id": "builtin:omni-bf16-turbo8",
        "builtin": True,
        "name": "Omni BF16 + Turbo · 8步加速",
        "template": "qwen-image-2.1",
        "diffusion": "https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-BF16/diffusion_pytorch_model.safetensors",
        "text_encoder": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_bf16.safetensors",
        "vae": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors",
        "loras": [
            {
                "repo_id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
                "weight_name": "chatrlabs-omni-turbo-8step-fp32.safetensors",
                "scale": 1.0,
            }
        ],
        "sampler": "euler",
        "scheduler": "simple",
        "steps": 8,
        "cfg": 1.0,
        "width": 1024,
        "height": 1536,
    },
]


GPUS = [
    {"id": "A100", "label": "A100", "hint": "推荐，生图/视频主力"},
    {"id": "H100", "label": "H100", "hint": "高算力，适合 FLUX.2 / 视频"},
    {"id": "G4", "label": "G4 · RTX PRO 6000", "hint": "大显存新卡，适合视频"},
    {"id": "L4", "label": "L4", "hint": "适合 Q5 量化生图"},
    {"id": "T4", "label": "T4", "hint": "仅轻量测试"},
]
IMAGE_MODELS = catalog_entries("image")
IMAGE_SIZES = [
    {"label": label, "width": w, "height": h}
    for label, w, h in (
        ("1:1", 1024, 1024), ("2:3", 768, 1152), ("3:2", 1152, 768),
        ("3:4", 896, 1152), ("4:3", 1152, 896), ("9:16", 768, 1280),
        ("16:9", 1280, 768), ("2:3 高清", 1024, 1536), ("3:2 高清", 1536, 1024),
    )
]
VIDEO_MODELS = catalog_entries("video")
VIDEO_WORKFLOWS = [
    {"id": "t2va", "label": "文生视频 + 音频", "needs": []},
    {"id": "fl2va", "label": "首帧 / 尾帧", "needs": ["first_or_last"]},
    {"id": "ref2va", "label": "图片 / 视频参考", "needs": ["image_or_video"]},
]
VIDEO_OFFLOAD_MODES = [
    {"id": "auto", "label": "自动", "hint": "按任务规划卸载"},
    {"id": "component", "label": "组件级", "hint": "每次载入一个完整组件"},
    {"id": "group", "label": "逐层", "hint": "从主存或磁盘分组载入模型层"},
    {"id": "none", "label": "关闭", "hint": "模型权重常驻显存"},
]
VIDEO_H3_PRECISIONS = [
    {"id": "bf16", "label": "BF16 · 原精度", "hint": "默认原精度，对应界面「允许量化」关闭", "ui_allow_quant": False},
    {"id": "auto_int8", "label": "自动 · 允许 INT8", "hint": "显存紧张时按需启用 INT8 量化，对应界面「允许量化」开启（推荐）", "ui_allow_quant": True},
    {"id": "int8_encoder", "label": "仅编码器 INT8", "hint": "手动仅量化编码器（退出自动规划开关）"},
    {"id": "int8_denoiser", "label": "仅去噪器 INT8", "hint": "手动仅量化去噪器（退出自动规划开关）"},
    {"id": "int8_both", "label": "编码器与去噪器 INT8", "hint": "手动同时量化编码器与去噪器（退出自动规划开关）"},
]
VIDEO_FPS, VIDEO_FRAME_ALIGN_STEP, VIDEO_FRAME_ALIGN_OFFSET = 24, 17, 5
VIDEO_FRAME_PRESETS = [
    {"frames": f, "label": label, "duration_s": round(f / VIDEO_FPS, 2)}
    for f, label in ((124, "5 秒"), (175, "7 秒"), (243, "10 秒"), (345, "14 秒"))
]


LIMITS = {
    "size_min": 512, "size_max": 1536, "size_step": 64,
    "steps_min": 2, "steps_max": 60,
    "cfg_min": 1.0, "cfg_max": 12.0,
    "frames_min": 120, "frames_max": 345,  # Largest 17*n+5 frame count within 15 seconds at 24 fps.
    "count_max": 4, "loras_max": 4, "lora_scale_max": 2.5, "refs_max": 6,
    "idle_minutes_min": 5, "idle_minutes_max": 60,
    "poll_rounds_min": 1, "poll_rounds_max": 10,
    "prompt_max": 12000, "negative_max": 1200, "upload_max_mb": 12, "video_upload_max_mb": 64,
    "queue_max": QUEUE_MAX,
}
VIDEO_ALIGNED_FRAMES: tuple[int, ...] = tuple(
    f for f in range(LIMITS["frames_min"], LIMITS["frames_max"] + 1)
    if (f - VIDEO_FRAME_ALIGN_OFFSET) % VIDEO_FRAME_ALIGN_STEP == 0
)


def align_h3_frames(num_frames: int) -> int:
    """Align frame count upward to the nearest MiniMax-H3 `17*n + 5` value within `[frames_min, frames_max]`."""
    clamped = max(LIMITS["frames_min"], min(LIMITS["frames_max"], int(num_frames)))
    return min(LIMITS["frames_max"], clamped + (VIDEO_FRAME_ALIGN_OFFSET - clamped) % VIDEO_FRAME_ALIGN_STEP)


def is_h3_frames_aligned(num_frames: object) -> bool:
    return (
        type(num_frames) is int
        and LIMITS["frames_min"] <= num_frames <= LIMITS["frames_max"]
        and (num_frames - VIDEO_FRAME_ALIGN_OFFSET) % VIDEO_FRAME_ALIGN_STEP == 0
    )


def nearest_h3_frames(num_frames: int) -> tuple[int, int]:
    """Return `(lower_or_equal, upper_or_equal)` aligned `17*n + 5` frame counts around `num_frames`."""
    return max((f for f in VIDEO_ALIGNED_FRAMES if f <= num_frames), default=VIDEO_ALIGNED_FRAMES[0]), align_h3_frames(num_frames)


DEFAULTS = {
    "image": {"width": 768, "height": 1152, "steps": 35, "cfg": 5.0, "model": DEFAULT_IMAGE_MODEL_ID},
    "video": {"width": 1280, "height": 768, "steps": 30, "cfg": 5.0, "num_frames": 124, "workflow": "t2va", "offload_mode": "auto", "h3_precision": "bf16", "model": DEFAULT_VIDEO_MODEL_ID},
    "gpu": "A100",
    "gpu_pool": ["A100"],
    "poll_rounds": 2,
    "poll_all_proxies": False,
    "idle_minutes": 10,
}
