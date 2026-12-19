"""Reference-blob caching, thumbnail generation, and video/audio muxing for the Colab worker.

Safe to import both as ``draw_studio.colab.worker_media`` and as a flat ``worker_media``
module under ``/content`` on Colab GPU kernels.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Any

if __package__:
    from .model_registry import H3_TIMING
    from .worker_events import ReferenceMismatch
else:
    from model_registry import H3_TIMING
    from worker_events import ReferenceMismatch


def valid_sha256_hex(value: Any) -> str:
    s = str(value or "").strip().lower()
    return s if re.fullmatch(r"[0-9a-f]{64}", s) else ""


def cache_ref_blob(worker: Any, src: Path, expected_hash: str) -> Path:
    cached = worker.REF_CACHE_DIR / f"{expected_hash}.bin"
    try:
        if cached.is_file() and cached.stat().st_size > 0:
            if hashlib.sha256(cached.read_bytes()).hexdigest() == expected_hash:
                return cached
    except OSError:
        pass
    tmp = cached.with_suffix(f".bin.{os.getpid()}.tmp")
    try:
        worker.REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp)
        os.replace(tmp, cached)
        if hashlib.sha256(cached.read_bytes()).hexdigest() == expected_hash:
            return cached
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return src
    return src


def _verified_cached_blob(worker: Any, expected_hash: str) -> Path | None:
    cached = worker.REF_CACHE_DIR / f"{expected_hash}.bin"
    try:
        if cached.is_file() and cached.stat().st_size > 0:
            actual = hashlib.sha256(cached.read_bytes()).hexdigest()
            if actual == expected_hash:
                return cached
            try:
                cached.unlink()
            except OSError:
                pass
    except OSError:
        pass
    return None


def load_ref_paths(worker: Any, job: dict) -> list[Path]:
    if not job.get("has_image"):
        return []
    paths: list[Path] = []
    ref_hashes = job.get("ref_hashes") if isinstance(job.get("ref_hashes"), list) else []
    ref_count = int(job.get("ref_count") or len(ref_hashes) or 0)
    if ref_count > 0:
        for idx in range(ref_count):
            h = valid_sha256_hex(ref_hashes[idx]) if idx < len(ref_hashes) else ""
            if h:
                cached = _verified_cached_blob(worker, h)
                if cached is not None:
                    paths.append(cached)
                    continue
            p = worker.Path(f"/content/reference_{idx}.bin")
            if not p.is_file() and idx == 0:
                legacy = worker.Path("/content/reference.bin")
                if legacy.is_file():
                    p = legacy
            if not p.is_file():
                if h:
                    raise ReferenceMismatch(
                        f"REF_HASH_MISMATCH: 缺少任务指定的参考图 #{idx + 1}（expected={h[:12]}）"
                    )
                raise RuntimeError(f"缺少任务指定的参考图 #{idx + 1}，请重新提交素材")
            if h:
                actual = hashlib.sha256(p.read_bytes()).hexdigest()
                if actual != h:
                    raise ReferenceMismatch(
                        f"REF_HASH_MISMATCH: 参考图 #{idx + 1} 内容校验不一致"
                        f"（expected={h[:12]}, actual={actual[:12]}）"
                    )
                paths.append(cache_ref_blob(worker, p, h))
            else:
                paths.append(p)
        return paths
    legacy = worker.Path("/content/reference.bin")
    if legacy.exists():
        paths.append(legacy)
    return paths


def load_last_ref_path(worker: Any, job: dict) -> Path:
    h = valid_sha256_hex(job.get("last_ref_hash"))
    if h:
        cached = _verified_cached_blob(worker, h)
        if cached is not None:
            return cached
    last_path = worker.Path("/content/last_frame.bin")
    if h:
        if not last_path.is_file():
            raise ReferenceMismatch(f"REF_HASH_MISMATCH: 缺少任务指定的尾帧图（expected={h[:12]}）")
        actual = hashlib.sha256(last_path.read_bytes()).hexdigest()
        if actual != h:
            raise ReferenceMismatch(
                f"REF_HASH_MISMATCH: 尾帧图内容校验不一致"
                f"（expected={h[:12]}, actual={actual[:12]}）"
            )
        return cache_ref_blob(worker, last_path, h)
    return last_path


def save_thumb(worker: Any, img: Any) -> None:
    """Write a small JPEG preview used by the gallery; never fails the job."""
    thumb_path = worker.Path("/content/generated_thumb.jpg")
    thumb_path.unlink(missing_ok=True)
    try:
        import numpy as np
        from PIL import Image

        if not isinstance(img, Image.Image):
            if hasattr(img, "detach"):
                arr = img.detach().cpu().float().numpy()
            else:
                arr = np.asarray(img)
            arr = np.squeeze(arr)
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype != np.uint8:
                if arr.min() < 0.0:
                    arr = (arr + 1.0) * 0.5
                if arr.max() <= 1.0:
                    arr = arr * 255.0
                arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            img = Image.fromarray(arr)
        thumb = img.convert("RGB")
        thumb.thumbnail((480, 480))
        thumb.save(thumb_path, "JPEG", quality=82, optimize=True)
    except Exception as exc:
        print(f"缩略图生成跳过：{exc}", flush=True)


def save_video_with_audio(
    worker: Any,
    frames: Any,
    audio: Any,
    sample_rate: int | None,
    out_path: Path,
    fps: int,
) -> None:
    # 1. Preferred: diffusers built-in encode_video (handles video + synchronized audio)
    try:
        from diffusers.utils.export_utils import encode_video

        kwargs: dict[str, Any] = {
            "video": frames,
            "fps": fps,
            "output_path": str(out_path),
        }
        if audio is not None and sample_rate:
            kwargs["audio"] = audio
            kwargs["audio_sample_rate"] = int(sample_rate)
        encode_video(**kwargs)
        if out_path.exists() and out_path.stat().st_size > 1024:
            print(f"encode_video 封装成功（含音轨={audio is not None}）", flush=True)
            return
    except Exception as exc:
        print(f"encode_video 回退到 ffmpeg 封装：{exc}", flush=True)

    # 2. Fallback: export_to_video + ffmpeg audio mux
    from diffusers.utils import export_to_video

    silent_mp4 = out_path.with_suffix(".silent.mp4")
    export_to_video(frames, str(silent_mp4), fps=fps)

    if audio is not None and sample_rate:
        import numpy as np
        import scipy.io.wavfile as wavfile

        wav_path = out_path.with_suffix(".wav")
        arr = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        arr = np.squeeze(arr)
        if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        arr = np.clip(arr, -1.0, 1.0)
        wavfile.write(str(wav_path), int(sample_rate), (arr * 32767.0).astype(np.int16))
        worker._sh(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(silent_mp4),
                "-i",
                str(wav_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )
        silent_mp4.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
    else:
        os.replace(silent_mp4, out_path)


def h3_video_reference(path: Path, continuation_frames: int, audio_rate: int):
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3VideoReference

    clip = MiniMaxH3VideoReference.from_file(path)
    if clip.audio is not None and (clip.sample_rate != audio_rate or clip.audio.shape[0] > 2):
        import av
        import torch

        # The audio VAE accepts mono or stereo. Use the stream layout for a surround downmix.
        with av.open(str(path)) as container:
            layout = container.streams.audio[0].layout
        frame = av.AudioFrame.from_ndarray(clip.audio.numpy(), format="fltp", layout=layout)
        frame.sample_rate = clip.sample_rate
        target_layout = "mono" if clip.audio.shape[0] == 1 else "stereo"
        resampler = av.AudioResampler(format="fltp", layout=target_layout, rate=audio_rate)
        blocks = resampler.resample(frame) + resampler.resample(None)
        clip.audio = torch.cat([torch.from_numpy(block.to_ndarray()) for block in blocks], dim=-1) if blocks else None
        clip.sample_rate = audio_rate if blocks else None

    if continuation_frames:
        aligned = H3_TIMING.round_up(continuation_frames)
        # Use the same frame boundaries as Diffusers, even for fractional or low source rates.
        slots = np.floor(np.arange(len(clip.frames) + 1) * (H3_TIMING.fps / clip.fps) + 0.5).astype(np.int64)
        start = int(slots[-1]) - aligned
        if start > 0:
            indices = np.searchsorted(slots, np.arange(start, start + aligned), side="right") - 1
            clip.frames = clip.frames[indices]
            clip.fps = float(H3_TIMING.fps)
            if clip.audio is not None:
                clip.audio = clip.audio[..., round(start * clip.sample_rate / H3_TIMING.fps) :]
                if not clip.audio.shape[-1]:
                    clip.audio = None
                    clip.sample_rate = None
    return clip


def h3_reference_inputs(
    images: list,
    video: Path | None,
    inputs: set[str],
    continuation_frames: int = 0,
    audio_rate: int = 32000,
) -> dict:
    if not inputs or "references" in inputs:
        try:
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

            references = [MiniMaxH3ImageReference(image=im) for im in images]
            if video is not None:
                references.append(h3_video_reference(video, continuation_frames, audio_rate))
            return {"references": references}
        except (ImportError, AttributeError) as exc:
            if video is not None:
                raise RuntimeError("读取参考视频需要支持 MiniMaxH3VideoReference.from_file 的 Diffusers 和 PyAV") from exc
            return {"references": images}
    if video is not None:
        raise RuntimeError("当前 MiniMax-H3 管线缺少 references 视频输入")
    if "reference_images" in inputs:
        return {"reference_images": images}
    if "images" in inputs:
        return {"images": images}
    if len(images) != 1 or "image" not in inputs:
        raise RuntimeError("当前 MiniMax-H3 管线不支持所选参考图输入")
    return {"image": images[0]}


def load_video_media_inputs(
    worker: Any,
    workflow: str,
    job: dict,
    ref_paths: list[Path],
    video_path: Path | None,
    last_path: Path,
    *,
    has_first: bool,
    has_last: bool,
    input_names: set[str],
    num_frames: int,
    audio_rate: int,
) -> dict[str, Any]:
    """Load reference images, video clip, and last frame into MiniMax-H3 pipeline kwargs."""
    from PIL import Image

    extra: dict[str, Any] = {}
    if workflow == "ref2va":
        ref_imgs = []
        for p in ref_paths:
            with Image.open(p) as im:
                ref_imgs.append(im.convert("RGB"))
        continuation_frames = num_frames if job.get("video_task") == "continue" else 0
        extra.update(
            worker._h3_reference_inputs(
                ref_imgs, video_path, input_names, continuation_frames, audio_rate
            )
        )
        print(f"已加载 {len(ref_imgs)} 张参考图、{int(video_path is not None)} 段参考视频", flush=True)
    elif workflow == "fl2va":
        if has_first:
            with Image.open(ref_paths[0]) as im:
                extra["image"] = im.convert("RGB")
        if has_last:
            with Image.open(last_path) as im:
                last_img = im.convert("RGB")
            print(f"加载尾帧图：{last_img.size}", flush=True)
            if input_names and "last_image" not in input_names:
                raise RuntimeError("当前 MiniMax-H3 管线缺少尾帧输入")
            extra["last_image"] = last_img
    return extra


def extract_video_outputs(results: Any) -> tuple[Any, Any, int]:
    """Extract (frames, audio, sample_rate) across ModularPipeline return variants."""
    frames = None
    audio = None
    sample_rate = 32000

    if isinstance(results, dict):
        vids = results.get("videos") or results.get("frames")
        frames = vids[0] if isinstance(vids, (list, tuple)) and len(vids) > 0 else vids
        auds = results.get("audio")
        audio = auds[0] if isinstance(auds, (list, tuple)) and len(auds) > 0 else auds
        sample_rate = results.get("sampling_rate") or results.get("audio_sample_rate") or 32000
    elif isinstance(results, tuple):
        frames = results[0][0] if isinstance(results[0], (list, tuple)) else results[0]
        if len(results) > 1:
            audio = results[1][0] if isinstance(results[1], (list, tuple)) else results[1]
        if len(results) > 2 and results[2]:
            sample_rate = results[2]
    else:
        vids = getattr(results, "videos", None) or getattr(results, "frames", None) or getattr(results, "images", None)
        frames = vids[0] if isinstance(vids, (list, tuple)) and len(vids) > 0 else vids
        auds = getattr(results, "audio", None)
        audio = auds[0] if isinstance(auds, (list, tuple)) and len(auds) > 0 else auds
        sample_rate = getattr(results, "sampling_rate", None) or 32000

    # MiniMaxH3AudioDecodeStep returns shape (1, 2, num_samples); squeeze batch dim so encode_video keeps stereo.
    if audio is not None and getattr(audio, "ndim", 0) == 3 and audio.shape[0] == 1:
        audio = audio[0]

    if frames is None:
        raise RuntimeError(f"MiniMax-H3 未返回视频帧（返回类型：{type(results).__name__}）")
    return frames, audio, int(sample_rate)
