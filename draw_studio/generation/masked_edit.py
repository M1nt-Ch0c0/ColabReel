"""Crop context for a regional edit and put only the painted pixels back."""
from __future__ import annotations

import io
import math
from typing import Annotated

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, ValidationError

from .catalog import LIMITS

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
MAX_SOURCE_PIXELS = 33_554_432  # 32 MP source budget
MAX_CANVAS_PIXELS = 16_777_216  # 16 MP letterbox canvas budget


def _snap_size(v: int) -> int:
    step = LIMITS["size_step"]
    snapped = int(round(v / step) * step)
    return int(max(LIMITS["size_min"], min(LIMITS["size_max"], snapped)))


class BrushStroke(BaseModel):
    size: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
    points: list[tuple[Unit, Unit]] = Field(min_length=1, max_length=12000)


class EditMask(BaseModel):
    source_id: str = Field(pattern=r"^\d{3,7}$")
    strokes: list[BrushStroke] = Field(min_length=1, max_length=256)


def normalize_mask(raw: dict) -> dict:
    try:
        mask = EditMask.model_validate(raw)
    except ValidationError as exc:
        raise ValueError("请在一张图片上涂出要修改的位置，再提交局部改图") from exc
    if sum(len(s.points) for s in mask.strokes) > 12000:
        raise ValueError("蒙版笔迹太多，请简化选区")
    return mask.model_dump()


def source_image(store, rid: str) -> bytes:
    found = store.media_path(rid) if isinstance(rid, str) else None
    if not found or found[0] != "image":
        raise ValueError(f"图片作品 #{rid} 不存在或已移除，请重新选择")
    try:
        return found[1].read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"图片作品 #{rid} 已移除，请重新选择") from exc


def _shift_interval(start: int, end: int, limit: int) -> tuple[int, int]:
    """Shift [start, end) inside [0, limit] without shrinking unless span > limit."""
    span = end - start
    if span >= limit:
        return 0, limit
    if start < 0:
        return 0, span
    if end > limit:
        return limit - span, limit
    return start, end


def _pad_edge_replicate(crop: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Pad right/bottom to (target_w, target_h) by replicating edge pixels, keeping origin at (0, 0)."""
    if target_w <= 0 or target_h <= 0 or target_w * target_h > MAX_CANVAS_PIXELS:
        raise ValueError("局部改图画布尺寸超出安全上限")
    cw, ch = crop.size
    if target_w <= cw and target_h <= ch:
        return crop
    canvas = Image.new(crop.mode, (target_w, target_h))
    canvas.paste(crop, (0, 0))
    if target_w > cw:
        right_edge = crop.crop((cw - 1, 0, cw, ch)).resize((target_w - cw, ch), Image.Resampling.NEAREST)
        canvas.paste(right_edge, (cw, 0))
    if target_h > ch:
        bottom_edge = canvas.crop((0, ch - 1, target_w, ch)).resize((target_w, target_h - ch), Image.Resampling.NEAREST)
        canvas.paste(bottom_edge, (0, ch))
    return canvas


class MaskedEdit:
    def __init__(
        self,
        source: bytes,
        mask: dict,
        *,
        target_width: int | None = None,
        target_height: int | None = None,
    ):
        if not source:
            raise ValueError("局部改图缺少原图素材，请重新选择图片")
        with Image.open(io.BytesIO(source)) as original:
            ow, oh = original.size
            if ow <= 0 or oh <= 0 or ow * oh > MAX_SOURCE_PIXELS:
                raise ValueError("局部改图原图像素超出安全上限")
            self.original = original.convert(
                "RGBA" if "A" in original.getbands() or "transparency" in original.info else "RGB"
            )
        w, h = self.original.size
        self.mask = Image.new("L", (w, h))
        draw = ImageDraw.Draw(self.mask)
        for stroke in mask["strokes"]:
            diameter = max(1, round(stroke["size"] * min(w, h)))
            points = [(round(x * (w - 1)), round(y * (h - 1))) for x, y in stroke["points"]]
            if len(points) > 1:
                draw.line(points, fill=255, width=diameter, joint="curve")
            if diameter == 1:
                draw.point(points, fill=255)
                continue
            before = diameter // 2
            after = diameter - before - 1
            for x, y in points:
                draw.ellipse((x - before, y - before, x + after, y + after), fill=255)
        bbox = self.mask.getbbox()
        if bbox is None:
            raise ValueError("蒙版选区为空，请重新涂抹要修改的位置")
        x0, y0, x1, y1 = bbox
        pad = max(24, round(max(x1 - x0, y1 - y0) * 0.3))
        # Compute the desired padded rectangle first, then shift inside source bounds
        # so edge strokes preserve their aspect ratio instead of getting asymmetrically clipped.
        bx0, bx1 = _shift_interval(x0 - pad, x1 + pad, w)
        by0, by1 = _shift_interval(y0 - pad, y1 + pad, h)
        self.box = (bx0, by0, bx1, by1)
        self.crop = self.original.crop(self.box)
        self._active_size: tuple[int, int] = self.crop.size
        self.canvas_size: tuple[int, int] = self.crop.size
        self.sampling_width: int = self.crop.width
        self.sampling_height: int = self.crop.height
        if target_width is not None and target_height is not None:
            self.prepare_sampling(target_width, target_height)

    def prepare_sampling(self, requested_width: int, requested_height: int) -> tuple[int, int]:
        """Compute aligned remote sampling dimensions and bounded sampling-resolution letterbox."""
        cw, ch = self.crop.size
        scale = max(int(requested_width), int(requested_height)) / max(cw, ch)
        sw = _snap_size(round(cw * scale))
        sh = _snap_size(round(ch * scale))
        if sw * sh > MAX_CANVAS_PIXELS:
            raise ValueError("局部改图采样尺寸超出安全上限")
        self.sampling_width = sw
        self.sampling_height = sh

        crop_ratio = cw / ch
        target_ratio = sw / sh
        if abs(crop_ratio - target_ratio) / target_ratio <= 0.02:
            native_w, native_h = cw, ch
        elif crop_ratio > target_ratio:
            native_w, native_h = cw, max(ch, math.ceil(cw / target_ratio))
        else:
            native_w, native_h = max(cw, math.ceil(ch * target_ratio)), ch

        if native_w <= sw and native_h <= sh and native_w * native_h <= MAX_CANVAS_PIXELS:
            # Keep lossless native resolution for small crops; never upscale reference bytes unnecessarily.
            self._active_size = (cw, ch)
            self.canvas_size = (native_w, native_h)
        elif abs(crop_ratio - target_ratio) / target_ratio <= 0.02:
            self._active_size = (sw, sh)
            self.canvas_size = (sw, sh)
        else:
            fit_scale = min(sw / cw, sh / ch)
            active_w = max(1, min(sw, round(cw * fit_scale)))
            active_h = max(1, min(sh, round(ch * fit_scale)))
            self._active_size = (active_w, active_h)
            self.canvas_size = (sw, sh)
        return sw, sh

    def reference(self) -> bytes:
        canvas_w, canvas_h = self.canvas_size
        active_w, active_h = self._active_size
        if canvas_w * canvas_h > MAX_CANVAS_PIXELS:
            raise ValueError("局部改图画布尺寸超出安全上限")
        src = self.crop
        if (active_w, active_h) != src.size:
            src = src.resize((active_w, active_h), Image.Resampling.LANCZOS)
        image = _pad_edge_replicate(src, canvas_w, canvas_h)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def composite(self, generated: Image.Image) -> Image.Image:
        cw, ch = self.crop.size
        canvas_w, canvas_h = self.canvas_size
        active_cw, active_ch = self._active_size
        src = generated.convert(self.original.mode)
        if active_cw != canvas_w or active_ch != canvas_h:
            active_w = max(1, min(src.width, round(src.width * active_cw / canvas_w)))
            active_h = max(1, min(src.height, round(src.height * active_ch / canvas_h)))
            src = src.crop((0, 0, active_w, active_h))
        patch = src.resize((cw, ch), Image.Resampling.LANCZOS)
        result = self.original.copy()
        result.paste(patch, self.box, self.mask.crop(self.box))
        return result
