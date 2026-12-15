"""Bounded image inputs and private, conversation-scoped originals for chat replay."""
import base64
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .harness_paths import private_dir, profile_home
from .harness_errors import HarnessError

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
ImageId = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ImageName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class ChatImageUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ImageName
    data_url: str = Field(min_length=1, max_length=32 + 4 * ((MAX_IMAGE_BYTES + 2) // 3))


class ChatImageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ImageName
    id: ImageId
    size: int = Field(gt=0, le=MAX_IMAGE_BYTES)


def image_folder(root, key) -> Path:
    return profile_home(root) / "conversations" / key / "images"


def _decode(upload):
    header, _, encoded = upload.data_url.partition(",")
    mime = header.removeprefix("data:").removesuffix(";base64")
    if mime not in IMAGE_FORMATS or header != f"data:{mime};base64":
        raise HarnessError("media_invalid")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if not 0 < len(raw) <= MAX_IMAGE_BYTES:
            raise ValueError("size")
        with Image.open(io.BytesIO(raw), formats=[IMAGE_FORMATS[mime]]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS or getattr(image, "is_animated", False):
                raise ValueError("dimensions or animation")
            image.load()
        return raw
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HarnessError("media_invalid") from exc


def resolve_images(root, key, images):
    result = []
    total = 0
    for item in images:
        if isinstance(item, ChatImageUpload):
            raw = _decode(item)
            ref = ChatImageRef(name=item.name, id=hashlib.sha256(raw).hexdigest(), size=len(raw))
        else:
            if not key:
                raise HarnessError("media_invalid")
            try:
                raw = (image_folder(root, key) / item.id).read_bytes()
            except FileNotFoundError as exc:
                raise HarnessError("media_invalid") from exc
            if len(raw) != item.size or hashlib.sha256(raw).hexdigest() != item.id:
                raise HarnessError("media_invalid")
            ref = item
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            raise HarnessError("media_invalid")
        result.append((ref, raw))
    return result


def save_images(root, key, images):
    folder = private_dir(image_folder(root, key))
    for ref, raw in images:
        path = folder / ref.id
        if not path.exists():
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                pending = Path(tmp.name)
                try:
                    tmp.write(raw)
                    tmp.close()
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)


def prune_images(root, key, rows):
    folder = image_folder(root, key)
    if folder.is_dir():
        keep = {ref["id"] for row in rows for ref in row.get("attachments", [])}
        for path in folder.iterdir():
            if path.name not in keep:
                path.unlink(missing_ok=True)
