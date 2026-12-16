import io
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Body, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from ..generation.catalog import LIMITS
from ..media import image_crop, import_media, video_clip, video_frame
from . import responses
from .core import IMAGE_BODY, IMMUTABLE, Raw, State, image_type, media_file, media_route, readable
from .requests.library import (
    BulkDeleteInput,
    BulkStarInput,
    CleanupInput,
    DeleteRoundInput,
    PurgeAllInput,
    PurgeInput,
    RestoreInput,
    StarRoundInput,
    UseRoundInput,
)

router = APIRouter(prefix="/api", tags=["作品库与参考图"])


@readable(router, "/storage")
def storage(s: State) -> responses.Storage:
    return s.store.storage_stats()


@readable(router, "/rounds")
def rounds(
    s: State,
    kind: str = "",
    starred: bool | None = None,
    q: str = "",
    order: str = "desc",
    offset: int = 0,
    limit: int = 0,
) -> responses.GalleryPage:
    return s.store.list(
        kind=kind,
        starred=starred,
        q=q.strip(),
        order=order,
        offset=max(0, offset),
        limit=max(0, min(1000, limit)),
    )


class FrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    position: Literal["first", "last", "time"] = "first"
    time_s: float = 0


class ClipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start_s: float
    end_s: float
    mute: bool = False


class CropRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    x: int = Field(ge=0, strict=True)
    y: int = Field(ge=0, strict=True)
    width: int = Field(gt=0, strict=True)
    height: int = Field(gt=0, strict=True)


@router.post(
    "/rounds/import",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                mime: {"schema": {"type": "string", "format": "binary"}}
                for mime in ("image/png", "image/jpeg", "image/webp", "video/mp4")
            },
        }
    },
)
def import_round(raw: Raw, s: State, kind: Literal["image", "video"], name: str = "") -> responses.ItemId:
    limit_mb = LIMITS["video_upload_max_mb" if kind == "video" else "upload_max_mb"]
    limit_bytes = limit_mb * 1048576
    if not raw or len(raw) > limit_bytes:
        raise HTTPException(
            413,
            detail={
                "code": "payload_too_large",
                "error": f"素材为空或超过 {limit_mb} MB",
                "details": {"limit_bytes": limit_bytes},
            },
        )
    return {"id": import_media(s.store, raw, kind, name)}


def source_media(s, rid: str, kind: Literal["image", "video"]) -> Path:
    found = s.store.media_path(rid)
    if not found:
        raise HTTPException(404, "原素材已移除")
    if found[0] != kind:
        raise ValueError("请选择一个图片作品" if kind == "image" else "请选择一个视频作品")
    return found[1]


@router.post("/rounds/{rid}/crop")
def crop_round(rid: str, body: CropRequest, s: State) -> responses.ItemId:
    return {"id": image_crop(s.store, rid, source_media(s, rid, "image"), **body.model_dump())}


@router.post("/rounds/{rid}/frame")
def extract_frame(rid: str, body: FrameRequest, s: State) -> responses.ItemId:
    return {"id": video_frame(s.store, rid, source_media(s, rid, "video"), body.position, body.time_s)}


@router.post("/rounds/{rid}/clip")
def extract_clip(rid: str, body: ClipRequest, s: State) -> responses.ItemId:
    return {"id": video_clip(s.store, rid, source_media(s, rid, "video"), body.start_s, body.end_s, body.mute)}


@router.post("/rounds/delete")
def delete_rounds(body: BulkDeleteInput, s: State) -> responses.DeletedMedia:
    return s.store.delete(body.ids, permanent=body.permanent)


@router.post("/rounds/star")
def star_rounds(body: BulkStarInput, s: State) -> responses.StarredItems:
    return {
        "ok": True,
        "updated": [i for i in body.ids if s.store.set_star(i, body.starred)],
        "starred": body.starred,
    }


@router.post("/rounds/cleanup")
def cleanup(body: CleanupInput, s: State) -> responses.Cleanup:
    filters = dict(
        older_than_days=body.older_than_days,
        keep_latest=body.keep_latest,
        kind=body.kind,
        include_starred=body.include_starred,
        max_mb=body.max_mb,
    )
    if body.dry_run:
        plan = s.store.cleanup_plan(**filters)
        deleted = {}
    else:
        plan, applied = s.store.apply_cleanup(body.expected_ids, **filters, permanent=body.permanent)
        deleted = {"deleted": applied["deleted"], "permanent": applied["permanent"]}
    return {
        "dry_run": body.dry_run,
        "matched": [item["id"] for item in plan],
        "count": len(plan),
        "bytes": sum(item["bytes"] for item in plan),
        **deleted,
    }


def serve_round(request: Request, found: tuple[str, Path] | None, **options):
    if not found:
        raise HTTPException(404, "作品不存在")
    kind, path = found
    return media_file(request, path, "video/mp4" if kind == "video" else "image/png", **options)


@media_route(router, "/rounds/{rid}", "image/png", "video/mp4")
def round_media(rid: str, request: Request, s: State, download: bool = False):
    found = s.store.media_path(rid)
    filename = f"colabreel-{rid}{found[1].suffix}" if found and download else None
    cache = "no-store" if "ticket" in request.query_params else IMMUTABLE
    return serve_round(request, found, cache=cache, download=filename)


@media_route(router, "/rounds/{rid}/thumb", "image/jpeg")
def round_thumb(rid: str, request: Request, s: State):
    return media_file(request, s.store.thumb_path(rid), "image/jpeg", IMMUTABLE)


@readable(router, "/rounds/{rid}/meta")
def round_meta(rid: str, s: State) -> responses.MediaDetails:
    item = s.store.get(rid)
    if not item:
        raise HTTPException(404, "作品不存在")
    return item


@router.delete("/rounds/{rid}")
@router.post("/rounds/{rid}/delete")
def delete_round(
    rid: str,
    request: Request,
    s: State,
    permanent: bool | None = None,
    body: DeleteRoundInput = Body(default_factory=DeleteRoundInput),
) -> responses.DeletedMedia:
    purge_flag = permanent if request.method == "DELETE" and permanent is not None else body.permanent
    result = s.store.delete([rid], permanent=purge_flag)
    if not result["deleted"]:
        raise HTTPException(404, "作品不存在")
    return result


@router.post("/rounds/{rid}/star")
@router.patch("/rounds/{rid}/star")
def star_round(
    rid: str,
    s: State,
    body: StarRoundInput = Body(default_factory=StarRoundInput),
) -> responses.StarredMedia:
    if not s.store.set_star(rid, body.starred):
        raise HTTPException(404, "作品不存在")
    return {"ok": True, "id": rid, "starred": body.starred}


@router.post("/rounds/{rid}/use")
def use_round(
    rid: str,
    s: State,
    slot: str = "first",
    body: UseRoundInput = Body(default_factory=UseRoundInput),
) -> responses.SelectedReference:
    target = body.slot or slot
    if target not in ("first", "last", "video"):
        raise ValueError("未知的参考素材位置")
    try:
        s.studio.use_round(rid, target, append=body.append, prepend=body.prepend)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    return {"ok": True, "slot": target, "references": s.studio.refs_report()}


@readable(router, "/trash")
def trash(s: State) -> responses.TrashPage:
    return s.store.trash_list()


@router.post("/trash/restore")
def restore(body: RestoreInput, s: State) -> responses.RestoredMedia:
    return s.store.restore(body.ids)


@router.post("/trash/purge")
def purge(body: PurgeInput, s: State) -> responses.PurgedMedia:
    return s.store.purge(None if isinstance(body, PurgeAllInput) else body.ids)


@media_route(router, "/trash/{rid}/thumb", "image/jpeg")
def trash_thumb(rid: str, request: Request, s: State):
    return media_file(request, s.store.thumb_path(rid, trash=True), "image/jpeg")


@media_route(router, "/trash/{rid}", "image/png", "video/mp4")
def trash_media(rid: str, request: Request, s: State):
    return serve_round(request, s.store.media_path(rid, trash=True))


def target_slot(request: Request, slot: str) -> str:
    return "last" if slot == "last" or request.url.path.endswith("/last-frame") else "first"


@media_route(router, "/video-reference", "video/mp4")
def video_reference(id: str, request: Request, s: State):
    return media_file(request, s.studio.video_ref_file(id), "video/mp4")


@router.post(
    "/video-reference",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "video/mp4": {"schema": {"type": "string", "format": "binary"}},
            },
        }
    },
)
def set_video_reference(raw: Raw, s: State) -> responses.UpdatedReferences:
    s.studio.set_video_ref(raw, "upload")
    return {"ok": True, "references": s.studio.refs_report()}


@router.delete("/video-reference")
def clear_video_reference(id: str, s: State) -> responses.UpdatedReferences:
    s.studio.clear_video_ref(id)
    return {"ok": True, "references": s.studio.refs_report()}


@media_route(router, "/reference", "image/png", "image/jpeg", "image/webp")
@media_route(router, "/last-frame", "image/png", "image/jpeg", "image/webp")
def reference(request: Request, s: State, slot: str = "first", id: str = ""):
    target = target_slot(request, slot)
    path = s.studio.ref_item_file(id) if id and target == "first" else s.studio.ref_file(target)
    if not path or not path.exists():
        raise HTTPException(404, "还没有设置")
    return media_file(request, path, image_type(path))


@router.delete("/reference")
@router.delete("/last-frame")
def clear_reference(request: Request, s: State, slot: str = "first", id: str = "") -> responses.UpdatedReferences:
    target = target_slot(request, slot)
    if id and target == "first":
        if not s.studio.remove_ref(id):
            raise HTTPException(404, "未找到该参考图")
    else:
        s.studio.clear_ref(target)
    return {"ok": True, "references": s.studio.refs_report()}


@router.post("/reference", openapi_extra=IMAGE_BODY)
@router.post("/last-frame", openapi_extra=IMAGE_BODY)
def set_reference(
    request: Request,
    raw: Raw,
    s: State,
    slot: str = "first",
    id: str = "",
    append: bool = False,
) -> responses.UploadedReference:
    target = target_slot(request, slot)
    limit_mb = LIMITS["upload_max_mb"]
    limit_bytes = limit_mb * 1048576
    if len(raw) > limit_bytes:
        raise HTTPException(
            413,
            detail={
                "code": "payload_too_large",
                "error": f"图片超过 {limit_mb}MB",
                "details": {"limit_bytes": limit_bytes},
            },
        )
    if len(raw) < 32:
        raise ValueError("图片为空或过小")
    if not (
        raw.startswith(b"\x89PNG")
        or raw.startswith(b"\xff\xd8")
        or (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP")
    ):
        raise ValueError("只接受 PNG、JPEG 或 WebP 图片")
    max_pixels = min(64_000_000, int(Image.MAX_IMAGE_PIXELS or 64_000_000))
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            img.verify()
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w * h > max_pixels:
                raise ValueError("图片尺寸无效或超过上限")
            img.load()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("图片文件损坏或格式无效") from exc
    item_id = ""
    if target == "last":
        s.studio.set_ref(target, raw, "upload")
    elif append:
        item_id = s.studio.add_ref(raw, "upload")["id"]
    elif id:
        item_id = s.studio.replace_ref(id, raw, "upload")["id"]
    else:
        s.studio.set_ref(target, raw, "upload")
        item_id = s.studio.refs_report()["items"][0]["id"]
    return {"ok": True, "slot": target, "id": item_id, "bytes": len(raw), "references": s.studio.refs_report()}


@router.post("/use-latest-image")
def use_latest(s: State) -> responses.OkId:
    latest = s.store.latest("image")
    if not latest:
        raise ValueError("还没有生成过图片")
    s.studio.use_round(latest["id"], "first")
    return {"ok": True, "id": latest["id"]}


@media_route(router, "/image", "image/png")
def latest(request: Request, s: State):
    return media_file(request, s.store.latest_media_path("image"), "image/png")
