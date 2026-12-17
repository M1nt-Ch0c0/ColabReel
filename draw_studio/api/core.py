from __future__ import annotations

import hmac
import math
import os
import re
import stat as stat_mod
import threading
import time
from collections import OrderedDict
from datetime import timezone
from email.utils import formatdate, parsedate_to_datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import Response, StreamingResponse

from ..generation.catalog import LIMITS
from ..runtime import Runtime
from ..workflows.asset_download import valid_download
from .errors import error_response

COOKIE = "qp_auth"
MAX_BODY = 16 * 1024 * 1024
IMMUTABLE = "private, max-age=31536000, immutable"
_CHUNK_SIZE = 64 * 1024
MAX_RANGES = 64
MAX_RANGE_DIGITS = 32


def runtime(request: Request) -> Runtime:
    rt = getattr(getattr(request.app, "state", None), "runtime", None)
    if rt is None:
        raise HTTPException(
            503,
            detail={"code": "service_unavailable", "error": "服务尚未就绪", "details": {}},
        )
    return rt


State = Annotated[Runtime, Depends(runtime)]


class LoginAttempts:
    WINDOW_SECONDS = 600.0
    MAX_FAILURES = 8
    MAX_TRACKED_IPS = 4096

    def __init__(self):
        self.failures: OrderedDict[str, list[float]] = OrderedDict()
        self.lock = threading.Lock()

    def _sweep_locked(self, now: float) -> None:
        cutoff = now - self.WINDOW_SECONDS
        expired = []
        for ip, stamps in self.failures.items():
            fresh = [at for at in stamps if at > cutoff]
            if fresh:
                self.failures[ip] = fresh
            else:
                expired.append(ip)
        for ip in expired:
            self.failures.pop(ip, None)
        if len(self.failures) <= self.MAX_TRACKED_IPS:
            return
        # Evict oldest non-locked-out entries first so active lockouts stay enforced.
        for ip in list(self.failures.keys()):
            if len(self.failures) <= self.MAX_TRACKED_IPS:
                break
            if len(self.failures[ip]) < self.MAX_FAILURES:
                self.failures.pop(ip, None)
        while len(self.failures) > self.MAX_TRACKED_IPS:
            self.failures.popitem(last=False)

    def check(self, ip: str, password: str, expected: str):
        now = time.monotonic()
        with self.lock:
            self._sweep_locked(now)
            cutoff = now - self.WINDOW_SECONDS
            hits = [at for at in self.failures.get(ip, []) if at > cutoff]
            if len(hits) >= self.MAX_FAILURES:
                retry_after = max(1, int(math.ceil(self.WINDOW_SECONDS - (now - hits[0]))))
                raise HTTPException(
                    429,
                    detail={
                        "code": "rate_limited",
                        "error": "尝试次数过多，请 10 分钟后再试",
                        "details": {"retry_after_s": retry_after},
                    },
                    headers={"Retry-After": str(retry_after)},
                )
            if not hmac.compare_digest(password.encode(), expected.encode()):
                self.failures[ip] = [*hits, now]
                self.failures.move_to_end(ip)
                self._sweep_locked(now)
                raise HTTPException(
                    401,
                    detail={"code": "unauthorized", "error": "密码不对", "details": {}},
                )
            if hits:
                self.failures[ip] = hits
                self.failures.move_to_end(ip)
            else:
                self.failures.pop(ip, None)


def authenticated(request: Request) -> bool:
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.cookies.get(COOKIE, "")
    return hmac.compare_digest(token.encode(), runtime(request).secret["token"].encode())


class HttpBoundary:
    """Apply authentication and byte limits before the framework parses the body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        path = scope["path"].removeprefix(scope.get("root_path", "")).rstrip("/") or "/"

        def failure(code, message, status, details=None):
            return error_response(code, status, message, details)

        async def send_headers(message):
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers.setdefault("Cache-Control", "no-store")
                response_headers["X-Content-Type-Options"] = "nosniff"
                response_headers["Referrer-Policy"] = "same-origin"
                response_headers["X-Frame-Options"] = "DENY"
            await send(message)

        if path.startswith("/api/") and path != "/api/login":
            request = Request(scope)
            rt = getattr(getattr(request.app, "state", None), "runtime", None)
            if rt is None:
                return await failure("service_unavailable", "服务尚未就绪", 503)(scope, receive, send_headers)
            if not authenticated(request):
                rid = path.removeprefix("/api/rounds/") if path.startswith("/api/rounds/") else ""
                if (
                    request.method not in {"GET", "HEAD"}
                    or not rid
                    or not valid_download(
                        rt.dsh.bridge_token, rid, request.query_params.get("ticket")
                    )
                ):
                    return await failure("unauthorized", "需要登录", 401)(scope, receive, send_headers)
        if scope["method"] in {"POST", "PATCH", "DELETE"}:
            media_upload = path in ("/api/video-reference", "/api/rounds/import") and scope["method"] == "POST"
            limit = LIMITS["video_upload_max_mb"] * 1048576 if media_upload else MAX_BODY
            try:
                length = int(headers.get("content-length", 0))
                if length < 0:
                    raise ValueError
            except ValueError:
                return await failure("invalid_argument", "无效的 Content-Length", 400)(
                    scope, receive, send_headers
                )
            if length > limit:
                return await failure(
                    "payload_too_large",
                    f"请求体超过 {limit // 1048576}MB",
                    413,
                    {"limit_bytes": limit},
                )(scope, receive, send_headers)
            # Enforce the same limit for chunked requests as for Content-Length.
            received = 0

            async def bounded_receive():
                nonlocal received
                message = await receive()
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(
                        413,
                        detail={
                            "code": "payload_too_large",
                            "error": f"请求体超过 {limit // 1048576}MB",
                            "details": {"limit_bytes": limit},
                        },
                    )
                return message

            return await self.app(scope, bounded_receive, send_headers)
        await self.app(scope, receive, send_headers)


def readable(router: APIRouter, path: str, **options):
    """GET with the same representation headers on HEAD, one OpenAPI operation."""

    def register(endpoint):
        router.head(path, include_in_schema=False)(endpoint)
        return router.get(path, **options)(endpoint)

    return register


IMAGE_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            mime: {"schema": {"type": "string", "format": "binary"}}
            for mime in ("image/png", "image/jpeg", "image/webp")
        },
    }
}


def media_route(router: APIRouter, path: str, *types: str):
    content = {mime: {"schema": {"type": "string", "format": "binary"}} for mime in types}
    return readable(
        router,
        path,
        response_class=Response,
        responses={
            200: {"description": "媒体内容", "content": content},
            206: {"description": "请求的字节范围", "content": content},
            304: {"description": "缓存命中"},
            416: {
                "description": "无效的字节范围",
                "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}},
            },
        },
    )


async def raw_body(request: Request) -> bytes:
    return await request.body()


Raw = Annotated[bytes, Depends(raw_body)]


def _content_disposition(download: str) -> str:
    quoted = quote(download)
    if quoted == download:
        return f'attachment; filename="{download}"'
    return f"attachment; filename*=utf-8''{quoted}"


def _parse_ranges(header: str, file_size: int, *, max_ranges: int = MAX_RANGES) -> list[tuple[int, int]] | None:
    specs = header[6:].split(",")
    if not specs or len(specs) > max_ranges:
        return None
    ranges: list[tuple[int, int]] = []
    for spec in specs:
        match = re.fullmatch(r"(\d*)-(\d*)", spec.strip())
        if not match:
            return None
        first_s, last_s = match.groups()
        if len(first_s) > MAX_RANGE_DIGITS or len(last_s) > MAX_RANGE_DIGITS:
            return None
        try:
            if first_s:
                start = int(first_s)
                if last_s:
                    raw_end = int(last_s)
                    if start > raw_end:
                        return None
                    if start >= file_size:
                        continue
                    end = min(raw_end, file_size - 1)
                else:
                    if start >= file_size:
                        continue
                    end = file_size - 1
                ranges.append((start, end))
            elif last_s:
                suffix = int(last_s)
                if suffix <= 0 or file_size == 0:
                    continue
                ranges.append((max(0, file_size - suffix), file_size - 1))
            else:
                return None
        except ValueError:
            return None
    return ranges or None


def _if_none_match_matches(header_value: str, etag: str) -> bool:
    if not header_value:
        return False
    target = etag[2:] if etag.startswith(("W/", "w/")) else etag
    for raw_tag in header_value.split(","):
        token = raw_tag.strip()
        if token == "*":
            return True
        if token.startswith(("W/", "w/")):
            token = token[2:]
        if token == target:
            return True
    return False


def _if_range_matches(if_range: str, etag: str, mtime: float) -> bool:
    value = if_range.strip()
    if not value:
        return True
    if value.startswith(('"', "W/", "w/")):
        # RFC 9110 §13.1.5 requires strong comparison for If-Range entity tags.
        if value.startswith(("W/", "w/")) or etag.startswith(("W/", "w/")):
            return False
        return value == etag
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return False
    if dt is None:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) == int(mtime)


def _multipart_parts(
    ranges: list[tuple[int, int]], file_size: int, ctype: str, boundary: str
) -> tuple[list[tuple[bytes, int, int]], bytes, int]:
    parts: list[tuple[bytes, int, int]] = []
    total = 0
    for start, end in ranges:
        part_header = (
            f"--{boundary}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Range: bytes {start}-{end}/{file_size}\r\n\r\n"
        ).encode("latin-1")
        length = end - start + 1
        parts.append((part_header, start, length))
        total += len(part_header) + length + 2
    trailer = f"--{boundary}--\r\n".encode("latin-1")
    total += len(trailer)
    return parts, trailer, total


def _stream_file_range(file_obj, start: int, length: int):
    try:
        if start:
            file_obj.seek(start)
        remaining = length
        while remaining > 0:
            chunk = file_obj.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        file_obj.close()


def _stream_file_multipart(file_obj, parts: list[tuple[bytes, int, int]], trailer: bytes):
    try:
        for header, start, length in parts:
            yield header
            file_obj.seek(start)
            remaining = length
            while remaining > 0:
                chunk = file_obj.read(min(_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
            yield b"\r\n"
        yield trailer
    finally:
        file_obj.close()


class _ManagedFileResponse(StreamingResponse):
    """StreamingResponse with deterministic ASGI finally FD cleanup on ClientDisconnect."""

    def __init__(
        self,
        file_obj,
        content,
        *,
        status_code: int,
        media_type: str,
        headers: dict[str, str],
    ) -> None:
        super().__init__(content, status_code=status_code, media_type=media_type, headers=headers)
        self._file_obj = file_obj

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._file_obj.close()


def _image_type_from_header(head: bytes) -> str:
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _raise_not_found(not_found: str | Exception) -> None:
    if isinstance(not_found, Exception):
        raise not_found
    raise HTTPException(404, not_found)


def media_file(
    request: Request,
    path: Path | None,
    ctype: str | None,
    cache: str = "no-store",
    download: str | None = None,
    *,
    not_found: str | Exception = "文件不存在",
) -> Response:
    if not path:
        _raise_not_found(not_found)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        _raise_not_found(not_found)

    try:
        file_obj = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise

    try:
        st = os.fstat(file_obj.fileno())
        if not stat_mod.S_ISREG(st.st_mode):
            file_obj.close()
            _raise_not_found(not_found)
        resolved_ctype = ctype
        if resolved_ctype is None:
            head = file_obj.read(12)
            file_obj.seek(0)
            resolved_ctype = _image_type_from_header(head)
        file_size = st.st_size
        etag = f'"{file_size}-{st.st_mtime_ns}"'
        headers = {
            "Cache-Control": cache,
            "ETag": etag,
            "Last-Modified": formatdate(st.st_mtime, usegmt=True),
            "Accept-Ranges": "bytes",
        }
        if download:
            headers["Content-Disposition"] = _content_disposition(download)
        if (
            not download
            and cache != "no-store"
            and _if_none_match_matches(request.headers.get("if-none-match", ""), etag)
        ):
            file_obj.close()
            return Response(status_code=304, headers=headers)

        is_head = request.method == "HEAD"
        requested = request.headers.get("range", "")
        if_range = request.headers.get("if-range", "")
        if requested.startswith("bytes=") and _if_range_matches(if_range, etag, st.st_mtime):
            ranges = _parse_ranges(requested, file_size)
            if ranges is None:
                file_obj.close()
                range_headers = {"Content-Range": f"bytes */{file_size}"}
                if is_head:
                    return Response(status_code=416, headers=range_headers)
                return error_response("range_not_satisfiable", 416, headers=range_headers)
            if len(ranges) == 1:
                start, end = ranges[0]
                length = end - start + 1
                headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
                headers["Content-Length"] = str(length)
                if is_head:
                    file_obj.close()
                    return Response(status_code=206, media_type=resolved_ctype, headers=headers)
                return _ManagedFileResponse(
                    file_obj,
                    _stream_file_range(file_obj, start, length),
                    status_code=206,
                    media_type=resolved_ctype,
                    headers=headers,
                )
            boundary = f"colabreel-{st.st_mtime_ns:x}"
            parts, trailer, total_len = _multipart_parts(ranges, file_size, resolved_ctype, boundary)
            headers["Content-Length"] = str(total_len)
            mp_type = f"multipart/byteranges; boundary={boundary}"
            if is_head:
                file_obj.close()
                return Response(
                    status_code=206,
                    media_type=mp_type,
                    headers=headers,
                )
            return _ManagedFileResponse(
                file_obj,
                _stream_file_multipart(file_obj, parts, trailer),
                status_code=206,
                media_type=mp_type,
                headers=headers,
            )

        headers["Content-Length"] = str(file_size)
        if is_head:
            file_obj.close()
            return Response(status_code=200, media_type=resolved_ctype, headers=headers)
        return _ManagedFileResponse(
            file_obj,
            _stream_file_range(file_obj, 0, file_size),
            status_code=200,
            media_type=resolved_ctype,
            headers=headers,
        )
    except Exception:
        file_obj.close()
        raise


def image_type(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(12)
    return _image_type_from_header(head)


def flag(v) -> bool:
    return v.lower() in {"1", "true", "yes", "on"} if isinstance(v, str) else bool(v)
