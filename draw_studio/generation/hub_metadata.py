"""Bounded, non-executing Hugging Face metadata reads for Studio previews and LoRA checks."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError as TransportError

from ..network.routes import ProxyTransport, RouteSnapshot
from ..network.transport import build_session, system_route_snapshot

HUB = "https://huggingface.co"
MAX_JSON = 512 * 1024
MAX_HEADER = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ReadResult:
    data: bytes | None
    status: int | None = None
    error: str = ""
    transient: bool = False

    @property
    def ok(self) -> bool:
        return self.data is not None


def _active_route(route: RouteSnapshot | None, transport: ProxyTransport | None) -> RouteSnapshot:
    if route is not None:
        return route
    if transport is not None:
        return transport.snapshot()
    return system_route_snapshot()


def read_detailed(
    path: str,
    token: str,
    start: int | None = None,
    end: int | None = None,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> ReadResult:
    """Bounded read returning HTTP status and transient-failure context without full downloads."""
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = None
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
        # Keep differently signed CDN range redirects out of the same HTTP cache entry.
        params = {"range": f"{start}-{end}"}
    active = _active_route(route, transport)
    try:
        with build_session(active, bypass_private=True) as session:
            with session.get(HUB + path, headers=headers, params=params, stream=True, timeout=(2, 4)) as r:
                status = int(r.status_code)
                if status in (401, 403):
                    return ReadResult(None, status=status, error="unauthorized" if status == 401 else "forbidden", transient=False)
                if status == 404:
                    return ReadResult(None, status=status, error="not_found", transient=False)
                if status == 429:
                    return ReadResult(None, status=status, error="rate_limited", transient=True)
                if status >= 500:
                    return ReadResult(None, status=status, error=f"http_{status}", transient=True)
                if start is not None:
                    assert end is not None
                    if (
                        status != 206
                        or r.headers.get("Content-Encoding", "identity") != "identity"
                        or not re.fullmatch(rf"bytes {start}-{end}/\d+", r.headers.get("Content-Range", ""))
                    ):
                        return ReadResult(None, status=status, error="range_unsupported", transient=False)
                    data = r.raw.read(end - start + 1)
                    if len(data) != end - start + 1:
                        return ReadResult(None, status=status, error="truncated", transient=True)
                    return ReadResult(data, status=status, error="", transient=False)
                if status != 200:
                    return ReadResult(None, status=status, error=f"http_{status}", transient=False)
                data = r.raw.read(MAX_JSON + 1, decode_content=True)
                if len(data) > MAX_JSON:
                    return ReadResult(None, status=status, error="oversize", transient=False)
                return ReadResult(data, status=status, error="", transient=False)
    except requests.Timeout:
        return ReadResult(None, status=None, error="timeout", transient=True)
    except (requests.RequestException, TransportError, OSError, EOFError):
        return ReadResult(None, status=None, error="network", transient=True)


def read(
    path: str,
    token: str,
    start: int | None = None,
    end: int | None = None,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> bytes | None:
    """A range-ignoring mirror or an oversized header must not trigger a full download."""
    return read_detailed(path, token, start, end, route=route, transport=transport).data


def parse_object(data: bytes | None) -> dict:
    try:
        value = json.loads(data) if data else None
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError, UnicodeError):
        return {}


def file_url(repo: str, revision: str, file: str) -> str:
    return f"/{quote(repo, safe='/')}/resolve/{quote(revision, safe='')}/{quote(file, safe='/')}"


def safetensors_header_detailed(
    repo: str,
    revision: str,
    file: str,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> tuple[dict, ReadResult]:
    path = file_url(repo, revision, file)
    prefix_res = read_detailed(path, token, 0, 7, route=route, transport=transport)
    if not prefix_res.ok or not prefix_res.data:
        return {}, prefix_res
    size = int.from_bytes(prefix_res.data, "little")
    if not (2 <= size <= MAX_HEADER):
        return {}, ReadResult(None, status=prefix_res.status, error="header_too_large", transient=False)
    body_res = read_detailed(path, token, 8, 7 + size, route=route, transport=transport)
    if not body_res.ok:
        return {}, body_res
    return parse_object(body_res.data), body_res


def safetensors_header(
    repo: str,
    revision: str,
    file: str,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> dict:
    header, _ = safetensors_header_detailed(repo, revision, file, token, route=route, transport=transport)
    return header
