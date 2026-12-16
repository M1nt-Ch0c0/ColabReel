"""Bounded, non-executing Hugging Face metadata reads for Studio previews and LoRA checks."""
from __future__ import annotations

from dataclasses import dataclass
import http.cookiejar
import json
import queue
import re
from threading import Lock
import time
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import HTTPError as TransportError

from ..network.routes import ProxyTransport, RouteSnapshot
from ..network.transport import build_session, system_route_snapshot

HUB = "https://huggingface.co"
MAX_JSON = 512 * 1024
MAX_HEADER = 2 * 1024 * 1024
PREFETCH_HEADER_BYTES = 128 * 1024
DEFAULT_TIMEOUT: tuple[float, float] = (5.0, 10.0)
_CONTENT_RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class _BlockAllCookies(http.cookiejar.CookiePolicy):
    """Prevent metadata sessions from storing or replaying cookies across requests or redirects."""

    netscape = True
    rfc2965 = False
    hide_cookie2 = True

    def set_ok(self, cookie, request) -> bool:
        return False

    def return_ok(self, cookie, request) -> bool:
        return False

    def domain_return_ok(self, domain, request) -> bool:
        return False

    def path_return_ok(self, path, request) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class ReadResult:
    data: bytes | None
    status: int | None = None
    error: str = ""
    transient: bool = False

    @property
    def ok(self) -> bool:
        return self.data is not None


def resolve_route(
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> RouteSnapshot:
    if route is not None:
        return route
    if transport is not None:
        return transport.snapshot()
    return system_route_snapshot()


_active_route = resolve_route


def _new_session(route: RouteSnapshot) -> requests.Session:
    session = build_session(route, bypass_private=True)
    session.cookies.set_policy(_BlockAllCookies())
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


class SessionPool:
    """Thread-safe pool of exclusively checked-out RoutedSession instances bound to one RouteSnapshot."""

    def __init__(self, route: RouteSnapshot, *, max_idle: int = 16) -> None:
        self.route = route
        self._max_idle = max(1, int(max_idle))
        self._idle: queue.SimpleQueue[requests.Session] = queue.SimpleQueue()
        self._lock = Lock()
        self._closed = False

    def acquire(self) -> requests.Session:
        with self._lock:
            if not self._closed:
                try:
                    return self._idle.get_nowait()
                except queue.Empty:
                    pass
        return _new_session(self.route)

    def release(self, session: requests.Session, *, discard: bool = False) -> None:
        if discard:
            try:
                session.close()
            except Exception:
                pass
            return
        with self._lock:
            if self._closed or self._idle.qsize() >= self._max_idle:
                should_close = True
            else:
                self._idle.put(session)
                should_close = False
        if should_close:
            try:
                session.close()
            except Exception:
                pass

    def close(self) -> None:
        sessions: list[requests.Session] = []
        with self._lock:
            self._closed = True
            while True:
                try:
                    sessions.append(self._idle.get_nowait())
                except queue.Empty:
                    break
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass

    def __enter__(self) -> SessionPool:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def session_pool(
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    *,
    max_idle: int = 16,
) -> SessionPool:
    return SessionPool(resolve_route(route, transport), max_idle=max_idle)


def _effective_timeout(
    timeout: tuple[float, float],
    deadline: float | None,
) -> tuple[float, float] | None:
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return None
    connect_t, read_t = timeout
    bounded = max(0.5, remaining)
    return (min(connect_t, bounded), min(read_t, bounded))


def _read_bounded(raw, limit: int, *, decode_content: bool = False) -> bytes:
    """Read up to ``limit`` bytes cleanly across chunked or TLS record boundaries."""
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk = raw.read(remaining, decode_content=decode_content)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_detailed(
    path: str,
    token: str,
    start: int | None = None,
    end: int | None = None,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    session: requests.Session | None = None,
    session_pool: SessionPool | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    deadline: float | None = None,
) -> ReadResult:
    """Bounded read returning HTTP status and transient-failure context without full downloads."""
    req_timeout = _effective_timeout(timeout, deadline)
    if req_timeout is None:
        return ReadResult(None, status=None, error="timeout", transient=True)
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = None
    if start is not None:
        assert end is not None and start >= 0 and end >= start
        headers["Range"] = f"bytes={start}-{end}"
        # Keep differently signed CDN range redirects out of the same HTTP cache entry.
        params = {"range": f"{start}-{end}"}

    active_session: requests.Session | None = None
    owned_session: requests.Session | None = None
    checked_out_pool: SessionPool | None = None
    discard = False
    try:
        if session is not None:
            active_session = session
        elif session_pool is not None:
            active_session = session_pool.acquire()
            checked_out_pool = session_pool
        else:
            active_session = _new_session(resolve_route(route, transport))
            owned_session = active_session

        with active_session.get(
            HUB + path,
            headers=headers,
            params=params,
            stream=True,
            timeout=req_timeout,
        ) as r:
            status = int(r.status_code)
            if status in (401, 403):
                discard = True
                return ReadResult(
                    None,
                    status=status,
                    error="unauthorized" if status == 401 else "forbidden",
                    transient=False,
                )
            if status == 404:
                discard = True
                return ReadResult(None, status=status, error="not_found", transient=False)
            if status == 429:
                discard = True
                return ReadResult(None, status=status, error="rate_limited", transient=True)
            if status >= 500:
                discard = True
                return ReadResult(None, status=status, error=f"http_{status}", transient=True)
            if start is not None:
                assert end is not None
                if status != 206 or r.headers.get("Content-Encoding", "identity") != "identity":
                    discard = True
                    return ReadResult(None, status=status, error="range_unsupported", transient=False)
                match = _CONTENT_RANGE_RE.fullmatch(r.headers.get("Content-Range", "").strip())
                if not match:
                    discard = True
                    return ReadResult(None, status=status, error="range_unsupported", transient=False)
                actual_start, actual_end, total = (
                    int(match.group(1)),
                    int(match.group(2)),
                    int(match.group(3)),
                )
                if (
                    actual_start != start
                    or actual_end < actual_start
                    or total <= actual_end
                    or actual_end != min(end, total - 1)
                ):
                    discard = True
                    return ReadResult(None, status=status, error="range_unsupported", transient=False)
                expected_len = actual_end - actual_start + 1
                data = _read_bounded(r.raw, expected_len + 1, decode_content=False)
                if len(data) != expected_len:
                    discard = True
                    return ReadResult(None, status=status, error="truncated", transient=True)
                return ReadResult(data, status=status, error="", transient=False)
            if status != 200:
                discard = True
                return ReadResult(None, status=status, error=f"http_{status}", transient=False)
            data = _read_bounded(r.raw, MAX_JSON + 1, decode_content=True)
            if len(data) > MAX_JSON:
                discard = True
                return ReadResult(None, status=status, error="oversize", transient=False)
            return ReadResult(data, status=status, error="", transient=False)
    except requests.Timeout:
        discard = True
        return ReadResult(None, status=None, error="timeout", transient=True)
    except (requests.RequestException, TransportError, OSError, EOFError):
        discard = True
        return ReadResult(None, status=None, error="network", transient=True)
    finally:
        if checked_out_pool is not None and active_session is not None:
            checked_out_pool.release(active_session, discard=discard)
        elif owned_session is not None:
            try:
                owned_session.close()
            except Exception:
                pass


def read(
    path: str,
    token: str,
    start: int | None = None,
    end: int | None = None,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    session: requests.Session | None = None,
    session_pool: SessionPool | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    deadline: float | None = None,
) -> bytes | None:
    """A range-ignoring mirror or an oversized header must not trigger a full download."""
    return read_detailed(
        path,
        token,
        start,
        end,
        route=route,
        transport=transport,
        session=session,
        session_pool=session_pool,
        timeout=timeout,
        deadline=deadline,
    ).data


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
    session: requests.Session | None = None,
    session_pool: SessionPool | None = None,
    deadline: float | None = None,
) -> tuple[dict, ReadResult]:
    path = file_url(repo, revision, file)
    local_session: requests.Session | None = None
    if session is None and session_pool is None:
        try:
            local_session = _new_session(resolve_route(route, transport))
        except (requests.RequestException, TransportError, OSError, EOFError):
            return {}, ReadResult(None, status=None, error="network", transient=True)
    try:
        use_session = session if session is not None else local_session
        first_res = read_detailed(
            path,
            token,
            0,
            PREFETCH_HEADER_BYTES - 1,
            route=route,
            transport=transport,
            session=use_session,
            session_pool=session_pool,
            deadline=deadline,
        )
        if not first_res.ok or not first_res.data:
            return {}, first_res
        data = first_res.data
        if len(data) < 8:
            return {}, ReadResult(None, status=first_res.status, error="truncated", transient=True)
        size = int.from_bytes(data[:8], "little")
        if not (2 <= size <= MAX_HEADER):
            return {}, ReadResult(None, status=first_res.status, error="header_too_large", transient=False)
        needed = 8 + size
        if len(data) >= needed:
            return parse_object(data[8:needed]), first_res
        if len(data) < PREFETCH_HEADER_BYTES:
            return {}, ReadResult(None, status=first_res.status, error="truncated", transient=False)
        tail_res = read_detailed(
            path,
            token,
            len(data),
            needed - 1,
            route=route,
            transport=transport,
            session=use_session,
            session_pool=session_pool,
            deadline=deadline,
        )
        if not tail_res.ok or not tail_res.data:
            return {}, tail_res
        body = data[8:] + tail_res.data
        if len(body) != size:
            return {}, ReadResult(None, status=tail_res.status, error="truncated", transient=True)
        return parse_object(body), tail_res
    finally:
        if local_session is not None:
            try:
                local_session.close()
            except Exception:
                pass


def safetensors_header(
    repo: str,
    revision: str,
    file: str,
    token: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    session: requests.Session | None = None,
    session_pool: SessionPool | None = None,
    deadline: float | None = None,
) -> dict:
    header, _ = safetensors_header_detailed(
        repo,
        revision,
        file,
        token,
        route=route,
        transport=transport,
        session=session,
        session_pool=session_pool,
        deadline=deadline,
    )
    return header
