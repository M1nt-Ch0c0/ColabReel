"""DNS-pinned public HTTP(S) fetcher with SSRF and proxy-bypass protection."""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import ssl
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable

import requests
import urllib3
from requests.adapters import HTTPAdapter
from requests.utils import prepend_scheme_if_needed, select_proxy
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.util import parse_url

from .. import __version__
from ..logs import redact_secrets
from .routes import ProxyBlockedError, ProxyTransport, RouteSnapshot
from .transport import (
    default_ca_bundle,
    ensure_route_allowed,
    proxies_for_url,
    system_route_snapshot,
    validate_proxies_mapping,
)

_LOG = logging.getLogger(__name__)
_ORIG_REQUESTS_SESSION = requests.Session

MAX_WEB_REDIRECTS = 8
_LOCAL_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "host.docker.internal",
    "gateway.docker.internal",
})
_LOCAL_SUFFIXES = (".local", ".internal", ".localhost")
_EXTRA_PROXY_CRED_RE = re.compile(r"(socks4a?://)[^/\s?#]+@", re.IGNORECASE)


def sanitize_fetch_error(text: str) -> str:
    cleaned = redact_secrets(str(text or ""))
    return _EXTRA_PROXY_CRED_RE.sub(r"\1***@", cleaned)


def is_forbidden_ip(ip_str: str) -> bool:
    raw = str(ip_str or "").strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if not raw or "%" in raw:
        return True
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and is_forbidden_ip(str(ip.ipv4_mapped)):
            return True
        if ip.sixtofour is not None and is_forbidden_ip(str(ip.sixtofour)):
            return True
        if ip.teredo is not None:
            server, client = ip.teredo
            if is_forbidden_ip(str(server)) or is_forbidden_ip(str(client)):
                return True
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    return False


def _canonical_authority(hostname: str, scheme: str, port: int) -> str:
    default_port = 443 if scheme == "https" else 80
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    return host_part if port == default_port else f"{host_part}:{port}"


def _format_connect_host(ip: str, port: int) -> str:
    return f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"


def _parse_and_validate_url(raw_url: str) -> tuple[str, str, str, int, str, str, bool]:
    """Validate URL syntax, scheme, credentials, port, and host/IP rules.

    Returns `(canonical_url, scheme, hostname, port, authority, literal_ip, is_literal_ip)`.
    """
    url = str(raw_url or "").strip()
    if not url or len(url) > 2048 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("URL 格式无效")
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("仅支持 http:// 或 https:// 公开链接")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("安全拦截：禁止在 URL 中嵌入用户名或密码")
    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError("URL 端口格式无效") from exc
    if parsed_port is not None and not 1 <= parsed_port <= 65535:
        raise ValueError("URL 端口格式无效")
    port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)

    raw_host = parsed.hostname
    if "%" in raw_host:
        raise ValueError(f"安全拦截：禁止使用带作用域的 IPv6 地址 ({raw_host})")
    stripped = raw_host.strip(".").lower()
    if not stripped or ".." in stripped:
        raise ValueError("URL 域名格式无效")

    bare_host = stripped.strip("[]")
    literal_ip = ""
    is_literal_ip = False
    try:
        ip_obj = ipaddress.ip_address(bare_host)
        is_literal_ip = True
        literal_ip = str(ip_obj)
    except ValueError:
        is_literal_ip = False

    if not is_literal_ip:
        try:
            canonical_ipv4 = socket.inet_ntoa(socket.inet_aton(bare_host))
        except OSError:
            canonical_ipv4 = None
        if canonical_ipv4 is not None:
            if is_forbidden_ip(canonical_ipv4):
                raise ValueError(f"安全拦截：禁止访问内网/回环 IP ({bare_host})")
            if canonical_ipv4 != bare_host:
                raise ValueError(f"安全拦截：禁止使用非标准 IP 地址 ({bare_host})")
            is_literal_ip = True
            literal_ip = canonical_ipv4

    if is_literal_ip:
        if is_forbidden_ip(literal_ip):
            raise ValueError(f"安全拦截：禁止访问内网/回环 IP ({bare_host})")
        hostname = literal_ip
    else:
        try:
            hostname = bare_host.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise ValueError("URL 域名格式无效") from exc
        if not hostname or any(ord(ch) <= 0x20 or ch in "@/\\#" for ch in hostname):
            raise ValueError("URL 域名格式无效")
        if hostname in _LOCAL_HOSTS or hostname.endswith(_LOCAL_SUFFIXES):
            raise ValueError(f"安全拦截：禁止访问本地或内网地址 ({hostname})")
        # Re-check canonicalized ASCII hostname against IP literals.
        try:
            ip_obj = ipaddress.ip_address(hostname)
            if is_forbidden_ip(str(ip_obj)):
                raise ValueError(f"安全拦截：禁止访问内网/回环 IP ({hostname})")
            is_literal_ip = True
            literal_ip = str(ip_obj)
            hostname = literal_ip
        except ValueError:
            try:
                canonical_ipv4 = socket.inet_ntoa(socket.inet_aton(hostname))
            except OSError:
                canonical_ipv4 = None
            if canonical_ipv4 is not None:
                if is_forbidden_ip(canonical_ipv4):
                    raise ValueError(f"安全拦截：禁止访问内网/回环 IP ({hostname})")
                if canonical_ipv4 != hostname:
                    raise ValueError(f"安全拦截：禁止使用非标准 IP 地址 ({hostname})")
                is_literal_ip = True
                literal_ip = canonical_ipv4

    authority = _canonical_authority(hostname, scheme, port)
    path = parsed.path or "/"
    canonical_url = urllib.parse.urlunsplit((scheme, authority, path, parsed.query, ""))
    return canonical_url, scheme, hostname, port, authority, literal_ip, is_literal_ip


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    """Single validated public URL and its pinned DNS resolution answer set."""

    url: str
    scheme: str
    hostname: str
    port: int
    authority: str
    ip: str
    ips: tuple[str, ...]

    def with_ip(self, ip: str) -> ResolvedTarget:
        return ResolvedTarget(
            url=self.url,
            scheme=self.scheme,
            hostname=self.hostname,
            port=self.port,
            authority=self.authority,
            ip=ip,
            ips=self.ips,
        )

    def matches(self, request_url: str | None) -> bool:
        if not request_url:
            return False
        parsed = urllib.parse.urlsplit(request_url)
        scheme = parsed.scheme.lower()
        if scheme != self.scheme or not parsed.hostname:
            return False
        try:
            parsed_port = parsed.port
        except ValueError:
            return False
        if parsed_port is not None and not 1 <= parsed_port <= 65535:
            return False
        port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)
        raw_host = parsed.hostname.strip(".").strip("[]").lower()
        try:
            host = str(ipaddress.ip_address(raw_host))
        except ValueError:
            try:
                host = raw_host.encode("idna").decode("ascii").lower()
            except UnicodeError:
                return False
        return host == self.hostname and port == self.port


def resolve_public_target(raw_url: str, *, resolve_dns: bool = True) -> ResolvedTarget:
    """Validate a public HTTP(S) URL and resolve its DNS answer set once (fail-closed)."""
    canonical_url, scheme, hostname, port, authority, literal_ip, is_literal_ip = _parse_and_validate_url(raw_url)
    if not resolve_dns:
        ip = literal_ip or ""
        return ResolvedTarget(
            url=canonical_url,
            scheme=scheme,
            hostname=hostname,
            port=port,
            authority=authority,
            ip=ip,
            ips=(ip,) if ip else (),
        )
    if is_literal_ip:
        return ResolvedTarget(
            url=canonical_url,
            scheme=scheme,
            hostname=hostname,
            port=port,
            authority=authority,
            ip=literal_ip,
            ips=(literal_ip,),
        )
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"无法解析域名 {hostname}：{exc}") from exc
    if not infos:
        raise ValueError(f"域名 {hostname} 无有效解析记录")
    verified_ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        raw_addr = str(sockaddr[0]) if sockaddr else ""
        if "%" in raw_addr or is_forbidden_ip(raw_addr):
            raise ValueError(f"安全拦截：{hostname} 解析到受限地址 ({raw_addr})")
        canonical_ip = str(ipaddress.ip_address(raw_addr))
        if canonical_ip not in seen:
            seen.add(canonical_ip)
            verified_ips.append(canonical_ip)
    if not verified_ips:
        raise ValueError(f"域名 {hostname} 无有效解析记录")
    return ResolvedTarget(
        url=canonical_url,
        scheme=scheme,
        hostname=hostname,
        port=port,
        authority=authority,
        ip=verified_ips[0],
        ips=tuple(verified_ips),
    )


def validate_public_url(raw_url: str, *, resolve_dns: bool = True) -> str:
    """Validate that a URL is public HTTP(S) and resolves only to public global IPs."""
    return resolve_public_target(raw_url, resolve_dns=resolve_dns).url


def _resolve_proxies(
    target: ResolvedTarget,
    *,
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
) -> dict[str, str]:
    if transport is not None:
        active_route = transport.snapshot() if route is None else route
        ensure_route_allowed(active_route)
        if transport.should_bypass(target.url, active_route):
            return {}
        return validate_proxies_mapping(transport.proxies_for(target.url, active_route) or {})
    active_route = system_route_snapshot() if route is None else route
    ensure_route_allowed(active_route)
    return proxies_for_url(target.url, active_route)


class _SingleHopSession(requests.Session):
    """Single-hop Session that prevents requests from draining 3xx redirect bodies."""

    def resolve_redirects(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        return iter(())


class _PinnedHttpTunnelConnection(HTTPConnection):
    """HTTPConnection that ALWAYS establishes an explicit numeric CONNECT tunnel over HTTP(S) proxy."""

    def __init__(
        self,
        *args: Any,
        proxy_scheme: str = "http",
        tunnel_host: str = "",
        tunnel_port: int = 80,
        tunnel_headers: dict[str, str] | None = None,
        verify_proxy: bool | str = True,
        **kwargs: Any,
    ) -> None:
        self._proxy_scheme = proxy_scheme
        self._pinned_tunnel_host = tunnel_host
        self._pinned_tunnel_port = tunnel_port
        self._pinned_tunnel_headers = dict(tunnel_headers or {})
        self._verify_proxy = verify_proxy
        super().__init__(*args, **kwargs)

    def _new_conn(self):
        raw = super()._new_conn()
        if self._proxy_scheme != "https":
            return raw
        try:
            if isinstance(self._verify_proxy, str):
                if os.path.isdir(self._verify_proxy):
                    ctx = ssl.create_default_context(capath=self._verify_proxy)
                else:
                    ctx = ssl.create_default_context(cafile=self._verify_proxy)
            else:
                ctx = ssl.create_default_context()
            ctx.check_hostname = True
            ctx.verify_mode = ssl.CERT_REQUIRED
            return ctx.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise

    def connect(self) -> None:
        headers = {
            "Host": _format_connect_host(self._pinned_tunnel_host, self._pinned_tunnel_port),
            **self._pinned_tunnel_headers,
        }
        # set_tunnel must be called before self.sock is assigned (http.client rejects setting tunnel on open sock).
        self.set_tunnel(
            self._pinned_tunnel_host,
            self._pinned_tunnel_port,
            headers=headers,
            scheme=self._proxy_scheme,
        )
        self.sock = self._new_conn()
        self._has_connected_to_proxy = True
        self._tunnel()
        self.proxy_is_verified = self._proxy_scheme == "https"


class _PinnedHttpTunnelPool(HTTPConnectionPool):
    ConnectionCls = _PinnedHttpTunnelConnection

    def __init__(
        self,
        proxy_host: str,
        proxy_port: int,
        *,
        proxy_scheme: str,
        tunnel_host: str,
        tunnel_port: int,
        tunnel_headers: dict[str, str],
        verify_proxy: bool | str,
        maxsize: int = 1,
        block: bool = False,
    ) -> None:
        self._tunnel_conn_kw = {
            "proxy_scheme": proxy_scheme,
            "tunnel_host": tunnel_host,
            "tunnel_port": tunnel_port,
            "tunnel_headers": tunnel_headers,
            "verify_proxy": verify_proxy,
        }
        super().__init__(
            host=proxy_host,
            port=proxy_port,
            maxsize=maxsize,
            block=block,
            retries=False,
        )

    def _new_conn(self):
        self.num_connections += 1
        return self.ConnectionCls(
            host=self.host,
            port=self.port,
            timeout=self.timeout.connect_timeout,
            **self._tunnel_conn_kw,
            **self.conn_kw,
        )


class PinnedAdapter(HTTPAdapter):
    """Single-hop, single-target HTTPAdapter connecting exclusively to target.ip:target.port."""

    def __init__(self, target: ResolvedTarget) -> None:
        self.target = target
        self._tunnel_pools: list[HTTPConnectionPool] = []
        super().__init__(max_retries=0)

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        host, options = super().build_connection_pool_key_attributes(request, verify, cert)
        target = self.target
        if not target.matches(request.url) or not verify:
            raise requests.exceptions.InvalidURL("Unexpected target or disabled TLS verification")
        host["host"] = target.ip
        host["port"] = target.port
        if host["scheme"] == "https":
            options["server_hostname"] = target.hostname
            options["assert_hostname"] = target.hostname
        return host, options

    def add_headers(self, request, **kwargs):
        # Never inject Proxy-Authorization into origin requests sent through a tunnel.
        return None

    def request_url(self, request, proxies):
        # Always send origin-form path URL; forward proxies with absolute hostname URLs are disallowed.
        return request.path_url

    def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
        proxy = select_proxy(request.url, proxies)
        try:
            host_params, pool_kwargs = self.build_connection_pool_key_attributes(request, verify, cert)
        except ValueError as exc:
            raise requests.exceptions.InvalidURL(exc, request=request) from exc

        if not proxy:
            return self.poolmanager.connection_from_host(**host_params, pool_kwargs=pool_kwargs)

        proxy = prepend_scheme_if_needed(proxy, "http")
        proxy_url = parse_url(proxy)
        if not proxy_url.host:
            raise requests.exceptions.InvalidProxyURL("Malformed proxy URL: missing host")
        if proxy_url.port is not None and not 1 <= proxy_url.port <= 65535:
            raise requests.exceptions.InvalidProxyURL(f"Invalid proxy port: {proxy_url.port}")
        proxy_scheme = (proxy_url.scheme or "http").lower()

        if proxy_scheme in {"socks4", "socks4a"}:
            if ipaddress.ip_address(self.target.ip).version != 4:
                raise requests.exceptions.ProxyError("SOCKS4 proxy does not support IPv6 targets")
            proxy_manager = self.proxy_manager_for(proxy)
            return proxy_manager.connection_from_host(**host_params, pool_kwargs=pool_kwargs)

        if proxy_scheme in {"socks5", "socks5h"}:
            # Target host is numeric IP; PySocks emits raw IPv4/IPv6 frame even when rdns=True.
            proxy_manager = self.proxy_manager_for(proxy)
            return proxy_manager.connection_from_host(**host_params, pool_kwargs=pool_kwargs)

        if proxy_scheme in {"http", "https"}:
            if host_params["scheme"] == "https":
                # urllib3 ProxyManager uses CONNECT <target.ip>:<target.port> with origin SNI=target.hostname.
                proxy_manager = self.proxy_manager_for(proxy)
                return proxy_manager.connection_from_host(**host_params, pool_kwargs=pool_kwargs)
            # HTTP origin over HTTP(S) proxy: force numeric CONNECT tunnel (fail closed if proxy rejects CONNECT).
            default_port = 443 if proxy_scheme == "https" else 80
            proxy_port = proxy_url.port if proxy_url.port is not None else default_port
            if proxy_port <= 0 or proxy_port > 65535:
                raise requests.exceptions.InvalidProxyURL(f"Invalid proxy port: {proxy_port}")
            pool = _PinnedHttpTunnelPool(
                proxy_url.host,
                proxy_port,
                proxy_scheme=proxy_scheme,
                tunnel_host=self.target.ip,
                tunnel_port=self.target.port,
                tunnel_headers=self.proxy_headers(proxy),
                verify_proxy=verify,
            )
            self._tunnel_pools.append(pool)
            return pool

        raise requests.exceptions.InvalidProxyURL(f"Unsupported proxy scheme: {proxy_scheme}")

    def close(self) -> None:
        super().close()
        while self._tunnel_pools:
            pool = self._tunnel_pools.pop()
            try:
                pool.close()
            except (OSError, urllib3.exceptions.HTTPError) as exc:
                _LOG.debug("Failed to close pinned HTTP tunnel pool: %s", exc)


def _select_candidate_ips(target: ResolvedTarget, proxy_url: str | None) -> tuple[str, ...]:
    if not proxy_url:
        return target.ips
    proxy_scheme = (parse_url(prepend_scheme_if_needed(proxy_url, "http")).scheme or "http").lower()
    if proxy_scheme in {"socks4", "socks4a"}:
        ipv4s = tuple(ip for ip in target.ips if ipaddress.ip_address(ip).version == 4)
        if not ipv4s:
            raise ValueError("SOCKS4 代理不支持纯 IPv6 目标地址")
        return ipv4s
    return target.ips


def fetch_public_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 25,
    accept: str = "*/*",
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
    session_factory: Callable[[], requests.Session] | None = None,
    verify: bool | str | None = None,
) -> tuple[bytes, str, str]:
    """Fetch bounded bytes from a public HTTP(S) URL with per-hop DNS pinning."""
    current_url = url
    base_headers = {
        "User-Agent": f"ColabReel/{__version__} (https://github.com/M1nt-Ch0c0/ColabReel)",
        "Accept": accept,
    }
    total_timeout = max(0.5, float(timeout))
    deadline = time.monotonic() + total_timeout
    tls_verify = default_ca_bundle() if verify is None else verify
    if not tls_verify:
        raise ValueError("安全拦截：禁止关闭公网抓取 TLS 证书校验")
    if session_factory is None:
        make_session = _SingleHopSession if requests.Session is _ORIG_REQUESTS_SESSION else requests.Session
    elif session_factory is _ORIG_REQUESTS_SESSION:
        make_session = _SingleHopSession
    else:
        make_session = session_factory

    try:
        for _ in range(MAX_WEB_REDIRECTS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.exceptions.Timeout("Public fetch deadline exceeded")
            active_route = (
                (transport.snapshot() if route is None else route)
                if transport is not None
                else (system_route_snapshot() if route is None else route)
            )
            ensure_route_allowed(active_route)
            parsed_target = resolve_public_target(current_url, resolve_dns=False)
            proxies = _resolve_proxies(parsed_target, transport=transport, route=active_route)
            target = parsed_target if parsed_target.ips else resolve_public_target(current_url, resolve_dns=True)
            selected_proxy = select_proxy(target.url, proxies)
            candidate_ips = _select_candidate_ips(target, selected_proxy)
            hop_headers = {**base_headers, "Host": target.authority}

            last_conn_err: requests.RequestException | None = None
            redirect_next: str | None = None

            for ip in candidate_ips:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise requests.exceptions.Timeout("Public fetch deadline exceeded")
                hop_target = target.with_ip(ip)
                adapter = PinnedAdapter(hop_target)
                try:
                    with make_session() as session:
                        session.trust_env = False
                        session.proxies = dict(proxies)
                        session.mount("http://", adapter)
                        session.mount("https://", adapter)
                        try:
                            with session.get(
                                hop_target.url,
                                headers=hop_headers,
                                timeout=(min(10.0, remaining), remaining),
                                allow_redirects=False,
                                stream=True,
                                verify=tls_verify,
                            ) as resp:
                                if resp.status_code in {301, 302, 303, 307, 308}:
                                    location = (resp.headers.get("Location") or "").strip()
                                    if not location:
                                        raise ValueError(f"重定向响应缺少 Location（HTTP {resp.status_code}）")
                                    redirect_next = urllib.parse.urljoin(hop_target.url, location)
                                    break
                                resp.raise_for_status()
                                final_url = str(resp.url or hop_target.url)
                                if not hop_target.matches(final_url):
                                    raise ValueError("安全拦截：响应地址与已校验目标不一致")
                                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                                chunks: list[bytes] = []
                                total = 0
                                for chunk in resp.iter_content(chunk_size=65536):
                                    if time.monotonic() > deadline:
                                        raise requests.exceptions.Timeout("Public fetch deadline exceeded")
                                    if not chunk:
                                        continue
                                    total += len(chunk)
                                    if total > max_bytes:
                                        raise ValueError(f"远端文件超过限制（>{max(1, max_bytes // 1048576)} MB）")
                                    chunks.append(chunk)
                                return b"".join(chunks), ctype, final_url
                        except requests.exceptions.SSLError:
                            raise
                        except requests.exceptions.ConnectionError as exc:
                            last_conn_err = exc
                            continue
                finally:
                    adapter.close()

            if redirect_next is not None:
                current_url = redirect_next
                continue
            if last_conn_err is not None:
                raise last_conn_err
    except ProxyBlockedError:
        raise
    except requests.RequestException as exc:
        raise RuntimeError(sanitize_fetch_error(str(exc))[:300]) from exc
    raise ValueError("远端链接重定向次数过多")
