"""Per-request outbound proxy transport with pure bypass matching (zero os.environ mutations)."""
from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from urllib.parse import unquote, urlsplit

import requests
from requests.auth import _basic_auth_str
from requests.sessions import merge_setting
from requests.utils import select_proxy

from .routes import DIRECT_ROUTE, ProxyBlockedError, ProxyTransport, RouteSnapshot

DEFAULT_BYPASS: tuple[str, ...] = (
    "localhost",
    "127.0.0.1",
    "::1",
    "host.docker.internal",
    "gateway.docker.internal",
)

_SOCKS5_RULESET_RE = re.compile(
    r"(?:connection not allowed by ruleset|socks5?[^\n]{0,40}\b0x02\b|\b0x02\s*:\s*(?:connection not allowed|ruleset))",
    re.IGNORECASE,
)


def is_socks_ruleset_error(exc: BaseException) -> bool:
    """Return True when an exception chain indicates a SOCKS5 0x02 ruleset refusal."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if _SOCKS5_RULESET_RE.search(str(cur)):
            return True
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
        for arg in getattr(cur, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
    return False


def _strip_zone(host: str) -> str:
    return host.split("%", 1)[0]


def is_local_or_private_host(host: str) -> bool:
    """Return True for localhost, Docker host gateways, .local names, or private/loopback/link-local IPs."""
    h = host.strip().lower().strip("[]").rstrip(".")
    if not h:
        return False
    if h in {"localhost", "host.docker.internal", "gateway.docker.internal"} or h.endswith((".local", ".localhost")):
        return True
    try:
        ip = ipaddress.ip_address(_strip_zone(h))
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def parse_bypass_list(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse a comma-separated NO_PROXY string or iterable into deduplicated lowercase rules."""
    if raw is None:
        return ()
    parts: Iterable[str]
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = raw
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in parts:
        token = str(item or "").strip()
        if not token:
            continue
        key = token.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(token)
    return tuple(cleaned)


def _split_rule_host_port(rule: str) -> tuple[str, int | None]:
    r = rule.strip().lower()
    if r.startswith("[") and "]" in r:
        host_part, rest = r[1:].split("]", 1)
        if rest.startswith(":") and rest[1:].isdigit():
            return host_part, int(rest[1:])
        return host_part, None
    if r.count(":") == 1:
        host_part, port_str = r.split(":", 1)
        if port_str.isdigit():
            return host_part, int(port_str)
    return r, None


def should_bypass_host(
    host: str,
    bypass: tuple[str, ...] = (),
    *,
    port: int | None = None,
    bypass_private: bool = False,
) -> bool:
    """Pure NO_PROXY matcher that never touches os.environ or system proxy APIs."""
    h = (host or "").strip().lower().strip("[]").rstrip(".")
    if not h:
        return True
    if bypass_private and is_local_or_private_host(h):
        return True
    if not bypass:
        return False

    h_ip = None
    try:
        h_ip = ipaddress.ip_address(_strip_zone(h))
    except ValueError:
        h_ip = None

    for raw_rule in bypass:
        rule = str(raw_rule or "").strip().lower()
        if not rule:
            continue
        if rule == "*":
            return True
        rule_host, rule_port = _split_rule_host_port(rule)
        if rule_port is not None and (port is None or port != rule_port):
            continue
        if "/" in rule_host:
            if h_ip is not None:
                try:
                    if h_ip in ipaddress.ip_network(rule_host, strict=False):
                        return True
                except ValueError:
                    pass
            continue
        if h_ip is not None:
            try:
                if h_ip == ipaddress.ip_address(_strip_zone(rule_host)):
                    return True
            except ValueError:
                pass
        dom = rule_host.lstrip(".").rstrip(".")
        if dom and (h == dom or h.endswith("." + dom)):
            return True
    return False


def ensure_route_allowed(route: RouteSnapshot | None) -> None:
    """Raise ProxyBlockedError if ``route`` is in a degraded/fail-closed blocked state."""
    if route is not None and route.blocked:
        raise ProxyBlockedError("代理配置处于降级阻断状态，已拒绝出站连接（不会回退直连）")


def validate_proxy_url(proxy_url: str) -> str:
    """Validate a configured or ambient proxy URL and reject invalid/port-0 endpoints fail-closed."""
    raw = str(proxy_url or "").strip()
    if not raw:
        return ""
    if any(ord(ch) < 32 or ch.isspace() for ch in raw):
        raise requests.exceptions.InvalidProxyURL("Malformed proxy URL: contains whitespace or control characters")
    candidate = raw if "://" in raw else f"http://{raw}"
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise requests.exceptions.InvalidProxyURL("Invalid proxy port in proxy URL") from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "socks4", "socks4a", "socks5", "socks5h"}:
        raise requests.exceptions.InvalidProxyURL(f"Unsupported proxy scheme: {scheme!r}")
    if not parsed.hostname:
        raise requests.exceptions.InvalidProxyURL("Malformed proxy URL: missing host")
    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if hostport.endswith(":"):
        raise requests.exceptions.InvalidProxyURL("Invalid proxy port: empty port")
    if port is not None and not 1 <= port <= 65535:
        raise requests.exceptions.InvalidProxyURL(f"Invalid proxy port: {port}")
    return raw


def validate_proxies_mapping(proxies: Mapping[str, str] | None) -> dict[str, str]:
    """Return a validated copy of a requests ``proxies`` mapping, failing closed on invalid ports/URLs."""
    if not proxies:
        return {}
    validated: dict[str, str] = {}
    for key, value in proxies.items():
        if value is None:
            continue
        raw = str(value).strip()
        if not raw:
            continue
        validated[str(key)] = validate_proxy_url(raw)
    return validated


def should_bypass_url(url: str, route: RouteSnapshot, *, bypass_private: bool = False) -> bool:
    """Return True if the request URL should bypass the configured proxy in ``route``."""
    if route.blocked:
        return False
    parsed = urlsplit(str(url or ""))
    host = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        scheme = parsed.scheme.lower()
        if scheme in {"http", "ws"}:
            port = 80
        elif scheme in {"https", "wss"}:
            port = 443
    return should_bypass_host(host, route.bypass, port=port, bypass_private=bypass_private)


def proxies_for_url(url: str, route: RouteSnapshot, *, bypass_private: bool = False) -> dict[str, str]:
    """Compute an explicit requests ``proxies`` mapping for ``url`` under ``route``."""
    ensure_route_allowed(route)
    if not route.configured:
        return {}
    if should_bypass_url(url, route, bypass_private=bypass_private):
        return {}
    out: dict[str, str] = {}
    if route.http:
        out["http"] = validate_proxy_url(route.http)
    if route.https:
        out["https"] = validate_proxy_url(route.https)
    return out


def default_ca_bundle(environ: Mapping[str, str | None] | None = None) -> bool | str:
    """Resolve explicit CA bundle from environment (read-only) since RoutedSession sets trust_env=False."""
    env = os.environ if environ is None else environ
    bundle = env.get("REQUESTS_CA_BUNDLE") or env.get("CURL_CA_BUNDLE") or env.get("SSL_CERT_FILE")
    if isinstance(bundle, str) and bundle.strip():
        return bundle.strip()
    return True


def system_route_snapshot(
    environ: Mapping[str, str | None] | None = None,
    *,
    revision: int = 0,
    include_default_bypass: bool = False,
) -> RouteSnapshot:
    """Read-only snapshot of ambient system proxy environment variables."""
    env = os.environ if environ is None else environ
    http_url = (
        env.get("http_proxy")
        or env.get("HTTP_PROXY")
        or env.get("all_proxy")
        or env.get("ALL_PROXY")
        or ""
    )
    https_url = (
        env.get("https_proxy")
        or env.get("HTTPS_PROXY")
        or env.get("all_proxy")
        or env.get("ALL_PROXY")
        or ""
    )
    no_proxy = env.get("no_proxy") or env.get("NO_PROXY") or ""
    bypass = (
        parse_bypass_list((*parse_bypass_list(no_proxy), *DEFAULT_BYPASS))
        if include_default_bypass
        else parse_bypass_list(no_proxy)
    )
    return RouteSnapshot(
        profile_id="",
        revision=revision,
        http=str(http_url).strip(),
        https=str(https_url).strip(),
        bypass=bypass,
    )


def _route_bypassed_and_proxies(
    url: str,
    route: RouteSnapshot,
    *,
    transport: ProxyTransport | None = None,
    bypass_private: bool = False,
) -> tuple[bool, dict[str, str]]:
    ensure_route_allowed(route)
    if transport is not None:
        bypassed = bool(
            transport.should_bypass(url, route)
            or (bypass_private and should_bypass_url(url, route, bypass_private=True))
        )
        if bypassed:
            return True, {}
        return False, validate_proxies_mapping(transport.proxies_for(url, route) or {})
    if should_bypass_url(url, route, bypass_private=bypass_private):
        return True, {}
    return False, proxies_for_url(url, route, bypass_private=bypass_private)


def merge_routed_environment_settings(
    session: requests.Session,
    route: RouteSnapshot,
    url: str,
    proxies: dict[str, str] | None,
    stream: bool | None,
    verify: Any,
    cert: Any,
    *,
    transport: ProxyTransport | None = None,
    bypass_private: bool = False,
) -> dict[str, Any]:
    """Compute requests environment settings using ``route``/``transport`` with fail-closed proxy validation."""
    bypassed, route_proxies = _route_bypassed_and_proxies(
        url,
        route,
        transport=transport,
        bypass_private=bypass_private,
    )
    if bypassed:
        merged_proxies: dict[str, str] = {}
    else:
        if route.configured:
            merged_base = route_proxies
        else:
            merged_base = merge_setting(session.proxies, route_proxies)
        merged_proxies = merge_setting(proxies, merged_base)
        merged_proxies = validate_proxies_mapping(merged_proxies)
    return {
        "proxies": merged_proxies,
        "stream": merge_setting(stream, session.stream),
        "verify": merge_setting(verify, session.verify),
        "cert": merge_setting(cert, session.cert),
    }


def rebuild_routed_proxies(
    session: requests.Session,
    route: RouteSnapshot,
    prepared_request: requests.PreparedRequest,
    proxies: dict[str, str] | None,
    *,
    transport: ProxyTransport | None = None,
    bypass_private: bool = False,
) -> dict[str, str]:
    """Recompute proxies and Proxy-Authorization for ``prepared_request`` without leaking SOCKS credentials."""
    url = str(prepared_request.url or "")
    scheme = urlsplit(url).scheme.lower()
    bypassed, route_proxies = _route_bypassed_and_proxies(
        url,
        route,
        transport=transport,
        bypass_private=bypass_private,
    )
    if bypassed:
        new_proxies: dict[str, str] = {}
    else:
        new_proxies = route_proxies
        if not route.configured and not route_proxies:
            if session.proxies:
                new_proxies = merge_setting(session.proxies, new_proxies)
            if proxies:
                new_proxies = merge_setting(proxies, new_proxies)
            new_proxies = validate_proxies_mapping(new_proxies)

    headers = prepared_request.headers
    if "Proxy-Authorization" in headers:
        del headers["Proxy-Authorization"]
    proxy_url = select_proxy(url, new_proxies)
    if proxy_url and not scheme.startswith("https"):
        candidate = proxy_url if "://" in proxy_url else f"http://{proxy_url}"
        parsed_proxy = urlsplit(candidate)
        if parsed_proxy.scheme.lower() in {"http", "https"} and parsed_proxy.username is not None:
            username = unquote(parsed_proxy.username)
            password = unquote(parsed_proxy.password or "")
            headers["Proxy-Authorization"] = _basic_auth_str(username, password)
    return new_proxies


class RoutedSessionMixin:
    """Shared redirect-safe, SOCKS-safe routing hooks for requests.Session subclasses."""

    _route: RouteSnapshot | None = DIRECT_ROUTE
    _transport: ProxyTransport | None = None
    _bypass_private: bool = False

    def _active_route(self) -> RouteSnapshot:
        route = getattr(self, "_route", None)
        if route is not None:
            return route
        transport = getattr(self, "_transport", None)
        if transport is not None:
            return transport.snapshot()
        return system_route_snapshot(include_default_bypass=True)

    def merge_environment_settings(
        self,
        url: str,
        proxies: dict[str, str] | None,
        stream: bool | None,
        verify: Any,
        cert: Any,
    ) -> dict[str, Any]:
        return merge_routed_environment_settings(
            self,  # type: ignore[arg-type]
            self._active_route(),
            url,
            proxies,
            stream,
            verify,
            cert,
            transport=getattr(self, "_transport", None),
            bypass_private=bool(getattr(self, "_bypass_private", False)),
        )

    def rebuild_proxies(
        self,
        prepared_request: requests.PreparedRequest,
        proxies: dict[str, str] | None,
    ) -> dict[str, str]:
        return rebuild_routed_proxies(
            self,  # type: ignore[arg-type]
            self._active_route(),
            prepared_request,
            proxies,
            transport=getattr(self, "_transport", None),
            bypass_private=bool(getattr(self, "_bypass_private", False)),
        )

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        if request.url:
            kwargs["proxies"] = self.rebuild_proxies(request, kwargs.get("proxies"))
        else:
            ensure_route_allowed(self._active_route())
        return super().send(request, **kwargs)  # type: ignore[misc]


def bind_routed_session(
    session: requests.Session,
    route: RouteSnapshot | None,
    *,
    transport: ProxyTransport | None = None,
    bypass_private: bool = False,
) -> None:
    """Install idempotent routed proxy/redirect/send hooks onto an existing requests.Session instance."""
    setattr(session, "_colabs_route", route)
    setattr(session, "_colabs_transport", transport)
    setattr(session, "_colabs_bypass_private", bypass_private)
    if getattr(session, "_colabs_routed_bound", False):
        return

    def _active_route() -> RouteSnapshot:
        r = getattr(session, "_colabs_route", None)
        if r is not None:
            return r
        tr = getattr(session, "_colabs_transport", None)
        if tr is not None:
            return tr.snapshot()
        return system_route_snapshot(include_default_bypass=True)

    orig_send = session.send

    def _merge_env(
        url: str,
        proxies: dict[str, str] | None,
        stream: bool | None,
        verify: Any,
        cert: Any,
    ) -> dict[str, Any]:
        return merge_routed_environment_settings(
            session,
            _active_route(),
            url,
            proxies,
            stream,
            verify,
            cert,
            transport=getattr(session, "_colabs_transport", None),
            bypass_private=bool(getattr(session, "_colabs_bypass_private", False)),
        )

    def _rebuild(
        prepared_request: requests.PreparedRequest,
        proxies: dict[str, str] | None,
    ) -> dict[str, str]:
        return rebuild_routed_proxies(
            session,
            _active_route(),
            prepared_request,
            proxies,
            transport=getattr(session, "_colabs_transport", None),
            bypass_private=bool(getattr(session, "_colabs_bypass_private", False)),
        )

    def _routed_send(request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        if request.url:
            kwargs["proxies"] = _rebuild(request, kwargs.get("proxies"))
        else:
            ensure_route_allowed(_active_route())
        return orig_send(request, **kwargs)

    session.merge_environment_settings = _merge_env  # type: ignore[method-assign]
    session.rebuild_proxies = _rebuild  # type: ignore[method-assign]
    session.send = _routed_send  # type: ignore[method-assign]
    setattr(session, "_colabs_routed_bound", True)


class RoutedSession(RoutedSessionMixin, requests.Session):
    """A requests.Session bound to an immutable RouteSnapshot with trust_env=False."""

    def __init__(
        self,
        route: RouteSnapshot,
        *,
        verify: bool | str = True,
        bypass_private: bool = False,
        single_hop: bool = False,
    ) -> None:
        ensure_route_allowed(route)
        super().__init__()
        self.trust_env = False
        self._route = route
        self._transport = None
        self._bypass_private = bypass_private
        self._single_hop = single_hop
        self.verify = default_ca_bundle() if verify is True else verify

    @property
    def route(self) -> RouteSnapshot:
        return self._route

    def resolve_redirects(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        if self._single_hop:
            return iter(())
        return super().resolve_redirects(*args, **kwargs)


class SingleHopRoutedSession(RoutedSession):
    """Single-hop RoutedSession that prevents requests from draining 3xx redirect bodies."""

    def __init__(
        self,
        route: RouteSnapshot,
        *,
        verify: bool | str = True,
        bypass_private: bool = False,
    ) -> None:
        super().__init__(route, verify=verify, bypass_private=bypass_private, single_hop=True)


def build_session(
    route: RouteSnapshot | None = None,
    *,
    verify: bool | str = True,
    url: str | None = None,
    bypass_private: bool = False,
    single_hop: bool = False,
) -> requests.Session:
    """Create a request-scoped RoutedSession bound to ``route`` with trust_env=False."""
    active = DIRECT_ROUTE if route is None else route
    ensure_route_allowed(active)
    session_cls = SingleHopRoutedSession if single_hop else RoutedSession
    session = session_cls(active, verify=verify, bypass_private=bypass_private)
    if url is not None:
        session.proxies = proxies_for_url(url, active, bypass_private=bypass_private)
    return session


class RouteTransport:
    """ProxyTransport implementation backed by a callable or fixed RouteSnapshot."""

    def __init__(
        self,
        route_provider: Callable[[], RouteSnapshot] | RouteSnapshot | None = None,
        *,
        bypass_private: bool = False,
    ) -> None:
        self._provider = route_provider
        self._bypass_private = bypass_private

    def snapshot(self) -> RouteSnapshot:
        if self._provider is None:
            return system_route_snapshot()
        if isinstance(self._provider, RouteSnapshot):
            return self._provider
        return self._provider()

    def should_bypass(self, url: str, route: RouteSnapshot | None = None) -> bool:
        active = self.snapshot() if route is None else route
        return should_bypass_url(url, active, bypass_private=self._bypass_private)

    def proxies_for(self, url: str, route: RouteSnapshot | None = None) -> dict[str, str]:
        active = self.snapshot() if route is None else route
        return proxies_for_url(url, active, bypass_private=self._bypass_private)

    def session(
        self,
        route: RouteSnapshot | None = None,
        *,
        verify: bool | str = True,
    ) -> requests.Session:
        active = self.snapshot() if route is None else route
        return build_session(active, verify=verify, bypass_private=self._bypass_private)


assert isinstance(RouteTransport(), ProxyTransport)
