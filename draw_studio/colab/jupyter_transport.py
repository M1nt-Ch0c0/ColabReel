"""Per-request HTTP and WebSocket transport isolation for Colab & Jupyter clients.

Eliminates process-global ``os.environ`` proxy writes and global ``websocket-client``
monkeypatching by passing an immutable :class:`RouteSnapshot` / :class:`ProxyTransport`
explicitly through ``requests.Session(trust_env=False)``, ``ContentsClient``,
``KernelHttpManager``, ``KernelWebSocketClient``, and ``ColabRuntime``.
"""
from __future__ import annotations

import base64
import ipaddress
import logging
import os
import socket
import ssl
import time
import typing as t
from collections.abc import Callable
from contextlib import closing
from urllib.parse import quote, unquote, urlsplit

import jupyter_kernel_client
import requests
import socks
import websocket
import websocket._exceptions as ws_exc
import websocket._http as ws_http
import websocket._url as ws_url
from colab_cli.contents import REQUEST_TIMEOUT as CONTENTS_REQUEST_TIMEOUT, ContentsClient
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState
from colab_cli.utils import get_status_code
from jupyter_kernel_client.constants import REQUEST_TIMEOUT as JUPYTER_REQUEST_TIMEOUT
from jupyter_kernel_client.manager import HTTP_PROTOCOL_REGEXP, KernelHttpManager
from jupyter_kernel_client.utils import url_path_join
from jupyter_kernel_client.wsclient import JupyterSubprotocol, KernelWebSocketClient
from requests.exceptions import HTTPError
from traitlets import Type, default

from ..network.routes import DIRECT_ROUTE, ProxyTransport, RouteSnapshot

_DEFAULT_BYPASS_HOSTS = (
    "localhost",
    "127.0.0.1",
    "::1",
    "host.docker.internal",
    "gateway.docker.internal",
)


def _lazy_network_transport() -> t.Any:
    """Optionally locate ``draw_studio.network.transport`` if merged in this workspace."""
    try:
        from ..network import transport as net_transport  # type: ignore[attr-defined]
    except ImportError:
        return None
    return net_transport


def _env_route_snapshot() -> RouteSnapshot:
    """Read-only snapshot of inherited process proxy env vars (never mutates os.environ)."""
    http_proxy = (
        os.environ.get("http_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("all_proxy")
        or os.environ.get("ALL_PROXY")
        or ""
    ).strip()
    https_proxy = (
        os.environ.get("https_proxy")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("all_proxy")
        or os.environ.get("ALL_PROXY")
        or ""
    ).strip()
    raw_bypass = (os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or "").strip()
    bypass_entries = tuple(
        dict.fromkeys(
            [*(s.strip() for s in raw_bypass.split(",") if s.strip()), *_DEFAULT_BYPASS_HOSTS]
        )
    )
    if not http_proxy and not https_proxy:
        return DIRECT_ROUTE
    return RouteSnapshot(
        profile_id="",
        revision=0,
        http=http_proxy,
        https=https_proxy,
        bypass=bypass_entries,
    )


def _normalize_http_url(url: str) -> str:
    low = url.lower()
    if low.startswith("wss://"):
        return "https://" + url[6:]
    if low.startswith("ws://"):
        return "http://" + url[5:]
    return url


def _host_matches_bypass(host: str, port: int | None, patterns: tuple[str, ...]) -> bool:
    clean = host.strip().lower().strip("[]")
    if not clean:
        return True
    if clean in _DEFAULT_BYPASS_HOSTS or clean.endswith(".local"):
        return True
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_obj = ipaddress.ip_address(clean)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (ip_obj.is_loopback or ip_obj.is_link_local):
        return True

    for raw in patterns:
        entry = raw.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        entry_host = entry
        entry_port: int | None = None
        if entry.startswith("["):
            end = entry.find("]")
            if end > 0:
                entry_host = entry[1:end]
                rest = entry[end + 1 :]
                if rest.startswith(":") and rest[1:].isdigit():
                    entry_port = int(rest[1:])
        elif "/" not in entry and entry.count(":") == 1:
            h_part, p_part = entry.rsplit(":", 1)
            if p_part.isdigit():
                entry_host = h_part
                entry_port = int(p_part)
        if entry_port is not None and port is not None and entry_port != port:
            continue
        if ip_obj is not None:
            try:
                if "/" in entry_host:
                    if ip_obj in ipaddress.ip_network(entry_host, strict=False):
                        return True
                elif ip_obj == ipaddress.ip_address(entry_host.strip("[]")):
                    return True
            except ValueError:
                pass
            continue
        if entry_host.startswith("."):
            suffix = entry_host[1:]
            if clean == suffix or clean.endswith(entry_host):
                return True
        elif clean == entry_host or clean.endswith("." + entry_host):
            return True
    return False


def should_bypass_route(url: str, route: RouteSnapshot | None) -> bool:
    """Pure bypass matcher operating solely on RouteSnapshot (never reading os.environ)."""
    if route is None or not route.configured:
        return True
    parsed = urlsplit(_normalize_http_url(url))
    host = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        port = None
    return _host_matches_bypass(host, port, route.bypass)


def proxies_for_route(url: str, route: RouteSnapshot | None) -> dict[str, str]:
    """Return an explicit requests ``proxies`` mapping for ``url`` under ``route``."""
    if route is None or not route.configured or should_bypass_route(url, route):
        return {}
    out: dict[str, str] = {}
    if route.http:
        out["http"] = route.http
    if route.https:
        out["https"] = route.https
    return out


def resolve_route(
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
) -> RouteSnapshot:
    if route is not None:
        return route
    if transport is not None:
        return transport.snapshot()
    return _env_route_snapshot()


def proxy_url_for(
    url: str,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
) -> str:
    """Resolve the single proxy URL (or empty string for direct) for ``url``."""
    http_url = _normalize_http_url(url)
    scheme = urlsplit(http_url).scheme.lower()
    if transport is not None:
        eff_route = route if route is not None else transport.snapshot()
        if transport.should_bypass(http_url, eff_route):
            return ""
        mapping = transport.proxies_for(http_url, eff_route) or {}
    else:
        eff_route = resolve_route(None, route)
        mapping = proxies_for_route(http_url, eff_route)
    if not mapping:
        return ""
    if scheme == "https":
        return str(mapping.get("https") or mapping.get("all") or "").strip()
    return str(mapping.get("http") or mapping.get("all") or "").strip()


class _RoutedRequestsSession(requests.Session):
    """A ``requests.Session`` pinned to ``trust_env=False`` and one immutable route."""

    def __init__(
        self,
        route: RouteSnapshot | None = None,
        *,
        transport: ProxyTransport | None = None,
        verify: bool | str = True,
    ) -> None:
        super().__init__()
        self.trust_env = False
        self.verify = verify
        self._route = route
        self._transport = transport

    def send(self, request: requests.PreparedRequest, **kwargs: t.Any) -> requests.Response:
        if not kwargs.get("proxies") and request.url:
            if self._transport is not None:
                eff = self._route if self._route is not None else self._transport.snapshot()
                kwargs["proxies"] = (
                    {}
                    if self._transport.should_bypass(request.url, eff)
                    else dict(self._transport.proxies_for(request.url, eff) or {})
                )
            else:
                kwargs["proxies"] = proxies_for_route(request.url, self._route)
        return super().send(request, **kwargs)


def create_session(
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
    *,
    verify: bool | str = True,
) -> requests.Session:
    """Create a request-scoped ``requests.Session`` with ``trust_env=False``."""
    if transport is not None:
        return transport.session(route, verify=verify)
    eff_route = resolve_route(None, route)
    net_transport = _lazy_network_transport()
    if net_transport is not None:
        factory = getattr(net_transport, "build_session", None) or getattr(net_transport, "session_for_route", None)
        if callable(factory):
            try:
                return factory(eff_route, verify=verify)
            except TypeError:
                pass
    return _RoutedRequestsSession(eff_route, verify=verify)


def configure_session(
    session: requests.Session,
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
    *,
    target_url: str = "https://oauth2.googleapis.com/token",
) -> None:
    """Configure an existing requests-derived session (e.g. OAuth2Session) without env writes."""
    session.trust_env = False
    if transport is not None:
        eff = route if route is not None else transport.snapshot()
        proxies = {} if transport.should_bypass(target_url, eff) else dict(transport.proxies_for(target_url, eff) or {})
    else:
        eff = resolve_route(None, route)
        proxies = proxies_for_route(target_url, eff)
    session.proxies = proxies


# ── Explicit socket / proxy / TLS dialer for WebSockets ───────────────


def _apply_socket_options(
    sk: socket.socket,
    timeout: float | None,
    sockopt: t.Iterable[tuple[t.Any, ...]] | None,
) -> None:
    if timeout is not None:
        sk.settimeout(timeout)
    for opt in ws_http.DEFAULT_SOCKET_OPTION:
        sk.setsockopt(*opt)
    for opt in sockopt or ():
        sk.setsockopt(*opt)


def _open_tcp(
    host: str,
    port: int,
    *,
    timeout: float | None,
    sockopt: t.Iterable[tuple[t.Any, ...]] | None,
) -> socket.socket:
    clean_host = host.strip("[]")
    try:
        addrinfos = socket.getaddrinfo(clean_host, port, 0, socket.SOCK_STREAM, socket.SOL_TCP)
    except socket.gaierror as exc:
        raise ws_exc.WebSocketAddressException(exc) from exc
    if not addrinfos:
        raise ws_exc.WebSocketException(f"Host not found.: {clean_host}:{port}")

    last_err: BaseException | None = None
    for family, socktype, proto, _, sockaddr in addrinfos:
        candidate = socket.socket(family, socktype, proto)
        try:
            _apply_socket_options(candidate, timeout, sockopt)
            candidate.connect(sockaddr)
            return candidate
        except OSError as exc:
            last_err = exc
            try:
                candidate.close()
            except OSError:
                pass
        except BaseException:
            try:
                candidate.close()
            except OSError:
                pass
            raise
    assert last_err is not None
    raise last_err


def _open_socks(
    proxy_scheme: str,
    proxy_host: str,
    proxy_port: int,
    username: str | None,
    password: str | None,
    target_host: str,
    target_port: int,
    *,
    timeout: float | None,
    sockopt: t.Iterable[tuple[t.Any, ...]] | None,
) -> socket.socket:
    if proxy_port <= 0:
        raise ws_exc.WebSocketProxyException("Cannot use port 0 when proxy_host specified")
    clean_phost = proxy_host.strip("[]")
    try:
        addrinfos = socket.getaddrinfo(clean_phost, proxy_port, 0, socket.SOCK_STREAM, socket.SOL_TCP)
    except socket.gaierror as exc:
        raise ws_exc.WebSocketAddressException(exc) from exc
    if not addrinfos:
        raise ws_exc.WebSocketException(f"Host not found.: {clean_phost}:{proxy_port}")

    ptype = socks.SOCKS5 if proxy_scheme.startswith("socks5") else socks.SOCKS4
    rdns = proxy_scheme in {"socks5h", "socks4a"}
    last_err: BaseException | None = None
    for family, socktype, proto, _, sockaddr in addrinfos:
        candidate = socks.socksocket(family, socktype, proto)
        try:
            _apply_socket_options(candidate, timeout, sockopt)
            candidate.set_proxy(
                ptype,
                sockaddr[0],
                proxy_port,
                rdns=rdns,
                username=username,
                password=password,
            )
            candidate.connect((target_host, target_port))
            return candidate
        except socks.GeneralProxyError:
            try:
                candidate.close()
            except OSError:
                pass
            raise
        except (socks.ProxyConnectionError, OSError) as exc:
            last_err = exc
            try:
                candidate.close()
            except OSError:
                pass
        except BaseException:
            try:
                candidate.close()
            except OSError:
                pass
            raise
    assert last_err is not None
    raise last_err


def _wrap_tls(sock: socket.socket, hostname: str, sslopt: dict[str, t.Any] | None = None) -> socket.socket:
    opts = dict(sslopt or {})
    if not ws_http.HAVE_SSL:
        raise ws_exc.WebSocketException("SSL not available.")
    if "context" in opts and opts["context"] is not None:
        ctx = opts["context"]
        server_hostname = opts.get("server_hostname") or hostname
        return ctx.wrap_socket(sock, server_hostname=server_hostname)
    # Default to verified TLS checking certificate and original hostname.
    opts.setdefault("cert_reqs", ssl.CERT_REQUIRED)
    opts.setdefault("check_hostname", True)
    opts.setdefault("server_hostname", hostname)
    return ws_http._ssl_socket(sock, opts, hostname)


def _open_http_tunnel(
    proxy_scheme: str,
    proxy_host: str,
    proxy_port: int,
    username: str | None,
    password: str | None,
    target_host: str,
    target_port: int,
    *,
    timeout: float | None,
    sockopt: t.Iterable[tuple[t.Any, ...]] | None,
    sslopt: dict[str, t.Any] | None,
) -> socket.socket:
    sock = _open_tcp(proxy_host, proxy_port, timeout=timeout, sockopt=sockopt)
    try:
        if proxy_scheme == "https":
            # Verify the HTTPS proxy's own identity against proxy_host before CONNECT.
            sock = _wrap_tls(sock, proxy_host.strip("[]"), None)
        host_header = f"[{target_host}]:{target_port}" if ":" in target_host else f"{target_host}:{target_port}"
        lines = [f"CONNECT {host_header} HTTP/1.1", f"Host: {host_header}"]
        if username is not None:
            raw_auth = f"{username}:{password or ''}".encode("utf-8")
            encoded = base64.b64encode(raw_auth).decode("ascii")
            lines.append(f"Proxy-Authorization: Basic {encoded}")
        lines.append("")
        lines.append("")
        sock.sendall("\r\n".join(lines).encode("utf-8"))
        status, _, status_message = ws_http.read_headers(sock)
        if status != 200:
            raise ws_exc.WebSocketProxyException(f"failed CONNECT via proxy status: {status} {status_message}")
        return sock
    except BaseException:
        try:
            sock.close()
        except OSError:
            pass
        raise


def dial_websocket_socket(
    url: str,
    *,
    route: RouteSnapshot | None = None,
    transport: ProxyTransport | None = None,
    timeout: float | None = None,
    sockopt: t.Iterable[tuple[t.Any, ...]] | None = None,
    sslopt: dict[str, t.Any] | None = None,
) -> socket.socket:
    """Open a fresh TCP/proxy socket for ``url`` and perform verified TLS if ``wss://``."""
    hostname, port, _resource, is_secure = ws_url.parse_url(url)
    proxy_url = proxy_url_for(url, route=route, transport=transport)
    sock: socket.socket | None = None
    try:
        if not proxy_url:
            sock = _open_tcp(hostname, port, timeout=timeout, sockopt=sockopt)
        else:
            parsed = urlsplit(proxy_url)
            scheme = parsed.scheme.lower()
            phost = parsed.hostname or ""
            if not phost:
                raise ws_exc.WebSocketProxyException(f"Invalid proxy URL for WebSocket: {proxy_url!r}")
            username = unquote(parsed.username) if parsed.username is not None else None
            password = unquote(parsed.password) if parsed.password is not None else None
            if scheme in {"socks4", "socks4a", "socks5", "socks5h"}:
                pport = int(parsed.port or 1080)
                sock = _open_socks(
                    scheme,
                    phost,
                    pport,
                    username,
                    password,
                    hostname,
                    port,
                    timeout=timeout,
                    sockopt=sockopt,
                )
            elif scheme in {"http", "https"}:
                pport = int(parsed.port or (443 if scheme == "https" else 80))
                sock = _open_http_tunnel(
                    scheme,
                    phost,
                    pport,
                    username,
                    password,
                    hostname,
                    port,
                    timeout=timeout,
                    sockopt=sockopt,
                    sslopt=sslopt,
                )
            else:
                raise ws_exc.WebSocketProxyException(f"Unsupported WebSocket proxy scheme: {scheme!r}")

        if is_secure:
            # websocket._http.connect() returns a pre-supplied socket as-is, so TLS
            # (with SNI + hostname verification against the origin) must be established here.
            sock = _wrap_tls(sock, hostname, sslopt)
        return sock
    except BaseException:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        raise


# ── Routed WebSocketApp, KernelWebSocketClient, KernelHttpManager, ContentsClient, ColabRuntime ──


class _RoutedWebSocketApp(websocket.WebSocketApp):
    """WebSocketApp that dials a fresh routed socket on every connect/reconnect without redirects."""

    def __init__(
        self,
        url: str,
        *,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
        connect_timeout: float | None = None,
        **kwargs: t.Any,
    ) -> None:
        self._route = route
        self._transport = transport
        self._connect_timeout = connect_timeout
        self._routed_sock: websocket.WebSocket | None = None
        super().__init__(url, **kwargs)

    @property
    def sock(self) -> websocket.WebSocket | None:
        return self._routed_sock

    @sock.setter
    def sock(self, value: websocket.WebSocket | None) -> None:
        if value is not None and not getattr(value, "_colabs_routed", False):
            orig_connect = value.connect

            def routed_connect(target_url: str, **options: t.Any) -> t.Any:
                # Fresh socket per connect/reconnect; disable redirects so websocket-client
                # can never fall back to environment-based dialing on a 301/302 handshake.
                dialed = dial_websocket_socket(
                    target_url,
                    route=self._route,
                    transport=self._transport,
                    timeout=options.get("timeout") or self._connect_timeout,
                    sockopt=getattr(value.sock_opt, "sockopt", None),
                    sslopt=getattr(value.sock_opt, "sslopt", None),
                )
                options["socket"] = dialed
                options["redirect_limit"] = 0
                options["http_no_proxy"] = ["*"]
                try:
                    return orig_connect(target_url, **options)
                except BaseException:
                    try:
                        dialed.close()
                    except OSError:
                        pass
                    raise

            value.connect = routed_connect  # type: ignore[method-assign]
            value._colabs_routed = True  # type: ignore[attr-defined]
        self._routed_sock = value


class RoutedKernelWebSocketClient(KernelWebSocketClient):
    """KernelWebSocketClient carrying an immutable route/transport into ``_run_websocket()``."""

    def __init__(
        self,
        endpoint: str,
        *args: t.Any,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
        **kwargs: t.Any,
    ) -> None:
        self._route = route
        self._transport = transport
        self._extra_params = dict(kwargs.pop("extra_params", None) or {})
        super().__init__(endpoint, *args, **kwargs)

    def start_channels(
        self,
        shell: bool = True,
        iopub: bool = True,
        stdin: bool = True,
        hb: bool = True,
        control: bool = True,
    ) -> None:
        from threading import Thread
        from urllib.parse import urlencode

        self.log.debug("Connecting kernel client to %s", self.kernel_ws_endpoint)
        url = self.kernel_ws_endpoint
        params = {"session_id": self.session.session}
        if self.token is not None:
            params["token"] = self.token
        if self._extra_params:
            params.update(self._extra_params)
        url += "?" + urlencode(params)
        subprotocols = (
            ["v1.kernel.websocket.jupyter.org"]
            if self._subprotocol == JupyterSubprotocol.V1
            else []
        )
        self.kernel_socket = _RoutedWebSocketApp(
            url,
            route=self._route,
            transport=self._transport,
            connect_timeout=self.timeout,
            header=self._headers,
            subprotocols=subprotocols,
            on_close=self._on_close,
            on_open=self._on_open,
            on_message=self._on_message,
        )
        self.connection_thread = Thread(target=self._run_websocket)
        self.connection_thread.start()

        self.connection_ready.wait(timeout=self.timeout)
        if iopub:
            self.iopub_channel.start()
        if shell:
            self.shell_channel.start()
        if stdin:
            self.stdin_channel.start()
            self.allow_stdin = True
        else:
            self.allow_stdin = False
        if hb:
            self.hb_channel.start()
        if control:
            self.control_channel.start()

    def _run_websocket(self) -> None:
        if self.kernel_socket is None:
            self.log.error("No websocket defined.")
            return
        try:
            self.log.debug("kernel socket: %s", self.kernel_socket.url)
            self.kernel_socket.run_forever(
                ping_interval=self.ping_interval,
                reconnect=self.reconnect_interval,
                http_no_proxy=["*"],
            )
        except ValueError as exc:
            self.log.error(
                "Unable to open websocket connection with %s",
                self.kernel_socket.url,
                exc_info=exc,
            )
        except BaseException as exc:
            self.log.error("Websocket listener thread stopped.", exc_info=exc)


class RoutedKernelHttpManager(KernelHttpManager):
    """KernelHttpManager routing every Jupyter REST call & WS channel via explicit transport."""

    client_factory = Type(klass="jupyter_client.client.KernelClientABC")

    @default("client_factory")
    def _client_factory_default(self) -> t.Any:
        return RoutedKernelWebSocketClient

    def __init__(
        self,
        server_url: str,
        token: str | None,
        username: str = os.environ.get("USER", "username"),
        kernel_id: str | None = None,
        client_kwargs: dict[str, t.Any] | None = None,
        headers: dict[str, t.Any] | None = None,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
        **kwargs: t.Any,
    ) -> None:
        self._route = route
        self._transport = transport
        merged_client_kwargs = dict(client_kwargs or {})
        merged_client_kwargs["route"] = route
        merged_client_kwargs["transport"] = transport
        super().__init__(
            server_url,
            token,
            username=username,
            kernel_id=kernel_id,
            client_kwargs=merged_client_kwargs,
            headers=headers,
            **kwargs,
        )

    def _routed_fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        timeout: float = JUPYTER_REQUEST_TIMEOUT,
        json_data: dict[str, t.Any] | None = None,
    ) -> requests.Response:
        extra_headers = getattr(self, "_KernelHttpManager__extra_headers", {}) or {}
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Jupyter Kernel Client",
            **extra_headers,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        with closing(create_session(self._transport, self._route)) as session:
            kwargs: dict[str, t.Any] = {"headers": headers, "timeout": timeout}
            if json_data is not None:
                kwargs["json"] = json_data
            response = session.request(method, url, **kwargs)
            response.raise_for_status()
            return response

    def _set_kernel(self, model: dict[str, t.Any] | None) -> None:
        setattr(self, "_KernelHttpManager__kernel", model)

    def _reset_client(self) -> None:
        client = getattr(self, "_KernelHttpManager__client", None)
        if client:
            client.stop_channels()
            setattr(self, "_KernelHttpManager__client", None)

    def refresh_model(self, timeout: float = JUPYTER_REQUEST_TIMEOUT) -> dict[str, t.Any] | None:
        if not self.kernel_url:
            raise RuntimeError("You must first start a kernel.")
        self.log.debug("Request kernel at: %s", self.kernel_url)
        try:
            response = self._routed_fetch(self.kernel_url, method="GET", timeout=timeout)
        except HTTPError as error:
            if error.response is not None and error.response.status_code == 404:
                self.log.warning("Kernel not found at: %s", self.kernel_url)
                model = None
            else:
                raise
        else:
            model = response.json()
        self._set_kernel(model)
        if model is None:
            self._reset_client()
        return model

    def list_kernels(self, timeout: float = JUPYTER_REQUEST_TIMEOUT) -> list[dict[str, t.Any]]:
        kernels_url = url_path_join(self.server_url, "api/kernels")
        try:
            response = self._routed_fetch(kernels_url, method="GET", timeout=timeout)
        except HTTPError as error:
            self.log.error("Error fetching kernels: %s", error)
            return []
        return response.json()

    def start_kernel(
        self, name: str, path: str | None = None, timeout: float = JUPYTER_REQUEST_TIMEOUT
    ) -> dict[str, t.Any]:
        if self.has_kernel:
            raise RuntimeError("A kernel is already started. Shutdown it before starting a new one.")
        response = self._routed_fetch(
            f"{self.server_url}/api/kernels",
            method="POST",
            json_data={"name": name, "path": path},
            timeout=timeout,
        )
        model = t.cast(dict[str, t.Any], response.json())
        self._set_kernel(model)
        self._reset_client()
        self.log.info("RoutedKernelHttpManager created a new kernel: %s", model)
        return model

    def shutdown_kernel(
        self, now: bool = False, restart: bool = False, timeout: float = JUPYTER_REQUEST_TIMEOUT
    ) -> None:
        if not self.kernel_url:
            raise RuntimeError("You must first start a kernel before requesting a client.")
        if not now:
            self.client.shutdown(restart)
            count = 10
            while count:
                if self.refresh_model() is None:
                    return
                count -= 1
                time.sleep(timeout / 10.0)
        try:
            self._routed_fetch(self.kernel_url, method="DELETE", timeout=timeout)
        except HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status not in {404, 410, 502, 503}:
                raise
        except (requests.RequestException, OSError) as exc:
            self.log.warning("Unable to shutdown the kernel: %s", exc)

    def restart_kernel(self, timeout: float = JUPYTER_REQUEST_TIMEOUT, **kw: t.Any) -> None:
        if not self.kernel_url:
            raise RuntimeError("You must first start a kernel before requesting a client.")
        self._routed_fetch(self.kernel_url + "/restart", method="POST", timeout=timeout)

    def interrupt_kernel(self, timeout: float = JUPYTER_REQUEST_TIMEOUT) -> None:
        if not self.kernel_url:
            raise RuntimeError("You must first start a kernel before requesting a client.")
        self._routed_fetch(self.kernel_url + "/interrupt", method="POST", timeout=timeout)


class RoutedContentsClient(ContentsClient):
    """ContentsClient routing every Jupyter contents HTTP request via an explicit session."""

    def __init__(
        self,
        session_state: SessionState,
        *,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
    ) -> None:
        super().__init__(session_state)
        self._route = route
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        params: dict | None = None,
        json_data: dict | None = None,
        timeout: t.Any = None,
    ) -> t.Any:
        quoted_path = quote(path.strip("/"), safe="/")
        url = f"{self.base_url}/api/contents/{quoted_path}"
        req_params = {"authuser": "0", "colab-runtime-proxy-token": self.token}
        if params:
            req_params.update(params)

        with closing(create_session(self._transport, self._route)) as session:
            response = session.request(
                method,
                url,
                params=req_params,
                json=json_data,
                timeout=CONTENTS_REQUEST_TIMEOUT if timeout is None else timeout,
            )
            if get_status_code(response) == 404:
                raise FileNotFoundError(f"File or directory not found: {path}")
            response.raise_for_status()
            if method == "DELETE":
                return None
            return response.json()

    def list_dir(self, path: str, *, timeout: t.Any = None) -> t.Any:
        return self._request("GET", path, timeout=timeout)


def _resolve_jupyter_client_base() -> tuple[type, str]:
    if hasattr(jupyter_kernel_client, "ColabKernelClient"):
        return jupyter_kernel_client.ColabKernelClient, "proxy_token"
    if hasattr(jupyter_kernel_client, "KernelClient"):
        return jupyter_kernel_client.KernelClient, "token"
    return jupyter_kernel_client.JupyterKernelClient, "token"


class RoutedColabRuntime(ColabRuntime):
    """ColabRuntime subclass that routes kernel REST and WebSocket traffic per instance."""

    def __init__(
        self,
        url: str,
        token: str,
        session_name: str | None = None,
        history: t.Any = None,
        kernel_id: str | None = None,
        session_id: str | None = None,
        on_kernel_started: Callable[[str], None] | None = None,
        on_session_started: Callable[[str], None] | None = None,
        *,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
    ) -> None:
        super().__init__(
            url,
            token,
            session_name=session_name,
            history=history,
            kernel_id=kernel_id,
            session_id=session_id,
            on_kernel_started=on_kernel_started,
            on_session_started=on_session_started,
        )
        self._route = route
        self._transport = transport

    @property
    def kernel_client(self) -> t.Any:
        if not self._kernel_client:
            retries = 3
            backoff = 2
            last_err: Exception | None = None
            base_cls, token_kw = _resolve_jupyter_client_base()

            class _RoutedKernelClient(base_cls):  # type: ignore[valid-type, misc]
                kernel_manager_class = Type(
                    default_value=RoutedKernelHttpManager,
                    config=True,
                )

            for attempt in range(retries):
                try:
                    client_kwargs: dict[str, t.Any] = {
                        "subprotocol": JupyterSubprotocol.DEFAULT,
                        "extra_params": {"colab-runtime-proxy-token": self.token},
                    }
                    if self.session_id:
                        client_kwargs["session"] = self.session_id

                    self._kernel_client = _RoutedKernelClient(
                        server_url=self.url,
                        **{token_kw: self.token},
                        kernel_id=self.kernel_id,
                        client_kwargs=client_kwargs,
                        headers={
                            "X-Colab-Client-Agent": "colab-cli",
                            "X-Colab-Runtime-Proxy-Token": self.token,
                        },
                        route=self._route,
                        transport=self._transport,
                    )
                    # Preserve ColabRuntime's lifecycle contract: never delete the kernel on close.
                    self._kernel_client._own_kernel = False
                    self._kernel_client.start()
                    self._apply_ws_hook()

                    if not self.kernel_id and self._kernel_client.id:
                        self.kernel_id = self._kernel_client.id
                        if self.on_kernel_started:
                            self.on_kernel_started(self.kernel_id)

                    if (
                        not self.session_id
                        and self._kernel_client._manager.client.session.session
                    ):
                        self.session_id = self._kernel_client._manager.client.session.session
                        if self.on_session_started:
                            self.on_session_started(self.session_id)
                    break
                except (
                    requests.exceptions.ReadTimeout,
                    requests.exceptions.ConnectTimeout,
                ) as exc:
                    last_err = exc
                    if attempt < retries - 1:
                        sleep_time = backoff ** (attempt + 1)
                        logging.debug(
                            "Kernel startup timeout, retrying in %ss... (%d/%d)",
                            sleep_time,
                            attempt + 1,
                            retries,
                        )
                        time.sleep(sleep_time)
                    else:
                        raise last_err
        return self._kernel_client


__all__ = [
    "HTTP_PROTOCOL_REGEXP",
    "RoutedColabRuntime",
    "RoutedContentsClient",
    "RoutedKernelHttpManager",
    "RoutedKernelWebSocketClient",
    "configure_session",
    "create_session",
    "dial_websocket_socket",
    "proxies_for_route",
    "proxy_url_for",
    "resolve_route",
    "should_bypass_route",
]
