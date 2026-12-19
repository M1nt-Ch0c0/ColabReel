"""Per-request transport selection and route isolation for Colab traffic."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests

from draw_studio.colab import client


def test_jupyter_transport_route_isolation_and_reconnect_fresh_sockets(tmp_path, monkeypatch):
    import os

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import DIRECT_ROUTE, RouteSnapshot

    # Ensure pure bypass & route resolution never mutate os.environ
    env_before = dict(os.environ)
    route = RouteSnapshot(
        profile_id="sg",
        revision=3,
        http="socks5h://u:p@proxy.invalid:1080",
        https="socks5h://u:p@proxy.invalid:1080",
        bypass=("127.0.0.1", "localhost", ".internal.test"),
    )
    assert jt.should_bypass_route("http://127.0.0.1:8188/api", route) is True
    assert jt.should_bypass_route("https://sub.internal.test/ws", route) is True
    assert jt.should_bypass_route("wss://8080-gpu.prod.r.colab.dev/api/kernels/k/channels", route) is False
    assert jt.proxy_url_for("wss://8080-gpu.prod.r.colab.dev/api", route=route) == "socks5h://u:p@proxy.invalid:1080"
    assert jt.proxy_url_for("wss://8080-gpu.prod.r.colab.dev/api", route=DIRECT_ROUTE) == ""
    assert dict(os.environ) == env_before

    # Verify _RoutedWebSocketApp dials a fresh socket on every connect & sets redirect_limit=0
    dialed_calls = []

    class FakeSock:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False

        def close(self):
            self.closed = True

    def fake_dial(url, *, route=None, transport=None, timeout=None, sockopt=None, sslopt=None):
        s = FakeSock(len(dialed_calls) + 1)
        dialed_calls.append((url, route, s))
        return s

    monkeypatch.setattr(jt, "dial_websocket_socket", fake_dial)
    app = jt._RoutedWebSocketApp("wss://runtime.invalid/channels", route=route, connect_timeout=5.0)
    seen_options = []

    for _attempt in range(2):
        fake_ws = SimpleNamespace(sock_opt=SimpleNamespace(sockopt=None, sslopt=None))

        def fake_connect(url, **opts):
            seen_options.append((url, opts))

        fake_ws.connect = fake_connect
        app.sock = fake_ws
        app.sock.connect("wss://runtime.invalid/channels")

    assert len(dialed_calls) == 2
    assert dialed_calls[0][2] is not dialed_calls[1][2]
    assert all(call[1] == route for call in dialed_calls)
    assert all(opts["redirect_limit"] == 0 and opts["http_no_proxy"] == ["*"] for _, opts in seen_options)
    assert seen_options[0][1]["socket"] is dialed_calls[0][2]
    assert seen_options[1][1]["socket"] is dialed_calls[1][2]

    # Verify ColabBackend.ensure_session binds immutable winning RouteSnapshot without env writes
    # and respects the proxy_routes + on_route_selected contract.
    backend = client.ColabBackend(tmp_path, lambda _line: None)
    assert backend.transport is None
    seen_routes = []
    selected_routes = []

    def fake_client(route=None):
        seen_routes.append(route)
        m = Mock(spec=client.Client)
        m.session = Mock()
        m.list_assignments.return_value = []
        m._get_assignment.return_value = SimpleNamespace(token="xsrf")
        if route and route.profile_id == "r1":
            raise requests.exceptions.ConnectionError("r1 down")
        m._post_assignment.return_value = SimpleNamespace(
            endpoint="ep-routed",
            runtime_proxy_info=SimpleNamespace(
                token="tok",
                url="https://ep-routed.invalid",
                expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        return m

    r1 = RouteSnapshot(profile_id="r1", revision=1, http="http://p1.invalid:8080", https="http://p1.invalid:8080")
    r2 = RouteSnapshot(profile_id="r2", revision=1, http="socks5h://p2.invalid:1080", https="socks5h://p2.invalid:1080")
    with patch.object(backend, "_client", side_effect=fake_client):
        sess = backend.ensure_session(
            gpu="G4",
            proxy_routes=[("R1", r1), ("R2", r2)],
            on_route_selected=selected_routes.append,
        )
    assert sess.endpoint == "ep-routed"
    assert selected_routes == [r2]
    assert backend._route_for(sess) == r2
    assert dict(os.environ) == env_before


def test_websocket_socks_dialer_ipv6_fallback_and_cleanup(monkeypatch):
    import socket

    import socks
    import websocket._exceptions as ws_exc
    import websocket._http as ws_http

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot

    created = []

    class FakeSocksSocket:
        def __init__(self, family=socket.AF_INET, socktype=socket.SOCK_STREAM, proto=0):
            self.family = family
            self.socktype = socktype
            self.proto = proto
            self.timeout = None
            self.sockopts = []
            self.proxy_args = None
            self.connected = None
            self.closed = False
            created.append(self)

        def settimeout(self, t):
            self.timeout = t

        def setsockopt(self, *args):
            self.sockopts.append(args)

        def set_proxy(self, ptype, host, port, rdns=True, username=None, password=None):
            self.proxy_args = (ptype, host, port, rdns, username, password)

        def connect(self, addr):
            if self.proxy_args[1] == "2001:db8::1":
                raise socks.ProxyConnectionError("v6 unreachable")
            self.connected = addr

        def close(self):
            self.closed = True

    # 1. SOCKS5H remote DNS + percent-encoded credentials + TLS wrapping.
    route_v4 = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://u%401:p%402@proxy.example:12324",
        https="socks5h://u%401:p%402@proxy.example:12324",
        bypass=("localhost", "127.0.0.1"),
    )
    addr_v4 = [(socket.AF_INET, socket.SOCK_STREAM, socket.SOL_TCP, "", ("198.51.100.10", 12324))]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_v4) as gai, \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host, opts)) as wrap_ssl:
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_v4, timeout=12)
        assert wrapped[0] == "TLS" and wrapped[2] == "gpu.colab.dev"
        assert wrapped[3]["check_hostname"] is True
        fake = wrapped[1]
        assert fake.family == socket.AF_INET
        assert fake.timeout == 12
        assert fake.proxy_args == (socks.SOCKS5, "198.51.100.10", 12324, True, "u@1", "p@2")
        assert fake.connected == ("gpu.colab.dev", 443)
        gai.assert_called_once_with("proxy.example", 12324, 0, socket.SOCK_STREAM, socket.SOL_TCP)
        wrap_ssl.assert_called_once()

    # 2. IPv6 SOCKS5 proxy address + local DNS (rdns=False).
    created.clear()
    route_v6 = RouteSnapshot(profile_id="s5", https="socks5://[::1]:1080")
    addr_v6 = [(socket.AF_INET6, socket.SOCK_STREAM, socket.SOL_TCP, "", ("::1", 1080, 0, 0))]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_v6) as gai_v6, \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host)):
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_v6)
        fake_v6 = wrapped[1]
        assert fake_v6.family == socket.AF_INET6
        assert fake_v6.proxy_args == (socks.SOCKS5, "::1", 1080, False, None, None)
        gai_v6.assert_called_once_with("::1", 1080, 0, socket.SOCK_STREAM, socket.SOL_TCP)

    # 3. Dual-stack fallback closes failed IPv6 socket before succeeding on IPv4.
    created.clear()
    route_dual = RouteSnapshot(profile_id="dual", https="socks5h://dual.example:1080")
    addr_dual = [
        (socket.AF_INET6, socket.SOCK_STREAM, socket.SOL_TCP, "", ("2001:db8::1", 1080, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, socket.SOL_TCP, "", ("198.51.100.20", 1080)),
    ]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_dual), \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host)):
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_dual)
        assert len(created) == 2
        assert created[0].family == socket.AF_INET6 and created[0].closed is True
        assert wrapped[1] is created[1]
        assert created[1].family == socket.AF_INET and created[1].proxy_args[1] == "198.51.100.20"

    # 4. Bypassed host skips socksocket and dials direct TCP.
    with patch.object(socks, "socksocket", side_effect=AssertionError("should bypass no_proxy")), \
         patch.object(jt.socket, "getaddrinfo", return_value=[]):
        with pytest.raises(ws_exc.WebSocketException):
            jt.dial_websocket_socket("wss://localhost:8787/ws", route=route_v4)


def test_routed_session_no_socks_proxy_auth_leak_and_sticky_bypass_fix():
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot
    from draw_studio.network.transport import build_session, should_bypass_url

    # W1-P0-04: SOCKS5 credentials must NEVER leak into cleartext http:// Proxy-Authorization.
    socks_route = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://alice:supersecret@proxy.example:1080",
        https="socks5h://alice:supersecret@proxy.example:1080",
        bypass=("localhost", "127.0.0.1", "example.com:8080"),
    )
    with build_session(socks_route, url="http://origin.example/path") as sess:
        req = sess.prepare_request(requests.Request("GET", "http://origin.example/path"))
        proxies = sess.rebuild_proxies(req, None)
        assert proxies["http"] == "socks5h://alice:supersecret@proxy.example:1080"
        assert "Proxy-Authorization" not in req.headers

        # W1-P1-10: Sticky session.proxies must NEVER override bypass for localhost/127.0.0.1.
        merged = sess.merge_environment_settings("http://127.0.0.1:8000/v1", None, None, None, None)
        assert merged["proxies"] == {}
        req_local = sess.prepare_request(requests.Request("GET", "http://127.0.0.1:8000/v1"))
        assert sess.rebuild_proxies(req_local, proxies) == {}
        assert "Proxy-Authorization" not in req_local.headers

    # HTTP proxy credentials DO populate Proxy-Authorization for http:// (incl. empty password) and strip on https://.
    http_route = RouteSnapshot(
        profile_id="hp",
        http="http://bob:@proxy.example:8080",
        https="http://bob:@proxy.example:8080",
    )
    with build_session(http_route) as sess:
        req_http = sess.prepare_request(requests.Request("GET", "http://origin.example/a"))
        sess.rebuild_proxies(req_http, None)
        assert req_http.headers.get("Proxy-Authorization", "").startswith("Basic ")
        req_https = sess.prepare_request(requests.Request("GET", "https://origin.example/a"))
        req_https.headers["Proxy-Authorization"] = "Basic stale"
        sess.rebuild_proxies(req_https, None)
        assert "Proxy-Authorization" not in req_https.headers

    # W1-CL-01: Canonical bypass parity across transport and jupyter_transport (implicit 443 != :8080 rule).
    assert should_bypass_url("https://example.com/v1", socks_route) is False
    assert jt.should_bypass_route("https://example.com/v1", socks_route) is False
    assert should_bypass_url("https://example.com:8080/v1", socks_route) is True
    assert jt.should_bypass_route("https://example.com:8080/v1", socks_route) is True


def test_degraded_blocked_route_port_zero_and_wss_over_https_proxy_fail_closed(tmp_path, monkeypatch):
    import websocket._exceptions as ws_exc

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import LogBuffer
    from draw_studio.network.public_fetch import (
        PinnedAdapter,
        ResolvedTarget,
        fetch_public_bytes,
    )
    from draw_studio.network.routes import ProxyBlockedError, RouteSnapshot
    from draw_studio.network.transport import (
        build_session,
        proxies_for_url,
        should_bypass_url,
    )
    from draw_studio.proxy import ProxyProfiles

    # W1-P1-12: Blocked degraded route must fail closed EVEN with NO_PROXY=* and bypass_private=True!
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    priv = tmp_path / "private"
    priv.mkdir(parents=True)
    (priv / "proxies.json").write_text("{corrupt", encoding="utf-8")
    degraded = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())
    assert degraded.degraded is True
    snap = degraded.snapshot()
    assert snap.blocked is True and snap.configured is True
    assert should_bypass_url("http://127.0.0.1:8080/", snap, bypass_private=True) is False
    assert should_bypass_url("https://example.com/", RouteSnapshot(blocked=True, bypass=("*",))) is False
    assert jt.should_bypass_route("https://example.com/", RouteSnapshot(blocked=True, bypass=("*",))) is False

    for fn in (
        lambda: proxies_for_url("https://example.com/", snap),
        lambda: degraded.proxies_for("https://example.com/"),
        lambda: build_session(snap),
        lambda: jt.dial_websocket_socket("wss://gpu.colab.dev/channels", route=snap),
        lambda: fetch_public_bytes("https://93.184.216.34/a.png", max_bytes=128, transport=degraded),
    ):
        with pytest.raises(ProxyBlockedError) as exc_info:
            fn()
        assert isinstance(exc_info.value, RuntimeError)
        assert isinstance(exc_info.value, requests.exceptions.ProxyError)

    # Port-0 fail closed (never rewritten to 80 / 1080) in BOTH jupyter_transport and public_fetch.
    for bad_proxy in ("http://127.0.0.1:0", "socks5h://127.0.0.1:0"):
        bad_route = RouteSnapshot(profile_id="p0", http=bad_proxy, https=bad_proxy)
        with pytest.raises(ws_exc.WebSocketProxyException, match="port"):
            jt.dial_websocket_socket("wss://gpu.colab.dev/channels", route=bad_route)

    target = ResolvedTarget(
        url="http://93.184.216.34/a",
        scheme="http",
        hostname="93.184.216.34",
        port=80,
        authority="93.184.216.34",
        ip="93.184.216.34",
        ips=("93.184.216.34",),
    )
    adapter = PinnedAdapter(target)
    try:
        prep = requests.Request("GET", target.url).prepare()
        with pytest.raises(requests.exceptions.InvalidProxyURL, match="port"):
            adapter.get_connection_with_tls_context(prep, verify=True, proxies={"http": "http://127.0.0.1:0"})
    finally:
        adapter.close()

    # W1-P1-13: wss:// over https:// proxy explicitly fails closed before opening any socket.
    https_proxy_route = RouteSnapshot(profile_id="hp", https="https://proxy.example:443")
    with patch.object(jt, "_open_tcp", side_effect=AssertionError("must fail closed before TCP connect")):
        with pytest.raises(ws_exc.WebSocketProxyException, match="https://"):
            jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=https_proxy_route)


def test_public_fetch_single_hop_skips_3xx_body_and_rejects_missing_location(monkeypatch):
    from requests.adapters import BaseAdapter

    from draw_studio.network import public_fetch

    consumed = {"bytes": 0, "closed": False}

    class GiantRaw:
        def __init__(self, body: bytes):
            self._body = body
            self._pos = 0

        def read(self, amt=None, decode_content=True):
            if amt is None:
                chunk = self._body[self._pos:]
            else:
                chunk = self._body[self._pos:self._pos + amt]
            self._pos += len(chunk)
            consumed["bytes"] += len(chunk)
            return chunk

        def stream(self, amt=65536, decode_content=True):
            while self._pos < len(self._body):
                yield self.read(amt)

        def close(self):
            consumed["closed"] = True

        def release_conn(self):
            pass

    calls = {"n": 0}

    class FakeAdapter(BaseAdapter):
        def __init__(self, target):
            self.target = target

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            calls["n"] += 1
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            if request.url.endswith("/redirect"):
                resp.status_code = 302
                resp.headers["Location"] = "/final"
                resp.raw = GiantRaw(b"X" * 65537)
            elif request.url.endswith("/no-loc"):
                resp.status_code = 302
                resp.raw = GiantRaw(b"Y" * 1024)
            else:
                resp.status_code = 200
                resp.headers["Content-Type"] = "text/plain"
                resp.raw = GiantRaw(b"ok")
            return resp

        def close(self):
            pass

    monkeypatch.setattr(public_fetch, "PinnedAdapter", FakeAdapter)
    # W1-P0-05: 302 with 65,537B body must NOT be drained when max_bytes=8.
    data, ctype, final_url = public_fetch.fetch_public_bytes("http://93.184.216.34/redirect", max_bytes=8)
    assert data == b"ok" and ctype == "text/plain" and final_url.endswith("/final")
    assert consumed["bytes"] == 2, f"3xx redirect body was drained! total bytes read={consumed['bytes']}"
    assert consumed["closed"] is True

    # W1-P1-14: Location-less 3xx fails immediately on 1st request (not looping 9 times).
    calls["n"] = 0
    with pytest.raises(ValueError, match="Location"):
        public_fetch.fetch_public_bytes("http://93.184.216.34/no-loc", max_bytes=128)
    assert calls["n"] == 1


def test_colab_redaction_stripped_ws_logs_and_no_redirects(tmp_path):
    from colab_cli.state import SessionState

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import redact_secrets

    # W1-P0-06 + W2A-P0-08: colab-runtime-proxy-token, apiKey/apikey, and general auth/key/sig params & headers redacted.
    raw = (
        "403 for https://ep.colab.dev/api/contents/a?authuser=0&colab-runtime-proxy-token=SECRET_COLAB_999"
        "&auth=AUTH_888&key=KEY_777&sig=SIG_666&apiKey=DEMO_APIKEY&apikey=DEMO_LOWER&xApiKey=DEMO_XAPI&accessKey=DEMO_AK"
        "&download=true X-Colab-Runtime-Proxy-Token: HDR_SECRET_555"
    )
    masked = redact_secrets(raw)
    for leaked in (
        "SECRET_COLAB_999",
        "AUTH_888",
        "KEY_777",
        "SIG_666",
        "HDR_SECRET_555",
        "DEMO_APIKEY",
        "DEMO_LOWER",
        "DEMO_XAPI",
        "DEMO_AK",
    ):
        assert leaked not in masked
    assert "colab-runtime-proxy-token=***" in masked
    assert "apiKey=***" in masked and "apikey=***" in masked and "download=true" in masked

    # W1-P0-07: RoutedContentsClient & RoutedKernelHttpManager & ColabBackend._kernel_api disable redirects
    # and never leak colab-runtime-proxy-token in raised HTTPError messages.
    seen_allow_redirects = []

    class FakeSession:
        def __init__(self, status=302):
            self.status = status

        def request(self, method, url, **kwargs):
            seen_allow_redirects.append((method, url, kwargs.get("allow_redirects")))
            resp = requests.Response()
            resp.status_code = self.status
            resp.url = url + "?colab-runtime-proxy-token=TOPSECRET_TOK"
            resp.headers["Location"] = "https://evil.invalid/steal"
            return resp

        def close(self):
            pass

    sess_state = SessionState(
        name="s",
        endpoint="ep1",
        url="https://ep1.colab.invalid",
        token="TOPSECRET_TOK",
        accelerator="L4",
        machine_shape="STANDARD",
    )
    with patch.object(jt, "create_session", return_value=FakeSession(status=302)):
        rc = jt.RoutedContentsClient(sess_state)
        with pytest.raises(requests.HTTPError, match="redirect"):
            rc.list_dir("content")
        km = jt.RoutedKernelHttpManager(server_url="https://ep1.colab.invalid", token="TOPSECRET_TOK")
        with pytest.raises(requests.HTTPError, match="redirect"):
            km._routed_fetch("https://ep1.colab.invalid/api/kernels")

    with patch.object(jt, "create_session", return_value=FakeSession(status=403)):
        rc403 = jt.RoutedContentsClient(sess_state)
        with pytest.raises(requests.HTTPError) as err_ctx:
            rc403.list_dir("content")
        assert "TOPSECRET_TOK" not in str(err_ctx.value)

    backend = client.ColabBackend(tmp_path, lambda _m: None)
    with patch.object(client, "create_session", return_value=FakeSession(status=200)):
        backend._kernel_api(sess_state, "GET", "/api/kernels")

    assert seen_allow_redirects and all(flag is False for _, _, flag in seen_allow_redirects)

    # W1-P0-06: RoutedKernelWebSocketClient logs stripped URL without query string.
    assert jt._strip_url_query("wss://ep.colab.dev/api/kernels/1/channels?token=abc&colab-runtime-proxy-token=xyz") == (
        "wss://ep.colab.dev/api/kernels/1/channels"
    )


def test_proxy_fchmod_fd_cleanup_and_test_honors_ca_bundle(tmp_path, monkeypatch):
    import os

    from draw_studio.logs import LogBuffer
    from draw_studio.proxy import ProxyProfiles

    p = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())

    # W1-P2-05 (part 1): If os.fchmod raises before os.fdopen, raw fd MUST be closed cleanly.
    closed_fds = []
    real_close = os.close

    def track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    with patch("draw_studio.proxy.os.fchmod", side_effect=OSError("fchmod failed")), \
         patch("draw_studio.proxy.os.close", side_effect=track_close):
        with pytest.raises(OSError, match="fchmod failed"):
            p._write_file_atomic(tmp_path / "private" / "x.json", {"ok": True})
    assert len(closed_fds) == 1

    # W1-P2-05 (part 2): ProxyProfiles.test() uses build_session() and honors REQUESTS_CA_BUNDLE.
    ca_path = str(tmp_path / "custom-ca.pem")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", ca_path)
    saved = p.save("TestRoute", "http://proxy.example:8080")
    pid = saved["profiles"][0]["id"]
    seen_verify = []

    def fake_get(self, url, **kwargs):
        seen_verify.append(self.verify)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b"loc=US\ncolo=LAX\n"
        return resp

    with patch.object(requests.Session, "get", fake_get):
        res = p.test(pid)
    assert res["ok"] is True and res["loc"] == "US" and res["colo"] == "LAX"
    assert seen_verify == [ca_path]


def test_routed_authorized_and_oauth_sessions_no_socks_leak_and_recompute_on_redirect():
    from requests.adapters import BaseAdapter
    from requests_oauthlib import OAuth2Session

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot

    socks_route = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://alice:supersecret@proxy.example:1080",
        https="socks5h://alice:supersecret@proxy.example:1080",
        bypass=("127.0.0.1", "localhost"),
    )

    class RedirectAdapter(BaseAdapter):
        def __init__(self, target_url: str):
            self.target_url = target_url
            self.seen: list[tuple[str, dict, dict]] = []

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            self.seen.append((str(request.url), dict(request.headers), dict(proxies or {})))
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            if str(request.url).startswith("https://start.example/"):
                resp.status_code = 302
                resp.headers["Location"] = self.target_url
                resp._content = b""
            else:
                resp.status_code = 200
                resp._content = b"ok"
            return resp

        def close(self):
            pass

    class DummyCreds:
        valid = True
        token = "tok"

        def before_request(self, _request, _method, _url, headers):
            headers["Authorization"] = "Bearer tok"

    # W2A-P0-07: Both _RoutedAuthorizedSession and configure_session(OAuth2Session)
    # must never leak SOCKS5 Proxy-Authorization and must recompute bypass/proxies on redirects & direct send().
    def make_sessions():
        auth_sess = client._RoutedAuthorizedSession(DummyCreds(), route=socks_route)
        oauth_sess = OAuth2Session(client_id="cid")
        jt.configure_session(oauth_sess, route=socks_route, default_timeout=(5.0, 10.0))
        return [auth_sess, oauth_sess]

    for target_url, expect_bypassed in (
        ("http://127.0.0.1:8080/local", True),
        ("http://other.example/plain", False),
    ):
        for sess in make_sessions():
            with sess:
                adapter = RedirectAdapter(target_url)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                resp = sess.get("https://start.example/go")
                assert resp.status_code == 200
                assert len(adapter.seen) == 2
                _, hop2_headers, hop2_proxies = adapter.seen[1]
                assert "Proxy-Authorization" not in hop2_headers
                if expect_bypassed:
                    assert hop2_proxies == {}
                else:
                    assert hop2_proxies["http"] == socks_route.http

                # Direct send() with non-empty stale proxies kwarg must STILL recompute bypass & strip auth!
                prep = sess.prepare_request(requests.Request("GET", "http://127.0.0.1:8080/direct"))
                prep.headers["Proxy-Authorization"] = "Basic stale"
                sess.send(prep, proxies={"http": "socks5h://stale:cred@evil.example:1080"})
                _, direct_headers, direct_proxies = adapter.seen[-1]
                assert direct_proxies == {}
                assert "Proxy-Authorization" not in direct_headers


def test_blocked_route_skips_dns_and_transport_rejects_port_zero_socks(tmp_path, monkeypatch):
    import websocket._exceptions as ws_exc

    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import LogBuffer
    from draw_studio.network import public_fetch
    from draw_studio.network.routes import ProxyBlockedError, RouteSnapshot
    from draw_studio.network.transport import (
        build_session,
        proxies_for_url,
        system_route_snapshot,
    )
    from draw_studio.proxy import ProxyProfiles

    # W2A-P1-11 (part 1): Blocked route must fail closed BEFORE socket.getaddrinfo DNS lookup!
    priv = tmp_path / "private"
    priv.mkdir(parents=True)
    (priv / "proxies.json").write_text("{corrupt", encoding="utf-8")
    degraded = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())
    assert degraded.degraded is True

    with patch("socket.getaddrinfo", side_effect=AssertionError("DNS must not run on blocked route")):
        with pytest.raises(ProxyBlockedError):
            public_fetch.fetch_public_bytes("https://blocked-host.example/a.png", max_bytes=128, transport=degraded)
        with pytest.raises(ProxyBlockedError):
            public_fetch.fetch_public_bytes(
                "https://blocked-host.example/a.png",
                max_bytes=128,
                route=RouteSnapshot(blocked=True),
            )

    # W2A-P1-11 (part 2): Ambient & explicit port-0 / invalid SOCKS & HTTP proxies are rejected fail-closed.
    for bad_proxy in (
        "socks5h://127.0.0.1:0",
        "socks5://127.0.0.1:0",
        "socks4a://127.0.0.1:0",
        "socks4://127.0.0.1:0",
        "http://127.0.0.1:0",
        "socks5h://127.0.0.1:",
        "socks5h://:1080",
    ):
        monkeypatch.setenv("HTTPS_PROXY", bad_proxy)
        monkeypatch.setenv("HTTP_PROXY", bad_proxy)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")
        snap = system_route_snapshot()
        with pytest.raises(requests.exceptions.InvalidProxyURL):
            proxies_for_url("https://example.com/resource", snap)
        with build_session(snap) as sess:
            with pytest.raises(requests.exceptions.InvalidProxyURL):
                sess.get("https://example.com/resource")
        with patch("socket.getaddrinfo", side_effect=AssertionError("DNS must not run for invalid proxy")):
            with pytest.raises(RuntimeError, match="port|host|Malformed"):
                public_fetch.fetch_public_bytes("https://example.com/a.png", max_bytes=128)
        with pytest.raises(ws_exc.WebSocketProxyException):
            jt.dial_websocket_socket("wss://gpu.colab.dev/channels")


def test_single_hop_routed_session_does_not_drain_302_body():
    from requests.adapters import BaseAdapter

    from draw_studio.network.routes import DIRECT_ROUTE
    from draw_studio.network.transport import SingleHopRoutedSession, build_session

    sess = build_session(DIRECT_ROUTE, single_hop=True)
    assert isinstance(sess, SingleHopRoutedSession)

    consumed = {"bytes": 0, "closed": False}

    class GiantRaw:
        def __init__(self, body: bytes):
            self._body = body
            self._pos = 0

        def read(self, amt=None, decode_content=True):
            chunk = self._body[self._pos:] if amt is None else self._body[self._pos:self._pos + amt]
            self._pos += len(chunk)
            consumed["bytes"] += len(chunk)
            return chunk

        def stream(self, amt=65536, decode_content=True):
            while self._pos < len(self._body):
                yield self.read(amt)

        def close(self):
            consumed["closed"] = True

        def release_conn(self):
            pass

    class RedirectBodyAdapter(BaseAdapter):
        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            resp.status_code = 302
            resp.headers["Location"] = "https://other.example/next"
            resp.raw = GiantRaw(b"Z" * 100_000)
            return resp

        def close(self):
            pass

    adapter = RedirectBodyAdapter()
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    resp = sess.get("https://api.example.invalid/v1/models", stream=True, timeout=5)
    try:
        assert resp.status_code == 302
    finally:
        resp.close()
    assert consumed["bytes"] == 0, f"302 body was drained ({consumed['bytes']} bytes)!"
    assert consumed["closed"] is True
