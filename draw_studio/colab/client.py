#!/usr/bin/env python3
"""Google Colab backend manager built directly on top of official google-colab-cli.

Handles headless OAuth2 (copy-paste flow, stored in a 0600 JSON file without requiring
a desktop Linux keyring), real-time Compute Unit queries with non-blocking background
refresh, GPU session provisioning, persistent Jupyter kernel execution with streaming
output and tqdm progress parsing, file upload/download, and clean teardown (unassign).
"""

from __future__ import annotations

import inspect
import json
import os
import re
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Optional

import requests
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from oauthlib.oauth2 import OAuth2Error

from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
from colab_cli.client import (
    Accelerator,
    Client,
    ColabRequestError,
    ListedAssignment,
    Prod,
    Shape,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
    shape_display_label,
)
from colab_cli.state import SessionState, StateStore

from ..errors import JobCanceled
from ..logs import redact_secrets
from ..network.routes import ProxyTransport, RouteSnapshot
from ..network.transport import (
    RoutedSessionMixin,
    default_ca_bundle,
    ensure_route_allowed,
    is_socks_ruleset_error,
)
from .jupyter_transport import (
    KernelConnectionLostError,
    REMOTE_JOB_STATUS_PATH,
    RoutedColabRuntime as ColabRuntime,
    RoutedContentsClient as ContentsClient,
    RuntimeGoneError,
    apply_default_timeout,
    configure_session,
    create_session,
    is_ws_connection_lost,
    reconcile_lost_execution,
)
from .resources import ResourceMonitor, ResourceReport

TOKEN_REFRESH_MARGIN = timedelta(minutes=5)
STATUS_TTL_SECONDS = 15.0
OAUTH_HTTP_TIMEOUT: tuple[float, float] = (10.0, 30.0)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TQDM_RE = re.compile(
    r"^(?:(?P<label>[^|\r\n]*?)\s*:?\s*)?(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*(?P<detail>[^\[\r\n]*?)\s*(?P<rate>\[[^\]\r\n]*\])?\s*$"
)

GPU_MAP: dict[str, Accelerator] = {
    "A100": Accelerator.A100,
    "H100": Accelerator.H100,
    "G4": Accelerator.G4,
    "L4": Accelerator.L4,
    "T4": Accelerator.T4,
}
# Google Colab rejects shape=hm (HTTP 400) for single-shape GPUs.
# colab_cli 0.8.0 only lists L4/TPUs in HIGH_MEM_ONLY_ACCELERATORS, missing H100 and G4.
SINGLE_SHAPE_GPUS: frozenset[str] = frozenset({"H100", "G4", "L4"})


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_tqdm_line(raw: str) -> Optional[dict[str, Any]]:
    """Parse a single tqdm progress bar line (diffusers / huggingface_hub / hf_xet)."""
    clean = strip_ansi(raw).strip()
    if not clean or "%|" not in clean:
        return None
    m = TQDM_RE.match(clean)
    if not m:
        return None
    pct = max(0, min(100, int(m.group("pct"))))
    label = (m.group("label") or "").strip(" :\t")[:80]
    detail = (m.group("detail") or "").strip()[:80]
    rate = (m.group("rate") or "").strip("[] ")[:60]
    return {"label": label, "pct": pct, "detail": detail, "rate": rate}


def _short_error_body(exc: Exception, limit: int = 160) -> str:
    """Extract a concise, secret-redacted text snippet from a ColabRequestError response."""
    raw = getattr(exc, "response_body", None)
    if not raw:
        resp = getattr(exc, "response", None)
        raw = getattr(resp, "text", None) if resp is not None else None
    if not raw:
        return ""
    s = re.sub(r"<style[^>]*>.*?</style>", " ", str(raw), flags=re.S | re.I)
    s = re.sub(r"<script[^>]*>.*?</script>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    return redact_secrets(s)[:limit]


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _load_bundled_oauth_config() -> dict:
    cfg = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(cfg.read_text(encoding="utf-8"))


class ColabOAuthError(RuntimeError):
    """User-facing OAuth failure with a safe message."""


def _iter_exceptions(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _close_client(client: Any) -> None:
    session = getattr(client, "session", None)
    close = getattr(session, "close", None)
    if callable(close):
        try:
            close()
        except OSError:
            pass


def _is_2xx(resp: Optional[requests.Response]) -> bool:
    if resp is None:
        return False
    code = getattr(resp, "status_code", None)
    return isinstance(code, int) and 200 <= code < 300


class _RoutedAuthorizedSession(RoutedSessionMixin, AuthorizedSession):
    """AuthorizedSession pinned to ``trust_env=False`` with RoutedSession redirect/proxy isolation."""

    def __init__(
        self,
        credentials: Credentials,
        *,
        route: RouteSnapshot | None = None,
        transport: ProxyTransport | None = None,
        refresh_session: requests.Session | None = None,
    ) -> None:
        self._route = route
        self._transport = transport
        self._bypass_private = False
        ensure_route_allowed(self._active_route())
        self._owned_refresh_session = refresh_session or create_session(transport, route)
        apply_default_timeout(self._owned_refresh_session, OAUTH_HTTP_TIMEOUT)
        super().__init__(credentials, auth_request=Request(self._owned_refresh_session))
        self.trust_env = False
        if self.verify is True:
            self.verify = default_ca_bundle()

    def close(self) -> None:
        try:
            super().close()
        finally:
            if self._owned_refresh_session is not None:
                try:
                    self._owned_refresh_session.close()
                except OSError:
                    pass
                self._owned_refresh_session = None


def _is_socks_ruleset_error(exc: BaseException) -> bool:
    return is_socks_ruleset_error(exc)


def _is_transient_network_error(exc: BaseException) -> bool:
    if is_ws_connection_lost(exc):
        return True
    types: list[type[BaseException]] = [
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    ]
    try:
        import socks

        types.append(socks.ProxyError)
    except ImportError:
        pass
    try:
        import websocket

        types.append(websocket.WebSocketException)
    except ImportError:
        pass
    err_tuple = tuple(types)
    return any(isinstance(err, err_tuple) for err in _iter_exceptions(exc))


def _format_network_error(action: str, exc: Exception) -> str:
    detail = redact_secrets(str(exc))
    if _is_socks_ruleset_error(exc):
        return (
            f"{action}失败：当前 SOCKS5 代理拒绝建立连接（0x02: Connection not allowed by ruleset，"
            f"常见原因为代理并发连接数达上限或规则限制），已重试仍未成功。可稍后重试、切换其他出口线路或改用 HTTP 代理。"
            f"（{detail[:220]}）"
        )
    return detail


def _classify_oauth_error(exc: Exception) -> str:
    chain = _iter_exceptions(exc)
    if any(isinstance(err, requests.exceptions.ProxyError) for err in chain):
        return "无法通过当前代理连接 Google 授权服务器，请检查「出口线路」配置与连通性后重试"
    if any(isinstance(err, requests.exceptions.Timeout) for err in chain):
        return "连接 Google 授权服务器超时，请检查网络或先在下方「出口线路」配置代理后重试"
    if any(isinstance(err, (requests.exceptions.SSLError, requests.exceptions.ConnectionError, OSError)) for err in chain):
        return "无法连接 Google 授权服务器，请检查网络或先在下方「出口线路」配置代理后重试"
    for err in chain:
        if isinstance(err, OAuth2Error):
            if getattr(err, "error", "") == "invalid_grant":
                return "授权码无效、已使用或已过期，请重新获取授权链接并粘贴新的授权码"
            return "Google 拒绝了本次授权请求，请重新获取授权链接后重试"
    return "Colab 授权失败，请重新获取授权链接后重试"


class ColabBackend:
    """Thread-safe manager for headless Google Colab GPU sessions."""

    def __init__(
        self,
        root: Path,
        logger: Callable[[str], None],
        transport: ProxyTransport | None = None,
    ) -> None:
        self.root = root
        self.log = logger
        self._transport: ProxyTransport | None = transport
        self._endpoint_routes_lock = threading.Lock()
        self._endpoint_routes: dict[str, RouteSnapshot] = {}
        self.token_path = root / "colab_token.json"
        self.sessions_path = root / "colab_sessions.json"
        self.hf_token_path = root / "hf_token.txt"
        self._store = StateStore(str(self.sessions_path))
        self._sessions_lock = threading.RLock()
        self._auth_lock = threading.Lock()
        self._auth_cond = threading.Condition(self._auth_lock)
        self._closed = threading.Event()
        self._auth_generation: int = 0
        self._refresh_creds_in_flight: bool = False
        self._active_refresh_sessions: set[requests.Session] = set()
        self._pending_flow: Optional[InstalledAppFlow] = None
        self._pending_flow_at: float = 0.0
        self._email_cache: str = ""
        self._status_lock = threading.Lock()
        self._status_cache: Optional[dict] = None
        self._status_at: float = 0.0
        self._refresh_in_flight: bool = False
        self._status_thread: Optional[threading.Thread] = None
        self._status_client: Optional[Client] = None
        self._active_clients_lock = threading.Lock()
        self._active_clients: set[Client] = set()
        self._status_generation = 0
        self._runtime_lock = threading.Lock()
        self._runtimes: dict[str, tuple[SessionState, ColabRuntime]] = {}
        self._busy_probe: Optional[Callable[[str], bool]] = None
        self._resource_monitor = ResourceMonitor(transport=self._transport)
        self._gpu_health_lock = threading.Lock()
        self._gpu_health: dict[str, dict[str, Any]] = {}
        self._grab_lock = threading.Lock()
        self._grab_state: dict[str, Any] = {
            "grabbing": False,
            "grab_gpu": None,
            "grab_round": 0,
            "grab_rounds": 0,
            "grab_route": "",
        }
        self.on_status_changed: Optional[Callable[[], None]] = None

    @property
    def transport(self) -> ProxyTransport | None:
        return self._transport

    @transport.setter
    def transport(self, transport: ProxyTransport | None) -> None:
        self.set_transport(transport)

    def set_transport(self, transport: ProxyTransport | None) -> None:
        """Bind or replace the outbound proxy transport without mutating os.environ."""
        self._transport = transport
        with self._status_lock:
            self._resource_monitor = ResourceMonitor(transport=self._transport)

    def _bind_endpoint_route(self, endpoint: str, route: RouteSnapshot | None) -> None:
        if not endpoint:
            return
        with self._endpoint_routes_lock:
            if route is None:
                self._endpoint_routes.pop(endpoint, None)
            else:
                self._endpoint_routes[endpoint] = route

    def _route_for(
        self,
        session_or_endpoint: SessionState | str | None = None,
        route: RouteSnapshot | None = None,
    ) -> RouteSnapshot | None:
        if route is not None:
            return route
        ep = (
            session_or_endpoint
            if isinstance(session_or_endpoint, str)
            else getattr(session_or_endpoint, "endpoint", "")
        )
        if ep:
            with self._endpoint_routes_lock:
                bound = self._endpoint_routes.get(ep)
            if bound is not None:
                return bound
        if self._transport is not None:
            return self._transport.snapshot()
        return None

    def _open_client(self, route: RouteSnapshot | None = None) -> Client:
        if route is None:
            return self._client()
        try:
            sig = inspect.signature(self._client)
            if "route" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return self._client(route=route)
        except (TypeError, ValueError):
            pass
        return self._client()

    def set_grab_state(
        self,
        *,
        grabbing: bool,
        gpu: str = "",
        round: int = 0,
        rounds: int = 0,
        route: str = "",
    ) -> None:
        with self._grab_lock:
            if grabbing:
                self._grab_state = {
                    "grabbing": True,
                    "grab_gpu": str(gpu) if gpu else None,
                    "grab_round": int(round),
                    "grab_rounds": int(rounds),
                    "grab_route": str(route or ""),
                }
            else:
                self._grab_state = {
                    "grabbing": False,
                    "grab_gpu": None,
                    "grab_round": 0,
                    "grab_rounds": 0,
                    "grab_route": "",
                }

    def _grab_snapshot(self) -> dict[str, Any]:
        with self._grab_lock:
            return dict(self._grab_state)

    def _record_gpu_health(self, gpu_key: str, status: str, code: int = 200, msg: str = "") -> None:
        with self._gpu_health_lock:
            self._gpu_health[gpu_key.upper()] = {
                "status": status,  # ok | unavailable | error
                "code": code,
                "at": int(time.time()),
                "msg": msg[:120],
            }

    def gpu_health_snapshot(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        with self._gpu_health_lock:
            # Keep recent observations for 30 minutes
            return {
                k: dict(v)
                for k, v in self._gpu_health.items()
                if now - float(v.get("at") or 0) < 1800
            }

    # ── HF Token helpers ──────────────────────────────────────────────

    def get_hf_token(self, fallback: str = "") -> str:
        if self.hf_token_path.exists():
            val = self.hf_token_path.read_text(encoding="utf-8").strip()
            if val:
                return val
        return fallback.strip()

    def set_hf_token(self, token: str) -> None:
        token = token.strip()
        if not token:
            self.hf_token_path.unlink(missing_ok=True)
            return
        _write_private(self.hf_token_path, token + "\n")

    # ── OAuth2 headless flow ──────────────────────────────────────────

    def has_credentials(self) -> bool:
        return self.token_path.exists()

    @staticmethod
    def _close_flow(flow: Optional[InstalledAppFlow]) -> None:
        session = getattr(flow, "oauth2session", None)
        close = getattr(session, "close", None)
        if callable(close):
            try:
                close()
            except OSError:
                pass

    def start_oauth(self) -> str:
        client_config = _load_bundled_oauth_config()
        flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
        flow.redirect_uri = REMOTE_REDIRECT_URI
        auth_url, _ = flow.authorization_url(
            prompt="consent",
            access_type="offline",
            token_usage="remote",
        )
        route = self._route_for()
        configure_session(
            flow.oauth2session,
            self._transport,
            route,
            default_timeout=OAUTH_HTTP_TIMEOUT,
        )
        with self._auth_lock:
            if self._closed.is_set():
                self._close_flow(flow)
                raise ColabOAuthError("服务正在关闭，无法发起授权")
            old_flow = self._pending_flow
            self._pending_flow = flow
            self._pending_flow_at = time.time()
        self._close_flow(old_flow)
        return auth_url

    def complete_oauth(self, code: str) -> dict:
        code = code.strip()
        if not code:
            raise ColabOAuthError("授权码不能为空")
        flow: Optional[InstalledAppFlow] = None
        expired_flow: Optional[InstalledAppFlow] = None
        with self._auth_lock:
            if self._closed.is_set():
                raise ColabOAuthError("服务正在关闭，无法完成授权")
            if self._pending_flow is None or time.time() - self._pending_flow_at > 900:
                expired_flow = self._pending_flow
                self._pending_flow = None
            else:
                flow = self._pending_flow
                auth_gen = self._auth_generation
                route = self._route_for()
                transport = self._transport
        if flow is None:
            self._close_flow(expired_flow)
            raise ColabOAuthError("授权会话已失效（可能已超时或服务重启），请重新获取授权链接")
        configure_session(
            flow.oauth2session,
            transport,
            route,
            default_timeout=OAUTH_HTTP_TIMEOUT,
        )
        try:
            flow.fetch_token(code=code)
        except Exception as exc:
            msg = _classify_oauth_error(exc)
            detail = next((getattr(e, "error", "") for e in _iter_exceptions(exc) if getattr(e, "error", "")), "") or type(exc).__name__
            self.log(f"Google Colab 授权失败：{msg} ({detail})")
            raise ColabOAuthError(msg) from exc
        creds = flow.credentials
        creds_json = creds.to_json()
        email = self._fetch_email(creds, transport=transport, route=route)
        with self._auth_cond:
            if self._closed.is_set() or self._auth_generation != auth_gen or self._pending_flow is not flow:
                self._close_flow(flow)
                raise ColabOAuthError("授权过程中会话已重置或已退出登录，请重新获取授权链接")
            _write_private(self.token_path, creds_json)
            self._resource_monitor = ResourceMonitor(transport=self._transport)
            self._pending_flow = None
            self._email_cache = email
            self._auth_generation += 1
            self._auth_cond.notify_all()
        self._close_flow(flow)
        self.invalidate_status()
        self.log(f"Google Colab 已授权：{email or 'ok'}")
        return self.status_report(force=True, blocking=True)

    def logout(self) -> None:
        with self._auth_cond:
            self._auth_generation += 1
            self.token_path.unlink(missing_ok=True)
            self._resource_monitor = ResourceMonitor(transport=self._transport)
            old_flow = self._pending_flow
            self._pending_flow = None
            self._email_cache = ""
            self._auth_cond.notify_all()
        self._close_flow(old_flow)
        with self._status_lock:
            self._status_generation += 1
            self._status_cache = None
            self._status_at = 0.0
        self.log("已清除本机保存的 Google Colab 授权凭据")

    def _load_credentials(self, route: RouteSnapshot | None = None) -> Credentials:
        with self._auth_cond:
            while self._refresh_creds_in_flight:
                if self._closed.is_set():
                    raise RuntimeError("Colab 服务已关闭，已中止凭据刷新")
                if not self.token_path.exists():
                    raise RuntimeError("尚未连接 Google Colab，请先在「设置」里完成授权")
                self._auth_cond.wait()
            if self._closed.is_set():
                raise RuntimeError("Colab 服务已关闭，已中止凭据加载")
            if not self.token_path.exists():
                raise RuntimeError("尚未连接 Google Colab，请先在「设置」里完成授权")
            try:
                data = json.loads(self.token_path.read_text(encoding="utf-8"))
                creds = Credentials.from_authorized_user_info(data, PUBLIC_SCOPES)
            except Exception as exc:
                raise RuntimeError(f"Colab 凭据文件损坏，请重新授权：{exc}") from exc
            auth_gen = self._auth_generation
            eff_route = self._route_for(route=route)
            transport = self._transport
            need_refresh = not creds.valid
            need_email = not self._email_cache
            if need_refresh:
                if not (creds.expired and creds.refresh_token):
                    raise RuntimeError("Colab 凭据已失效且无 refresh_token，请重新授权")
                self._refresh_creds_in_flight = True

        if need_refresh:
            refresh_session: Optional[requests.Session] = None
            try:
                refresh_session = create_session(transport, eff_route)
                apply_default_timeout(refresh_session, OAUTH_HTTP_TIMEOUT)
                with self._auth_cond:
                    if self._closed.is_set() or self._auth_generation != auth_gen:
                        raise RuntimeError("Colab 授权已清除或服务已关闭")
                    self._active_refresh_sessions.add(refresh_session)
                try:
                    creds.refresh(Request(refresh_session))
                finally:
                    with self._auth_cond:
                        self._active_refresh_sessions.discard(refresh_session)
                creds_json = creds.to_json()
            except Exception as exc:
                with self._auth_cond:
                    self._refresh_creds_in_flight = False
                    self._auth_cond.notify_all()
                raise RuntimeError(f"Colab 凭据刷新失败，请重新授权：{exc}") from exc
            finally:
                if refresh_session is not None:
                    try:
                        refresh_session.close()
                    except OSError:
                        pass
            with self._auth_cond:
                try:
                    if self._closed.is_set() or self._auth_generation != auth_gen or not self.token_path.exists():
                        raise RuntimeError("Colab 授权已清除，已丢弃过期刷新凭据")
                    _write_private(self.token_path, creds_json)
                finally:
                    self._refresh_creds_in_flight = False
                    self._auth_cond.notify_all()

        if need_email and not self._closed.is_set():
            email = self._fetch_email(creds, transport=transport, route=eff_route)
            if email:
                with self._auth_lock:
                    if not self._closed.is_set() and self._auth_generation == auth_gen and not self._email_cache:
                        self._email_cache = email
        return creds

    @staticmethod
    def _fetch_email(
        creds: Credentials,
        *,
        transport: ProxyTransport | None = None,
        route: RouteSnapshot | None = None,
    ) -> str:
        try:
            with closing(create_session(transport, route)) as session:
                resp = session.get(
                    "https://www.googleapis.com/oauth2/v3/tokeninfo",
                    params={"access_token": creds.token},
                    timeout=10,
                    allow_redirects=False,
                )
                if _is_2xx(resp):
                    return str(resp.json().get("email") or "")
        except (requests.RequestException, ValueError, OSError):
            pass
        return ""

    def _client(self, route: RouteSnapshot | None = None) -> Client:
        eff_route = self._route_for(route=route)
        creds = self._load_credentials(route=eff_route)
        refresh_session = create_session(self._transport, eff_route)
        session = _RoutedAuthorizedSession(
            creds,
            route=eff_route,
            transport=self._transport,
            refresh_session=refresh_session,
        )
        return Client(Prod(), session)

    # ── Status & Compute Units (non-blocking background refresh) ──────

    def set_busy_probe(self, probe: Optional[Callable[[str], bool]]) -> None:
        self._busy_probe = probe

    def _is_endpoint_busy(self, endpoint: str) -> bool:
        with self._runtime_lock:
            if endpoint in self._runtimes:
                return True
        probe = self._busy_probe
        return bool(probe(endpoint)) if probe is not None else False

    def _remember_session_in_status_cache(
        self,
        session: SessionState,
        *,
        expected_generation: int | None = None,
        drop_endpoint: str | None = None,
    ) -> None:
        shape_enum = Shape[session.machine_shape] if session.machine_shape in Shape.__members__ else Shape.STANDARD
        row = {
            "name": session.name,
            "endpoint": session.endpoint,
            "gpu": "CPU" if session.accelerator == "NONE" else session.accelerator,
            "shape": shape_display_label(shape_enum),
            "variant": session.variant if session.variant in ("GPU", "TPU", "CPU") else "GPU",
        }
        try:
            hf_token_set = bool(self.get_hf_token())
        except OSError:
            hf_token_set = False
        with self._status_lock:
            if expected_generation is not None and self._status_generation != expected_generation:
                return
            self._status_generation += 1
            self._status_at = 0.0
            self._resource_monitor = ResourceMonitor(transport=self._transport)
            if self._closed.is_set() or not self.has_credentials():
                return
            excluded = {session.endpoint}
            if drop_endpoint:
                excluded.add(drop_endpoint)
            if self._status_cache and self._status_cache.get("authed") and self._status_cache.get("ok"):
                rows = [s for s in self._status_cache.get("sessions", []) if s.get("endpoint") not in excluded]
                rows.append(row)
                self._status_cache = dict(
                    self._status_cache,
                    sessions=rows,
                    any_running=True,
                    assignments_count=len(rows),
                )
            else:
                self._status_cache = {
                    "authed": True,
                    "ok": True,
                    "email": self._email_cache,
                    "error": "",
                    "checked_at": 0,
                    "balance": self._status_cache.get("balance") if self._status_cache else None,
                    "rate_per_hour": self._status_cache.get("rate_per_hour") if self._status_cache else None,
                    "assignments_count": 1,
                    "eligible_gpus": list(self._status_cache.get("eligible_gpus") or []) if self._status_cache else [],
                    "eligible_tpus": list(self._status_cache.get("eligible_tpus") or []) if self._status_cache else [],
                    "sessions": [row],
                    "any_running": True,
                    "hf_token_set": hf_token_set,
                    "refreshing": False,
                }

    def invalidate_status(self) -> None:
        with self._status_lock:
            self._status_generation += 1
            self._status_at = 0.0
            self._resource_monitor = ResourceMonitor(transport=self._transport)

    def resource_report(self, endpoint: str | None) -> ResourceReport:
        for _ in range(2):
            monitor = self._resource_monitor
            if not self.has_credentials():
                return ResourceReport(state="not_connected", instances=[])
            report = monitor.read(
                endpoint, self._client, route=self._route_for(endpoint), is_busy=self._is_endpoint_busy
            )
            if monitor is self._resource_monitor:
                return report
        return ResourceReport(state="inventory_unavailable", instances=[], endpoint=endpoint)

    def _local_sessions(self) -> dict[str, SessionState]:
        with self._sessions_lock:
            return self._store.list()

    def _save_session(self, session: SessionState) -> None:
        with self._sessions_lock:
            if self._closed.is_set():
                return
            self._store.add(session)

    def _forget_endpoint(self, endpoint: str) -> None:
        with self._sessions_lock:
            if self._closed.is_set():
                return
            self._bind_endpoint_route(endpoint, None)
            for name, session in self._store.list().items():
                if session.endpoint == endpoint:
                    if self._closed.is_set():
                        return
                    self._store.remove(name)

    def clear_gpu_health(self) -> None:
        with self._gpu_health_lock:
            self._gpu_health.clear()
        self.invalidate_status()

    def _unauthed_report(self) -> dict:
        return {
            "authed": False,
            "ok": True,
            "email": "",
            "error": "",
            "checked_at": int(time.time()),
            "balance": None,
            "rate_per_hour": None,
            "assignments_count": 0,
            "eligible_gpus": [],
            "eligible_tpus": [],
            "gpu_health": self.gpu_health_snapshot(),
            "sessions": [],
            "any_running": False,
            "hf_token_set": bool(self.get_hf_token()),
            "refreshing": False,
            **self._grab_snapshot(),
        }

    @staticmethod
    def _fetch_eligible_accelerators(client: Client) -> tuple[list[str], list[str]]:
        try:
            url = client.colab_domain.rstrip("/") + "/tun/m/ccu-info"
            resp = client.session.get(
                url,
                params={"authuser": "0"},
                headers={
                    "Accept": "application/json",
                    "X-Colab-Client-Agent": "cli",
                },
                timeout=10,
            )
            if not _is_2xx(resp):
                return [], []
            raw = client._strip_xssi_prefix(resp.text)
            data = json.loads(raw) if raw else {}
            gpus = [str(x).upper() for x in (data.get("eligibleGpus") or []) if x]
            tpus = [str(x).upper() for x in (data.get("eligibleTpus") or []) if x]
            return gpus, tpus
        except Exception:
            return [], []

    def _fetch_status_sync(self) -> dict:
        if self._closed.is_set():
            return dict(self._unauthed_report())
        if not self.has_credentials():
            report = self._unauthed_report()
            with self._status_lock:
                self._status_cache = report
                self._status_at = time.time()
            return dict(report)

        with self._status_lock:
            generation = self._status_generation
        client = None
        try:
            client = self._client()
            with self._status_lock:
                if self._closed.is_set():
                    raise RuntimeError("Colab 服务已关闭")
                self._status_client = client
            usage = client.get_consumption_user_info()
            eligible_gpus, eligible_tpus = self._fetch_eligible_accelerators(client)
            local = self._local_sessions()
            assignments = client.list_assignments()
            if self._closed.is_set():
                raise RuntimeError("Colab 服务已关闭")
            for ep in {s.endpoint for s in local.values()} - {a.endpoint for a in assignments}:
                if self._closed.is_set():
                    raise RuntimeError("Colab 服务已关闭")
                self._forget_endpoint(ep)
            name_by_ep = {s.endpoint: s.name for s in local.values()}
            rows = []
            for a in assignments:
                rows.append(
                    {
                        "name": name_by_ep.get(a.endpoint, "external"),
                        "endpoint": a.endpoint,
                        "gpu": "CPU" if a.accelerator.value == "NONE" else a.accelerator.value,
                        "shape": shape_display_label(a.machine_shape),
                        "variant": a.variant.name,
                    }
                )
            report = {
                "authed": True,
                "ok": True,
                "email": self._email_cache,
                "error": "",
                "checked_at": int(time.time()),
                "balance": round(float(usage.paid_compute_units_balance), 2),
                "rate_per_hour": round(float(usage.consumption_rate_hourly), 2),
                "assignments_count": int(usage.assignments_count),
                "eligible_gpus": eligible_gpus,
                "eligible_tpus": eligible_tpus,
                "sessions": rows,
                "any_running": bool(rows),
                "hf_token_set": bool(self.get_hf_token()),
                "refreshing": False,
                **self._grab_snapshot(),
            }
        except Exception as exc:
            report = {
                "authed": self.has_credentials(),
                "ok": False,
                "email": self._email_cache,
                "error": redact_secrets(str(exc))[:260],
                "checked_at": int(time.time()),
                "balance": None,
                "rate_per_hour": None,
                "assignments_count": 0,
                "eligible_gpus": [],
                "eligible_tpus": [],
                "sessions": [],
                "any_running": False,
                "hf_token_set": bool(self.get_hf_token()),
                "refreshing": False,
                **self._grab_snapshot(),
            }
        finally:
            with self._status_lock:
                if self._status_client is client:
                    self._status_client = None
            _close_client(client)
        with self._status_lock:
            if not self._closed.is_set() and generation == self._status_generation:
                self._status_cache = report
                self._status_at = time.time() - (0.0 if report["ok"] else 10.0)
        return dict(report)

    def _notify_status_changed(self) -> None:
        cb = self.on_status_changed
        if callable(cb) and not self._closed.is_set():
            try:
                cb()
            except Exception:
                pass

    def _trigger_bg_refresh(self) -> None:
        with self._status_lock:
            if self._closed.is_set() or self._refresh_in_flight:
                return
            self._refresh_in_flight = True

            def worker() -> None:
                try:
                    self._fetch_status_sync()
                finally:
                    with self._status_lock:
                        self._refresh_in_flight = False
                        if self._status_thread is threading.current_thread():
                            self._status_thread = None
                self._notify_status_changed()

            thread = threading.Thread(target=worker, daemon=True, name="colab-status-refresh")
            self._status_thread = thread
            try:
                thread.start()
            except Exception:
                self._refresh_in_flight = False
                if self._status_thread is thread:
                    self._status_thread = None
                raise

    def _register_active_client(self, client: Client) -> None:
        with self._active_clients_lock:
            self._active_clients.add(client)

    def _unregister_active_client(self, client: Optional[Client]) -> None:
        if client is None:
            return
        with self._active_clients_lock:
            self._active_clients.discard(client)

    def begin_close(self) -> None:
        """Signal shutdown immediately so retry backoffs and in-flight refreshes abort."""
        self._closed.set()
        with self._auth_cond:
            self._auth_generation += 1
            old_flow = self._pending_flow
            self._pending_flow = None
            refresh_sessions = list(self._active_refresh_sessions)
            self._auth_cond.notify_all()
        self._close_flow(old_flow)
        for sess in refresh_sessions:
            try:
                sess.close()
            except OSError:
                pass
        with self._status_lock:
            self._status_generation += 1
            status_client = self._status_client
        _close_client(status_client)
        with self._active_clients_lock:
            active_clients = list(self._active_clients)
            self._active_clients.clear()
        for active in active_clients:
            _close_client(active)

    def close(self, timeout: float = 5.0) -> bool:
        """Stop background status/credential refreshes and join tracked writers within ``timeout``.

        Returns ``True`` if all background refresh/session-store writers exited before the deadline,
        otherwise ``False``.
        """
        self.begin_close()
        with self._status_lock:
            thread = self._status_thread
        deadline = time.monotonic() + max(0.0, float(timeout))
        drained = True
        if thread is not None and thread is not threading.current_thread():
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                drained = False
            else:
                with self._status_lock:
                    if self._status_thread is thread:
                        self._status_thread = None
                        self._refresh_in_flight = False
        with self._status_lock:
            if self._refresh_in_flight or (
                self._status_thread is not None
                and self._status_thread is not threading.current_thread()
                and self._status_thread.is_alive()
            ):
                drained = False
        with self._auth_cond:
            while self._refresh_creds_in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    drained = False
                    break
                self._auth_cond.wait(timeout=remaining)
            if self._refresh_creds_in_flight:
                drained = False
        remaining = max(0.0, deadline - time.monotonic())
        if self._sessions_lock.acquire(timeout=remaining):
            self._sessions_lock.release()
        else:
            drained = False
        return drained

    def cached_status_report(self) -> dict:
        """Return the latest in-memory Colab status snapshot without triggering network/background refreshes."""
        if not self.has_credentials():
            return dict(self._unauthed_report())
        with self._status_lock:
            cached = self._status_cache
            in_flight = self._refresh_in_flight
        if cached is not None and cached.get("authed"):
            out = dict(cached)
            out["hf_token_set"] = bool(self.get_hf_token())
            out["gpu_health"] = self.gpu_health_snapshot()
            out["refreshing"] = in_flight
            out.update(self._grab_snapshot())
            return out
        return self._unauthed_report() if not self.has_credentials() else {
            "authed": True,
            "ok": False,
            "email": "",
            "balance": None,
            "rate_per_hour": None,
            "checked_at": 0,
            "assignments_count": 0,
            "sessions": [],
            "any_running": False,
            "eligible_gpus": [],
            "eligible_tpus": [],
            "gpu_health": self.gpu_health_snapshot(),
            "hf_token_set": bool(self.get_hf_token()),
            "refreshing": in_flight,
            "error": "",
            **self._grab_snapshot(),
        }

    def status_report(self, force: bool = False, blocking: bool = True) -> dict:
        if not self.has_credentials():
            report = self._unauthed_report()
            with self._status_lock:
                self._status_cache = report
                self._status_at = time.time()
            return dict(report)

        now = time.time()
        with self._status_lock:
            cached = self._status_cache
            if cached is not None and not cached.get("authed"):
                cached = None
            fresh = cached is not None and (now - self._status_at) < STATUS_TTL_SECONDS
            in_flight = self._refresh_in_flight

        if not force and fresh and cached is not None:
            out = dict(cached)
            out["hf_token_set"] = bool(self.get_hf_token())
            out["gpu_health"] = self.gpu_health_snapshot()
            out["refreshing"] = in_flight
            out.update(self._grab_snapshot())
            return out

        if not blocking and not force:
            self._trigger_bg_refresh()
            if cached is not None:
                out = dict(cached)
                out["hf_token_set"] = bool(self.get_hf_token())
                out["gpu_health"] = self.gpu_health_snapshot()
                out["refreshing"] = True
                out.update(self._grab_snapshot())
                return out
            return {
                "authed": True,
                "ok": True,
                "email": self._email_cache,
                "error": "",
                "checked_at": 0,
                "balance": None,
                "rate_per_hour": None,
                "assignments_count": 0,
                "eligible_gpus": [],
                "eligible_tpus": [],
                "gpu_health": self.gpu_health_snapshot(),
                "sessions": [],
                "any_running": False,
                "hf_token_set": bool(self.get_hf_token()),
                "refreshing": True,
                **self._grab_snapshot(),
            }

        rep = self._fetch_status_sync()
        rep["gpu_health"] = self.gpu_health_snapshot()
        rep.update(self._grab_snapshot())
        self._notify_status_changed()
        return rep

    # ── Session Lifecycle ─────────────────────────────────────────────

    def _effective_cancel(self, cancel_check: Optional[Callable[[], bool]] = None) -> Callable[[], bool]:
        if cancel_check is None:
            return self._closed.is_set
        return lambda: self._closed.is_set() or bool(cancel_check())

    def _sleep_with_cancel(self, delay: float, cancel_check: Optional[Callable[[], bool]] = None) -> None:
        deadline = time.monotonic() + max(0.0, float(delay))
        while True:
            if self._closed.is_set() or (cancel_check and cancel_check()):
                raise JobCanceled("任务已取消")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            step = min(0.05, remaining) if cancel_check is not None else remaining
            if self._closed.wait(timeout=step):
                raise JobCanceled("任务已取消")

    def _retry_transient(
        self,
        action: str,
        fn: Callable[[], Any],
        *,
        attempts: int = 4,
        base_delay: float = 1.5,
        cancel_check: Optional[Callable[[], bool]] = None,
        wrap_ruleset: bool = True,
    ) -> Any:
        effective_cancel = self._effective_cancel(cancel_check)
        total = max(1, int(attempts))
        for attempt in range(1, total + 1):
            if effective_cancel():
                raise JobCanceled("任务已取消")
            try:
                return fn()
            except Exception as exc:
                if effective_cancel():
                    raise JobCanceled("任务已取消") from exc
                if not _is_transient_network_error(exc):
                    raise
                if attempt >= total:
                    if wrap_ruleset and _is_socks_ruleset_error(exc):
                        raise RuntimeError(_format_network_error(action, exc)) from exc
                    raise
                delay = min(6.0, base_delay * (2 ** (attempt - 1)))
                self.log(
                    f"{action}遇到临时网络/代理错误（{redact_secrets(str(exc))[:140]}），"
                    f"{delay:.1f} 秒后第 {attempt + 1}/{total} 次重试…"
                )
                self._sleep_with_cancel(delay, effective_cancel)

    def _unavailable_error(self, gpu: str, code: int, detail: str) -> RuntimeError:
        if detail:
            self.log(f"{gpu} 申请返回 HTTP {code}：{detail}")
        reason = "暂无空闲库存" if code == 503 else "暂时无法分配"
        return RuntimeError(f"{gpu} {reason}（HTTP {code}），可换卡、换出口或稍后重试。")

    def _assign_with_retries(
        self,
        client: Client,
        gpu_key: str,
        accelerator: Accelerator,
        shape: Optional[Shape],
        cancel_check: Optional[Callable[[], bool]] = None,
        retries_override: Optional[int] = None,
    ):
        effective_cancel = self._effective_cancel(cancel_check)
        nbh = uuid.uuid4()
        retries = (
            max(0, int(retries_override))
            if retries_override is not None
            else max(0, int(os.getenv("COLAB_CLI_ASSIGN_RETRIES", "3")))
        )
        backoff = max(0.0, float(os.getenv("COLAB_CLI_RETRY_BACKOFF", "10")))

        assignment = self._retry_transient(
            "申请 Colab 运行时",
            lambda: client._get_assignment(nbh, Variant.GPU, accelerator, shape),
            attempts=max(1, retries + 1),
            base_delay=1.5,
            cancel_check=effective_cancel,
            wrap_ruleset=False,
        )
        if not hasattr(assignment, "token"):
            return assignment

        for attempt in range(retries + 1):
            if effective_cancel():
                raise JobCanceled("任务已取消")
            try:
                return client._post_assignment(
                    nbh, assignment.token, Variant.GPU, accelerator, shape
                )
            except (ColabRequestError, requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                if effective_cancel():
                    raise JobCanceled("任务已取消") from exc
                status = (
                    exc.response.status_code
                    if isinstance(exc, ColabRequestError) and exc.response is not None
                    else None
                )
                if status == 412:
                    raise TooManyAssignmentsError(str(exc)) from exc
                is_net_err = isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout))
                retryable = is_net_err or status in (502, 503, 504)
                if not retryable or attempt >= retries:
                    raise
                delay = (
                    min(6.0, 1.5 * (2**attempt))
                    if is_net_err
                    else backoff * (2**attempt)
                )
                detail = ""
                if isinstance(exc, ColabRequestError) and getattr(exc, "response_body", None):
                    raw_body = re.sub(r"<style[^>]*>.*?</style>", " ", str(exc.response_body), flags=re.S | re.I)
                    raw_body = re.sub(r"<script[^>]*>.*?</script>", " ", raw_body, flags=re.S | re.I)
                    raw_body = re.sub(r"<[^>]+>", " ", raw_body)
                    raw_body = re.sub(r"\s+", " ", raw_body).strip()
                    if raw_body:
                        detail = f" · {redact_secrets(raw_body)[:100]}"
                if isinstance(exc, requests.exceptions.Timeout):
                    reason = "超时"
                elif isinstance(exc, requests.exceptions.ConnectionError):
                    reason = f"网络/代理连接异常（{redact_secrets(str(exc))[:100]}）"
                else:
                    reason = f"HTTP {status}（暂无空闲库存或服务繁忙{detail}）"
                self.log(
                    f"申请 {gpu_key} 遇到 {reason}，{int(delay)} 秒后进行第 {attempt + 2}/{retries + 1} 次尝试…"
                )
                self._sleep_with_cancel(delay, effective_cancel)
                assignment = self._retry_transient(
                    "申请 Colab 运行时",
                    lambda: client._get_assignment(nbh, Variant.GPU, accelerator, shape),
                    attempts=max(1, retries + 1),
                    base_delay=1.5,
                    cancel_check=effective_cancel,
                    wrap_ruleset=False,
                )
                if not hasattr(assignment, "token"):
                    return assignment

    @staticmethod
    def _held_session(live: ListedAssignment, local: SessionState | None, name: str) -> SessionState:
        return SessionState(
            name=name, endpoint=live.endpoint, variant=live.variant.name,
            accelerator=live.accelerator.value, machine_shape=live.machine_shape.name,
            token=live.runtime_proxy_info.token, url=live.runtime_proxy_info.url,
            token_expires_at=live.runtime_proxy_info.expires_at(),
            kernel_id=local.kernel_id if local else None, session_id=local.session_id if local else None,
        )

    def held_gpu_sessions(
        self,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, SessionState]:
        """Resolve only live GPU assignments. This path has no provisioning or replacement step."""
        effective_cancel = self._effective_cancel(cancel_check)
        if effective_cancel():
            raise JobCanceled("任务已取消")
        client = self._client()
        self._register_active_client(client)
        try:
            assignments = self._retry_transient(
                "查询已持有 GPU",
                client.list_assignments,
                cancel_check=effective_cancel,
            )
        finally:
            self._unregister_active_client(client)
            _close_client(client)
        local = {s.endpoint: s for s in self._local_sessions().values()}
        return {
            a.endpoint: self._held_session(a, local.get(a.endpoint),
                                           local[a.endpoint].name if a.endpoint in local else f"held-{a.endpoint}")
            for a in assignments if a.endpoint and a.variant.name == "GPU" and a.accelerator.value in GPU_MAP
        }

    def ensure_session(
        self,
        gpu: str = "A100",
        high_mem: bool = True,
        session_name: str = "playground",
        cancel_check: Optional[Callable[[], bool]] = None,
        fallback_gpus: Optional[list[str]] = None,
        poll_rounds: int = 1,
        proxy_hooks: Optional[list[tuple[Any, ...]]] = None,
        on_attempt: Optional[Callable[[str, int, str], None]] = None,
        prefer_held: bool = False,
        allocate_new: bool = False,
        on_allocated: Optional[Callable[[], None]] = None,
        route: RouteSnapshot | None = None,
        proxy_routes: Optional[list[tuple[str, RouteSnapshot]]] = None,
        on_route_selected: Optional[Callable[[RouteSnapshot], Any]] = None,
    ) -> SessionState:
        gpu_key = gpu.upper().strip()
        if gpu_key not in GPU_MAP:
            raise RuntimeError(f"不支持的 GPU 类型：{gpu}")

        candidates = [gpu_key]
        if fallback_gpus:
            for alt in fallback_gpus:
                ak = str(alt or "").upper().strip()
                if ak in GPU_MAP and ak not in candidates:
                    candidates.append(ak)

        effective_cancel = self._effective_cancel(cancel_check)
        if effective_cancel():
            raise JobCanceled("任务已取消")

        accelerator = GPU_MAP[gpu_key]
        active_route: RouteSnapshot | None = route
        client = self._open_client(active_route)
        self._register_active_client(client)
        try:
            with self._status_lock:
                list_gen = self._status_generation
            assignments = self._retry_transient(
                "查询 Colab 运行时列表",
                client.list_assignments,
                cancel_check=effective_cancel,
            )
            by_ep = {a.endpoint: a for a in assignments}
            local = self._local_sessions()
            existing = local.get(session_name)
            existing_live = existing if (existing and existing.endpoint in by_ep) else None
            if existing and not existing_live:
                self._forget_endpoint(existing.endpoint)

            if prefer_held:
                owned_by_endpoint = {s.endpoint: s for s in local.values()}
                for live in assignments:
                    if live.endpoint and live.variant.name == "GPU" and live.accelerator.value in GPU_MAP:
                        cached = owned_by_endpoint.get(live.endpoint)
                        s = self._held_session(live, cached, cached.name if cached else f"held-{live.endpoint}")
                        self._remember_session_in_status_cache(s, expected_generation=list_gen)
                        return s

            if not prefer_held and not allocate_new:
                if existing_live:
                    live = by_ep[existing_live.endpoint]
                    if live.accelerator == accelerator or (len(candidates) > 1 and live.accelerator.value in candidates):
                        existing_live.token = live.runtime_proxy_info.token
                        existing_live.url = live.runtime_proxy_info.url
                        existing_live.token_expires_at = live.runtime_proxy_info.expires_at()
                        self._save_session(existing_live)
                        self._record_gpu_health(live.accelerator.value, "ok", 200, "运行中")
                        self.log(
                            f"复用运行中的 Colab {live.accelerator.value}（{shape_display_label(live.machine_shape)}），"
                            "沿用常驻 Kernel 与已缓存模型"
                        )
                        self._remember_session_in_status_cache(existing_live, expected_generation=list_gen)
                        return existing_live

                # Adopt an existing live assignment with matching GPU without releasing or overwriting other held cards.
                for a in assignments:
                    if a.accelerator == accelerator or (len(candidates) > 1 and a.accelerator.value in candidates):
                        previous = next((s for s in local.values() if s.endpoint == a.endpoint), None)
                        adopt_name = previous.name if previous else (f"held-{a.endpoint}" if existing_live else session_name)
                        s = self._held_session(a, previous, adopt_name)
                        self._save_session(s)
                        self._record_gpu_health(a.accelerator.value, "ok", 200, "运行中")
                        self.log(f"接管已有 Colab {a.accelerator.value} 实例 {a.endpoint}")
                        self._remember_session_in_status_cache(s, expected_generation=list_gen)
                        return s

            held_gpus = [a for a in assignments if a.endpoint and a.variant.name == "GPU" and a.accelerator.value in GPU_MAP]
            if held_gpus:
                self.log(f"保留现有 {len(held_gpus)} 台运行中 GPU，向 Google Colab 追加申请 {'/'.join(candidates)}…")

            rounds = max(1, min(10, int(poll_rounds or 1)))
            if proxy_routes is not None:
                raw_proxies: list[tuple[Any, ...]] = list(proxy_routes) or [("", None)]
            else:
                raw_proxies = list(proxy_hooks) if proxy_hooks else [("", None)]
            total_slots = rounds * len(raw_proxies) * len(candidates)
            # Fail fast (1 attempt per slot) whenever polling across multiple GPUs, proxies, or rounds.
            per_gpu_retries = 0 if total_slots > 1 else None
            last_err: Optional[Exception] = None
            slot_idx = 0
            backoff = max(0.0, float(os.getenv("COLAB_CLI_RETRY_BACKOFF", "10"))) if rounds > 1 else 0

            for r_idx in range(1, rounds + 1):
                for p_idx, entry in enumerate(raw_proxies):
                    if effective_cancel():
                        raise JobCanceled("任务已取消")
                    p_label = str(entry[0] or "")
                    hook_or_route = entry[1] if len(entry) > 1 else None
                    commit_fn: Optional[Callable[[], None]] = entry[2] if len(entry) > 2 else None
                    slot_route: RouteSnapshot | None = active_route

                    try:
                        if isinstance(hook_or_route, RouteSnapshot):
                            slot_route = hook_or_route
                            self._unregister_active_client(client)
                            _close_client(client)
                            client = None
                            client = self._open_client(slot_route)
                            self._register_active_client(client)
                            if len(raw_proxies) > 1:
                                self.log(f"切换至出口线路：{p_label}（第 {r_idx}/{rounds} 轮 · 线路 {p_idx + 1}/{len(raw_proxies)}）")
                        elif callable(hook_or_route):
                            self._unregister_active_client(client)
                            _close_client(client)
                            client = None
                            maybe_route = hook_or_route()
                            slot_route = maybe_route if isinstance(maybe_route, RouteSnapshot) else None
                            client = self._open_client(slot_route)
                            self._register_active_client(client)
                            if len(raw_proxies) > 1:
                                self.log(f"切换至出口线路：{p_label}（第 {r_idx}/{rounds} 轮 · 线路 {p_idx + 1}/{len(raw_proxies)}）")
                    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                        if effective_cancel():
                            raise JobCanceled("任务已取消") from exc
                        last_err = exc
                        slot_idx += len(candidates)
                        if slot_idx < total_slots:
                            self.log(
                                f"出口线路 {p_label or '(默认)'} 网络/代理连接异常"
                                f"（{redact_secrets(str(exc))[:120]}），继续下一轮询项…"
                            )
                            continue
                        raise RuntimeError(
                            _format_network_error(f"连接 Google Colab（{p_label or '默认线路'}）", exc)
                        ) from exc

                    for g_idx, cand_key in enumerate(candidates):
                        if effective_cancel():
                            raise JobCanceled("任务已取消")
                        if on_attempt:
                            on_attempt(cand_key, r_idx, p_label)
                        slot_idx += 1
                        has_more = slot_idx < total_slots
                        cand_acc = GPU_MAP[cand_key]
                        shape: Optional[Shape] = (
                            None if cand_key in SINGLE_SHAPE_GPUS else resolve_assign_shape(cand_acc, high_mem=high_mem)
                        )
                        ctx_parts = []
                        if rounds > 1:
                            ctx_parts.append(f"第 {r_idx}/{rounds} 轮")
                        if p_label:
                            ctx_parts.append(p_label)
                        if len(candidates) > 1:
                            ctx_parts.append(f"候选 {g_idx + 1}/{len(candidates)}")
                        ctx = f"（{' · '.join(ctx_parts)}）" if ctx_parts else ""
                        self.log(
                            f"正在向 Google Colab 申请 {cand_key}"
                            + ("（High-RAM）" if shape == Shape.HIGH_RAM else "")
                            + f" 运行时{ctx}…"
                        )
                        with self._status_lock:
                            assign_gen = self._status_generation
                        try:
                            res = self._assign_with_retries(
                                client, cand_key, cand_acc, shape, cancel_check=effective_cancel, retries_override=per_gpu_retries
                            )
                        except TooManyAssignmentsError as exc:
                            self._record_gpu_health(cand_key, "error", 412, "活跃实例过多")
                            if held_gpus:
                                raise RuntimeError(
                                    "当前已持有实例达到 Colab 并发上限（HTTP 412），现有运行中 GPU 未受影响。请先手动释放不需要的旧卡后再重试。"
                                ) from exc
                            raise RuntimeError(
                                "Colab 拒绝分配（活跃实例过多或当前卡型暂时无库存，HTTP 412）。请先释放不需要的实例或换一档 GPU 重试。"
                            ) from exc
                        except ColabRequestError as exc:
                            code = exc.response.status_code if exc.response is not None else None
                            body_txt = _short_error_body(exc)
                            body_sfx = f" | 响应: {body_txt}" if body_txt else ""
                            if code in (400, 502, 503, 504) and shape == Shape.HIGH_RAM:
                                if code == 400:
                                    self.log(f"{cand_key} 不接受 shape=hm 参数{body_sfx}，改用标准规格重试…")
                                else:
                                    self.log(f"{cand_key}（High-RAM）返回 HTTP {code}{body_sfx}，自动降级尝试标准内存规格…")
                                shape = None
                                try:
                                    res = self._assign_with_retries(
                                        client, cand_key, cand_acc, None, cancel_check=effective_cancel, retries_override=per_gpu_retries
                                    )
                                except (ColabRequestError, requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc2:
                                    if isinstance(exc2, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                                        self._record_gpu_health(cand_key, "unavailable", 504, "网络/代理连接异常")
                                        last_err = exc2
                                        if has_more:
                                            self.log(f"{cand_key} 标准规格网络/代理异常（{redact_secrets(str(exc2))[:120]}），继续下一轮询项…")
                                            continue
                                        raise RuntimeError(_format_network_error(f"向 Google Colab 申请 {cand_key}", exc2)) from exc2
                                    code2 = exc2.response.status_code if exc2.response is not None else 504
                                    body2 = _short_error_body(exc2)
                                    body2_sfx = f" | 响应: {body2}" if body2 else ""
                                    self._record_gpu_health(cand_key, "unavailable" if code2 in (502, 503, 504) else "error", int(code2 or 0), f"HTTP {code2}")
                                    last_err = exc2
                                    if has_more:
                                        self.log(f"{cand_key} 标准规格返回 HTTP {code2}{body2_sfx}，继续下一轮询项…")
                                        continue
                                    if code2 == 503:
                                        raise self._unavailable_error(cand_key, code2, body2) from exc2
                                    raise RuntimeError(f"账号暂不支持或暂无 {cand_key} 配额（HTTP {code2}{body2_sfx}），请切换其他 GPU。") from exc2
                            elif code in (502, 503, 504):
                                self._record_gpu_health(cand_key, "unavailable", int(code), f"HTTP {code} 无库存/超时")
                                last_err = exc
                                if has_more:
                                    self.log(f"{cand_key} 返回 HTTP {code}{body_sfx}，继续下一轮询项…")
                                    continue
                                raise self._unavailable_error(cand_key, code, body_txt) from exc
                            elif code == 400:
                                self._record_gpu_health(cand_key, "error", 400, "HTTP 400 不支持")
                                last_err = exc
                                if has_more:
                                    self.log(f"{cand_key} 返回 HTTP 400{body_sfx}，继续下一轮询项…")
                                    continue
                                raise RuntimeError(
                                    f"Colab 拒绝了 {cand_key} 申请（HTTP 400{body_sfx}），请切换其他 GPU。"
                                ) from exc
                            else:
                                self._record_gpu_health(cand_key, "error", int(code or 0), f"HTTP {code}")
                                raise RuntimeError(f"Colab 申请运行时失败（HTTP {code}{body_sfx}）：{exc}") from exc
                        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                            self._record_gpu_health(
                                cand_key,
                                "unavailable",
                                504,
                                "代理连接受限" if _is_socks_ruleset_error(exc) else "申请超时/连接失败",
                            )
                            last_err = exc
                            if has_more:
                                self.log(
                                    f"{cand_key} 网络/代理连接异常（{redact_secrets(str(exc))[:120]}），继续下一轮询项…"
                                )
                                continue
                            if _is_socks_ruleset_error(exc):
                                raise RuntimeError(_format_network_error(f"向 Google Colab 申请 {cand_key}", exc)) from exc
                            if isinstance(exc, requests.exceptions.Timeout):
                                raise RuntimeError(
                                    f"向 Google Colab 申请 {cand_key} 多次超时，请稍后重试或切换其他 GPU。"
                                ) from exc
                            self.log(f"{cand_key} 连接异常：{redact_secrets(str(exc))[:220]}")
                            raise RuntimeError(f"当前出口未能连接 Google Colab，{cand_key} 申请失败。请检查出口线路后重试。") from exc

                        self._record_gpu_health(cand_key, "ok", 200, "已就绪")
                        target_name = f"held-{res.endpoint}" if existing_live else session_name
                        s = SessionState(
                            name=target_name,
                            token=res.runtime_proxy_info.token,
                            url=res.runtime_proxy_info.url,
                            endpoint=res.endpoint,
                            token_expires_at=res.runtime_proxy_info.expires_at(),
                            variant=Variant.GPU.value,
                            accelerator=cand_acc.value,
                            machine_shape=(
                                Shape.HIGH_RAM.name
                                if (shape == Shape.HIGH_RAM or cand_key in SINGLE_SHAPE_GPUS)
                                else Shape.STANDARD.name
                            ),
                        )
                        self._save_session(s)
                        if slot_route is not None:
                            self._bind_endpoint_route(s.endpoint, slot_route)
                            if callable(on_route_selected):
                                on_route_selected(slot_route)
                        if callable(commit_fn):
                            commit_fn()
                        if on_allocated and s.endpoint not in by_ep:
                            on_allocated()
                        self._remember_session_in_status_cache(s, expected_generation=assign_gen)
                        self.log(f"Colab {cand_key} 已就绪（{p_label + ' · ' if p_label else ''}{s.endpoint}）")
                        return s

                if r_idx < rounds and backoff:
                    delay = min(30.0, backoff * 2 ** (r_idx - 1))
                    self.log(f"第 {r_idx}/{rounds} 轮未抢到空闲卡，{delay:g} 秒后开始下一轮轮询…")
                    self._sleep_with_cancel(delay, effective_cancel)

            proxy_names = " / ".join(str(entry[0]) for entry in raw_proxies if entry and entry[0])
            raise RuntimeError(
                f"已完成 {rounds} 轮轮询（GPU：{' / '.join(candidates)}"
                + (f"，线路：{proxy_names}" if proxy_names else "")
                + f"），目前均无空闲库存（{last_err}）。请稍后重试或勾选更多 GPU。"
            )
        finally:
            self._unregister_active_client(client)
            _close_client(client)

    def refresh_session(self, session: SessionState, *, force: bool = False) -> SessionState:
        if (
            not force
            and session.token_expires_at
            and session.token_expires_at - datetime.now(timezone.utc) > TOKEN_REFRESH_MARGIN
        ):
            return session

        def _fetch_assignments():
            client = self._client()
            try:
                return client.list_assignments()
            finally:
                _close_client(client)

        by_ep = {
            a.endpoint: a
            for a in self._retry_transient("刷新 Colab 会话", _fetch_assignments)
        }
        if session.endpoint not in by_ep:
            self._forget_endpoint(session.endpoint)
            raise RuntimeGoneError("Colab 运行时已断开或被回收，请重新点击生成")
        live = by_ep[session.endpoint]
        session.token = live.runtime_proxy_info.token
        session.url = live.runtime_proxy_info.url
        session.token_expires_at = live.runtime_proxy_info.expires_at()
        self._save_session(session)
        return session

    def _contents_client(self, session: SessionState) -> ContentsClient:
        route = self._route_for(session)
        return ContentsClient(session, route=route, transport=self._transport)

    def upload_file(self, session: SessionState, local: Path, remote: str) -> None:
        session = self.refresh_session(session)
        remote_path = remote.lstrip("/")
        self._retry_transient(
            f"上传文件 {local.name}",
            lambda: self._contents_client(session).upload(str(local), remote_path),
            attempts=4,
            base_delay=1.2,
        )

    def remote_cached_refs(self, session: SessionState) -> set[str] | None:
        """List sha256 ref hashes already cached under /content/ref_cache on the live runtime."""
        if not getattr(session, "url", None) or not getattr(session, "token", None):
            return None
        try:
            session = self.refresh_session(session)
            contents = self._contents_client(session)
            try:
                listing = contents.list_dir("content/ref_cache", timeout=(3, 5))
            except TypeError:
                listing = contents.list_dir("content/ref_cache")
        except FileNotFoundError:
            return set()
        except (requests.RequestException, OSError, ValueError, RuntimeError):
            return None
        content = listing.get("content") if isinstance(listing, dict) else None
        if not isinstance(content, list):
            return set()
        hashes: set[str] = set()
        for item in content:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if name.endswith(".bin"):
                stem = name[:-4].lower()
                if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem):
                    hashes.add(stem)
        return hashes

    def download_file(self, session: SessionState, remote: str, local: Path) -> None:
        session = self.refresh_session(session)
        local.parent.mkdir(parents=True, exist_ok=True)
        remote_path = remote.lstrip("/")
        self._retry_transient(
            f"下载文件 {local.name}",
            lambda: self._contents_client(session).download(remote_path, str(local)),
            attempts=4,
            base_delay=1.2,
        )

    def _kernel_api(
        self, session: SessionState, method: str, suffix: str, timeout: float = 10.0
    ) -> Optional[requests.Response]:
        if not session or not session.url or not session.token:
            return None
        url = session.url.rstrip("/") + suffix
        headers = {
            "X-Colab-Runtime-Proxy-Token": session.token,
            "X-Colab-Client-Agent": "cli",
        }
        route = self._route_for(session)
        for attempt in range(2):
            try:
                with closing(create_session(self._transport, route)) as http:
                    return http.request(
                        method,
                        url,
                        headers=headers,
                        timeout=timeout,
                        allow_redirects=False,
                    )
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt == 0 and not self._closed.is_set():
                    if self._closed.wait(timeout=0.8):
                        return None
                    continue
                return None
            except (requests.RequestException, OSError):
                return None
        return None

    def _list_kernels(self, session: SessionState) -> Optional[list[dict[str, Any]]]:
        if not session:
            return None
        resp = self._kernel_api(session, "GET", "/api/kernels", timeout=10.0)
        if not _is_2xx(resp):
            return None
        try:
            data = resp.json() or []
        except ValueError:
            return None
        if not isinstance(data, list):
            return None
        return [item for item in data if isinstance(item, dict) and item.get("id")]

    def _shutdown_kernel(self, session: SessionState, kernel_id: str) -> bool:
        if not session or not kernel_id:
            return False
        resp = self._kernel_api(session, "DELETE", f"/api/kernels/{kernel_id}", timeout=10.0)
        return bool(_is_2xx(resp) or (resp is not None and resp.status_code == 404))

    def _kernel_state(self, session: SessionState) -> Optional[str]:
        if not session or not session.kernel_id:
            return None
        kernels = self._list_kernels(session)
        if kernels is None:
            return None
        for item in kernels:
            if item.get("id") == session.kernel_id:
                return str(item.get("execution_state") or "")
        return None

    def _probe_kernel_state(self, session: SessionState) -> str:
        if not session or not session.kernel_id:
            return "absent"
        kernels = self._list_kernels(session)
        if kernels is None:
            raise KernelConnectionLostError("无法查询远端 Colab Kernel 状态")
        for item in kernels:
            if item.get("id") == session.kernel_id:
                return str(item.get("execution_state") or "")
        return "absent"

    def _reconcile_kernels(self, session: SessionState) -> Optional[str]:
        """Adopt an existing live kernel and shut down any duplicate/orphan kernels."""
        kernels = self._list_kernels(session)
        if kernels is None:
            return None

        by_id: dict[str, dict[str, Any]] = {str(k["id"]): k for k in kernels}
        if session.kernel_id:
            cur = by_id.get(session.kernel_id)
            cur_state = str(cur.get("execution_state") or "") if cur else ""
            if cur is None or cur_state == "dead":
                if cur is not None:
                    self._shutdown_kernel(session, session.kernel_id)
                    by_id.pop(session.kernel_id, None)
                session.kernel_id = None
                session.session_id = None
                self._save_session(session)

        if not session.kernel_id and by_id:
            alive = [k for k in by_id.values() if str(k.get("execution_state") or "") != "dead"]
            if alive:
                chosen = next((k for k in alive if str(k.get("execution_state") or "") == "idle"), alive[0])
                session.kernel_id = str(chosen["id"])
                session.session_id = None
                self._save_session(session)
                self.log(f"复用 Colab 已有 Kernel {session.kernel_id[:8]}，避免重复启动占用显存")

        for other_id in list(by_id.keys()):
            if other_id != session.kernel_id:
                if self._shutdown_kernel(session, other_id):
                    self.log(f"已关闭 Colab 多余的残留 Kernel {other_id[:8]} 以释放显存")

        if session.kernel_id and session.kernel_id in by_id:
            return str(by_id[session.kernel_id].get("execution_state") or "")
        return None

    def _interrupt_kernel(self, session: SessionState) -> bool:
        if not session or not session.kernel_id:
            return False
        resp = self._kernel_api(session, "POST", f"/api/kernels/{session.kernel_id}/interrupt", timeout=10.0)
        return _is_2xx(resp)

    def _restart_kernel(self, session: SessionState, wait_s: float = 15.0) -> bool:
        if not session or not session.kernel_id:
            return False
        resp = self._kernel_api(session, "POST", f"/api/kernels/{session.kernel_id}/restart", timeout=15.0)
        if not _is_2xx(resp):
            return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            st = self._kernel_state(session)
            if st == "idle":
                return True
            time.sleep(0.8)
        return True

    def _ensure_kernel_idle(self, session: SessionState) -> None:
        """Reconcile runtime kernels and interrupt/restart if a previous job left ours busy."""
        state = self._reconcile_kernels(session)
        if not session.kernel_id or state != "busy":
            return
        self.log("检测到上次任务仍在 Colab Kernel 后台运行，正在发送中断信号…")
        self._interrupt_kernel(session)
        deadline = time.time() + 6.0
        while time.time() < deadline:
            time.sleep(0.8)
            if self._kernel_state(session) != "busy":
                self.log("Colab Kernel 已恢复空闲，继续执行新任务")
                return
        self.log("Kernel 未响应中断，自动重启 Python Kernel（保留当前 GPU 实例与已下载模型）…")
        self._restart_kernel(session, wait_s=15.0)

    def execute_code(
        self,
        session: SessionState,
        code: str,
        cancel_check: Optional[Callable[[], bool]] = None,
        idle_timeout: float = 0.0,
        progress_cb: Optional[Callable[[dict], None]] = None,
        job_id: Optional[str] = None,
    ) -> list[dict]:
        effective_cancel = self._effective_cancel(cancel_check)
        max_runs = 3 if job_id else 1
        outputs: list[dict] = []
        errors: list[str] = []

        for run_idx in range(1, max_runs + 1):
            session = self.refresh_session(session)
            self._ensure_kernel_idle(session)

            def on_kernel(kid: str) -> None:
                session.kernel_id = kid
                self._save_session(session)

            def on_sess(sid: str) -> None:
                session.session_id = sid
                self._save_session(session)

            runtime: Optional[ColabRuntime] = None
            session_route = self._route_for(session)
            for attempt in range(1, 5):
                if effective_cancel():
                    raise JobCanceled("任务已取消")
                candidate = ColabRuntime(
                    session.url,
                    session.token,
                    session_name=session.name,
                    kernel_id=session.kernel_id,
                    session_id=session.session_id,
                    on_kernel_started=on_kernel,
                    on_session_started=on_sess,
                    route=session_route,
                    transport=self._transport,
                    on_log=self.log,
                )
                with self._runtime_lock:
                    self._runtimes[session.endpoint] = (session, candidate)
                try:
                    candidate.execute_code(
                        "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')",
                        timeout=60.0,
                    )
                    runtime = candidate
                    break
                except Exception as exc:
                    with self._runtime_lock:
                        self._runtimes.pop(session.endpoint, None)
                    try:
                        candidate.stop(shutdown_kernel=False)
                    except (RuntimeError, OSError):
                        pass
                    if effective_cancel():
                        raise JobCanceled("任务已取消") from exc
                    if not _is_transient_network_error(exc):
                        raise
                    if attempt >= 4:
                        if _is_socks_ruleset_error(exc):
                            raise RuntimeError(_format_network_error("连接 Colab Kernel", exc)) from exc
                        raise
                    delay = min(6.0, 1.5 * (2 ** (attempt - 1)))
                    self.log(
                        f"连接 Colab Kernel 遇到临时网络/代理错误（{redact_secrets(str(exc))[:140]}），"
                        f"{delay:.1f} 秒后第 {attempt + 1}/4 次重试…"
                    )
                    self._sleep_with_cancel(delay, effective_cancel)

            assert runtime is not None

            stream_buf = {"line": ""}
            errors = []
            last_completed_tqdm = {"key": ""}

            def handle_line(raw_line: str) -> None:
                clean = strip_ansi(raw_line).strip()
                if not clean:
                    return
                if clean.startswith("H3METRIC ") and len(clean) <= 32768:
                    try:
                        event = json.loads(clean[9:])
                        if (event.get("v") == 2 and isinstance(event.get("seq"), int)
                                and isinstance(event.get("attempt"), str) and isinstance(event.get("event"), str)):
                            if progress_cb:
                                progress_cb({"h3_event": event})
                            if event["event"] in ("plan", "oom", "finish"):
                                self.log(f"H3 {event['event']} · {event.get('signature') or event.get('status') or event.get('stage')}")
                            return
                    except (ValueError, TypeError, AttributeError):
                        pass
                if clean.startswith("IMGPROGRESS ") and len(clean) <= 4096:
                    try:
                        pinfo = json.loads(clean[12:])
                        if isinstance(pinfo, dict) and "pct" in pinfo:
                            if progress_cb:
                                try:
                                    payload = {
                                        "label": str(pinfo.get("label") or "")[:80],
                                        "pct": pinfo.get("pct"),
                                        "detail": str(pinfo.get("detail") or "")[:80],
                                        "rate": str(pinfo.get("rate") or "")[:60],
                                    }
                                    stage = str(pinfo.get("stage") or "").strip()[:40]
                                    if stage:
                                        payload["stage"] = stage
                                    progress_cb(payload)
                                except (TypeError, ValueError, RuntimeError):
                                    pass
                            return
                    except (ValueError, TypeError, AttributeError):
                        pass
                if "hf_" in clean.lower() and "token" in clean.lower():
                    return
                info = parse_tqdm_line(clean)
                if info is not None:
                    if progress_cb:
                        try:
                            progress_cb(info)
                        except (TypeError, ValueError, RuntimeError):
                            pass
                    if info["pct"] >= 100:
                        key = f"{info['label']}|{info['detail']}"
                        if key != last_completed_tqdm["key"]:
                            last_completed_tqdm["key"] = key
                            self.log(redact_secrets(clean)[-300:])
                    return
                self.log(redact_secrets(clean)[-400:])

            def emit_text(chunk: str) -> None:
                if not chunk:
                    return
                text = chunk.replace("\r\n", "\n").replace("\r", "\n")
                lines = (stream_buf["line"] + text).split("\n")
                stream_buf["line"] = lines.pop()
                for ln in lines:
                    handle_line(ln)
                # tqdm often writes a full progress bar without trailing \r/\n until next tick.
                tail = stream_buf["line"]
                if tail and "%|" in tail:
                    info = parse_tqdm_line(tail)
                    if info is not None:
                        handle_line(tail)
                        stream_buf["line"] = ""

            def hook(out: dict) -> None:
                if effective_cancel():
                    self._interrupt_kernel(session)
                    runtime.stop(shutdown_kernel=False)
                    raise JobCanceled("任务已取消")
                otype = out.get("output_type")
                if otype == "stream":
                    emit_text(str(out.get("text") or ""))
                elif otype == "error":
                    ename = out.get("ename", "Error")
                    evalue = redact_secrets(str(out.get("evalue", "")))
                    tb = out.get("traceback") or []
                    summary = f"{ename}: {evalue}"
                    errors.append(summary)
                    self.log("ERR " + summary[:350])
                    for tb_line in tb[-4:]:
                        for sub in strip_ansi(str(tb_line)).splitlines():
                            if sub.strip():
                                self.log("  " + redact_secrets(sub.strip())[-350:])

            try:
                try:
                    if effective_cancel():
                        raise JobCanceled("任务已取消")
                    outputs = runtime.execute_code(
                        code,
                        output_hook=hook,
                        timeout=None if idle_timeout <= 0 else idle_timeout,
                    )
                    if stream_buf["line"].strip():
                        handle_line(stream_buf["line"])
                finally:
                    with self._runtime_lock:
                        self._runtimes.pop(session.endpoint, None)
                    runtime.stop(shutdown_kernel=False)
                break
            except Exception as exc:
                if effective_cancel():
                    raise JobCanceled("任务已取消") from exc
                if not job_id or not is_ws_connection_lost(exc):
                    raise
                self.log(f"Colab 执行通道中断（{redact_secrets(str(exc))[:140]}），正在核对远端任务状态…")
                def _refresh_in_place(force: bool) -> SessionState:
                    nonlocal session
                    session = self.refresh_session(session, force=force) if force else self.refresh_session(session)
                    return session

                outcome = reconcile_lost_execution(
                    job_id=job_id,
                    refresh_session=_refresh_in_place,
                    kernel_state=lambda: self._probe_kernel_state(session),
                    read_status=lambda: self._contents_client(session).read_json(REMOTE_JOB_STATUS_PATH, timeout=(5, 10)),
                    interrupt_kernel=lambda: self._interrupt_kernel(session),
                    sleep=lambda delay: self._sleep_with_cancel(delay, effective_cancel),
                    cancel_check=effective_cancel,
                    log=self.log,
                )
                if outcome == "done":
                    return []
                if run_idx >= max_runs:
                    raise KernelConnectionLostError(
                        f"Colab WebSocket 多次中断（已重试 {max_runs - 1} 次），任务未完成：{redact_secrets(str(exc))[:140]}"
                    ) from exc
                delay = min(6.0, 2.0 * run_idx)
                self.log(f"远端 Kernel 空闲且任务尚未启动，{delay:.0f} 秒后第 {run_idx + 1}/{max_runs} 次自动重连执行…")
                self._sleep_with_cancel(delay, effective_cancel)

        for out in outputs:
            if out.get("output_type") == "error":
                ename = out.get("ename", "Error")
                evalue = redact_secrets(str(out.get("evalue", "")))
                raise RuntimeError(f"Colab 执行报错：{ename}: {evalue}")
        if errors:
            raise RuntimeError(f"Colab 执行报错：{errors[-1]}")
        return outputs

    def interrupt_active(self, endpoint: str | None = None) -> None:
        with self._runtime_lock:
            targets = [pair for ep, pair in self._runtimes.items() if endpoint is None or ep == endpoint]
        for sess, rt in targets:
            try:
                self._interrupt_kernel(sess)
            except (requests.RequestException, OSError, RuntimeError):
                pass
            try:
                rt.stop(shutdown_kernel=False)
            except (OSError, RuntimeError):
                pass

    @staticmethod
    def _unassign_endpoint(client: Client, endpoint: str) -> bool:
        try:
            client.unassign(endpoint)
            return True
        except ColabRequestError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return False
            raise

    def _released_endpoint(self, endpoint: str) -> None:
        self._forget_endpoint(endpoint)
        with self._status_lock:
            self._status_generation += 1
            self._status_at = 0.0
            if self._status_cache:
                rows = [s for s in self._status_cache["sessions"] if s["endpoint"] != endpoint]
                self._status_cache = dict(self._status_cache, sessions=rows, assignments_count=len(rows),
                                          any_running=bool(rows))

    def discard_acquired_session(self, session: SessionState) -> None:
        """An assignment response can arrive after release-all's list snapshot."""
        client = self._client()
        try:
            self._unassign_endpoint(client, session.endpoint)
            self._released_endpoint(session.endpoint)
        finally:
            _close_client(client)

    def release_endpoint(self, endpoint: str) -> tuple[bool, list[str]]:
        """Unassign exactly the given live endpoint. A repeat after release is a success."""
        client = self._client()
        try:
            assignments = self._retry_transient("查询 Colab 运行时列表", client.list_assignments)
            released = any(a.endpoint == endpoint for a in assignments) and self._unassign_endpoint(client, endpoint)
            self._released_endpoint(endpoint)
            remaining = ["CPU" if a.accelerator.value == "NONE" else a.accelerator.value
                         for a in assignments if a.endpoint != endpoint]
            return released, remaining
        finally:
            _close_client(client)

    def release_all(self, session_name: Optional[str] = None) -> list[str]:
        """Unassign active Colab runtime(s) so compute units stop burning immediately."""
        self.invalidate_status()
        if not self.has_credentials():
            raise RuntimeError("请先在设置中授权 Google Colab，再释放实例")
        client = self._client()
        try:
            local = self._local_sessions()
            assignments = self._retry_transient("查询 Colab 运行时列表", client.list_assignments)
            released: list[str] = []

            if session_name:
                target = local.get(session_name)
                if target:
                    if self._unassign_endpoint(client, target.endpoint):
                        released.append(f"{target.accelerator} ({target.endpoint})")
                    self._released_endpoint(target.endpoint)
                    self.invalidate_status()
                    return released

                local_endpoints = {s.endpoint for s in local.values()}
                matched: list[ListedAssignment] = []
                if session_name == "external":
                    matched = [a for a in assignments if a.endpoint not in local_endpoints]
                elif session_name.startswith("held-"):
                    ep = session_name.removeprefix("held-")
                    matched = [a for a in assignments if a.endpoint == ep]
                else:
                    matched = [a for a in assignments if a.endpoint == session_name]

                failed_named = []
                for a in matched:
                    try:
                        if self._unassign_endpoint(client, a.endpoint):
                            released.append(f"{a.accelerator.value} ({a.endpoint})")
                        self._released_endpoint(a.endpoint)
                    except Exception as exc:
                        failed_named.append(a.endpoint)
                        self.log(f"释放 {a.endpoint} 失败：{exc}")
                self.invalidate_status()
                if failed_named:
                    raise RuntimeError("未能释放 Colab 实例：" + "、".join(failed_named))
                return released

            failed = []
            for a in assignments:
                try:
                    if self._unassign_endpoint(client, a.endpoint):
                        released.append(f"{a.accelerator.value} ({a.endpoint})")
                    self._released_endpoint(a.endpoint)
                except Exception as exc:
                    failed.append(a.endpoint)
                    self.log(f"释放 {a.endpoint} 失败：{exc}")
            for ep in {s.endpoint for s in local.values()} - {a.endpoint for a in assignments}:
                self._released_endpoint(ep)
            self.invalidate_status()
            if failed:
                raise RuntimeError("未能释放 Colab 实例：" + "、".join(failed))
            return released
        finally:
            _close_client(client)
