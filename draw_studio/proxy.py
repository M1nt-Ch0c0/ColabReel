"""Saved outbound proxy routes and per-request route snapshots (zero os.environ mutations)."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .network.routes import RouteSnapshot
from .network.transport import (
    DEFAULT_BYPASS,
    RouteTransport,
    build_session,
    is_local_or_private_host,
    is_socks_ruleset_error,
    parse_bypass_list,
    proxies_for_url,
    should_bypass_url,
    system_route_snapshot,
    validate_proxy_url,
)

PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
BYPASS_ENV = ("NO_PROXY", "no_proxy")
_PROFILE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_DEGRADED_PROXY_URL = "http://127.0.0.1:0"


def _in_docker() -> bool:
    return Path("/.dockerenv").exists()


def _is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower().strip("[]")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ProxyNotFound(ValueError):
    pass


@dataclass(frozen=True)
class Route:
    id: str
    label: str
    url: str = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.id, str) or not _PROFILE_ID_RE.fullmatch(self.id):
            raise ValueError("代理线路 ID 格式无效")
        if not isinstance(self.url, str):
            raise ValueError("请输入有效的 HTTP、HTTPS、SOCKS5 或 SOCKS5H 代理地址")
        try:
            validate_proxy_url(self.url)
            u = urlsplit(self.url)
            port = u.port
            valid = (
                u.scheme in {"http", "https", "socks5", "socks5h"}
                and bool(u.hostname)
                and (port is None or 1 <= port <= 65535)
                and u.path in ("", "/")
                and not u.query
                and not u.fragment
                and not any(ch.isspace() or ord(ch) < 32 for ch in self.url)
            )
        except (ValueError, requests.exceptions.InvalidProxyURL):
            valid = False
        if not valid:
            raise ValueError("请输入有效的 HTTP、HTTPS、SOCKS5 或 SOCKS5H 代理地址")
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or len(self.label) > 80
            or not self.label.isprintable()
        ):
            raise ValueError("代理名称须为 1 到 80 个字符")

    def public(self) -> dict:
        u = urlsplit(self.url)
        host = f"[{u.hostname}]" if ":" in (u.hostname or "") else u.hostname
        auth = "***@" if u.username is not None or u.password is not None else ""
        port = f":{u.port}" if u.port is not None else ""
        return {
            "id": self.id,
            "label": self.label,
            "configured": True,
            "hint": "",
            "masked": f"{u.scheme}://{auth}{host}{port}",
        }


class AllocationRoutes(list[tuple[str, RouteSnapshot]]):
    """Immutable list of (label, RouteSnapshot) candidates, usable directly or via ``with``."""

    def __init__(self, items: list[tuple[str, RouteSnapshot]], revision: int) -> None:
        super().__init__(items)
        self.revision = revision

    def __enter__(self) -> AllocationRoutes:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _validate_store_payload(raw_text: str) -> tuple[dict[str, Route], str]:
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("代理配置顶层必须是 JSON 对象")
    profiles = data.get("profiles")
    active = data.get("active")
    if not isinstance(profiles, list) or not isinstance(active, str):
        raise ValueError("代理配置缺少有效的 profiles 或 active 字段")
    routes: dict[str, Route] = {}
    for row in profiles:
        if not isinstance(row, dict) or set(row.keys()) != {"id", "label", "url"}:
            raise ValueError("代理配置条目格式无效")
        route = Route(row["id"], row["label"], row["url"])
        if route.id in routes:
            raise ValueError(f"代理配置存在重复的线路 ID: {route.id}")
        routes[route.id] = route
    if active and active not in routes:
        raise ValueError("代理配置中的当前线路不存在")
    return routes, active


class ProxyProfiles:
    """Thread-safe proxy profile store implementing ProxyTransport without mutating os.environ."""

    def __init__(
        self,
        root: Path,
        secret: dict,
        queue_path: Path,
        *,
        on_change: Callable[[], None],
        log: Callable[[str], None],
    ):
        directory = root / "private"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "proxies.json"
        self.backup_path = directory / ".proxies.json.bak"
        self._lock = threading.RLock()
        self._selection_revision = 0
        self._on_change = on_change
        self._log = log
        # Read-only snapshot of ambient environment variables at boot. Never written back to os.environ.
        self._environment = {name: os.environ.get(name) for name in (*PROXY_ENV, *BYPASS_ENV)}
        self._last_test: dict | None = None
        self._degraded = False
        self._boot_error = ""
        self._routes: dict[str, Route] = {}
        self._active: str = ""
        self.transport = RouteTransport(self.snapshot)

        if self.path.exists():
            self._load_existing()
        else:
            self._routes, self._active = self._import_routes(root, secret, queue_path)
            self._write(self._routes, self._active)

    @property
    def degraded(self) -> bool:
        with self._lock:
            return self._degraded

    @property
    def boot_error(self) -> str:
        with self._lock:
            return self._boot_error

    def _load_existing(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
            routes, active = _validate_store_payload(raw)
        except (OSError, ValueError, TypeError) as exc:
            self._log(f"代理配置 {self.path.name} 读取或校验失败（{type(exc).__name__}）：{exc}")
            if self.backup_path.is_file():
                try:
                    bak_raw = self.backup_path.read_text(encoding="utf-8")
                    routes, active = _validate_store_payload(bak_raw)
                except (OSError, ValueError, TypeError) as bak_exc:
                    self._degraded = True
                    self._boot_error = f"代理配置与备份均损坏，已禁用直连回退：{exc}"
                    self._log(f"代理备份 {self.backup_path.name} 亦无效（{type(bak_exc).__name__}），保持降级阻断状态")
                    return
                self._routes, self._active = routes, active
                self._log(f"已从最近有效备份 {self.backup_path.name} 恢复代理配置（未覆盖原损坏文件）")
                return
            self._degraded = True
            self._boot_error = f"代理配置文件损坏且无有效备份，已禁用直连回退：{exc}"
            self._log("代理配置文件损坏且无有效备份，已进入降级保护状态（不会静默改为直连或清空原文件）")
            return

        self._routes, self._active = routes, active
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        if not self.backup_path.exists():
            self._write_backup_best_effort(self._routes, self._active)

    def _import_routes(self, root: Path, secret: dict, queue_path: Path) -> tuple[dict[str, Route], str]:
        routes: dict[str, Route] = {}
        for key, raw in secret.items():
            if not raw or (key != "proxy_url" and not key.startswith("proxy_url_")):
                continue
            pid = "default" if key == "proxy_url" else key.removeprefix("proxy_url_")
            if not re.fullmatch(r"[a-z0-9_-]{1,64}", pid) or pid in routes:
                raise ValueError("旧代理配置中有重复或无效的线路 ID")
            routes[pid] = Route(pid, "默认代理" if pid == "default" else pid, raw.strip())
        previous = root / "proxy_custom.txt"
        if previous.is_file() and (value := previous.read_text(encoding="utf-8").strip()):
            routes["custom"] = Route("custom", "自定义代理", value)
        selected = ""
        if routes and queue_path.is_file():
            try:
                state = json.loads(queue_path.read_text(encoding="utf-8"))
                if isinstance(state, dict):
                    selected = state.get("proxy_profile") or ""
            except (OSError, ValueError):
                self._log("旧代理选择读取失败，使用第一条已导入线路")
        return routes, selected if selected in routes else next(iter(routes), "")

    def _write_file_atomic(self, dest: Path, payload: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".proxies-")
        try:
            os.fchmod(fd, 0o600)
            fobj = os.fdopen(fd, "w", encoding="utf-8")
            fd = -1
            with fobj as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dest)
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            Path(tmp).unlink(missing_ok=True)

    def _write_backup_best_effort(self, routes: dict[str, Route], active: str) -> None:
        try:
            self._write_file_atomic(
                self.backup_path,
                {"profiles": [asdict(r) for r in routes.values()], "active": active},
            )
        except OSError as exc:
            self._log(f"更新代理配置备份失败：{exc}")

    def _write(self, routes: dict[str, Route], active: str) -> None:
        payload = {"profiles": [asdict(r) for r in routes.values()], "active": active}
        self._write_file_atomic(self.path, payload)
        self._write_backup_best_effort(routes, active)

    def close(self) -> None:
        return None

    # ── ProxyTransport protocol ──────────────────────────────────────

    def _bypass_tuple_locked(self) -> tuple[str, ...]:
        raw = self._environment.get("NO_PROXY") or self._environment.get("no_proxy") or ""
        return parse_bypass_list((*parse_bypass_list(raw), *DEFAULT_BYPASS))

    def _snapshot_for_locked(self, pid: str, revision: int) -> RouteSnapshot:
        if pid and pid in self._routes:
            url = self._routes[pid].url
            return RouteSnapshot(
                profile_id=pid,
                revision=revision,
                http=url,
                https=url,
                bypass=self._bypass_tuple_locked(),
            )
        if self._degraded:
            return RouteSnapshot(
                profile_id="__degraded__",
                revision=revision,
                http=_DEGRADED_PROXY_URL,
                https=_DEGRADED_PROXY_URL,
                bypass=(),
                blocked=True,
            )
        return system_route_snapshot(self._environment, revision=revision)

    def snapshot(self) -> RouteSnapshot:
        with self._lock:
            return self._snapshot_for_locked(self._active, self._selection_revision)

    def should_bypass(self, url: str, route: RouteSnapshot | None = None) -> bool:
        return should_bypass_url(url, self.snapshot() if route is None else route)

    def proxies_for(self, url: str, route: RouteSnapshot | None = None) -> dict[str, str]:
        return proxies_for_url(url, self.snapshot() if route is None else route)

    def session(
        self,
        route: RouteSnapshot | None = None,
        *,
        verify: bool | str = True,
    ) -> requests.Session:
        return build_session(self.snapshot() if route is None else route, verify=verify)

    # ── CRUD & selection ─────────────────────────────────────────────

    def _state_locked(self) -> dict:
        return {
            "active": self._active,
            "profiles": [r.public() for r in self._routes.values()],
            "last_test": dict(self._last_test) if self._last_test else None,
        }

    def state(self) -> dict:
        with self._lock:
            return self._state_locked()

    def _commit_locked(
        self,
        routes: dict[str, Route],
        active: str,
        *,
        notify: bool = True,
    ) -> tuple[dict, bool, str]:
        if active and active not in routes:
            raise ProxyNotFound("所选代理线路不存在")
        before = self._routes.get(self._active)
        after = routes.get(active)
        if self._active == active and self._routes == routes and not self._degraded:
            if notify:
                self._selection_revision += 1
            return self._state_locked(), False, ""
        self._write(routes, active)
        if self._last_test:
            pid = self._last_test["profile"]
            if self._routes.get(pid) != routes.get(pid):
                self._last_test = None
        self._routes, self._active = routes, active
        self._degraded = False
        self._boot_error = ""
        if notify:
            self._selection_revision += 1
        changed_url = (before.url if before else None) != (after.url if after else None)
        if notify and changed_url:
            return self._state_locked(), True, f"出站线路已切换为{after.label if after else '系统网络'}"
        return self._state_locked(), False, ""

    def _notify_after_commit(self, changed: bool, message: str) -> None:
        if changed:
            self._on_change()
            if message:
                self._log(message)

    def save(self, label: str, url: str, profile_id: str | None = None) -> dict:
        with self._lock:
            if profile_id is None:
                pid = "px_" + uuid.uuid4().hex
            else:
                pid = profile_id
                if pid not in self._routes:
                    raise ProxyNotFound("要编辑的代理线路不存在")
            value = url.strip()
            if not value and pid in self._routes:
                value = self._routes[pid].url
            route = Route(pid, label.strip(), value)
            result, changed, message = self._commit_locked(
                {**self._routes, pid: route},
                self._active if self._routes else pid,
            )
        self._notify_after_commit(changed, message)
        return result

    def delete(self, profile_id: str) -> dict:
        with self._lock:
            if profile_id not in self._routes:
                raise ProxyNotFound("要删除的代理线路不存在")
            routes = dict(self._routes)
            del routes[profile_id]
            active = next(iter(routes), "") if self._active == profile_id else self._active
            result, changed, message = self._commit_locked(routes, active)
        self._notify_after_commit(changed, message)
        return result

    def configure(self, active: str | None, custom_url: str | None = None) -> dict:
        """Select a route; accept the original single-custom-URL request from existing clients."""
        with self._lock:
            routes = dict(self._routes)
            if custom_url is not None:
                if custom_url.strip():
                    routes["custom"] = Route("custom", "自定义代理", custom_url.strip())
                else:
                    routes.pop("custom", None)
            target = active if active is not None else self._active
            if active is None and target and target not in routes:
                target = next(iter(routes), "")
            result, changed, message = self._commit_locked(routes, target)
        self._notify_after_commit(changed, message)
        return result

    # ── Multi-proxy allocation candidates & CAS winner commit ────────

    def polling_routes(self, *, all_routes: bool) -> list[tuple[str, str]]:
        with self._lock:
            if not all_routes:
                return [(self._active, self._routes[self._active].label)] if self._active else []
            rows = sorted(self._routes.values(), key=lambda r: r.id != self._active)
            return [(r.id, r.label) for r in rows]

    def allocation_routes(self, *, all_routes: bool) -> AllocationRoutes:
        """Return immutable (label, RouteSnapshot) candidates tagged with the current selection revision."""
        with self._lock:
            revision = self._selection_revision
            pairs = self.polling_routes(all_routes=all_routes)
            if not pairs:
                return AllocationRoutes([("", self._snapshot_for_locked("", revision))], revision)
            if not all_routes:
                pid, label = pairs[0]
                return AllocationRoutes([(label, self._snapshot_for_locked(pid, revision))], revision)
            items = [(label, self._snapshot_for_locked(pid, revision)) for pid, label in pairs]
            return AllocationRoutes(items, revision)

    def commit_allocation_route(self, route: RouteSnapshot | None) -> bool:
        """Compare-and-swap winning allocation route into active selection if revision is unchanged."""
        if route is None or route.blocked or not route.profile_id or route.profile_id == "__degraded__":
            return False
        with self._lock:
            if route.revision != self._selection_revision:
                return False
            if route.profile_id not in self._routes:
                return False
            if self._active == route.profile_id:
                return True
            self._commit_locked(self._routes, route.profile_id, notify=False)
            return True

    def test(self, profile_id: str | None = None) -> dict:
        with self._lock:
            pid = profile_id or self._active
            route = self._routes.get(pid)
            if not route:
                raise ProxyNotFound("请先选择已保存的代理线路")
        start = time.monotonic()
        loc, colo, error = "", "", ""
        try:
            test_route = RouteSnapshot(profile_id=pid, http=route.url, https=route.url)
            with build_session(test_route, single_hop=True) as session:
                with session.get(
                    "https://www.cloudflare.com/cdn-cgi/trace",
                    timeout=12,
                    allow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        error = f"代理测试返回 HTTP {response.status_code}"
                    else:
                        trace = dict(line.split("=", 1) for line in response.text.splitlines() if "=" in line)
                        loc, colo = trace.get("loc", ""), trace.get("colo", "")
                        if not (re.fullmatch(r"[A-Z]{2}", loc) and re.fullmatch(r"[A-Z0-9]{3,6}", colo)):
                            loc, colo, error = "", "", "代理测试响应格式无效"
        except requests.RequestException as exc:
            if is_socks_ruleset_error(exc):
                error = "代理拒绝连接（0x02: ruleset，可能是并发连接数达到上限或规则限制）"
            elif _in_docker() and _is_loopback_url(route.url):
                error = "代理连接失败：Docker 容器内不能用 127.0.0.1/localhost 访问宿主机代理，请改用宿主机网关地址（如 host.docker.internal 或网桥 IP）"
            elif (
                urlsplit(route.url).scheme.lower() == "socks5"
                and not isinstance(exc, requests.exceptions.SSLError)
            ):
                error = "代理连接失败或超时：socks5:// 会在本机解析 DNS（在 Clash Fake-IP 或 DNS 污染环境下易超时），建议改用 socks5h:// 由代理端解析，并核对地址、端口与凭据"
            else:
                error = "代理连接失败或超时，请检查地址与凭据"
        result = {
            "profile": pid,
            "ok": not error,
            "loc": loc,
            "colo": colo,
            "ms": round((time.monotonic() - start) * 1000),
            "at": int(time.time()),
            "error": error,
        }
        with self._lock:
            if self._routes.get(pid) == route:
                self._last_test = result
        return result


__all__ = [
    "AllocationRoutes",
    "BYPASS_ENV",
    "PROXY_ENV",
    "ProxyNotFound",
    "ProxyProfiles",
    "Route",
    "is_local_or_private_host",
]
