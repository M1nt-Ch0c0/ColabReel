"""On-demand reads from Colab's Jupyter server, independent of the inference kernel."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from contextlib import closing
from typing import Literal

import requests
from colab_cli.client import (
    TUN_ENDPOINT, XSSI_PREFIX, Client, ListedAssignment, ListedAssignments, RuntimeProxyInfo, shape_display_label,
)
from google.auth.exceptions import GoogleAuthError
from pydantic import BaseModel

from ..network.routes import ProxyTransport, RouteSnapshot
from .jupyter_transport import create_session

TTL_SECONDS = 5
BUSY_GRACE_SECONDS = 25.0
TIMEOUT = (3, 5)
KernelState = Literal["not_started", "idle", "busy", "starting", "unknown"]


class HeldInstance(BaseModel):
    endpoint: str
    gpu: str
    shape: str


class DeviceUsage(BaseModel):
    name: str | None
    utilization_percent: float | None
    used_bytes: int | None
    total_bytes: int | None


class ResourceReading(BaseModel):
    status: Literal["online", "metrics_unavailable", "access_denied", "unreachable"]
    kernel: KernelState
    sampled_at: int | None
    gpus: list[DeviceUsage]
    ram_used_bytes: int | None
    ram_total_bytes: int | None


class ResourceReport(BaseModel):
    state: Literal["held", "empty", "released", "not_connected", "inventory_unavailable"]
    instances: list[HeldInstance]
    endpoint: str | None = None
    reading: ResourceReading | None = None
    job_stage: str | None = None


def _read_json(
    proxy: RuntimeProxyInfo,
    path: str,
    *,
    session: requests.Session | None = None,
    transport: ProxyTransport | None = None,
    route: RouteSnapshot | None = None,
):
    # Only the account's assignment response supplies the URL and token. Custom
    # authentication headers must never follow a redirect to another origin.
    status = None
    headers = {"X-Colab-Runtime-Proxy-Token": proxy.token, "X-Colab-Client-Agent": "cli"}
    url = proxy.url.rstrip("/") + path
    owns_session = session is None
    http = create_session(transport, route) if owns_session else session
    try:
        with http.get(
            url,
            headers=headers,
            timeout=TIMEOUT,
            allow_redirects=False,
        ) as response:
            status = response.status_code
            if status == 200:
                return status, json.loads(response.text.removeprefix(XSSI_PREFIX))
    except (requests.RequestException, ValueError):
        pass
    finally:
        if owns_session:
            http.close()
    return status, None


def _byte_count(value) -> int | None:
    # Some Google JSON representations encode int64 as a decimal string.
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 19:
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if type(value) is int and value >= 0 else None


def _device(row: dict) -> DeviceUsage:
    utilization = row.get("gpuUtilization")
    used = _byte_count(row.get("memoryUsedBytes"))
    total = _byte_count(row.get("memoryTotalBytes")) or None
    name = row.get("name")
    return DeviceUsage(
        name=name if isinstance(name, str) and name else None,
        utilization_percent=round(utilization * 100, 2) if type(utilization) in (float, int) and 0 <= utilization <= 1 else None,
        used_bytes=used if total is None or used is None or used <= total else None, total_bytes=total,
    )


def _kernel_state(kernels) -> KernelState:
    if not isinstance(kernels, list):
        return "unknown"
    if not kernels:
        return "not_started"
    states = [k.get("execution_state") if isinstance(k, dict) else None for k in kernels]
    if "busy" in states:
        return "busy"
    if all(state == "idle" for state in states):
        return "idle"
    if any(state in ("starting", "restarting", "autorestarting") for state in states):
        return "starting"
    return "unknown"


class _Sampler:
    """Coalesce readers of one runtime without holding locks across network I/O."""

    def __init__(
        self,
        *,
        transport: ProxyTransport | None = None,
        route: RouteSnapshot | None = None,
    ):
        self.lock = threading.Lock()
        self._cond = threading.Condition(self.lock)
        self._in_flight = False
        self.expires = 0.0
        self.last: ResourceReading | None = None
        self.last_online: ResourceReading | None = None
        self.last_online_at: float = 0.0
        self._transport = transport
        self._route = route

    def read(
        self,
        proxy: RuntimeProxyInfo,
        *,
        transport: ProxyTransport | None = None,
        route: RouteSnapshot | None = None,
        busy_hint: bool = False,
    ) -> ResourceReading:
        eff_transport = transport if transport is not None else self._transport
        eff_route = route if route is not None else self._route
        with self._cond:
            while True:
                now_mono = time.monotonic()
                if self.last is not None and now_mono < self.expires:
                    return self.last
                if not self._in_flight:
                    self._in_flight = True
                    prev_last = self.last
                    break
                self._cond.wait()
        try:
            with closing(create_session(eff_transport, eff_route)) as session:
                code, resources = _read_json(proxy, "/api/colab/resources", session=session)
                resources = resources if isinstance(resources, dict) else {}
                memory = resources.get("memory")
                devices = resources.get("gpus")
                received = isinstance(memory, dict) or isinstance(devices, list)
                memory = memory if isinstance(memory, dict) else {}
                total = _byte_count(memory.get("totalBytes")) or None
                free = _byte_count(memory.get("freeBytes"))
                gpus = [_device(g) for g in devices if isinstance(g, dict)] if isinstance(devices, list) else []
                measured = total is not None or any(
                    g.utilization_percent is not None or g.used_bytes is not None or g.total_bytes is not None for g in gpus
                )
                sampled_at = int(time.time()) if measured else (prev_last.sampled_at if prev_last else None)
                _, kernels = _read_json(proxy, "/api/kernels", session=session)
            kernel = _kernel_state(kernels)
            if measured:
                status = "online"
            elif code in (401, 403):
                status = "access_denied"
            elif received or isinstance(kernels, list):
                status = "metrics_unavailable"
            else:
                status = "unreachable"
            reading = ResourceReading(
                status=status, kernel=kernel, sampled_at=sampled_at, gpus=gpus, ram_total_bytes=total,
                ram_used_bytes=total - free if total is not None and free is not None and free <= total else None,
            )
            after_mono = time.monotonic()
            with self._cond:
                was_busy = self.last_online is not None and self.last_online.kernel == "busy"
                busy = kernel == "busy" or busy_hint or (status == "unreachable" and was_busy)
                if measured:
                    self.last_online = reading
                    self.last_online_at = after_mono
                elif (
                    busy
                    and status in ("metrics_unavailable", "unreachable")
                    and self.last_online is not None
                    and (after_mono - self.last_online_at) <= BUSY_GRACE_SECONDS
                ):
                    effective_kernel = kernel if kernel != "unknown" else "busy"
                    reading = self.last_online.model_copy(update={"kernel": effective_kernel})
                else:
                    self.last_online = None
                    self.last_online_at = 0.0
                self.last = reading
                self.expires = after_mono + TTL_SECONDS
                return self.last
        finally:
            with self._cond:
                self._in_flight = False
                self._cond.notify_all()


class ResourceMonitor:
    """One account's held endpoints. No polling threads and no session-store writes."""

    def __init__(self, *, transport: ProxyTransport | None = None):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._refreshing = False
        self._expires = 0.0
        self._available = False
        self._targets: dict[str, tuple[ListedAssignment, _Sampler]] = {}
        self._transport = transport

    @staticmethod
    def _fetch_assignments(client_factory: Callable[[], Client]) -> ListedAssignments:
        client = client_factory()
        with closing(client.session):
            # Use the CLI's assignments wire model with a bounded GET. The
            # response contains private runtime proxy credentials.
            response = client.session.get(
                f"{client.colab_domain.rstrip('/')}{TUN_ENDPOINT}/assignments",
                params={"authuser": "0"}, headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
                timeout=TIMEOUT, allow_redirects=False,
            )
            if response.status_code != 200:
                raise RuntimeError("Colab assignment list unavailable")
            return ListedAssignments.model_validate_json(response.text.removeprefix(XSSI_PREFIX))

    def _ensure_fresh(self, client_factory: Callable[[], Client]) -> None:
        with self._cond:
            while True:
                if time.monotonic() < self._expires:
                    return
                if not self._refreshing:
                    self._refreshing = True
                    break
                self._cond.wait()
        listed: ListedAssignments | None = None
        try:
            listed = self._fetch_assignments(client_factory)
        except (OSError, ValueError, RuntimeError, GoogleAuthError):
            listed = None
        finally:
            with self._cond:
                if listed is not None:
                    targets = {}
                    for assignment in listed.assignments:
                        previous = self._targets.get(assignment.endpoint)
                        same_runtime = previous and previous[0].runtime_proxy_info.url == assignment.runtime_proxy_info.url
                        sampler = previous[1] if same_runtime else _Sampler(transport=self._transport)
                        targets[assignment.endpoint] = (assignment, sampler)
                    self._targets = targets
                    self._available = True
                else:
                    # A failed account lookup cannot establish that a card was released;
                    # preserve per-endpoint samplers so transient control-plane blips keep history.
                    self._available = False
                self._expires = time.monotonic() + TTL_SECONDS
                self._refreshing = False
                self._cond.notify_all()

    def _selection(self, selected: str | None) -> ResourceReport:
        if not self._available:
            return ResourceReport(state="inventory_unavailable", instances=[], endpoint=selected)
        instances = [
            HeldInstance(endpoint=a.endpoint, gpu="CPU" if a.accelerator.value == "NONE" else a.accelerator.value,
                         shape=shape_display_label(a.machine_shape))
            for a, _ in self._targets.values()
        ]
        if selected is None:
            return ResourceReport(state="empty", instances=[])
        return ResourceReport(state="held" if selected in self._targets else "released", instances=instances, endpoint=selected)

    def read(
        self,
        endpoint: str | None,
        client_factory: Callable[[], Client],
        *,
        route: RouteSnapshot | None = None,
        is_busy: Callable[[str], bool] | None = None,
    ) -> ResourceReport:
        self._ensure_fresh(client_factory)
        with self._lock:
            if not self._available:
                return self._selection(endpoint)
            selected = endpoint or next(iter(self._targets), None)
            if selected is None or selected not in self._targets:
                return self._selection(selected)
            assignment, sampler = self._targets[selected]
        busy_hint = bool(is_busy(selected)) if is_busy is not None else False
        reading = sampler.read(
            assignment.runtime_proxy_info, transport=self._transport, route=route, busy_hint=busy_hint
        )
        with self._lock:
            # A concurrent lookup may have observed a release, proxy replacement or
            # account lookup failure during a slow resource GET.
            report = self._selection(selected)
            target = self._targets.get(selected)
            if self._available and target and target[1] is sampler:
                report.reading = reading
            return report
