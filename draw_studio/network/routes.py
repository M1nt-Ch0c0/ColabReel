"""Immutable network route snapshots and transport contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import requests


class ProxyBlockedError(requests.exceptions.ProxyError, RuntimeError):
    """Raised when outbound networking is blocked by a degraded/fail-closed route."""


@dataclass(frozen=True, slots=True)
class RouteSnapshot:
    """Immutable proxy route configuration safe to pass across threads."""

    profile_id: str = ""
    revision: int = 0
    http: str = field(default="", repr=False)
    https: str = field(default="", repr=False)
    bypass: tuple[str, ...] = ()
    blocked: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.blocked or self.http or self.https)


DIRECT_ROUTE = RouteSnapshot()


@runtime_checkable
class ProxyTransport(Protocol):
    """Per-request outbound transport contract (never mutates os.environ)."""

    def snapshot(self) -> RouteSnapshot:
        ...

    def should_bypass(self, url: str, route: RouteSnapshot | None = None) -> bool:
        ...

    def proxies_for(self, url: str, route: RouteSnapshot | None = None) -> dict[str, str]:
        ...

    def session(
        self,
        route: RouteSnapshot | None = None,
        *,
        verify: bool | str = True,
    ) -> requests.Session:
        ...
