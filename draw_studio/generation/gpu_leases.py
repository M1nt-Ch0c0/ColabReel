"""GPU use and automatic release authority, guarded by Studio._work."""
from __future__ import annotations

from dataclasses import dataclass
from secrets import token_hex
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from colab_cli.state import SessionState


@dataclass(frozen=True, slots=True)
class Acquisition:
    session: SessionState
    created: bool
    epoch: int


@dataclass(frozen=True, slots=True)
class Allocation:
    endpoint: str
    gpu: str
    allocation_id: str


class GpuLeases:
    """An account listing is inventory, not a receipt for a new assignment.

    Active users are derived from the existing running jobs. This ledger only
    tracks allocations that the current login and process may release on idle.
    History and credentials never restore release authority by themselves.
    """

    def __init__(self):
        self.epoch = 0
        self._owned: dict[str, Allocation] = {}

    def reset(self) -> None:
        self.epoch += 1
        self._owned.clear()

    def record(self, acquired: Acquisition) -> None:
        if acquired.created and acquired.epoch == self.epoch:
            session = acquired.session
            self._owned[session.endpoint] = Allocation(session.endpoint, session.accelerator, token_hex(12))

    def get(self, endpoint: str) -> Allocation | None:
        return self._owned.get(endpoint)

    def forget(self, endpoint: str) -> None:
        self._owned.pop(endpoint, None)

    def managed(self) -> tuple[Allocation, ...]:
        return tuple(self._owned.values())

    def binding(self, session: SessionState) -> dict:
        allocation = self.get(session.endpoint)
        if allocation and allocation.gpu != session.accelerator:
            self.forget(session.endpoint)
            allocation = None
        return {
            "runtime_endpoint": session.endpoint, "runtime_gpu": session.accelerator,
            "runtime_ownership": "managed" if allocation else "borrowed",
            **({"allocation_id": allocation.allocation_id} if allocation else {}),
        }
