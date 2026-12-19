"""A storyboard shot survives reordering. Positions are a legacy lookup only."""
from __future__ import annotations

from dataclasses import dataclass

from .harness_store import SHOT_ID


def source_shot(row: dict) -> str | None:
    # A generated prompt also has its own editable shot_id. Its source
    # determines which keyframe or clip follows the storyboard during a move.
    value = row.get("source_shot_id") or row.get("shot_id")
    return value if isinstance(value, str) and SHOT_ID.fullmatch(value) else None


def matching_shots(items: list[dict], source: str | None) -> list[dict] | None:
    """None means legacy unlinked material. An empty list is a real miss."""
    if not source or not any(item.get("source_shot_id") for item in items):
        return None
    return [item for item in items if item.get("source_shot_id") == source]


@dataclass(frozen=True, slots=True)
class Scene:
    position: int
    index: int
    source: str | None

    @property
    def legacy_key(self) -> str:
        return f"{self.position}:{self.index}"

    @property
    def key(self) -> str:
        return self.source or self.legacy_key

    def fields(self) -> dict:
        return {"scene_index": self.index, **({"source_shot_id": self.source} if self.source else {})}
