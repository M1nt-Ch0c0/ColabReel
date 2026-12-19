"""A storyboard shot survives reordering. Positions are a legacy lookup only."""
from __future__ import annotations

from dataclasses import dataclass
import re
import secrets

SHOT_ID = re.compile(r"sh_[a-f0-9]{12}")
SHOT_LISTS = {"llm_script": "scenes", "h3_prompt": "items"}
SHOT_FIELDS = {
    "llm_script": ("keyframe_prompt", "video_prompt", "audio_notes", "search_query", "prompt"),
    "h3_prompt": ("video_prompt", "prompt"),
}


def shot_seq(row, position):
    value = row.get("scene_index", row.get("index"))
    return value if type(value) is int and value > 0 else position


def stamp_shots(state, step_type, *, previous=None, replace=False):
    """Give the JSON checkpoint server-owned identities and field versions."""
    key = SHOT_LISTS[step_type]
    output = state.get("output") or {}
    rows = output.get(key)
    generation = state.get("shot_generation", 0)
    if type(generation) is not int or generation < 0:
        generation = 0
    if replace:
        generation += 1
    elif isinstance(rows, list) and generation == 0 and rows:
        generation = 1
    if generation:
        state["shot_generation"] = generation
    if not isinstance(rows, list) or not rows:
        return
    edits = replace or previous is not None
    old = {row["shot_id"]: row for row in previous or () if isinstance(row, dict) and "shot_id" in row}
    # Only an entirely id-less, same-sized legacy edit can rely on position.
    positional = previous is not None and len(previous) == len(rows) and not any(
        isinstance(row, dict) and row.get("shot_id") for row in rows
    )
    used = set()
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        sid = row.get("shot_id")
        prior = None
        if not replace and previous is not None:
            if isinstance(sid, str) and sid in old:
                prior = old[sid]
            elif positional and isinstance(previous[pos], dict):
                prior = previous[pos]
            sid = prior.get("shot_id") if prior else None
        if replace or not isinstance(sid, str) or not SHOT_ID.fullmatch(sid) or sid in used:
            sid = "sh_" + secrets.token_hex(6)
            prior = None
        used.add(sid)
        versions = prior.get("field_versions", {}) if prior else row.get("field_versions", {}) if not edits else {}
        versions = versions if isinstance(versions, dict) else {}
        row.update(shot_id=sid, generation=generation, field_versions={
            field: (versions[field] if type(versions.get(field)) is int and versions[field] > 0 else 1)
                   + int(prior is not None and row.get(field, "") != prior.get(field, ""))
            for field in SHOT_FIELDS[step_type]
        })


def source_shot(row: dict) -> str | None:
    # A generated prompt also has its own editable shot_id. Its source
    # determines which keyframe or clip follows the storyboard during a move.
    value = row.get("source_shot_id") or row.get("shot_id")
    return value if isinstance(value, str) and SHOT_ID.fullmatch(value) else None


def matching_shots(items: list[dict], source: str | None, *, share_single: bool = False) -> list[dict] | None:
    """None means unlinked material. Only a complete single asset can be shared."""
    if share_single and len(items) == 1:
        return items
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
