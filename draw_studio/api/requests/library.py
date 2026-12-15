"""Pydantic v2 request models for media library, trash, and reference routes."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from . import RoundIdStr, StrictFloat, StrictInt, StrictRequest

RoundIds = Annotated[list[str], Field(min_length=1, max_length=2000)]


class BulkDeleteInput(StrictRequest):
    ids: RoundIds
    permanent: bool = False


class BulkStarInput(StrictRequest):
    ids: RoundIds
    starred: bool = True


class CleanupInput(StrictRequest):
    older_than_days: StrictFloat | None = Field(default=None, ge=0)
    keep_latest: StrictInt | None = Field(default=None, ge=0)
    max_mb: StrictFloat | None = Field(default=None, ge=0)
    kind: Literal["", "image", "video"] = ""
    include_starred: bool = False
    dry_run: bool = False
    permanent: bool = False
    expected_ids: list[RoundIdStr] | None = None

    @model_validator(mode="after")
    def validate_criteria(self) -> CleanupInput:
        if self.older_than_days is None and self.keep_latest is None and self.max_mb is None:
            raise ValueError("至少指定一个有效的非负清理条件")
        if self.max_mb is not None and (self.older_than_days is not None or self.keep_latest is not None):
            raise ValueError("空间上限不能和时间或保留数量条件同时使用")
        if not self.dry_run and self.expected_ids is None:
            raise ValueError("请先预览，并提交预览返回的 expected_ids")
        return self


class DeleteRoundInput(StrictRequest):
    permanent: bool = False


class StarRoundInput(StrictRequest):
    starred: bool = True


class UseRoundInput(StrictRequest):
    slot: Literal["first", "last", "video"] | None = None
    append: bool = False
    prepend: bool = False

    @model_validator(mode="after")
    def validate_ordering(self) -> UseRoundInput:
        if self.append and self.prepend:
            raise ValueError("append 和 prepend 不能同时为 true")
        return self


class RestoreInput(StrictRequest):
    ids: RoundIds


class PurgeAllInput(StrictRequest):
    all: Literal[True]
    ids: None = None


class PurgeIdsInput(StrictRequest):
    ids: RoundIds
    all: Literal[False] | None = None


PurgeInput = PurgeAllInput | PurgeIdsInput
