"""Shared shot and prompt operations for the workflow API and the model tools."""
from __future__ import annotations

import copy
import json
import os
import secrets
import time
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ..errors import LlmError
from ..gallery import Store
from ..generation.catalog import LIMITS, VIDEO_WORKFLOWS
from ..generation.video_reference import VIDEO_TASKS
from .harness_errors import HarnessError, host_disconnected_error
from .harness_store import PROPOSAL_TTL, UNDO_TTL, dump
from .scene_identity import SHOT_FIELDS, SHOT_LISTS, shot_seq
from .scene_identity import matching_shots, source_shot
from .prompt_rules import PromptConversation, build_rewrite_prompt, normalize_h3_prompt

ShotId = Annotated[str, Field(pattern=r"^sh_[a-f0-9]{12}$")]
RoundId = Annotated[str, Field(pattern=r"^[0-9]{3,7}$")]
Atomicity = Literal["all", "per_shot"]
ProposalField = Literal["keyframe_prompt", "video_prompt", "prompt"]
TextField = Literal["keyframe_prompt", "video_prompt", "prompt", "audio_notes", "search_query"]


class ReviewChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    if_review_version: str = Field(pattern=r"^[a-f0-9]{32}$")


class SceneChoice(BaseModel):
    """Shared HTTP and assistant command. A null round explicitly clears the choice."""

    model_config = ConfigDict(extra="forbid")
    shot_id: ShotId
    round_id: RoundId | None
    if_output_version: str = Field(pattern=r"^[a-f0-9]{32}$")
    if_revision: str | None = None


class ShotVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shot_id: ShotId
    field: TextField
    generation: Annotated[StrictInt, Field(ge=1)]
    expected_version: Annotated[StrictInt, Field(ge=1)]


class ShotEdit(ShotVersion):
    value: str = Field(max_length=LIMITS["prompt_max"])


class Shot(BaseModel):
    run_id: str
    step_id: str
    shot_id: ShotId
    generation: int
    seq: int
    title: str
    fields: dict[str, str]
    field_versions: dict[str, int]
    keyframe_round_id: str | None
    keyframe_asset_file: str | None = None
    clip_round_id: str | None


class Shots(BaseModel):
    shots: list[Shot]


class ShotConflict(BaseModel):
    shot_id: ShotId
    field: TextField
    expected_version: int
    current_version: int | None
    expected_generation: int
    current_generation: int | None
    n: int | None = None


class ShotChange(BaseModel):
    shot_id: ShotId
    n: int
    field: TextField
    generation: int
    version: int
    value: str


class RunShotUpdate(BaseModel):
    run_id: str
    step_id: str
    changes: list[ShotChange]


class ProposalText(BaseModel):
    shot_id: ShotId | None
    n: int
    text: str


class ReferenceUsed(BaseModel):
    id: str
    thumb: str
    label: str


class RewriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shot_ids: list[ShotId] = Field(default_factory=list, max_length=8)
    field: ProposalField | None = None
    instruction: str = Field(min_length=1, max_length=3000)
    reference_round_ids: list[RoundId] = Field(default_factory=list, max_length=LIMITS["refs_max"])


class ProposalTarget(BaseModel):
    shot_ids: list[ShotId]
    field: ProposalField
    instruction: str
    reference_round_ids: list[RoundId]
    conflicts: list[ShotConflict] = Field(default_factory=list)
    workspace: Literal["image", "video"] | None = None


class Proposal(BaseModel):
    proposal_id: str
    scope_key: str
    kind: Literal["shots", "composer"]
    run_id: str | None
    step_id: str | None
    target: ProposalTarget
    readset: list[ShotVersion]
    writeset: list[ShotEdit]
    before: list[ProposalText]
    after: list[ProposalText]
    references_used: list[ReferenceUsed]
    model: str
    status: Literal["writing", "pending", "applied", "rejected", "undone", "expired"]
    undo_id: str | None
    created_at: int
    expires_at: int


class ProposalAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    atomicity: Atomicity = "all"


class ComposerPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace: Literal["image", "video"]
    prompt: str = Field(max_length=LIMITS["prompt_max"])


class ComposerWriteResult(ComposerPrompt):
    proposal: Proposal


class ShotWriteResult(BaseModel):
    applied: list[ShotChange]
    conflicts: list[ShotConflict]
    undo_id: str | None
    step_output: dict
    run_updated: RunShotUpdate
    proposal: Proposal | None = None


class ToolStats(BaseModel):
    total: int
    success_rate: float
    p50_ms: int
    p95_ms: int
    retries: int


class Telemetry(ToolStats):
    by_tool: dict[str, ToolStats]
    by_tool_op: dict[str, ToolStats] = Field(default_factory=dict)
    by_error: dict[str, int]
    cache_hit_tokens: int
    cache_miss_tokens: int
    proposal_outcomes: dict[str, int]
    proposal_adoption_rate: float


def _steps(run):
    return {step["id"]: step for step in run["workflow"]["steps"]}


def _output(run, step_id):
    return run["step_states"].get(step_id, {}).get("output") or {}


def _rows(run, step_id):
    step = _steps(run).get(step_id)
    key = SHOT_LISTS.get(step["type"]) if step else None
    rows = _output(run, step_id).get(key) if key else None
    return {row["shot_id"]: (shot_seq(row, index), row) for index, row in enumerate(rows or [], 1)
            if isinstance(row, dict) and "shot_id" in row} if isinstance(rows, list) else {}


def _matching_asset_keyframe(run, step, seq):
    kf_source = step["config"].get("keyframe_from")
    if not kf_source:
        return None, None
    candidate = next((c for c in reversed(run["workflow"]["steps"])
                      if c["type"] == "asset_input" and c["id"] == kf_source), None)
    if not candidate:
        return None, None
    out = _output(run, candidate["id"])
    options = candidate["config"]
    rids = [str(r) for r in (out.get("round_ids") or options.get("round_ids") or []) if str(r)]
    files = [str(f) for f in (out.get("asset_files") or options.get("asset_files") or []) if str(f)]
    entries = [("round", r) for r in rids] + [("asset", f) for f in files]
    if not entries:
        return None, None
    if 1 <= seq <= len(entries):
        kind, value = entries[seq - 1]
    elif len(entries) == 1:
        kind, value = entries[0]
    else:
        return None, None
    if kind == "round":
        return (value if Store.valid_id(value) else None), None
    return None, value


def _matching_round(run, step, kind, seq, shot_id=None):
    config = step["config"]
    source = config.get("scenes_from") if step["type"] == "h3_prompt" else step["id"]
    if kind == "image_gen" and step["type"] == "h3_prompt":
        if not str(config.get("keyframe_from") or "").strip():
            return None
    fallback_rid = None
    for candidate in reversed(run["workflow"]["steps"]):
        options = candidate["config"]
        if kind == "image_gen":
            if candidate["type"] == "asset_input" and candidate["id"] == config.get("keyframe_from"):
                rid, _ = _matching_asset_keyframe(run, step, seq)
                if rid:
                    return rid
                continue
            if candidate["type"] != "image_gen":
                continue
            matches = candidate["id"] == config.get("keyframe_from") if config.get("keyframe_from") else (
                bool(source) and options.get("scenes_from") == source)
        else:
            if candidate["type"] != kind:
                continue
            prompts = options.get("prompts_from")
            matches = prompts == step["id"] if step["type"] == "h3_prompt" else (
                options.get("scenes_from") == step["id"] or
                _steps(run).get(prompts, {}).get("config", {}).get("scenes_from") == step["id"])
        if matches:
            cand_out = _output(run, candidate["id"])
            valid = [
                item for item in (cand_out.get("items") or [])
                if isinstance(item, dict) and Store.valid_id(item.get("round_id"))
            ]
            # Keep looking for an exact sibling match before using a single shared image.
            if fallback_rid is None and kind == "image_gen" and len(valid) == 1 and not cand_out.get("partial"):
                fallback_rid = valid[0]["round_id"]
            linked = matching_shots(valid, shot_id)
            if linked is not None:
                if linked:
                    return linked[0]["round_id"]
                continue
            for item in valid:
                if item.get("scene_index") == seq:
                    return item["round_id"]
    return fallback_rid


def _shot(run, step, seq, row):
    keyframe = row.get("keyframe_round_id")
    keyframe_asset = str(row.get("keyframe_asset_file") or "").strip() or None
    clip = row.get("clip_round_id")
    versions = row["field_versions"]
    if Store.valid_id(keyframe):
        resolved_kf_rid, resolved_kf_asset = keyframe, None
    elif keyframe_asset:
        resolved_kf_rid, resolved_kf_asset = None, keyframe_asset
    else:
        resolved_kf_rid, resolved_kf_asset = _matching_asset_keyframe(run, step, seq)
        if not resolved_kf_rid and not resolved_kf_asset:
            resolved_kf_rid = _matching_round(run, step, "image_gen", seq, source_shot(row))
    return {"run_id": run["id"], "step_id": step["id"], "shot_id": row["shot_id"], "generation": row["generation"],
            "seq": seq, "title": str(row.get("title") or ""),
            "fields": {field: str(row.get(field) or "") for field in versions}, "field_versions": dict(versions),
            "keyframe_round_id": resolved_kf_rid,
            "keyframe_asset_file": resolved_kf_asset,
            "clip_round_id": clip if Store.valid_id(clip) else _matching_round(run, step, "video_gen", seq, source_shot(row))}


def read_shots(runtime, run_id, step_id=None):
    with runtime.workflows.shot_run(run_id) as run:
        steps = _steps(run)
        if step_id is not None and step_id not in steps:
            raise HarnessError("not_found")
        selected = (steps[step_id],) if step_id is not None else steps.values()
        return [_shot(run, step, seq, row) for step in selected for seq, row in _rows(run, step["id"]).values()]


def _reference(runtime, rid, *, required=False):
    found = runtime.store.media_path(rid)
    if found and found[0] == "image":
        path = found[1]
        try:
            if path.stat().st_size <= LIMITS["upload_max_mb"] * 1048576:
                asset = runtime.store.get(rid) or {}
                return ({"id": rid, "thumb": f"api/rounds/{rid}" + ("/thumb" if asset.get("has_thumb") else ""),
                         "label": str(asset.get("prompt") or "")[:80]}, path.read_bytes())
        except FileNotFoundError:
            pass
    if required:
        raise HarnessError("media_invalid")
    return None


def _asset_reference(runtime, run_id: str, filename: str):
    path = runtime.workflows.asset_path(run_id, filename)
    if not path:
        return None
    try:
        if not 0 < path.stat().st_size <= LIMITS["upload_max_mb"] * 1048576:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    return (
        {
            "id": f"asset:{path.name}",
            "thumb": f"api/workflows/runs/{run_id}/assets/{quote(path.name, safe='')}?thumb=1",
            "label": path.name[:80],
        },
        data,
    )


def _open_slot_handle(path):
    if not path:
        return None
    try:
        return path.open("rb")
    except OSError:
        return None


def _slot_reference_from_handle(runtime, fh, *, ref_id, source="", updated_at=0, slot=None):
    try:
        st = os.fstat(fh.fileno())
        if not 0 < st.st_size <= LIMITS["upload_max_mb"] * 1048576:
            return None
        data = fh.read()
    except OSError:
        return None
    finally:
        fh.close()
    if isinstance(source, str) and source.startswith("round:"):
        rid = source.removeprefix("round:")
        if Store.valid_id(rid) and (asset := runtime.store.get(rid)):
            return ({"id": rid, "thumb": f"api/rounds/{rid}" + ("/thumb" if asset.get("has_thumb") else ""),
                     "label": str(asset.get("prompt") or "")[:80]}, data)
    stamp = int(updated_at or 0)
    thumb = f"api/reference?slot={slot}&t={stamp}" if slot else f"api/reference?id={ref_id}&t={stamp}"
    return ({"id": slot or ref_id, "thumb": thumb, "label": ""}, data)


def _slot_reference(runtime, path, *, ref_id, source="", updated_at=0, slot=None):
    fh = _open_slot_handle(path)
    if fh is None:
        return None
    return _slot_reference_from_handle(
        runtime, fh, ref_id=ref_id, source=source, updated_at=updated_at, slot=slot
    )


def _composer_images(runtime, options, mode, explicit):
    attached, used_refs = [], {}
    limit = LIMITS["refs_max"]

    def read_active_items(max_items):
        opened = []
        with runtime.studio._lock:
            report = runtime.studio.refs_report()
            for entry in (report.get("items") or ())[:max_items]:
                fh = _open_slot_handle(runtime.studio.ref_item_file(entry["id"]))
                if fh is not None:
                    opened.append((fh, entry["id"], entry.get("source", ""), entry.get("updated_at", 0)))
        rows = []
        try:
            while opened:
                fh, ref_id, source, updated_at = opened.pop(0)
                resolved = _slot_reference_from_handle(
                    runtime, fh, ref_id=ref_id, source=source, updated_at=updated_at
                )
                if resolved:
                    rows.append(resolved)
        finally:
            for fh, *_ in opened:
                fh.close()
        return rows

    def read_last_slot():
        with runtime.studio._lock:
            info = runtime.studio.refs_report().get("last") or {}
            if not info.get("set"):
                return None
            fh = _open_slot_handle(runtime.studio.ref_file("last"))
            if fh is None:
                return None
            source = info.get("source", "")
            updated_at = info.get("updated_at", 0)
        return _slot_reference_from_handle(
            runtime, fh, ref_id="last", source=source, updated_at=updated_at, slot="last"
        )

    def read_option_refs():
        raw_ids = options.get("reference_round_ids")
        if not isinstance(raw_ids, list):
            return []
        out = []
        for rid in dict.fromkeys(raw_ids):
            if isinstance(rid, str) and Store.valid_id(rid) and (resolved := _reference(runtime, rid)):
                out.append((rid, resolved))
        return out[:limit]

    if mode == "image":
        if explicit:
            for rid, (item, data) in list(explicit.items())[:limit]:
                used_refs[rid] = item
                attached.append((f"图{len(attached) + 1}", data))
            return attached, used_refs, {"editing": True, "chain": False, "has_image": True, "has_last_image": False}
        if mask_id := options.get("mask_id"):
            try:
                mask = runtime.operations.get_mask(mask_id)
            except HarnessError:
                mask = None
            if mask and (ref := _reference(runtime, mask["source_id"])):
                item, data = ref
                used_refs[mask["source_id"]] = item
                attached.append(("局部改图原图", data))
                return attached, used_refs, {"editing": True, "chain": False, "has_image": True, "has_last_image": False}
        if opt_refs := read_option_refs():
            for rid, (item, data) in opt_refs:
                used_refs[rid] = item
                attached.append((f"图{len(attached) + 1}", data))
            return attached, used_refs, {"editing": True, "chain": False, "has_image": True, "has_last_image": False}
        if options.get("chain"):
            latest = runtime.store.latest("image")
            if latest and (ref := _reference(runtime, latest["id"])):
                item, data = ref
                used_refs[latest["id"]] = item
                attached.append(("图1（最新生成作品）", data))
                return attached, used_refs, {"editing": True, "chain": True, "has_image": True, "has_last_image": False}
            return attached, used_refs, {"editing": False, "chain": True, "has_image": False, "has_last_image": False}
        if options.get("has_image"):
            for item, data in read_active_items(limit):
                used_refs[item["id"]] = item
                attached.append((f"图{len(attached) + 1}", data))
        return attached, used_refs, {"editing": bool(attached), "chain": False, "has_image": bool(attached), "has_last_image": False}

    effective_video_refs = list(explicit.items()) or read_option_refs()
    workflow = options.get("workflow") if options.get("workflow") in {row["id"] for row in VIDEO_WORKFLOWS} else "t2va"
    if workflow == "fl2va":
        has_first = has_last = False
        explicit_items = effective_video_refs
        last_rid = options.get("last_frame_round_id")
        want_first = bool(explicit_items) if "has_image" not in options else bool(options.get("has_image")) or bool(explicit_items)
        if options.get("has_image") is False and options.get("has_last_image") and not explicit_items:
            want_first = False
        if want_first:
            first_ref = None
            if explicit_items:
                rid, first_ref = explicit_items[0]
                used_refs[rid] = first_ref[0]
            elif items := read_active_items(1):
                first_ref = items[0]
                used_refs[first_ref[0]["id"]] = first_ref[0]
            if first_ref:
                attached.append(("<Picture 1> (First Frame at 0.00s)", first_ref[1]))
                has_first = True
        last_ref = None
        if Store.valid_id(last_rid) and (ref := _reference(runtime, last_rid)):
            last_ref = ref
            used_refs[last_rid] = ref[0]
        elif len(explicit_items) >= 2:
            rid2, ref2 = explicit_items[1]
            last_ref = ref2
            used_refs[rid2] = ref2[0]
        elif options.get("has_last_image") and (ref := read_last_slot()):
            last_ref = ref
            used_refs[ref[0]["id"]] = ref[0]
        if last_ref:
            attached.append((f"<Picture {len(attached) + 1}> (Last Frame at end)", last_ref[1]))
            has_last = True
        return attached, used_refs, {"editing": False, "chain": False, "has_image": has_first, "has_last_image": has_last}

    if workflow == "ref2va":
        if effective_video_refs:
            for rid, (item, data) in effective_video_refs[:limit]:
                used_refs[rid] = item
                attached.append((f"<Picture {len(attached) + 1}>", data))
        elif options.get("has_image"):
            for item, data in read_active_items(limit):
                used_refs[item["id"]] = item
                attached.append((f"<Picture {len(attached) + 1}>", data))
        return attached, used_refs, {"editing": False, "chain": False, "has_image": bool(attached), "has_last_image": False}

    for rid, (item, data) in effective_video_refs[:limit]:
        used_refs[rid] = item
        attached.append((f"<Picture {len(attached) + 1}>", data))
    return attached, used_refs, {"editing": False, "chain": False, "has_image": bool(attached), "has_last_image": False}


def _writer_options(mode, options, image_data):
    frames = options.get("num_frames", 124)
    safe_frames = frames if type(frames) is int else 124
    video_mode = options.get("workflow", "t2va")
    if video_mode not in {row["id"] for row in VIDEO_WORKFLOWS}:
        video_mode = "t2va"
    video_task = options.get("video_task")
    override = [
        item if isinstance(item, tuple) else (f"图{number}" if mode == "image" else f"<Picture {number}>", item)
        for number, item in enumerate(image_data, 1)
    ]
    return dict(mode=mode, editing=bool(options.get("editing", mode == "image" and bool(override))),
                workflow=video_mode, num_frames=safe_frames, ref_count=len(override), override_images=override,
                chain=bool(options.get("chain")), has_image=bool(options.get("has_image", bool(override))),
                video_task=video_task if isinstance(video_task, str) and video_task in VIDEO_TASKS else None,
                has_last_image=bool(options.get("has_last_image")))


def prepare_rewrite(runtime, request: RewriteInput, *, scope, run_id=None, step_id=None, composer=None, cancel=None):
    instruction = request.instruction.strip()
    if not instruction or len(set(request.shot_ids)) != len(request.shot_ids):
        raise HarnessError("invalid_argument")
    explicit = {rid: _reference(runtime, rid, required=True) for rid in dict.fromkeys(request.reference_round_ids)}
    if composer is not None:
        if run_id or step_id or request.shot_ids or request.field not in (None, "prompt"):
            raise HarnessError("invalid_argument")
        field = "prompt"
        targets = [({"shot_id": None, "seq": 0, "fields": {"prompt": composer.get("prompt", "")}}, composer)]
    else:
        if not run_id or not step_id:
            raise HarnessError("invalid_argument")
        with runtime.workflows.shot_run(run_id, write=True) as run:
            step = _steps(run).get(step_id)
            if step is None:
                raise HarnessError("not_found")
            step_type = step["type"]
            field = request.field or ("video_prompt" if step_type == "h3_prompt" else "keyframe_prompt")
            if field not in SHOT_FIELDS.get(step_type, ()):
                raise HarnessError("invalid_argument")
            rows = _rows(run, step_id)
            ids = request.shot_ids or list(rows)
            if not ids or any(sid not in rows for sid in ids):
                raise HarnessError("not_found")
            if len(ids) > 8:
                raise HarnessError("invalid_argument")
            targets = [(_shot(run, step, *rows[sid]), {**step["config"], **{
                key: rows[sid][1][key] for key in ("video_round_id", "video_task", "last_frame_round_id") if key in rows[sid][1]
            }}) for sid in ids]

    before, reads, jobs = [], [], []
    refs = {}
    for shot, options in targets:
        if cancel and cancel.is_set():
            raise HarnessError("turn_stopped")
        sid, n = shot["shot_id"], shot["seq"]
        original = shot["fields"].get(field, "")
        mode = "video" if field == "video_prompt" or composer and composer.get("mode") == "video" else "image"
        if composer is not None:
            references, used_refs, flags = _composer_images(runtime, options, mode, explicit)
            for key, item in used_refs.items():
                refs.setdefault(key, item)
            writer_options = {**options, **flags}
        else:
            reference_ids = list(explicit)
            keyframe = shot.get("keyframe_round_id")
            keyframe_asset = None if keyframe else shot.get("keyframe_asset_file")
            tail = options.get("last_frame_round_id") if options.get("workflow") == "fl2va" and field == "video_prompt" else None
            if keyframe:
                reference_ids.insert(0, keyframe)
            if Store.valid_id(tail):
                reference_ids.append(tail)
            references = []
            used = set()
            has_first_ref = False
            has_last_ref = False
            if keyframe_asset:
                asset_ref = _asset_reference(runtime, run_id, keyframe_asset)
                if asset_ref:
                    item, data = asset_ref
                    refs.setdefault(item["id"], item)
                    has_first_ref = True
                    if mode == "video" and options.get("workflow") == "fl2va":
                        references.append(("<Picture 1> (First Frame at 0.00s)", data))
                    else:
                        references.append(data)
            remaining = max(0, LIMITS["refs_max"] - len(references))
            for rid in list(dict.fromkeys(reference_ids))[:remaining]:
                reference = explicit.get(rid) or _reference(runtime, rid)
                if reference:
                    item, data = reference
                    refs.setdefault(rid, item)
                    used.add(rid)
                    if mode == "video" and options.get("workflow") == "fl2va":
                        is_last = rid == tail and (rid != keyframe or has_first_ref)
                        if is_last:
                            has_last_ref = True
                        else:
                            has_first_ref = True
                        label = (f"<Picture {len(references) + 1}> (Last Frame at end)" if is_last
                                 else "<Picture 1> (First Frame at 0.00s)" if not references
                                 else f"<Picture {len(references) + 1}>")
                        references.append((label, data))
                    else:
                        references.append(data)
            if mode == "video" and options.get("workflow") == "fl2va":
                writer_options = {**options, "has_image": has_first_ref, "has_last_image": has_last_ref}
            else:
                writer_options = {**options, "has_last_image": tail in used}
        brief = f"修改要求：{instruction}\n现有提示词：\n{original}"
        if title := shot.get("title"):
            brief = f"镜头：{title}\n{brief}"
        try:
            runtime.studio.validate_rewrite_request(brief)
        except ValueError as exc:
            raise HarnessError("invalid_argument", message=str(exc)) from exc
        jobs.append((brief, _writer_options(mode, writer_options, references)))
        before.append({"shot_id": sid, "n": n, "text": original})
        if sid:
            reads.append({"shot_id": sid, "field": field, "generation": shot["generation"],
                          "expected_version": shot["field_versions"][field]})
    if cancel and cancel.is_set():
        raise HarnessError("turn_stopped")
    h3_norm_specs = []
    for _, params in jobs:
        if params["mode"] == "video":
            h3_norm_specs.append({
                "workflow": params["workflow"],
                "num_frames": params["num_frames"],
                "has_first_image": bool(params["has_image"]),
                "has_last_image": bool(params["has_last_image"]),
            })
        else:
            h3_norm_specs.append(None)
    now = int(time.time())
    proposal = {"proposal_id": "pr_" + secrets.token_hex(12), "scope_key": scope,
                "kind": "composer" if composer is not None else "shots", "run_id": run_id, "step_id": step_id,
                "target": {"shot_ids": [item["shot_id"] for item in reads], "field": field, "instruction": instruction,
                           **({"workspace": composer["mode"]} if composer is not None else {}),
                           "reference_round_ids": list(explicit), "conflicts": [],
                           **({"_h3_norm": h3_norm_specs} if any(h3_norm_specs) else {})},
                "readset": reads, "before": before,
                "references_used": list(refs.values()), "status": "pending", "undo_id": None,
                "created_at": now, "expires_at": now + PROPOSAL_TTL}
    return proposal, jobs


def finish_rewrite(runtime, proposal, texts, model):
    expected = len(proposal["before"])
    if not isinstance(texts, list) or len(texts) != expected or not all(isinstance(t, str) for t in texts):
        raise HarnessError("invalid_argument", message=f"texts 需要正好 {expected} 段提示词，每个任务依次对应一段",
                           details={"fields": ["texts"], "required_text_count": expected})
    target = proposal.get("target") or {}
    norm_specs = target.get("_h3_norm") if isinstance(target.get("_h3_norm"), list) else None
    is_video_proposal = target.get("field") == "video_prompt" or (
        proposal.get("kind") == "composer" and target.get("workspace") == "video"
    )
    try:
        values = []
        for idx, text in enumerate(texts):
            cleaned = runtime.studio.clean_rewrite(text)
            spec = norm_specs[idx] if norm_specs and idx < len(norm_specs) else None
            if isinstance(spec, dict):
                cleaned = normalize_h3_prompt(
                    cleaned,
                    workflow=spec.get("workflow", "fl2va"),
                    num_frames=spec.get("num_frames", 124),
                    has_first_image=bool(spec.get("has_first_image", True)),
                    has_last_image=bool(spec.get("has_last_image", False)),
                )
            elif is_video_proposal:
                cleaned = normalize_h3_prompt(
                    cleaned,
                    workflow="fl2va",
                    num_frames=124,
                    has_first_image=bool(proposal.get("references_used")),
                    has_last_image=False,
                )
            values.append(cleaned)
    except ValueError as exc:
        raise HarnessError("invalid_argument", message=str(exc)) from exc
    except RuntimeError as exc:
        raise HarnessError("model_error", message=str(exc)) from exc
    clean_target = {k: v for k, v in target.items() if k != "_h3_norm"}
    proposal = {**proposal, "target": clean_target, "model": model,
                "after": [{**old, "text": text} for old, text in zip(proposal["before"], values)],
                "writeset": [{**version, "value": text} for version, text in zip(proposal["readset"], values)]}
    if proposal["status"] == "writing":
        with runtime.harness_store.transaction() as db:
            updated = db.execute("""UPDATE proposals SET status='pending', model=?, target_json=?, after_json=?, writeset_json=?
                                 WHERE proposal_id=? AND status='writing' AND expires_at>?""",
                                 (model, dump(clean_target), dump(proposal["after"]), dump(proposal["writeset"]),
                                  proposal["proposal_id"], int(time.time())))
            if not updated.rowcount:
                raise HarnessError("revision_conflict")
        proposal["status"] = "pending"
    else:
        runtime.harness_store.save_proposal(proposal)
    _publish_proposal(runtime, runtime.harness_store.public_proposal(proposal))
    return proposal


def _publish_proposal(runtime, public_proposal: dict | None) -> None:
    if not public_proposal:
        return
    events = getattr(runtime, "events", None)
    if events is None:
        return
    try:
        events.publish("proposal", public_proposal, key=public_proposal.get("proposal_id"))
    except Exception:
        pass


def rewrite_prompt(runtime, request: RewriteInput, *, scope, run_id=None, step_id=None, composer=None, cancel=None,
                   record_model=None):
    proposal, jobs = prepare_rewrite(runtime, request, scope=scope, run_id=run_id, step_id=step_id,
                                     composer=composer, cancel=cancel)
    try:
        _, model = runtime.studio._resolve_llm_target()
    except (LlmError, ValueError) as exc:
        if getattr(exc, "code", None) == "host_disconnected" or (runtime.dsh.enabled and not runtime.dsh.connected):
            raise host_disconnected_error() from exc
        raise HarnessError("model_unconfigured") from exc
    if record_model:
        record_model(model, "")
    conversation = PromptConversation(run_id or scope, "workflow" if run_id else composer["mode"], "",
                                      run_id, step_id or "", cancel, key=scope)
    texts = []
    for index, (brief, params) in enumerate(jobs):
        if cancel and cancel.is_set():
            raise HarnessError("turn_stopped")
        n = proposal["before"][index]["n"]
        conversation.title = f"改写第 {n} 镜提示词" if run_id else "改写创作台提示词"
        if index == len(jobs) - 1:
            conversation.proposal_id = proposal["proposal_id"]
        try:
            result = runtime.studio.write_prompt_rich(brief, conversation=conversation, **params)
        except HarnessError:
            raise
        except (LlmError, ValueError, RuntimeError, OSError) as exc:
            code = getattr(exc, "code", None)
            if code in ("host_disconnected", "model_unconfigured"):
                raise HarnessError(code, message=str(exc) or None, details=getattr(exc, "details", None) or None) from exc
            raise HarnessError("model_error", message=str(exc)) from exc
        texts.append(result.get("prompt"))
        model = result.get("model") or model
    if cancel and cancel.is_set():
        raise HarnessError("turn_stopped")
    return finish_rewrite(runtime, proposal, texts, model)


def rewrite_materials(jobs):
    """Describe the writing task to the assistant already handling the user's turn."""
    from .dsh_daemon import _prepare_bridge_images

    tasks, images = [], []
    for index, (brief, params) in enumerate(jobs, 1):
        refs = params["override_images"]
        guide, request, _ = build_rewrite_prompt(brief, mode=params["mode"], workflow=params["workflow"],
            editing=params["editing"], num_frames=params["num_frames"], attached=refs, eff_refs=len(refs),
            video_task=params["video_task"], has_last_image=params["has_last_image"])
        tasks.append({"request": request, "guide": guide})
        images.extend((f"稿件 {index} · {label}", blob) for label, blob in refs)
    return {"tasks": tasks, "images": _prepare_bridge_images(images)}


def _diff(patches, rows, numbers=()):
    conflicts = []
    numbers = dict(numbers)
    for patch in patches:
        sid, field = patch["shot_id"], patch["field"]
        n, row = rows.get(sid, (numbers.get(sid), {}))
        generation = row.get("generation")
        version = row.get("field_versions", {}).get(field)
        if generation != patch["generation"] or version != patch["expected_version"]:
            conflicts.append({"shot_id": sid, "field": field, "expected_version": patch["expected_version"],
                              "current_version": version, "expected_generation": patch["generation"],
                              "current_generation": generation, "n": n})
    return conflicts


def _write(db, store, rows, patches):
    changed, inverse, expected = [], [], []
    for patch in patches:
        sid, field, value = patch["shot_id"], patch["field"], patch["value"]
        n, row = rows[sid]
        versions = row["field_versions"]
        old = str(row.get(field) or "")
        if old == value:
            continue
        versions[field] += 1
        row[field] = value
        store.store_fields(db, row)
        version = {"shot_id": sid, "field": field, "generation": row["generation"], "expected_version": versions[field]}
        expected.append(version)
        inverse.append({**version, "value": old})
        changed.append({"shot_id": sid, "n": n, "field": field, "generation": row["generation"],
                        "version": versions[field], "value": value})
    return changed, inverse, expected


def _result(run, step_id, changes, *, conflicts=(), undo_id=None, proposal=None):
    return {"applied": changes, "conflicts": list(conflicts), "undo_id": undo_id,
            "step_output": copy.deepcopy(_output(run, step_id)),
            "run_updated": {"run_id": run["id"], "step_id": step_id, "changes": changes},
            "proposal": proposal}


def _conflict(conflicts=(), *, status=None):
    return HarnessError("shot_conflict", details={"conflicts": list(conflicts), **({"status": status} if status else {})})


def apply_shot_edits(runtime, *, atomicity="all", proposal_id=None, run_id=None, step_id=None,
                     patches=(), scope=None, record_undo=True):
    store = runtime.harness_store
    if atomicity not in ("all", "per_shot"):
        raise HarnessError("invalid_argument")
    if proposal_id:
        p = store.get_proposal(proposal_id)
        if not p or (scope and p["scope_key"] != scope):
            raise HarnessError("not_found")
        if p["kind"] == "composer":
            raise HarnessError("approval_required")
        run_id, step_id = p["run_id"], p["step_id"]
    if not run_id or not step_id:
        raise HarnessError("invalid_argument")
    changed_flag = False
    pub_proposal = None
    with runtime.workflows.shot_run(run_id, write=True) as run:
        rows = _rows(run, step_id)
        with store.transaction() as db:
            proposal = store.read_proposal(db, proposal_id) if proposal_id else None
            numbers = ()
            if proposal:
                status = proposal["status"]
                if status == "applied":
                    return _result(run, step_id, proposal["target"].get("applied", []),
                                   conflicts=proposal["target"].get("conflicts", ()), undo_id=proposal["undo_id"],
                                   proposal=store.public_proposal(proposal))
                if status != "pending" or proposal["expires_at"] <= time.time():
                    raise _conflict(status="expired" if status == "pending" else status)
                patches = proposal["writeset"]
                numbers = ((item["shot_id"], item["n"]) for item in proposal["before"])
            else:
                allowed = SHOT_FIELDS.get(_steps(run).get(step_id, {}).get("type"), ())
                if not allowed:
                    raise HarnessError("not_found")
                keys = {(patch["shot_id"], patch["field"]) for patch in patches}
                if not 1 <= len(patches) <= 32 or len(patches) != len(keys) or any(field not in allowed for _, field in keys):
                    raise HarnessError("invalid_argument")
            conflicts = _diff(patches, rows, numbers)
            if conflicts and atomicity == "all":
                raise _conflict(conflicts)
            skipped = {(conflict["shot_id"], conflict["field"]) for conflict in conflicts}
            accepted = [patch for patch in patches if (patch["shot_id"], patch["field"]) not in skipped]
            if not accepted:
                raise _conflict(conflicts)
            changes, inverse, expected = _write(db, store, rows, accepted)
            undo_id = None
            if expected and record_undo:
                undo_id = "un_" + secrets.token_hex(12)
                db.execute("""INSERT INTO undo_records (undo_id, scope_key, run_id, step_id, inverse_json,
                           expected_versions_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                           (undo_id, scope or run_id, run_id, step_id, dump(inverse), dump(expected), int(time.time())))
            if proposal:
                proposal["target"].update(conflicts=conflicts, applied=changes)
                store.proposal_status(db, proposal, "applied", undo_id=undo_id)
                pub_proposal = store.public_proposal(proposal)
        if changes:
            runtime.workflows.mirror_shot_write(run, step_id)
            changed_flag = True
        res = _result(run, step_id, changes, conflicts=conflicts, undo_id=undo_id, proposal=pub_proposal)
    # Publish SSE strictly after releasing WorkflowEngine._lock and HarnessStore.lock.
    if pub_proposal is not None:
        _publish_proposal(runtime, pub_proposal)
    if changed_flag and hasattr(runtime.workflows, "publish_run"):
        runtime.workflows.publish_run(run_id)
    return res


def reject_proposal(runtime, proposal_id):
    store = runtime.harness_store
    changed = False
    with store.transaction() as db:
        proposal = store.read_proposal(db, proposal_id)
        if not proposal:
            raise HarnessError("not_found")
        if proposal["status"] == "rejected":
            return store.public_proposal(proposal)
        if proposal["status"] != "pending" or proposal["expires_at"] <= time.time():
            raise _conflict(status="expired" if proposal["status"] == "pending" else proposal["status"])
        store.proposal_status(db, proposal, "rejected")
        pub = store.public_proposal(proposal)
        changed = True
    if changed:
        _publish_proposal(runtime, pub)
    return pub


def apply_composer(runtime, proposal_id, current: ComposerPrompt):
    store = runtime.harness_store
    changed = False
    with store.transaction() as db:
        proposal = store.read_proposal(db, proposal_id)
        if not proposal or proposal["kind"] != "composer":
            raise HarnessError("not_found")
        before, after = proposal["before"][0]["text"], proposal["after"][0]["text"]
        workspace = proposal["target"].get("workspace", current.workspace)
        if workspace != current.workspace:
            raise _conflict()
        if proposal["status"] == "applied" and current.prompt in (before, after):
            return {"workspace": workspace, "prompt": after, "proposal": store.public_proposal(proposal)}
        if proposal["status"] != "pending" or proposal["expires_at"] <= time.time():
            raise _conflict(status="expired" if proposal["status"] == "pending" else proposal["status"])
        if before != current.prompt:
            raise _conflict()
        undo_id = "un_" + secrets.token_hex(12)
        db.execute("""INSERT INTO undo_records (undo_id,scope_key,run_id,step_id,inverse_json,expected_versions_json,created_at)
                      VALUES (?, ?, '', '', ?, ?, ?)""", (undo_id, proposal["scope_key"],
                   dump({"workspace": workspace, "prompt": before}), dump({"workspace": workspace, "prompt": after}), int(time.time())))
        store.proposal_status(db, proposal, "applied", undo_id=undo_id)
        pub = store.public_proposal(proposal)
        changed = True
    if changed:
        _publish_proposal(runtime, pub)
    return {"workspace": workspace, "prompt": after, "proposal": pub}


def undo_composer(runtime, undo_id, current: ComposerPrompt):
    store = runtime.harness_store
    with store.transaction() as db:
        record = db.execute("SELECT * FROM undo_records WHERE undo_id=? AND run_id=''", (undo_id,)).fetchone()
        proposal = store.decode_proposal(db.execute("SELECT * FROM proposals WHERE undo_id=?", (undo_id,)).fetchone())
        if not record or not proposal:
            raise HarnessError("not_found")
        if record["consumed"] or record["created_at"] + UNDO_TTL <= time.time():
            raise _conflict(status="expired")
        if json.loads(record["expected_versions_json"]) != current.model_dump():
            raise _conflict()
        db.execute("UPDATE undo_records SET consumed=1 WHERE undo_id=?", (undo_id,))
        store.proposal_status(db, proposal, "undone", undo_id=undo_id)
        inv = json.loads(record["inverse_json"])
        pub = store.public_proposal(proposal)
    _publish_proposal(runtime, pub)
    return {**inv, "proposal": pub}


def undo_change(runtime, undo_id, *, scope=None):
    store = runtime.harness_store
    with store.transaction() as db:
        record = db.execute("SELECT * FROM undo_records WHERE undo_id=?", (undo_id,)).fetchone()
    if not record or (scope and record["scope_key"] != scope):
        raise HarnessError("not_found")
    run_id, step_id = record["run_id"], record["step_id"]
    pub_proposal = None
    with runtime.workflows.shot_run(run_id, write=True) as run:
        rows = _rows(run, step_id)
        with store.transaction() as db:
            record = db.execute("SELECT * FROM undo_records WHERE undo_id=?", (undo_id,)).fetchone()
            if not record:
                raise _conflict(status="expired")
            conflicts = _diff(json.loads(record["expected_versions_json"]), rows)
            if record["consumed"] or record["created_at"] + UNDO_TTL <= time.time():
                raise _conflict(conflicts, status="expired")
            if conflicts:
                raise _conflict(conflicts)
            changes, _, _ = _write(db, store, rows, json.loads(record["inverse_json"]))
            db.execute("UPDATE undo_records SET consumed=1 WHERE undo_id=?", (undo_id,))
            proposal = store.decode_proposal(db.execute("SELECT * FROM proposals WHERE undo_id=?", (undo_id,)).fetchone())
            if proposal:
                store.proposal_status(db, proposal, "undone", undo_id=undo_id)
                pub_proposal = store.public_proposal(proposal)
        runtime.workflows.mirror_shot_write(run, step_id)
        res = _result(run, step_id, changes, proposal=pub_proposal)
    if pub_proposal is not None:
        _publish_proposal(runtime, pub_proposal)
    if hasattr(runtime.workflows, "publish_run"):
        runtime.workflows.publish_run(run_id)
    return res
