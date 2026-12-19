"""Unified DSH -> Studio session sync coordinator and pure deterministic turn merger."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import hashlib
import logging
import re
import threading
import time
from typing import Any

from ..api.error_models import ERROR_CODES
from ..logs import redact_secrets
from .copilot import (
    RECENT_EXCHANGES_CAP,
    _load_recent_exchanges_strict,
    _publish_session_updated,
    _publish_sse,
    _write_recent_exchanges,
)
from .harness_errors import PERSISTED_ERROR_REASONS, HarnessError
from .harness_store import opt_nonneg_int

log = logging.getLogger(__name__)

MAX_RECONNECT_SYNC_SESSIONS = 5
TIMELINE_SYNC_COOLDOWN_S = 5.0
DEFAULT_SYNC_TIMEOUT_S = 12.0
IN_PROGRESS_FOLLOWUP_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0)
SYNC_MAX_TURNS = 60

_ERROR_CODE_SET: frozenset[str] = frozenset(ERROR_CODES)
_STUDIO_RPC_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_BEARER_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")
_GH_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|\bgithub_pat_[A-Za-z0-9_]{20,}")
_DATA_URI_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]*", re.IGNORECASE)
_WS_COLLAPSE_RE = re.compile(r"\s+")

_SKILL_USE_PREFIX = "\n\n请使用技能 "
_SKILL_USE_MID = " 处理以下请求：\n"
_SKILL_RUN_PREFIX = "\n\n请按技能 "
_SKILL_RUN_SUFFIX = " 执行。"
_LEGACY_HISTORY_PREFIX = "本编辑器先前的对话记录：\n"
_LEGACY_HISTORY_SEP = "\n用户当前请求：\n"
_PROMPT_GUIDE_MARKER = "\n\n写作要求\n"

_SAFE_TOOL_KEYS = ("name", "op", "ok", "call_id", "code", "summary", "error")
_VALID_ORIGINS = frozenset({"studio", "host", "goal", "retry"})
_VALID_STATES = frozenset({"done", "error", "stopped"})


@dataclass(slots=True)
class MergeResult:
    rows: list[dict[str, Any]]
    changed: bool
    added_count: int
    upgraded_ids: list[str]
    latest_preview: str | None
    first_title: str | None


def _norm_ws(text: str | None) -> str:
    return _WS_COLLAPSE_RE.sub(" ", str(text or "").strip())


def redact_sync_text(text: str | None, *, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub secrets, Bearer tokens, API keys, bridge tokens, and inline base64 blobs."""
    s = redact_secrets(str(text or ""))
    s = _DATA_URI_RE.sub("[image]", s)
    s = _BEARER_RE.sub(r"\1***", s)
    s = _SK_KEY_RE.sub("sk-***", s)
    s = _GH_TOKEN_RE.sub("gh_***", s)
    for secret in extra_secrets:
        if isinstance(secret, str) and len(secret) >= 8 and secret in s:
            s = s.replace(secret, "***")
    return s


def strip_studio_prompt_wrappers(
    text: str,
    *,
    rpc_id: str | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Deterministically strip Studio-injected prompt wrappers when replaying DSH turns."""
    s = str(text or "")
    has_studio_rpc = isinstance(rpc_id, str) and bool(_STUDIO_RPC_ID_RE.fullmatch(rpc_id))
    has_known_wrapper = (
        s.startswith("[当前界面上下文] ")
        or s.startswith(_LEGACY_HISTORY_PREFIX)
        or _SKILL_USE_PREFIX in s
        or (_SKILL_RUN_PREFIX in s and s.rstrip().endswith(_SKILL_RUN_SUFFIX))
    )
    if not (has_studio_rpc or has_known_wrapper):
        return s.strip(), None

    # 1. Strip [当前界面上下文] ... prefix (with or without legacy <skill_content> block).
    is_prompt_writing_turn = False
    if s.startswith("[当前界面上下文] "):
        if '<skill_content name="colabreel-workbench">' in s and "</skill_content>" in s:
            end_idx = s.find("</skill_content>") + len("</skill_content>")
            header = s[:end_idx]
            is_prompt_writing_turn = "当前是提示词写作回合" in header
            s = s[end_idx:].lstrip("\r\n")
        elif "\n\n" in s:
            header, s = s.split("\n\n", 1)
            is_prompt_writing_turn = "当前是提示词写作回合" in header

    # 2. Strip legacy local history envelope.
    if s.startswith(_LEGACY_HISTORY_PREFIX) and _LEGACY_HISTORY_SEP in s:
        s = s.split(_LEGACY_HISTORY_SEP, 1)[1]

    # 3. Unwrap Studio skill invocation body back into `/<name> <args>`.
    inferred_cmd: dict[str, str] | None = None
    skill_use_bare = _SKILL_USE_PREFIX.lstrip("\n")
    skill_run_bare = _SKILL_RUN_PREFIX.lstrip("\n")
    if (_SKILL_USE_PREFIX in s or s.startswith(skill_use_bare)) and _SKILL_USE_MID in s:
        after = s.split(_SKILL_USE_PREFIX, 1)[1] if _SKILL_USE_PREFIX in s else s[len(skill_use_bare):]
        if _SKILL_USE_MID in after:
            skill_name, req_body = after.split(_SKILL_USE_MID, 1)
            skill_name = skill_name.strip()[:120]
            req_args = req_body.strip()[:2000]
            if skill_name:
                inferred_cmd = {"name": skill_name, "args": req_args, "source": "skill"}
                s = f"/{skill_name} {req_args}".strip()
    elif (_SKILL_RUN_PREFIX in s or s.startswith(skill_run_bare)) and s.rstrip().endswith(_SKILL_RUN_SUFFIX):
        stripped_r = s.rstrip()
        after = stripped_r.split(_SKILL_RUN_PREFIX, 1)[1] if _SKILL_RUN_PREFIX in stripped_r else stripped_r[len(skill_run_bare):]
        skill_name = after[: -len(_SKILL_RUN_SUFFIX)].strip()[:120]
        if skill_name:
            inferred_cmd = {"name": skill_name, "args": "", "source": "skill"}
            s = f"/{skill_name}"

    # 4. Strip trailing prompt-writing rubric only when the stripped context header marked a prompt-writing turn.
    if is_prompt_writing_turn and _PROMPT_GUIDE_MARKER in s:
        s = s.split(_PROMPT_GUIDE_MARKER, 1)[0]

    return s.strip(), inferred_cmd


def deterministic_sync_turn_id(
    dsh_session_id: str,
    dsh_created_at: int | None,
    start_seq: int | None,
    end_seq: int | None,
) -> str:
    raw = (
        f"dsh:{dsh_session_id}:"
        f"{dsh_created_at if dsh_created_at is not None else ''}:"
        f"{start_seq if start_seq is not None else ''}:"
        f"{end_seq if end_seq is not None else ''}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _sanitize_tool(raw: Any, *, extra_secrets: Iterable[str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not raw["name"].strip():
        return None
    entry: dict[str, Any] = {"name": raw["name"].strip()[:120]}
    if isinstance(raw.get("op"), str) and raw["op"].strip():
        entry["op"] = raw["op"].strip()[:64]
    ok = raw.get("ok")
    entry["ok"] = bool(ok) if ok is not None else None
    if isinstance(raw.get("call_id"), str) and raw["call_id"].strip():
        entry["call_id"] = raw["call_id"].strip()[:120]
    code = raw.get("code")
    if isinstance(code, str) and code in _ERROR_CODE_SET:
        entry["code"] = code
    elif entry["ok"] is False:
        entry["code"] = "internal_error"
    if isinstance(raw.get("summary"), str) and raw["summary"].strip():
        entry["summary"] = redact_sync_text(raw["summary"], extra_secrets=extra_secrets).strip()[:240]
    if isinstance(raw.get("error"), str) and raw["error"].strip():
        entry["error"] = redact_sync_text(raw["error"], extra_secrets=extra_secrets).strip()[:240]
    return entry


def _sanitize_block(raw: Any, *, extra_secrets: Iterable[str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    btype = raw.get("type")
    if btype == "text" and isinstance(raw.get("text"), str):
        out: dict[str, Any] = {
            "type": "text",
            "text": redact_sync_text(raw["text"], extra_secrets=extra_secrets)[:64_000],
        }
        if isinstance(raw.get("block_id"), str) and raw["block_id"].strip():
            out["block_id"] = raw["block_id"].strip()[:120]
        return out
    if btype == "thinking" and isinstance(raw.get("text"), str):
        out = {
            "type": "thinking",
            "text": redact_sync_text(raw["text"], extra_secrets=extra_secrets)[:16_000],
        }
        if isinstance(raw.get("block_id"), str) and raw["block_id"].strip():
            out["block_id"] = raw["block_id"].strip()[:120]
        return out
    if btype == "tool":
        tool = _sanitize_tool(raw, extra_secrets=extra_secrets)
        return {"type": "tool", **tool} if tool else None
    if btype == "plan" and isinstance(raw.get("items"), list):
        items: list[dict[str, str]] = []
        for item in raw["items"][:64]:
            if not isinstance(item, dict) or not isinstance(item.get("content"), str):
                continue
            entry: dict[str, str] = {
                "content": redact_sync_text(item["content"], extra_secrets=extra_secrets).strip()[:300],
                "status": str(item.get("status") or "pending")[:32],
            }
            if isinstance(item.get("id"), str) and item["id"].strip():
                entry["id"] = item["id"].strip()[:64]
            items.append(entry)
        return {"type": "plan", "items": items}
    if btype == "host_approval" and raw.get("state") in ("waiting", "resolved"):
        out = {"type": "host_approval", "state": raw["state"]}
        if isinstance(raw.get("kind"), str) and raw["kind"].strip():
            out["kind"] = raw["kind"].strip()[:64]
        if isinstance(raw.get("summary"), str) and raw["summary"].strip():
            out["summary"] = redact_sync_text(raw["summary"], extra_secrets=extra_secrets).strip()[:240]
        return out
    if btype == "proposal" and isinstance(raw.get("proposal_id"), str) and raw["proposal_id"].strip():
        return {"type": "proposal", "proposal_id": raw["proposal_id"].strip()[:64]}
    if btype == "operation" and isinstance(raw.get("operation_id"), str) and raw["operation_id"].strip():
        return {"type": "operation", "operation_id": raw["operation_id"].strip()[:64]}
    if btype == "question" and isinstance(raw.get("request_id"), str) and raw["request_id"].strip():
        out = {
            "type": "question",
            "request_id": raw["request_id"].strip()[:200],
            "questions": copy.deepcopy(raw["questions"]) if isinstance(raw.get("questions"), list) else [],
        }
        if raw.get("outcome") in ("answered", "cancelled"):
            out["outcome"] = raw["outcome"]
        if isinstance(raw.get("answers"), list):
            out["answers"] = copy.deepcopy(raw["answers"])
        return out
    return None


def sanitize_projected_turn(
    raw: Any,
    *,
    default_created_at: int | None,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Validate, redact, and bound a single ``ProjectedTurn`` from host ``sync_session``."""
    if not isinstance(raw, dict):
        return None
    start_seq = opt_nonneg_int(raw.get("dsh_start_seq"))
    end_seq = opt_nonneg_int(raw.get("dsh_end_seq"))
    if end_seq is None:
        return None
    created_at = opt_nonneg_int(raw.get("dsh_created_at"))
    if created_at is None:
        created_at = default_created_at

    raw_rpc = raw.get("rpc_id")
    rpc_id = raw_rpc.strip() if isinstance(raw_rpc, str) and raw_rpc.strip() else None

    raw_user = redact_sync_text(raw.get("user"), extra_secrets=extra_secrets)
    clean_user, inferred_cmd = strip_studio_prompt_wrappers(raw_user, rpc_id=rpc_id)
    user = clean_user[:4000] or "继续对话"

    raw_cmd = raw.get("command")
    command: dict[str, str] | None = None
    if isinstance(raw_cmd, dict) and isinstance(raw_cmd.get("name"), str) and raw_cmd["name"].strip():
        command = {
            "name": raw_cmd["name"].strip()[:120],
            "args": redact_sync_text(raw_cmd.get("args") or "", extra_secrets=extra_secrets)[:2000],
            "source": str(raw_cmd.get("source") or "command")[:80],
        }
    elif inferred_cmd is not None:
        command = inferred_cmd

    raw_state = raw.get("state")
    state = raw_state if raw_state in _VALID_STATES else "done"

    raw_origin = raw.get("origin")
    origin = raw_origin if raw_origin in _VALID_ORIGINS else ("studio" if (rpc_id and _STUDIO_RPC_ID_RE.fullmatch(rpc_id)) else "host")

    tools: list[dict[str, Any]] = []
    if isinstance(raw.get("tools"), list):
        for item in raw["tools"][:128]:
            sanitized = _sanitize_tool(item, extra_secrets=extra_secrets)
            if sanitized is not None:
                tools.append(sanitized)

    blocks: list[dict[str, Any]] = []
    if isinstance(raw.get("blocks"), list):
        for item in raw["blocks"][:128]:
            sanitized_block = _sanitize_block(item, extra_secrets=extra_secrets)
            if sanitized_block is not None:
                blocks.append(sanitized_block)

    answer = redact_sync_text(raw.get("answer") or "", extra_secrets=extra_secrets)[:64_000]
    if state == "done" and not answer.strip():
        prior_text = "\n\n".join(
            str(b["text"]).strip()
            for b in blocks
            if b.get("type") == "text" and str(b.get("text") or "").strip()
        )
        if prior_text:
            answer = prior_text[:64_000]
        elif command and not tools:
            answer = f"已执行 /{command['name']}"
            blocks.append({"type": "text", "text": answer})
        elif tools:
            ok_count = sum(1 for t in tools if t.get("ok"))
            answer = f"已完成 {ok_count or len(tools)} 项工具调用。"
            blocks.append({"type": "text", "text": answer})
    elif answer.strip() and not any(b.get("type") == "text" for b in blocks):
        blocks.append({"type": "text", "text": answer})

    error_code: str | None = None
    error_reason: str | None = None
    if state != "done":
        raw_code = raw.get("error_code")
        if isinstance(raw_code, str) and raw_code in _ERROR_CODE_SET:
            error_code = raw_code
        elif state == "stopped":
            error_code = "turn_stopped"
        else:
            error_code = "model_error"
        raw_reason = raw.get("error_reason")
        if isinstance(raw_reason, str) and raw_reason in PERSISTED_ERROR_REASONS:
            error_reason = raw_reason

    return {
        "rpc_id": rpc_id,
        "user": user,
        "answer": answer,
        "tools": tools,
        "blocks": blocks,
        "state": state,
        "origin": origin,
        "command": command,
        "error_code": error_code,
        "error_reason": error_reason,
        "dsh_created_at": created_at,
        "dsh_start_seq": start_seq,
        "dsh_end_seq": end_seq,
    }


def _build_new_exchange_row(
    turn: dict[str, Any],
    *,
    dsh_session_id: str,
    workspace: str,
    target: dict[str, Any] | None,
) -> dict[str, Any]:
    rpc_id = turn.get("rpc_id")
    if isinstance(rpc_id, str) and _STUDIO_RPC_ID_RE.fullmatch(rpc_id):
        row_id = rpc_id
    else:
        row_id = deterministic_sync_turn_id(
            dsh_session_id,
            turn.get("dsh_created_at"),
            turn.get("dsh_start_seq"),
            turn.get("dsh_end_seq"),
        )
    row: dict[str, Any] = {
        "id": row_id,
        "user": turn["user"],
        "answer": turn["answer"],
        "tools": copy.deepcopy(turn["tools"]),
        "blocks": copy.deepcopy(turn["blocks"]),
        "workspace": workspace if workspace in ("workflow", "image", "video") else "workflow",
        "state": turn["state"],
        "origin": turn["origin"],
        "dsh_end_seq": turn["dsh_end_seq"],
    }
    if target is not None:
        row["target"] = dict(target)
    if turn.get("dsh_created_at") is not None:
        row["dsh_created_at"] = turn["dsh_created_at"]
    if turn.get("dsh_start_seq") is not None:
        row["dsh_start_seq"] = turn["dsh_start_seq"]
    if turn.get("command") is not None:
        row["command"] = copy.deepcopy(turn["command"])
    if turn.get("error_code") is not None:
        row["error_code"] = turn["error_code"]
    if turn.get("error_reason") is not None:
        row["error_reason"] = turn["error_reason"]
    return row


def _stamp_missing_seq(row: dict[str, Any], turn: dict[str, Any]) -> bool:
    mutated = False
    for key in ("dsh_created_at", "dsh_start_seq", "dsh_end_seq"):
        val = turn.get(key)
        if val is not None and row.get(key) is None:
            row[key] = val
            mutated = True
    return mutated


def _merge_tools_lossless(existing_tools: list[dict[str, Any]], synced_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_call_id: dict[str, dict[str, Any]] = {}
    for item in existing_tools:
        if isinstance(item, dict) and isinstance(item.get("call_id"), str) and item["call_id"]:
            by_call_id[item["call_id"]] = item

    merged: list[dict[str, Any]] = []
    seen_call_ids: set[str] = set()
    seen_name_ops: set[tuple[str, Any]] = set()
    for tool in synced_tools:
        cid = tool.get("call_id")
        if isinstance(cid, str) and cid and cid in by_call_id:
            base = {k: v for k, v in by_call_id[cid].items() if k in _SAFE_TOOL_KEYS}
            combined = {**base, **tool}
            merged.append(combined)
            seen_call_ids.add(cid)
        else:
            merged.append(dict(tool))
            if isinstance(cid, str) and cid:
                seen_call_ids.add(cid)
        seen_name_ops.add((tool.get("name", ""), tool.get("op")))

    for item in existing_tools:
        if not isinstance(item, dict):
            continue
        cid = item.get("call_id")
        if isinstance(cid, str) and cid:
            if cid in seen_call_ids:
                continue
            seen_call_ids.add(cid)
        elif (item.get("name", ""), item.get("op")) in seen_name_ops:
            continue
        merged.append({k: v for k, v in item.items() if k in _SAFE_TOOL_KEYS})
    return merged[:128]


def _merge_blocks_lossless(existing_blocks: list[dict[str, Any]], synced_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = [copy.deepcopy(b) for b in synced_blocks]
    seen_proposals = {b.get("proposal_id") for b in merged if b.get("type") == "proposal" and b.get("proposal_id")}
    seen_ops = {b.get("operation_id") for b in merged if b.get("type") == "operation" and b.get("operation_id")}
    seen_qs = {b.get("request_id") for b in merged if b.get("type") == "question" and b.get("request_id")}
    for block in existing_blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "proposal" and block.get("proposal_id") and block["proposal_id"] not in seen_proposals:
            seen_proposals.add(block["proposal_id"])
            merged.append(copy.deepcopy(block))
        elif btype == "operation" and block.get("operation_id") and block["operation_id"] not in seen_ops:
            seen_ops.add(block["operation_id"])
            merged.append(copy.deepcopy(block))
        elif btype == "question" and block.get("request_id") and block["request_id"] not in seen_qs:
            seen_qs.add(block["request_id"])
            merged.append(copy.deepcopy(block))
    return merged[:128]


def _merge_into_existing_row(existing_row: dict[str, Any], turn: dict[str, Any]) -> tuple[bool, bool]:
    """Merge a synced turn into an already-matched local row.

    Returns ``(row_mutated, meaningful_upgrade)``.
    - Case 1: Existing ``state == "done"`` is NEVER overwritten (only missing seq stamps added).
    - Case 2: Existing ``state in ("error", "stopped")`` (especially ``host_disconnected``)
      merges losslessly in-place while preserving all Studio-owned fields.
    - Cold-interrupted no-op polish: ``host_disconnected`` -> ``host_disconnected`` with no new
      answer/blocks/tools only stamps seq silently without counting as an upgrade.
    """
    if existing_row.get("state") == "done":
        return _stamp_missing_seq(existing_row, turn), False

    if (
        existing_row.get("state") == "error"
        and existing_row.get("error_code") == "host_disconnected"
        and turn["state"] == "error"
        and turn.get("error_code") == "host_disconnected"
    ):
        has_new_answer = bool(turn["answer"].strip()) and (
            _norm_ws(turn["answer"]) != _norm_ws(existing_row.get("answer"))
            and len(turn["answer"].strip()) > len(str(existing_row.get("answer") or "").strip())
        )
        has_new_blocks = len(turn["blocks"]) > len(existing_row.get("blocks") or ())
        has_new_tools = len(turn["tools"]) > len(existing_row.get("tools") or ())
        if not (has_new_answer or has_new_blocks or has_new_tools):
            return _stamp_missing_seq(existing_row, turn), False

    should_upgrade = (
        existing_row.get("error_code") == "host_disconnected"
        or turn["state"] == "done"
        or (existing_row.get("state") == "error" and turn["state"] == "stopped")
    )
    if not should_upgrade:
        return _stamp_missing_seq(existing_row, turn), False

    # Lossless in-place merge: preserve id, user, attachments, command, target, workspace,
    # instructions, images, proposal_ids, operation_ids, operation_id, created_run_id,
    # editor*, base_revision, run_request, questions, and original origin.
    existing_row["state"] = turn["state"]
    if turn["answer"].strip():
        existing_row["answer"] = turn["answer"]
    existing_row["tools"] = _merge_tools_lossless(existing_row.get("tools") or [], turn["tools"])
    existing_row["blocks"] = _merge_blocks_lossless(existing_row.get("blocks") or [], turn["blocks"])
    if not existing_row.get("origin"):
        existing_row["origin"] = turn["origin"]
    if turn.get("dsh_created_at") is not None:
        existing_row["dsh_created_at"] = turn["dsh_created_at"]
    if turn.get("dsh_start_seq") is not None:
        existing_row["dsh_start_seq"] = turn["dsh_start_seq"]
    existing_row["dsh_end_seq"] = turn["dsh_end_seq"]

    if turn["state"] == "done":
        existing_row.pop("error_code", None)
        existing_row.pop("error_reason", None)
    else:
        if turn.get("error_code") is not None:
            existing_row["error_code"] = turn["error_code"]
        else:
            existing_row.pop("error_code", None)
        if turn.get("error_reason") is not None:
            existing_row["error_reason"] = turn["error_reason"]
        else:
            existing_row.pop("error_reason", None)
    return True, True


def _tool_names(tools: Any) -> list[str]:
    if not isinstance(tools, list):
        return []
    return [str(t["name"]) for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)]


def _legacy_turn_matches_row(row: dict[str, Any], turn: dict[str, Any]) -> bool:
    """Deterministic Pass-2 content matcher for legacy pre-v1.6.0 turns lacking rpc_id/seq."""
    # 1. Command match (e.g. legacy `/goal <args>` Turn 0).
    r_cmd = row.get("command") if isinstance(row.get("command"), dict) else None
    t_cmd = turn.get("command") if isinstance(turn.get("command"), dict) else None
    if r_cmd and t_cmd:
        r_name = str(r_cmd.get("name") or "").strip().lower()
        t_name = str(t_cmd.get("name") or "").strip().lower()
        if r_name and r_name == t_name:
            args_eq = _norm_ws(r_cmd.get("args")) == _norm_ws(t_cmd.get("args"))
            user_eq = _norm_ws(row.get("user"))[:200] == _norm_ws(turn.get("user"))[:200]
            if args_eq or user_eq:
                if row.get("state") == turn["state"]:
                    return True
                r_ans, t_ans = _norm_ws(row.get("answer"))[:120], _norm_ws(turn.get("answer"))[:120]
                if r_ans and t_ans and r_ans == t_ans:
                    return True

    # 2. Origin-compatible user + answer / tool-only parity match.
    r_origin = row.get("origin") or "studio"
    t_origin = turn.get("origin") or "host"
    origins_compatible = (
        r_origin == t_origin
        or (r_origin in ("host", "goal", "retry") and t_origin in ("host", "goal", "retry"))
    )
    if not origins_compatible:
        return False

    if _norm_ws(row.get("user"))[:200] != _norm_ws(turn.get("user"))[:200]:
        return False

    r_ans = _norm_ws(row.get("answer"))
    t_ans = _norm_ws(turn.get("answer"))
    if r_ans and t_ans and r_ans[:300] == t_ans[:300]:
        return True

    # Tool-only fallback parity: Studio may have stored "已完成 N 项工具调用。" while DSH stored empty/same summary.
    r_tools = _tool_names(row.get("tools"))
    t_tools = _tool_names(turn.get("tools"))
    if row.get("state") == turn["state"] and r_tools == t_tools:
        if r_tools and (
            (r_ans.startswith("已完成 ") and (not t_ans or t_ans.startswith("已完成 ")))
            or (t_ans.startswith("已完成 ") and (not r_ans or r_ans.startswith("已完成 ")))
        ):
            return True
        if not r_ans and not t_ans:
            return True
    return False


def merge_synced_turns(
    existing_rows: list[dict[str, Any]],
    synced_turns: list[dict[str, Any]],
    *,
    dsh_session_id: str,
    dsh_created_at: int | None,
    session_last_dsh_seq: int | None,
    epoch_reset: bool = False,
    truncated: bool = False,
    skipped_turns: int = 0,
    force: bool = False,
    workspace: str = "workflow",
    target: dict[str, Any] | None = None,
    extra_secrets: Iterable[str] = (),
) -> MergeResult:
    """Pure, deterministic 5-case merger for host ``sync_session`` turns into ``recent.json``."""
    clean_turns: list[dict[str, Any]] = []
    for raw in synced_turns:
        sanitized = sanitize_projected_turn(
            raw,
            default_created_at=dsh_created_at,
            extra_secrets=extra_secrets,
        )
        if sanitized is not None:
            clean_turns.append(sanitized)

    rows = [copy.deepcopy(r) for r in existing_rows]
    if not clean_turns:
        return MergeResult(rows=rows, changed=False, added_count=0, upgraded_ids=[], latest_preview=None, first_title=None)

    changed = False
    added_count = 0
    upgraded_ids: list[str] = []
    first_title: str | None = None

    def _note_preview_and_title(row: dict[str, Any], *, is_new: bool) -> None:
        nonlocal first_title
        if is_new and first_title is None:
            usr = str(row.get("user") or "").strip()
            if usr:
                first_title = usr[:48]

    def _find_match_idx(turn: dict[str, Any], *, new_epoch_only: bool) -> int | None:
        t_created = turn.get("dsh_created_at")
        t_start = turn.get("dsh_start_seq")
        t_end = turn["dsh_end_seq"]
        t_rpc = turn.get("rpc_id")
        det_id = deterministic_sync_turn_id(dsh_session_id, t_created, t_start, t_end)

        def _epoch_ok(r: dict[str, Any], *, allow_untagged: bool) -> bool:
            rc = r.get("dsh_created_at")
            if new_epoch_only:
                if rc is not None:
                    return rc == t_created
                return allow_untagged
            return rc is None or t_created is None or rc == t_created

        for idx, r in enumerate(rows):
            if r.get("background"):
                continue
            if r.get("dsh_end_seq") == t_end and _epoch_ok(r, allow_untagged=not new_epoch_only):
                return idx
        if t_rpc:
            for idx, r in enumerate(rows):
                if r.get("background"):
                    continue
                if r.get("id") == t_rpc and _epoch_ok(r, allow_untagged=True):
                    return idx
        for idx, r in enumerate(rows):
            if r.get("background"):
                continue
            if r.get("id") == det_id and _epoch_ok(r, allow_untagged=not new_epoch_only):
                return idx
        if t_start is not None:
            for idx, r in enumerate(rows):
                if r.get("background"):
                    continue
                if r.get("dsh_start_seq") == t_start and _epoch_ok(r, allow_untagged=not new_epoch_only):
                    return idx
        return None

    # Branch 1 (Case 5: epoch_reset) and Branch 2 (Cases 1/2/3: already bootstrapped).
    if epoch_reset or session_last_dsh_seq is not None:
        for turn in clean_turns:
            idx = _find_match_idx(turn, new_epoch_only=epoch_reset)
            if idx is not None:
                mutated, upgraded = _merge_into_existing_row(rows[idx], turn)
                if mutated:
                    changed = True
                if upgraded:
                    upgraded_ids.append(rows[idx]["id"])
                    _note_preview_and_title(rows[idx], is_new=False)
            else:
                new_row = _build_new_exchange_row(
                    turn, dsh_session_id=dsh_session_id, workspace=workspace, target=target,
                )
                rows.append(new_row)
                changed = True
                added_count += 1
                _note_preview_and_title(new_row, is_new=True)
    else:
        # Branch 3 (Case 4: legacy pre-v1.6.0 bootstrap where session_last_dsh_seq is None).
        matched_t_to_row: dict[int, int] = {}
        used_rows: set[int] = set()

        # Pass 1: hard anchors (exact seq / rpc_id / deterministic id).
        for t_idx, turn in enumerate(clean_turns):
            idx = _find_match_idx(turn, new_epoch_only=False)
            if idx is not None and idx not in used_rows:
                matched_t_to_row[t_idx] = idx
                used_rows.add(idx)

        # Pass 2: deterministic sequential bracket match between Pass-1 anchors.
        anchors = sorted(matched_t_to_row.items())
        brackets: list[tuple[int, int, int, int]] = []
        prev_t, prev_r = 0, 0
        for a_t, a_r in anchors:
            if a_r >= prev_r:
                brackets.append((prev_t, a_t, prev_r, a_r))
                prev_t, prev_r = a_t + 1, a_r + 1
            else:
                prev_t = a_t + 1
        brackets.append((prev_t, len(clean_turns), prev_r, len(rows)))

        for t_lo, t_hi, r_lo, r_hi in brackets:
            row_cursor = r_lo
            for t_idx in range(t_lo, t_hi):
                if t_idx in matched_t_to_row:
                    continue
                turn = clean_turns[t_idx]
                for r_idx in range(row_cursor, r_hi):
                    if r_idx in used_rows:
                        continue
                    candidate = rows[r_idx]
                    if candidate.get("background") or candidate.get("dsh_end_seq") is not None:
                        continue
                    if _legacy_turn_matches_row(candidate, turn):
                        matched_t_to_row[t_idx] = r_idx
                        used_rows.add(r_idx)
                        row_cursor = r_idx + 1
                        break

        existing_done_count = sum(
            1
            for r in rows
            if r.get("state") == "done"
            and not r.get("background")
            and (
                r.get("dsh_created_at") is None
                or dsh_created_at is None
                or r.get("dsh_created_at") == dsh_created_at
            )
        )

        if matched_t_to_row:
            for t_idx, r_idx in sorted(matched_t_to_row.items()):
                mutated, upgraded = _merge_into_existing_row(rows[r_idx], clean_turns[t_idx])
                if mutated:
                    changed = True
                if upgraded:
                    upgraded_ids.append(rows[r_idx]["id"])
                    _note_preview_and_title(rows[r_idx], is_new=False)

            first_matched_t = min(matched_t_to_row)
            inserts_before: dict[int, list[dict[str, Any]]] = {}
            tail_appends: list[dict[str, Any]] = []
            sorted_anchor_ts = sorted(matched_t_to_row)

            for t_idx, turn in enumerate(clean_turns):
                if t_idx in matched_t_to_row:
                    continue
                # Skip older evicted turns before the first matched anchor when local history has done rows.
                if existing_done_count >= 1 and t_idx < first_matched_t:
                    continue
                new_row = _build_new_exchange_row(
                    turn, dsh_session_id=dsh_session_id, workspace=workspace, target=target,
                )
                next_anchor_t = next((a_t for a_t in sorted_anchor_ts if a_t > t_idx), None)
                if next_anchor_t is not None:
                    inserts_before.setdefault(matched_t_to_row[next_anchor_t], []).append(new_row)
                else:
                    tail_appends.append(new_row)
                changed = True
                added_count += 1
                _note_preview_and_title(new_row, is_new=True)

            if inserts_before or tail_appends:
                rebuilt: list[dict[str, Any]] = []
                for r_idx, existing in enumerate(rows):
                    if r_idx in inserts_before:
                        rebuilt.extend(inserts_before[r_idx])
                    rebuilt.append(existing)
                rebuilt.extend(tail_appends)
                rows = rebuilt
        else:
            # Zero-match legacy safety guard: append only if local history has no done turns,
            # explicit manual force, or >60 offline turns truncated all local turns off the tail.
            allow_zero_match_append = (
                existing_done_count == 0
                or force
                or (truncated and skipped_turns >= existing_done_count)
            )
            if allow_zero_match_append:
                for turn in clean_turns:
                    new_row = _build_new_exchange_row(
                        turn, dsh_session_id=dsh_session_id, workspace=workspace, target=target,
                    )
                    rows.append(new_row)
                    changed = True
                    added_count += 1
                    _note_preview_and_title(new_row, is_new=True)

    rows = rows[-RECENT_EXCHANGES_CAP:]
    if added_count > 0 or upgraded_ids:
        latest_preview = next(
            (
                str(r.get("answer") or "").strip()
                for r in reversed(rows)
                if not r.get("background") and str(r.get("answer") or "").strip()
            ),
            None,
        )
    else:
        latest_preview = None
    return MergeResult(
        rows=rows,
        changed=changed,
        added_count=added_count,
        upgraded_ids=upgraded_ids,
        latest_preview=latest_preview,
        first_title=first_title,
    )


class SessionSyncCoordinator:
    """Coordinate background and manual DSH -> Studio history reconciliation."""

    def __init__(
        self,
        runtime,
        *,
        clock: Callable[[], float] = time.monotonic,
        cooldown_seconds: float = TIMELINE_SYNC_COOLDOWN_S,
        followup_delays: tuple[float, ...] = IN_PROGRESS_FOLLOWUP_DELAYS,
    ) -> None:
        self.runtime = runtime
        self._clock = clock
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._followup_delays = tuple(max(0.01, float(d)) for d in followup_delays)
        self._lock = threading.Lock()
        self._closing = False
        self._in_flight: set[str] = set()
        self._last_kick: dict[str, tuple[int, float]] = {}
        self._followup_timers: dict[str, tuple[int, threading.Timer]] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="studio-sync")

    def begin_close(self) -> None:
        with self._lock:
            self._closing = True
            timers = [timer for _, timer in self._followup_timers.values()]
            self._followup_timers.clear()
        for timer in timers:
            timer.cancel()

    def shutdown(self, *, wait_timeout: float = 5.0) -> bool:
        self.begin_close()
        self._executor.shutdown(wait=False, cancel_futures=True)
        threads = list(getattr(self._executor, "_threads", ()))
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        drained = True
        for thread in threads:
            if thread is threading.current_thread() or not thread.is_alive():
                continue
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                drained = False
        return drained

    def cancel_followup(self, key: str) -> None:
        if not key:
            return
        with self._lock:
            entry = self._followup_timers.pop(key, None)
        if entry is not None:
            entry[1].cancel()

    def on_host_disconnected(self) -> None:
        with self._lock:
            timers = [timer for _, timer in self._followup_timers.values()]
            self._followup_timers.clear()
        for timer in timers:
            timer.cancel()

    def _schedule_followup(self, key: str, attempt_idx: int, conn_gen: int) -> None:
        if attempt_idx >= len(self._followup_delays):
            return
        delay = self._followup_delays[attempt_idx]

        def _fire() -> None:
            with self._lock:
                cur = self._followup_timers.get(key)
                if cur is not None and cur[0] == attempt_idx:
                    self._followup_timers.pop(key, None)
                if self._closing:
                    return
            dsh = getattr(self.runtime, "dsh", None)
            if dsh is None:
                return
            connected, has_sync, cur_gen, _, _ = dsh.conn_state()
            if not connected or not has_sync or cur_gen != conn_gen:
                return
            try:
                self._executor.submit(self._run_bg_sync, key, attempt_idx + 1, "followup")
            except RuntimeError:
                return

        timer = threading.Timer(delay, _fire)
        timer.daemon = True
        with self._lock:
            if self._closing:
                return
            prev = self._followup_timers.pop(key, None)
            self._followup_timers[key] = (attempt_idx, timer)
        if prev is not None:
            prev[1].cancel()
        timer.start()

    def _run_bg_sync(self, key: str, followup_idx: int, reason: str) -> None:
        try:
            self.sync_session(key, force=False, _followup_idx=followup_idx)
        except Exception:
            log.debug("Background session sync (%s) failed for %s", reason, key, exc_info=True)

    def on_host_connected(self, conn_gen: int, skip_dsh_ids: frozenset[str] = frozenset()) -> None:
        """Warm reconnect sweep: Priority 1 disconnected sessions, Priority 2 recent interactive sessions (cap 5)."""
        self.on_host_disconnected()
        dsh = getattr(self.runtime, "dsh", None)
        store = getattr(self.runtime, "harness_store", None)
        sessions = getattr(self.runtime, "harness_sessions", None)
        if dsh is None or store is None or sessions is None:
            return

        with self._lock:
            if self._closing:
                return

        connected, has_sync, cur_gen, _, _ = dsh.conn_state()
        if not connected or not has_sync or cur_gen != conn_gen:
            return

        candidates: list[str] = []
        seen: set[str] = set()

        def _consider(session_state: dict[str, Any] | None) -> None:
            if session_state is None or len(candidates) >= MAX_RECONNECT_SYNC_SESSIONS:
                return
            k = session_state["key"]
            if k in seen or session_state.get("background"):
                return
            dsh_id = session_state["dsh_session_id"]
            if dsh_id in skip_dsh_ids:
                return
            if store.is_pending_dsh_forget(k) or store.is_pending_dsh_forget(dsh_id):
                return
            guard = sessions.snapshot_sync_guard(k)
            if guard["closing"] or guard["active"] or guard["deleting"] or guard["settling"]:
                return
            if dsh.has_active_turn_for_session(dsh_id):
                return
            seen.add(k)
            candidates.append(k)

        # Priority 1: sessions that suffered mid-turn disconnect.
        for raw_key in dsh.take_disconnected_sessions():
            st = store.get_session_sync_state(raw_key)
            if st is None:
                resolved = store.resolve_session_by_dsh_id(raw_key)
                st = store.get_session_sync_state(resolved["key"]) if resolved is not None else None
            _consider(st)

        # Priority 2: recently active non-background sessions in last 24h.
        if len(candidates) < MAX_RECONNECT_SYNC_SESSIONS:
            for st in store.list_recent_interactive_sessions(limit=MAX_RECONNECT_SYNC_SESSIONS * 3, hours=24.0):
                _consider(st)
                if len(candidates) >= MAX_RECONNECT_SYNC_SESSIONS:
                    break

        if not candidates:
            return

        def _sweep() -> None:
            for k in candidates:
                with self._lock:
                    if self._closing:
                        return
                is_conn, cap_ok, now_gen, _, _ = dsh.conn_state()
                if not is_conn or not cap_ok or now_gen != conn_gen:
                    return
                self._run_bg_sync(k, 0, "reconnect")

        try:
            self._executor.submit(_sweep)
        except RuntimeError:
            return

    def maybe_kick(self, key: str, *, reason: str = "timeline") -> bool:
        """Non-blocking O(1) trigger for GET /timeline?sync=true (never waits on WS RPC)."""
        if not key:
            return False
        dsh = getattr(self.runtime, "dsh", None)
        store = getattr(self.runtime, "harness_store", None)
        sessions = getattr(self.runtime, "harness_sessions", None)
        if dsh is None or store is None or sessions is None:
            return False

        connected, has_sync, conn_gen, _, _ = dsh.conn_state()
        if not connected or not has_sync:
            return False

        guard = sessions.snapshot_sync_guard(key)
        if guard["closing"] or guard["active"] or guard["deleting"] or guard["settling"]:
            return False

        now = self._clock()
        with self._lock:
            if self._closing or key in self._in_flight:
                return False
            prev = self._last_kick.get(key)
            if prev is not None and prev[0] == conn_gen and (now - prev[1]) < self._cooldown_seconds:
                return False

        dsh_id = store.resolve_dsh_session_id(key)
        if dsh.is_in_reconnect_settle(dsh_id) or dsh.has_active_turn_for_session(dsh_id):
            return False

        with self._lock:
            if self._closing or key in self._in_flight:
                return False
            prev = self._last_kick.get(key)
            if prev is not None and prev[0] == conn_gen and (now - prev[1]) < self._cooldown_seconds:
                return False
            self._last_kick[key] = (conn_gen, now)

        try:
            self._executor.submit(self._run_bg_sync, key, 0, reason)
        except RuntimeError:
            return False
        return True

    def sync_session(
        self,
        key: str,
        *,
        force: bool = False,
        timeout: float = DEFAULT_SYNC_TIMEOUT_S,
        _followup_idx: int = 0,
        allow_rebinding: bool = False,
    ) -> dict[str, Any]:
        """Synchronize missed DSH turns for ``key`` via the 3-phase lock-free RPC pattern."""
        dsh = getattr(self.runtime, "dsh", None)
        store = getattr(self.runtime, "harness_store", None)
        sessions = getattr(self.runtime, "harness_sessions", None)
        if dsh is None or store is None or sessions is None:
            return {"synced": False, "status": "unsupported", "added_count": 0, "upgraded_count": 0, "in_progress": False}

        def _result(
            status: str,
            *,
            synced: bool = False,
            added_count: int = 0,
            upgraded_count: int = 0,
            in_progress: bool = False,
        ) -> dict[str, Any]:
            return {
                "synced": synced,
                "status": status,
                "added_count": added_count,
                "upgraded_count": upgraded_count,
                "in_progress": in_progress,
            }

        # ── Phase 1: Snapshot & Admission (disjoint short locks, zero nesting) ──
        with self._lock:
            if self._closing:
                return _result("disconnected")
            if key in self._in_flight:
                return _result("skipped_busy")
            self._in_flight.add(key)

        try:
            connected, has_sync, conn_gen, _, _ = dsh.conn_state()
            if not connected:
                return _result("disconnected")
            if not has_sync:
                return _result("unsupported")

            guard_before = sessions.snapshot_sync_guard(key)
            if guard_before["closing"]:
                return _result("disconnected")
            if (
                guard_before["active"]
                or guard_before["deleting"]
                or guard_before["settling"]
                or (guard_before.get("rebinding") and not allow_rebinding)
            ):
                return _result("skipped_busy")

            session = store.get_session_sync_state(key)
            if session is None:
                return _result("not_found")
            if session.get("background"):
                return _result("skipped_busy")
            dsh_id = session["dsh_session_id"]
            if store.is_pending_dsh_forget(key) or store.is_pending_dsh_forget(dsh_id):
                return _result("not_found")

            if not force and dsh.is_in_reconnect_settle(dsh_id):
                return _result("skipped_busy")
            if dsh.has_active_turn_for_session(dsh_id):
                return _result("skipped_busy")

            # ── Phase 2: Unlocked WS RPC (ZERO locks held) ──
            try:
                resp = dsh.sync_session(
                    dsh_id,
                    since_seq=session["last_dsh_seq"],
                    expected_created_at=session["dsh_created_at"],
                    max_turns=SYNC_MAX_TURNS,
                    timeout=timeout,
                )
            except HarnessError as exc:
                if exc.code == "host_disconnected":
                    return _result("disconnected")
                if exc.code == "plugin_unavailable":
                    return _result("unsupported")
                if exc.code in ("not_found", "forbidden"):
                    return _result("not_found")
                if force:
                    raise
                log.debug("Session sync RPC failed for %s (%s)", key, exc.code)
                return _result("disconnected")

            resp_status = str(resp.get("status") or "synced")
            if resp_status == "not_found":
                return _result("not_found")

            resp_created_at = opt_nonneg_int(resp.get("dsh_created_at"))
            resp_cursor = opt_nonneg_int(resp.get("cursor"))
            epoch_reset = bool(resp.get("epoch_reset")) or resp_status == "epoch_reset"
            in_progress = bool(resp.get("in_progress"))
            truncated = bool(resp.get("truncated"))
            skipped_turns = max(0, opt_nonneg_int(resp.get("skipped_turns")) or 0)
            raw_turns = resp.get("turns") if isinstance(resp.get("turns"), list) else []

            # ── Phase 3: Revalidate & Commit under finalization_gate(key) ──
            merged: MergeResult | None = None
            updated_session: dict[str, Any] | None = None
            with sessions.finalization_gate(key):
                guard_after = sessions.snapshot_sync_guard(key)
                if (
                    guard_after["closing"]
                    or guard_after["active"]
                    or guard_after["deleting"]
                    or guard_after["settling"]
                    or (guard_after.get("rebinding") and not allow_rebinding)
                    or guard_after["gen"] != guard_before["gen"]
                    or guard_after["del_gen"] != guard_before["del_gen"]
                ):
                    return _result("skipped_busy")
                if dsh.has_active_turn_for_session(dsh_id):
                    return _result("skipped_busy")

                latest = store.get_session_sync_state(key)
                if latest is None or store.is_pending_dsh_forget(key) or store.is_pending_dsh_forget(dsh_id):
                    return _result("not_found")
                if (
                    latest["dsh_created_at"],
                    latest["last_dsh_seq"],
                    latest["target_kind"],
                    latest["target_id"],
                ) != (
                    session["dsh_created_at"],
                    session["last_dsh_seq"],
                    session["target_kind"],
                    session["target_id"],
                ):
                    return _result("skipped_busy")

                try:
                    existing_rows = _load_recent_exchanges_strict(self.runtime.root, key)
                except (OSError, ValueError) as exc:
                    log.warning("Skipping sync for %s due to unreadable recent.json (%s)", key, type(exc).__name__)
                    return _result("skipped_busy")

                merged = merge_synced_turns(
                    existing_rows,
                    raw_turns,
                    dsh_session_id=dsh_id,
                    dsh_created_at=resp_created_at,
                    session_last_dsh_seq=session["last_dsh_seq"],
                    epoch_reset=epoch_reset,
                    truncated=truncated,
                    skipped_turns=skipped_turns,
                    force=force,
                    workspace=latest["workspace"],
                    target=latest.get("target"),
                    extra_secrets=(dsh.bridge_token,),
                )
                if merged.changed:
                    _write_recent_exchanges(self.runtime.root, key, merged.rows)

                updated_session = store.commit_session_sync(
                    key,
                    dsh_created_at=resp_created_at,
                    last_dsh_seq=resp_cursor,
                    epoch_reset=epoch_reset,
                    added_count=merged.added_count,
                    upgraded_count=len(merged.upgraded_ids),
                    preview=merged.latest_preview,
                    title=merged.first_title,
                )

            # ── Post-Commit (ZERO locks held) ──
            with self._lock:
                self._last_kick[key] = (conn_gen, self._clock())

            assert merged is not None
            upgraded_count = len(merged.upgraded_ids)
            if merged.added_count > 0 or upgraded_count > 0:
                _publish_sse(
                    self.runtime,
                    "exchange",
                    {
                        "session_key": key,
                        "phase": "synced",
                        "added_count": merged.added_count,
                        "upgraded_ids": list(merged.upgraded_ids),
                        "in_progress": in_progress,
                    },
                    key=key,
                )
                _publish_session_updated(self.runtime, key, updated_session)

            if in_progress and not dsh.has_active_turn_for_session(dsh_id):
                self._schedule_followup(key, _followup_idx, conn_gen)
            elif not in_progress:
                self.cancel_followup(key)

            final_status = (
                "epoch_reset"
                if epoch_reset
                else ("synced" if (merged.added_count > 0 or upgraded_count > 0) else "up_to_date")
            )
            return _result(
                final_status,
                synced=bool(merged.added_count > 0 or upgraded_count > 0 or epoch_reset),
                added_count=merged.added_count,
                upgraded_count=upgraded_count,
                in_progress=in_progress,
            )
        finally:
            with self._lock:
                self._in_flight.discard(key)
