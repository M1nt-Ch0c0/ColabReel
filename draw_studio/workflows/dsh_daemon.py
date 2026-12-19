"""Manage the authenticated reverse WebSocket bridge to host DSH instances."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import concurrent.futures
from dataclasses import dataclass
from datetime import datetime, timezone
import hmac
import io
import json
import logging
import os
import queue
import re
import secrets
import threading
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
from urllib.parse import urljoin

from fastapi import WebSocket, WebSocketDisconnect

from ..errors import LlmError
from ..logs import redact_secrets
from .agent_bridge import ToolBridge, tool_event
from .agent_tools import TOOL_LABELS, TOOLS, tool_meta
from .harness_errors import HarnessError, host_disconnected_error
from .session_targets import opt_nonneg_int
from .workbench_prompt import workbench_skills_payload, workbench_system_prompt

log = logging.getLogger(__name__)
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MAX_BRIDGE_IMAGES_BYTES = 10 * 1024 * 1024
HELLO_TIMEOUT_SECONDS = 10.0
# Host turns: allowed silence between host events, and the absolute cap for one turn.
TURN_IDLE_SECONDS = 180.0
TURN_MAX_SECONDS = 1800.0
# Hosts get a slightly later hard cap so the studio always stops the turn first with a valid cancel.
HOST_DEADLINE_MARGIN_SECONDS = 30.0
RECONNECT_GRACE_S = 15.0
REATTACH_CONFIRM_S = 5.0
RECONNECT_SYNC_SETTLE_S = 1.5
MAX_DISCONNECTED_KEYS = 32
MIN_PLUGIN_VERSION = "1.7.0"
MAX_ACTIVE_HOST_TURNS = 64
TURN_ID_HEX_RE = re.compile(r"^[a-f0-9]{32}$")
_SEMVER_RE = re.compile(r"^v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:-([0-9A-Za-z.-]{1,32}))?(?:\+[0-9A-Za-z.-]{1,32})?$")
_DSH_META_FIELDS = ("dsh_created_at", "dsh_start_seq", "dsh_end_seq", "dsh_turn")


def _extract_dsh_meta(source: object, target: dict[str, int]) -> None:
    if not isinstance(source, dict):
        return
    for key in _DSH_META_FIELDS:
        val = opt_nonneg_int(source.get(key))
        if val is not None:
            target[key] = val


def _parse_semver(version: str | None) -> tuple[int, int, int, int] | None:
    if not isinstance(version, str) or len(version) > 64:
        return None
    match = _SEMVER_RE.fullmatch(version.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)), 0 if match.group(4) else 1)


def is_plugin_outdated(plugin_version: str | None, *, min_version: str = MIN_PLUGIN_VERSION) -> bool:
    raw = str(plugin_version or "").strip()
    if not raw:
        return True
    cur, req = _parse_semver(raw), _parse_semver(min_version)
    return cur < req if (cur is not None and req is not None) else False


def _disconnect_error(mid_turn: bool = False, msg: str | None = None) -> HarnessError:
    if not mid_turn and not msg:
        return host_disconnected_error()
    reason = "mid_turn_disconnect" if mid_turn else "host_disconnected"
    default = "本轮连接中断，请重试" if mid_turn else "助手端还没连上"
    return HarnessError("host_disconnected", message=msg or default, details={"reason": reason})


@dataclass(slots=True)
class _ActiveTurn:
    req_id: str
    session_id: str
    turn_id: str
    ws: WebSocket | None
    fut: concurrent.futures.Future
    ev_queue: queue.Queue
    host_profile: str
    host_pid: int | None
    token_gen: int


@dataclass(slots=True)
class _HostTurnStream:
    session_id: str
    turn_id: str
    ws: WebSocket | None
    ev_queue: queue.Queue
    ready_event: threading.Event
    cancel: threading.Event
    dropped: threading.Event
    host_profile: str
    host_pid: int | None
    token_gen: int
    started_event: dict
    last_seq: int = -1
    finished: bool = False


def _same_host(turn: _ActiveTurn | _HostTurnStream, host_meta: dict) -> bool:
    new_pid = host_meta.get("pid")
    if turn.host_pid is not None and new_pid is not None:
        return turn.host_pid == new_pid
    new_profile = str(host_meta.get("host_profile") or "")
    return turn.host_profile == new_profile if (turn.host_profile and new_profile) else True


def _ensure_not_in_event_loop(method: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(f"{method} must run in a worker thread, not an asyncio event loop")


class TurnDeadline:
    """Idle deadline with an optional absolute cap for one host turn.

    ``timeout_seconds`` is the allowed silence between host events: ``touch()`` re-arms it and
    open tool calls (``tool_started``/``tool_finished``) suspend it. ``max_seconds`` caps the
    whole turn regardless of activity. Waiting on interactive questions or host approvals pauses both clocks.
    Without ``touch()`` or ``max_seconds`` it behaves as a single fixed deadline.
    """

    def __init__(
        self,
        timeout_seconds: float,
        *,
        grace_seconds: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
        max_seconds: float | None = None,
    ) -> None:
        self._clock = clock
        self._idle = max(0.1, float(timeout_seconds))
        self._grace = max(0.0, float(grace_seconds))
        now = clock()
        self.started_at = now
        self._deadline = now + self._idle + self._grace
        self._max_deadline = (
            None if max_seconds is None else now + max(self._idle, float(max_seconds)) + self._grace
        )
        self._paused_at: float | None = None
        self._open_tools: set[str] = set()

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    @property
    def open_tools(self) -> int:
        return len(self._open_tools)

    def pause(self) -> None:
        if self._paused_at is None:
            self._paused_at = self._clock()

    def resume(self) -> None:
        if self._paused_at is not None:
            paused_for = max(0.0, self._clock() - self._paused_at)
            self._deadline += paused_for
            if self._max_deadline is not None:
                self._max_deadline += paused_for
            self._paused_at = None

    def touch(self) -> None:
        """Record host activity: re-arm the idle window (never shortens it)."""
        if self._paused_at is None:
            self._deadline = max(self._deadline, self._clock() + self._idle + self._grace)

    def tool_started(self, call_id: str) -> None:
        self._open_tools.add(call_id)
        self.touch()

    def tool_finished(self, call_id: str) -> None:
        self._open_tools.discard(call_id)
        self.touch()

    def _effective(self) -> float:
        idle = float("inf") if self._open_tools else self._deadline
        return min(idle, self._max_deadline) if self._max_deadline is not None else idle

    def remaining(self) -> float:
        now = self._paused_at if self._paused_at is not None else self._clock()
        left = self._effective() - now
        return max(0.0, left) if self._paused_at is not None else left

    def expired(self) -> bool:
        return not self.paused and self._clock() >= self._effective()

    def reason(self) -> str:
        """Which limit tripped: ``max`` for the absolute cap, otherwise ``idle``."""
        if self._max_deadline is not None and self._clock() >= self._max_deadline:
            return "max"
        return "idle"

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self.started_at)


def _normalize_vision_bytes(raw: bytes, *, max_side: int = 1024, quality: int = 85) -> bytes:
    """Resize/re-encode vision references as compact JPEG so bridge payloads stay bounded."""
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(raw))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()
    except (OSError, ValueError, SyntaxError):
        return raw


def _prepare_bridge_images(images: list[tuple[str, bytes]]) -> list[dict]:
    """Normalize reference images and enforce an aggregate size budget below the 16 MiB bridge cap."""
    normalized = [(label, _normalize_vision_bytes(blob, max_side=1024, quality=85)) for label, blob in images]
    if sum(len(blob) for _, blob in normalized) > MAX_BRIDGE_IMAGES_BYTES:
        normalized = [(label, _normalize_vision_bytes(blob, max_side=768, quality=72)) for label, blob in images]
    if sum(len(blob) for _, blob in normalized) > MAX_BRIDGE_IMAGES_BYTES:
        raise LlmError(400, "参考图总大小超出改写请求限制，请减少图片数量或缩小尺寸")
    return [
        {"label": label, "data_b64": base64.b64encode(blob).decode("ascii")}
        for label, blob in normalized
    ]


def tools_payload() -> list[dict]:
    """Return fixed-order Studio tool schemas with optional bridge metadata for the plugin."""
    payload: list[dict] = []
    for name, (desc, schema) in TOOLS.items():
        entry: dict = {"name": name, "description": desc, "parameters": schema}
        meta = tool_meta(name)
        bridge = meta.bridge_payload() if meta else {}
        if bridge:
            entry["bridge"] = bridge
        payload.append(entry)
    return payload


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _turn_error(code: str, message: str | None = None, *, has_images: bool = False) -> HarnessError:
    clean_msg = redact_secrets(str(message or "")).strip()[:400] or None
    if code == "host_disconnected":
        return _disconnect_error(True, clean_msg)
    if code == "question_expired":
        return HarnessError("revision_conflict", message="这个问题已结束，请查看最新回复", details={"reason": code})
    if code in {"session_archived", "session_blocked"}:
        default_msg = ("这段对话已在助手端归档，请取消归档或新建对话" if code == "session_archived"
                       else "助手端已阻止这段对话继续，请到助手端查看会话状态")
        return HarnessError("model_error", status=409, message=default_msg, details={"reason": code})
    if code == "turn_blocked":
        return HarnessError("model_error", status=409, message=clean_msg or "助手端阻止了这轮对话", details={"reason": code})
    if code in {"busy", "invalid_argument", "internal_error", "model_unconfigured", "turn_stopped", "turn_timeout"}:
        details = {"reason": clean_msg} if clean_msg and code == "invalid_argument" else None
        return HarnessError(code, message=clean_msg, details=details)  # type: ignore[arg-type]
    details: dict[str, object] = {}
    if code and code != "model_error":
        details["reason"] = code
    elif has_images:
        details["reason"] = "attachment_rejected"
    if clean_msg:
        return HarnessError("model_error", message=clean_msg, details=details)
    if code and code != "model_error":
        return HarnessError("model_error", message=f"模型请求失败（{code}）", details=details)
    if has_images:
        return HarnessError(
            "model_error",
            message="当前模型未回应或不支持图片附件，请切换支持视觉的模型后重试",
            details=details,
        )
    return HarnessError("model_error", details=details)


class DshBridge:
    """Own the authenticated reverse WebSocket bridge to an external host DSH instance."""

    def __init__(
        self, runtime, *, clock: Callable[[], float] = time.monotonic,
        reconnect_grace_seconds: float = RECONNECT_GRACE_S, reattach_confirm_seconds: float = REATTACH_CONFIRM_S,
        reconnect_sync_settle_seconds: float = RECONNECT_SYNC_SETTLE_S,
    ) -> None:
        self.runtime = runtime
        self.root = Path(runtime.root).resolve()
        self.enabled = os.environ.get("QP_DSH_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
        self._clock = clock
        self._reconnect_grace_seconds = max(0.0, float(reconnect_grace_seconds))
        self._reattach_confirm_seconds = max(0.0, float(reattach_confirm_seconds))
        self._reconnect_sync_settle_seconds = max(0.0, float(reconnect_sync_settle_seconds))
        self._lock = threading.RLock()
        self._rotate_lock = threading.Lock()
        self._token_path = self.root / "private" / "dsh-bridge.json"
        self._bridge_token = self._load_or_create_token()
        self._token_generation: int = 0
        self._conn_gen: int = 0
        self._connected_at_mono: float = 0.0
        self._reconnect_skip_dsh_ids: set[str] = set()
        self._disconnected_keys: OrderedDict[str, None] = OrderedDict()

        self._bridge = ToolBridge(runtime=self.runtime)

        self._ws: WebSocket | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._host_meta: dict = {}
        self._host_status: dict = {}
        self._host_approval: dict | None = None
        self._last_error: str = ""
        self._closing = False

        self._pending_rpcs: dict[str, tuple[WebSocket | None, concurrent.futures.Future]] = {}
        self._stream_queues: dict[str, tuple[WebSocket | None, queue.Queue]] = {}
        self._active_turns: dict[str, _ActiveTurn] = {}
        self._host_turns: dict[tuple[str, str], _HostTurnStream] = {}
        self._pending_stops: set[tuple[str, str | None]] = set()
        self._inbound_rpc_cancels: dict[tuple[WebSocket, str], threading.Event] = {}
        self._questions: dict[tuple[str, str, str], tuple[WebSocket | None, bool]] = {}
        self._bg_tasks: set[asyncio.Task] = set()

    def _publish_host_status(self) -> None:
        events = getattr(self.runtime, "events", None)
        if events is None:
            return
        try:
            events.publish("host", self.status(wait=False), key="dsh")
        except Exception:
            log.debug("Failed to publish SSE host event", exc_info=True)

    def has_capability(self, cap: str) -> bool:
        with self._lock:
            if self._ws is None:
                return False
            caps = self._host_meta.get("capabilities")
            return bool(isinstance(caps, dict) and caps.get(cap))

    def conn_state(self) -> tuple[bool, bool, int, float, frozenset[str]]:
        """Atomically snapshot ``(connected, has_session_sync, conn_gen, connected_at, skip_dsh_ids)``."""
        with self._lock:
            is_conn = self._ws is not None and self.enabled and not self._closing
            caps = self._host_meta.get("capabilities") if is_conn else None
            has_sync = bool(isinstance(caps, dict) and caps.get("session_sync"))
            return (
                is_conn,
                has_sync,
                self._conn_gen,
                self._connected_at_mono,
                frozenset(self._reconnect_skip_dsh_ids),
            )

    def is_in_reconnect_settle(self, dsh_session_id: str) -> bool:
        if not dsh_session_id:
            return False
        with self._lock:
            if self._ws is None or self._reconnect_sync_settle_seconds <= 0:
                return False
            if dsh_session_id not in self._reconnect_skip_dsh_ids:
                return False
            return (self._clock() - self._connected_at_mono) < self._reconnect_sync_settle_seconds

    def has_active_turn_for_session(self, dsh_session_id: str) -> bool:
        """Return True iff any outbound Studio turn or inbound host turn is active/unsettled on ``dsh_session_id``."""
        if not dsh_session_id:
            return False
        with self._lock:
            if any(t.session_id == dsh_session_id for t in self._active_turns.values()):
                return True
            if any(ht.session_id == dsh_session_id and not ht.dropped.is_set() for ht in self._host_turns.values()):
                return True
            return False

    def record_disconnected_session(self, key: str) -> None:
        clean = str(key or "").strip()
        if not clean:
            return
        with self._lock:
            self._disconnected_keys[clean] = None
            self._disconnected_keys.move_to_end(clean)
            while len(self._disconnected_keys) > MAX_DISCONNECTED_KEYS:
                self._disconnected_keys.popitem(last=False)

    def take_disconnected_sessions(self) -> list[str]:
        with self._lock:
            keys = list(reversed(self._disconnected_keys.keys()))
            self._disconnected_keys.clear()
            return keys

    def _load_or_create_token(self) -> str:
        env_token = (os.environ.get("QP_DSH_BRIDGE_TOKEN") or "").strip()
        if env_token:
            return env_token
        try:
            if self._token_path.is_file():
                data = json.loads(self._token_path.read_text(encoding="utf-8"))
                tok = str(data.get("token") or "").strip()
                if tok:
                    return tok
        except (OSError, ValueError):
            log.debug("Could not read existing bridge token file")
        tok = secrets.token_urlsafe(24)
        self._save_token(tok)
        return tok

    def _save_token(self, token: str) -> None:
        _private_dir(self._token_path.parent)
        payload = json.dumps({"token": token, "updated_at": _now_iso()}, ensure_ascii=False)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._token_path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.chmod(temp_path, 0o600)
                os.replace(temp_path, self._token_path)
            finally:
                temp_path.unlink(missing_ok=True)

    @property
    def bridge_token(self) -> str:
        with self._lock:
            return self._bridge_token

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._ws is not None

    def rotate_token(self) -> dict:
        """Rotate the bridge pairing token, save atomically, and close any active host socket."""
        old_ws, old_loop = None, None
        with self._rotate_lock:
            new_token = secrets.token_urlsafe(24)
            self._save_token(new_token)
            with self._lock:
                self._bridge_token = new_token
                self._token_generation += 1
                old_ws = self._ws
                old_loop = self._loop
                self._ws = None
                self._ws_lock = None
                self._host_meta = {}
                self._host_status = {}
                self._host_approval = None
                self._last_error = ""
                self._pending_stops.clear()
        self._fail_socket_waiters(old_ws, permanent=True, include_detached=True)
        if old_ws is not None and old_loop is not None and not old_loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(old_ws.close(code=4001, reason="token rotated"), old_loop)
            except RuntimeError:
                log.debug("Bridge loop already closed during token rotation")
        status_snap = self.status(wait=False)
        self._publish_host_status()
        return status_snap

    def _drop_turn_locked(self, turn: _ActiveTurn) -> None:
        self._active_turns.pop(turn.req_id, None)
        self._pending_rpcs.pop(turn.req_id, None)
        self._stream_queues.pop(turn.req_id, None)
        for qk in [qk for qk in self._questions if qk[0] == turn.session_id and qk[1] == turn.turn_id]:
            self._questions.pop(qk, None)

    def _drop_host_turn_locked(self, ht: _HostTurnStream) -> None:
        self._host_turns.pop((ht.session_id, ht.turn_id), None)
        ht.dropped.set()
        for qk in [qk for qk in self._questions if qk[0] == ht.session_id and qk[1] == ht.turn_id]:
            self._questions.pop(qk, None)

    def drop_host_turn(self, session_id: str, turn_id: str) -> None:
        cleared_appr = False
        ht: _HostTurnStream | None = None
        with self._lock:
            ht = self._host_turns.pop((session_id, turn_id), None)
            if ht is not None:
                ht.dropped.set()
            for qk in [qk for qk in self._questions if qk[0] == session_id and qk[1] == turn_id]:
                self._questions.pop(qk, None)
            if isinstance(self._host_approval, dict) and self._host_approval.get("turn_id") == turn_id:
                self._host_approval = None
                cleared_appr = True
        if ht is not None:
            ht.ready_event.set()
        if cleared_appr:
            self._publish_host_status()

    def wait_host_turn_ready(
        self, session_id: str, *, cancel: threading.Event | None = None, timeout: float = 20.0,
    ) -> None:
        """Wait outside locks for any initializing projected host turn on `session_id` to bind EditorTools."""
        if not session_id:
            return
        deadline = self._clock() + max(0.0, float(timeout))
        while True:
            if cancel is not None and cancel.is_set():
                return
            with self._lock:
                pending = next(
                    (
                        ht for ht in self._host_turns.values()
                        if ht.session_id == session_id and not ht.ready_event.is_set()
                    ),
                    None,
                )
            if pending is None or pending.cancel.is_set() or pending.dropped.is_set():
                return
            remaining = deadline - self._clock()
            if remaining <= 0:
                return
            pending.ready_event.wait(timeout=min(0.05, remaining))

    def _fail_socket_waiters(
        self, target_ws: WebSocket | None, *, permanent: bool = False, include_detached: bool = False,
    ) -> None:
        rpc_items: list[tuple[concurrent.futures.Future, bool]] = []
        queue_notices: list[tuple[queue.Queue, dict]] = []
        ready_events: list[threading.Event] = []
        with self._lock:
            now = self._clock()
            matched = [
                t for t in self._active_turns.values()
                if (target_ws is not None and t.ws is target_ws) or (include_detached and t.ws is None)
            ]
            turn_ids = {t.req_id for t in matched}
            allow_grace = (not permanent) and (not self._closing) and self._reconnect_grace_seconds > 0
            for turn in matched:
                if turn.fut.done():
                    self._drop_turn_locked(turn)
                    queue_notices.append((turn.ev_queue, {"_bridge_response_ready": True}))
                    continue
                has_q = any(qk[0] == turn.session_id and qk[1] == turn.turn_id for qk in self._questions)
                if allow_grace and not has_q:
                    turn.ws = None
                    if turn.req_id in self._pending_rpcs:
                        self._pending_rpcs[turn.req_id] = (None, turn.fut)
                    if turn.req_id in self._stream_queues:
                        self._stream_queues[turn.req_id] = (None, turn.ev_queue)
                    queue_notices.append((turn.ev_queue, {"_bridge_blip": True, "at": now}))
                else:
                    self._drop_turn_locked(turn)
                    rpc_items.append((turn.fut, True))
                    queue_notices.append((turn.ev_queue, {"_bridge_disconnected": True, "permanent": True}))
            matched_host = [
                ht for ht in self._host_turns.values()
                if (target_ws is not None and ht.ws is target_ws) or (include_detached and ht.ws is None)
            ]
            for ht in matched_host:
                if ht.finished and not self._closing:
                    ht.ws = None
                    continue
                has_q = any(qk[0] == ht.session_id and qk[1] == ht.turn_id for qk in self._questions)
                if allow_grace and not has_q:
                    ht.ws = None
                    queue_notices.append((ht.ev_queue, {"_bridge_blip": True, "at": now}))
                else:
                    self._drop_host_turn_locked(ht)
                    ready_events.append(ht.ready_event)
                    queue_notices.append((ht.ev_queue, {"_bridge_disconnected": True, "permanent": True}))
            if target_ws is not None:
                for rid, (sock, fut) in list(self._pending_rpcs.items()):
                    if sock is target_ws and rid not in turn_ids:
                        self._pending_rpcs.pop(rid, None)
                        rpc_items.append((fut, False))
                for rid, (sock, q) in list(self._stream_queues.items()):
                    if sock is target_ws and rid not in turn_ids:
                        self._stream_queues.pop(rid, None)
                        queue_notices.append((q, {"_bridge_disconnected": True, "permanent": True}))
                for key in [k for k in self._inbound_rpc_cancels if k[0] is target_ws]:
                    self._inbound_rpc_cancels.pop(key).set()
                for qkey in [qk for qk, (sock, _) in self._questions.items() if sock is target_ws]:
                    self._questions.pop(qkey, None)
        for ev in ready_events:
            ev.set()
        for fut, is_turn in rpc_items:
            if not fut.done():
                fut.set_exception(_disconnect_error(True) if is_turn else host_disconnected_error())
        for q, payload in queue_notices:
            q.put(payload)

    async def _send_json(self, websocket: WebSocket, send_lock: asyncio.Lock, payload: dict) -> None:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        async with send_lock:
            await websocket.send_text(text)

    async def _safe_close(self, websocket: WebSocket, *, code: int, reason: str) -> None:
        try:
            await websocket.close(code=code, reason=reason)
        except (WebSocketDisconnect, RuntimeError, OSError):
            log.debug("WebSocket already closed (%s)", reason)

    async def _handle_inbound_rpc(self, websocket: WebSocket, send_lock: asyncio.Lock, msg: dict,
                                  rpc_cancel: threading.Event) -> None:
        req_id = msg.get("req_id")
        path = msg.get("path")
        body = msg.get("body")
        if not isinstance(req_id, str) or not req_id:
            return
        tool_name = body.get("name") if (path == "/tool" and isinstance(body, dict) and isinstance(body.get("name"), str)) else ""
        meta = tool_meta(tool_name) if tool_name else None
        try:
            if meta is not None and meta.requires_prompt_chat:
                with self._lock:
                    supports_chat = self._host_status.get("prompt_chat")
                if not supports_chat:
                    raise HarnessError("plugin_unavailable", message="请更新助手端 ColabReel 插件以在当前对话内改写")
            result = await asyncio.to_thread(
                self._bridge.handle,
                path,
                body if isinstance(body, dict) else {},
                cancel=rpc_cancel,
            )
            if meta is not None and meta.inject_media_url and isinstance(result, dict) and "download_path" in result:
                base = websocket.base_url.replace(scheme="https" if websocket.url.scheme == "wss" else "http")
                result["media_url"] = urljoin(str(base), result["download_path"])
            reply = {"type": "rpc_from_studio", "req_id": req_id, "ok": True, "result": result}
        except HarnessError as exc:
            reply = {"type": "rpc_from_studio", "req_id": req_id, "ok": False, "error": exc.body()}
        except Exception as exc:
            reply = {
                "type": "rpc_from_studio",
                "req_id": req_id,
                "ok": False,
                "error": {"code": "internal_error", "error": redact_secrets(str(exc))},
            }
        finally:
            with self._lock:
                self._inbound_rpc_cancels.pop((websocket, req_id), None)
        if rpc_cancel.is_set():
            return
        try:
            await self._send_json(websocket, send_lock, reply)
        except (WebSocketDisconnect, RuntimeError, OSError):
            log.debug("Failed to send inbound RPC reply %s (socket closed)", req_id)

    async def handle_websocket(self, websocket: WebSocket) -> None:
        """Accept and serve an authenticated host DSH WebSocket bridge connection."""
        if not self.enabled:
            await websocket.close(code=1008, reason="bridge disabled")
            return
        await websocket.accept()
        send_lock = asyncio.Lock()
        registered = False
        old_ws: WebSocket | None = None
        old_loop: asyncio.AbstractEventLoop | None = None
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=HELLO_TIMEOUT_SECONDS)
            hello = json.loads(raw)
        except (TimeoutError, ValueError, WebSocketDisconnect):
            await self._safe_close(websocket, code=4401, reason="invalid handshake")
            return

        if not isinstance(hello, dict) or hello.get("type") != "hello":
            await self._safe_close(websocket, code=4401, reason="expected hello")
            return

        provided = str(hello.get("token") or "")
        with self._lock:
            expected = self._bridge_token
            verified_gen = self._token_generation
        if not expected or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            try:
                await self._send_json(websocket, send_lock, {"type": "hello_ack", "ok": False, "error": "invalid token"})
            except (WebSocketDisconnect, RuntimeError, OSError):
                log.debug("Socket closed before invalid-token ack")
            await self._safe_close(websocket, code=4401, reason="invalid token")
            return

        if hello.get("probe"):
            try:
                await self._send_json(websocket, send_lock, {"type": "hello_ack", "ok": True})
            except (WebSocketDisconnect, RuntimeError, OSError):
                log.debug("Socket closed before probe ack")
            await self._safe_close(websocket, code=1000, reason="probe ok")
            return

        loop = asyncio.get_running_loop()
        status_snapshot = hello.get("status") if isinstance(hello.get("status"), dict) else {}
        raw_caps = hello.get("capabilities")
        capabilities = {
            str(k): bool(v)
            for k, v in raw_caps.items()
            if isinstance(k, str)
        } if isinstance(raw_caps, dict) else {}
        host_meta = {
            "host_profile": str(hello.get("host_profile") or status_snapshot.get("host_profile") or "web"),
            "host_version": str(hello.get("host_version") or status_snapshot.get("host_version") or ""),
            "plugin_version": str(hello.get("plugin_version") or status_snapshot.get("plugin_version") or ""),
            "pid": hello.get("pid") or status_snapshot.get("pid"),
            "web_url": hello.get("web_url") if hello.get("web_url") is not None else status_snapshot.get("web_url"),
            "capabilities": capabilities,
            "connected_at": _now_iso(),
        }

        raw_active = hello.get("active_req_ids")
        active_req_ids = {x for x in raw_active if isinstance(x, str) and x} if isinstance(raw_active, list) else None
        raw_active_host = hello.get("active_host_turns")
        active_host_keys = (
            {
                (str(item["session_id"]), str(item["turn_id"]))
                for item in raw_active_host
                if isinstance(item, dict)
                and isinstance(item.get("session_id"), str) and item["session_id"]
                and isinstance(item.get("turn_id"), str) and item["turn_id"]
            }
            if isinstance(raw_active_host, list)
            else None
        )
        stale_token = closing = False
        rebound_hints, rebound_host_hints, rebound_notices = [], [], []
        dropped_turns, dropped_host_turns, pending_stops = [], [], []
        conn_gen = 0
        skip_dsh_ids: set[str] = set()
        with self._lock:
            if self._closing:
                closing = True
            elif (
                self._token_generation != verified_gen
                or not hmac.compare_digest(provided.encode("utf-8"), self._bridge_token.encode("utf-8"))
            ):
                stale_token = True
            else:
                old_ws = self._ws
                old_loop = self._loop
                self._ws = websocket
                self._ws_lock = send_lock
                self._loop = loop
                self._host_meta = host_meta
                self._host_status = status_snapshot
                self._host_approval = None
                self._last_error = ""
                registered = True
                now = self._clock()
                self._conn_gen += 1
                conn_gen = self._conn_gen
                self._connected_at_mono = now
                rebound_sessions: set[str] = set()
                for turn in list(self._active_turns.values()):
                    if turn.ws is not None and turn.ws is not old_ws:
                        continue
                    if turn.fut.done():
                        self._drop_turn_locked(turn)
                        rebound_notices.append((turn.ev_queue, {"_bridge_response_ready": True}))
                        continue
                    has_q = any(qk[0] == turn.session_id and qk[1] == turn.turn_id for qk in self._questions)
                    same = _same_host(turn, host_meta) and turn.token_gen == self._token_generation
                    missing = active_req_ids is not None and turn.req_id not in active_req_ids
                    if has_q or not same or missing or self._reconnect_grace_seconds <= 0:
                        self._drop_turn_locked(turn)
                        dropped_turns.append((turn.fut, turn.ev_queue))
                        continue
                    turn.ws = websocket
                    if turn.req_id in self._pending_rpcs:
                        self._pending_rpcs[turn.req_id] = (websocket, turn.fut)
                    if turn.req_id in self._stream_queues:
                        self._stream_queues[turn.req_id] = (websocket, turn.ev_queue)
                    confirmed = active_req_ids is not None and turn.req_id in active_req_ids
                    rebound_sessions.add(turn.session_id)
                    rebound_hints.append({"req_id": turn.req_id, "session_id": turn.session_id, "turn_id": turn.turn_id})
                    rebound_notices.append((turn.ev_queue, {"_bridge_reconnected": True, "confirmed": confirmed, "at": now}))
                for ht in list(self._host_turns.values()):
                    if ht.ws is not None and ht.ws is not old_ws:
                        continue
                    if ht.finished:
                        ht.ws = None
                        continue
                    has_q = any(qk[0] == ht.session_id and qk[1] == ht.turn_id for qk in self._questions)
                    same = _same_host(ht, host_meta) and ht.token_gen == self._token_generation
                    key_pair = (ht.session_id, ht.turn_id)
                    missing = active_host_keys is not None and key_pair not in active_host_keys
                    if has_q or not same or missing or self._reconnect_grace_seconds <= 0:
                        self._drop_host_turn_locked(ht)
                        dropped_host_turns.append((ht.ready_event, ht.ev_queue))
                        continue
                    ht.ws = websocket
                    confirmed = active_host_keys is not None and key_pair in active_host_keys
                    rebound_sessions.add(ht.session_id)
                    rebound_host_hints.append({"session_id": ht.session_id, "turn_id": ht.turn_id})
                    rebound_notices.append((ht.ev_queue, {"_bridge_reconnected": True, "confirmed": confirmed, "at": now}))
                skip_dsh_ids = set(rebound_sessions)
                if active_host_keys:
                    skip_dsh_ids.update(sid for sid, _ in active_host_keys)
                self._reconnect_skip_dsh_ids = set(skip_dsh_ids)
                if self._pending_stops:
                    pending_stops = [
                        (sid, tid) for sid, tid in self._pending_stops
                        if (tid and capabilities.get("targeted_stop"))
                        or (sid not in rebound_sessions and not any(key[0] == sid for key in active_host_keys or ()))
                    ]
                    self._pending_stops.clear()

        if closing:
            await self._safe_close(websocket, code=1001, reason="server shutting down")
            return
        if stale_token:
            try:
                await self._send_json(websocket, send_lock, {"type": "hello_ack", "ok": False, "error": "invalid token"})
            except (WebSocketDisconnect, RuntimeError, OSError):
                log.debug("Socket closed before stale-token ack")
            await self._safe_close(websocket, code=4401, reason="token rotated")
            return

        if is_plugin_outdated(host_meta["plugin_version"]):
            log.warning("Host bridge plugin version %r < %s", host_meta["plugin_version"] or "(missing)", MIN_PLUGIN_VERSION)
        for fut, ev_q in dropped_turns:
            if not fut.done():
                fut.set_exception(_disconnect_error(True))
            ev_q.put({"_bridge_disconnected": True, "permanent": True})
        for ready_ev, ev_q in dropped_host_turns:
            ready_ev.set()
            ev_q.put({"_bridge_disconnected": True, "permanent": True})
        for ev_q, notice in rebound_notices:
            ev_q.put(notice)

        if old_ws is not None and old_ws is not websocket:
            self._fail_socket_waiters(old_ws, permanent=True)
            if old_loop is not None and not old_loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(old_ws.close(code=4001, reason="superseded"), old_loop)
                except RuntimeError:
                    log.debug("Previous bridge loop closed while superseding socket")

        try:
            ack: dict = {
                "type": "hello_ack",
                "ok": True,
                "tools": tools_payload(),
                "system_prompt": workbench_system_prompt(),
                "skills": workbench_skills_payload(),
                "min_plugin_version": MIN_PLUGIN_VERSION,
            }
            if rebound_hints:
                ack["active_turns"] = rebound_hints
            if rebound_host_hints:
                ack["active_host_turns"] = rebound_host_hints
            await self._send_json(websocket, send_lock, ack)
            self._publish_host_status()
            for sid, tid in pending_stops:
                await self._send_json(websocket, send_lock, {
                    "type": "request", "req_id": uuid.uuid4().hex, "op": "stop",
                    "payload": {"session_id": sid, **({"turn_id": tid} if tid else {})},
                })
            hk_task = asyncio.create_task(
                self._post_connect_housekeeping(websocket, conn_gen, frozenset(skip_dsh_ids))
            )
            self._bg_tasks.add(hk_task)
            hk_task.add_done_callback(self._bg_tasks.discard)
            while True:
                raw_msg = await websocket.receive_text()
                try:
                    msg = json.loads(raw_msg)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "ping":
                    await self._send_json(websocket, send_lock, {"type": "pong", "ts": msg.get("ts")})
                elif mtype == "pong":
                    continue
                elif mtype == "status_update":
                    snap = msg.get("status")
                    if isinstance(snap, dict):
                        updated = False
                        with self._lock:
                            if self._ws is websocket:
                                self._host_status = snap
                                if snap.get("web_url") is not None:
                                    self._host_meta["web_url"] = snap.get("web_url")
                                if snap.get("host_profile"):
                                    self._host_meta["host_profile"] = str(snap["host_profile"])
                                if snap.get("plugin_version"):
                                    self._host_meta["plugin_version"] = str(snap["plugin_version"])
                                updated = True
                        if updated:
                            self._publish_host_status()
                elif mtype == "stream":
                    req_id = msg.get("req_id")
                    event = msg.get("event")
                    if isinstance(req_id, str) and isinstance(event, dict):
                        with self._lock:
                            entry = self._stream_queues.get(req_id)
                        if entry is not None and entry[0] is websocket:
                            entry[1].put(event)
                elif mtype == "host_turn":
                    self._handle_inbound_host_turn(websocket, msg)
                elif mtype == "response":
                    req_id = msg.get("req_id")
                    if isinstance(req_id, str):
                        matched, turn_q = None, None
                        with self._lock:
                            entry = self._pending_rpcs.get(req_id)
                            if entry is not None and entry[0] is websocket:
                                self._pending_rpcs.pop(req_id, None)
                                matched = entry
                                turn = self._active_turns.get(req_id)
                                if turn is not None and turn.ws is websocket:
                                    turn_q = turn.ev_queue
                        if matched is not None and not matched[1].done():
                            matched[1].set_result(msg)
                            if turn_q is not None:
                                turn_q.put({"_bridge_response_ready": True})
                elif mtype == "rpc_to_studio":
                    req_id = msg.get("req_id")
                    if not isinstance(req_id, str) or not req_id:
                        continue
                    rpc_cancel = threading.Event()
                    with self._lock:
                        if self._ws is not websocket or (websocket, req_id) in self._inbound_rpc_cancels:
                            continue
                        self._inbound_rpc_cancels[(websocket, req_id)] = rpc_cancel
                    task = asyncio.create_task(self._handle_inbound_rpc(websocket, send_lock, msg, rpc_cancel))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
                elif mtype == "rpc_cancel":
                    req_id = msg.get("req_id")
                    if isinstance(req_id, str):
                        with self._lock:
                            event = self._inbound_rpc_cancels.get((websocket, req_id))
                        if event is not None:
                            event.set()
        except WebSocketDisconnect:
            log.debug("Host bridge WebSocket disconnected")
        except Exception as exc:
            log.debug("Host bridge WebSocket loop terminated: %s", type(exc).__name__)
        finally:
            if registered:
                cleared = False
                permanent = False
                with self._lock:
                    if self._ws is websocket:
                        self._ws = None
                        self._ws_lock = None
                        self._host_meta = {}
                        self._host_status = {}
                        self._host_approval = None
                        self._reconnect_skip_dsh_ids.clear()
                        cleared = True
                    permanent = self._closing or not cleared
                self._fail_socket_waiters(websocket, permanent=permanent)
                if cleared:
                    session_sync = getattr(self.runtime, "session_sync", None)
                    if session_sync is not None and callable(getattr(session_sync, "on_host_disconnected", None)):
                        session_sync.on_host_disconnected()
                    self._publish_host_status()

    async def _post_connect_housekeeping(
        self,
        websocket: WebSocket,
        conn_gen: int,
        skip_dsh_ids: frozenset[str],
    ) -> None:
        """Wait settle window after hello_ack, flush pending_dsh_forgets FIRST, then kick warm sync sweep."""
        try:
            settle_s = self._reconnect_sync_settle_seconds
            if settle_s > 0:
                await asyncio.sleep(settle_s)
            with self._lock:
                if self._closing or self._ws is not websocket or self._conn_gen != conn_gen:
                    return
            await asyncio.to_thread(self._run_post_connect_sync, websocket, conn_gen, skip_dsh_ids)
        except asyncio.CancelledError:
            return
        except Exception:
            log.debug("Post-connect housekeeping failed", exc_info=True)

    def _run_post_connect_sync(
        self,
        websocket: WebSocket,
        conn_gen: int,
        skip_dsh_ids: frozenset[str],
    ) -> None:
        store = getattr(self.runtime, "harness_store", None)
        if store is not None and callable(getattr(store, "list_pending_dsh_forgets", None)):
            try:
                pending = store.list_pending_dsh_forgets(limit=256)
            except Exception:
                pending = []
            for sid in pending:
                with self._lock:
                    if self._closing or self._ws is not websocket or self._conn_gen != conn_gen:
                        return
                try:
                    if store.resolve_session_by_dsh_id(sid) is not None:
                        store.clear_pending_dsh_forget(sid)
                        continue
                except Exception:
                    continue
                self.forget(sid)

        with self._lock:
            if self._closing or self._ws is not websocket or self._conn_gen != conn_gen:
                return
            caps = self._host_meta.get("capabilities")
            has_sync = bool(isinstance(caps, dict) and caps.get("session_sync"))
        if not has_sync:
            return
        session_sync = getattr(self.runtime, "session_sync", None)
        if session_sync is not None and callable(getattr(session_sync, "on_host_connected", None)):
            session_sync.on_host_connected(conn_gen, skip_dsh_ids)

    def _call_ws(
        self,
        op: str,
        payload: dict,
        *,
        timeout: float = 30.0,
        stream_queue: queue.Queue | None = None,
        owner: WebSocket | None = None,
        cancel: threading.Event | None = None,
    ) -> dict:
        _ensure_not_in_event_loop("DshBridge._call_ws")
        if not self.enabled:
            raise host_disconnected_error()
        if cancel is not None and cancel.is_set():
            raise HarnessError("turn_stopped")
        with self._lock:
            ws = self._ws
            if owner is not None and ws is not owner:
                raise _turn_error("question_expired")
            send_lock = self._ws_lock
            loop = self._loop
        if ws is None or send_lock is None or loop is None or loop.is_closed():
            raise host_disconnected_error()

        req_id = uuid.uuid4().hex
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._ws is not ws:
                raise host_disconnected_error()
            self._pending_rpcs[req_id] = (ws, fut)
            if stream_queue is not None:
                self._stream_queues[req_id] = (ws, stream_queue)

        def _send_cancel() -> None:
            if loop.is_closed():
                return
            try:
                asyncio.run_coroutine_threadsafe(
                    self._send_json(ws, send_lock, {"type": "cancel", "req_id": req_id}),
                    loop,
                )
            except RuntimeError:
                log.debug("Bridge loop closed before cancel frame sent")

        frame = {"type": "request", "req_id": req_id, "op": op, "payload": payload}
        try:
            send_fut = asyncio.run_coroutine_threadsafe(self._send_json(ws, send_lock, frame), loop)
            send_fut.result(timeout=min(10.0, max(1.0, float(timeout))))
            if cancel is None:
                return fut.result(timeout=float(timeout))
            deadline = self._clock() + float(timeout)
            while True:
                if cancel.is_set():
                    _send_cancel()
                    raise HarnessError("turn_stopped")
                remaining = deadline - self._clock()
                if remaining <= 0:
                    _send_cancel()
                    raise HarnessError("turn_timeout")
                try:
                    return fut.result(timeout=min(0.2, remaining))
                except concurrent.futures.TimeoutError:
                    continue
        except HarnessError:
            raise
        except concurrent.futures.TimeoutError as exc:
            _send_cancel()
            raise HarnessError("turn_timeout") from exc
        except Exception as exc:
            if not self.connected:
                raise host_disconnected_error() from exc
            raise HarnessError("model_error") from exc
        finally:
            with self._lock:
                self._pending_rpcs.pop(req_id, None)
                if stream_queue is not None:
                    self._stream_queues.pop(req_id, None)

    def ensure_started(self, timeout: float = 20.0) -> ToolBridge:
        del timeout
        if not self.enabled or not self.connected:
            raise host_disconnected_error()
        return self._bridge

    def has_routable_model(self) -> bool:
        if not self.enabled or not self.connected:
            return False
        st = self.status(wait=False)
        return bool(st.get("routable"))

    def status(self, wait: bool = False) -> dict:
        with self._lock:
            ws = self._ws
            meta = dict(self._host_meta)
            snap = dict(self._host_status)
            host_approval = dict(self._host_approval) if isinstance(self._host_approval, dict) else None
            token = self._bridge_token
            err = self._last_error

        if wait and ws is not None and self.enabled:
            try:
                res = self._call_ws("status", {}, timeout=5.0)
                if res.get("ok") and isinstance(res.get("data"), dict):
                    snap = dict(res["data"])
                    with self._lock:
                        if self._ws is ws:
                            self._host_status = snap
                            if snap.get("plugin_version"):
                                self._host_meta["plugin_version"] = meta["plugin_version"] = str(snap["plugin_version"])
            except HarnessError:
                log.debug("Host status refresh skipped due to transient bridge error")

        is_conn = ws is not None and self.enabled
        is_ready = bool(is_conn and snap.get("ready", True))
        plugin_version = meta.get("plugin_version", "") if is_conn else ""
        return {
            "enabled": self.enabled,
            "connected": is_conn,
            "running": is_conn,
            "ready": is_ready,
            "host": "127.0.0.1",
            "port": None,
            "host_profile": meta.get("host_profile") if is_conn else None,
            "host_version": meta.get("host_version", "") if is_conn else "",
            "plugin_version": plugin_version,
            "min_plugin_version": MIN_PLUGIN_VERSION,
            "plugin_outdated": is_plugin_outdated(plugin_version) if is_conn else False,
            "capabilities": dict(meta.get("capabilities") or {}) if is_conn else {},
            "host_approval": host_approval if is_conn else None,
            "bridge_token": token,
            "connected_at": meta.get("connected_at") if is_conn else None,
            "web_url": (snap.get("web_url") if is_conn else None) or (meta.get("web_url") if is_conn else None),
            "pid": snap.get("pid") if is_conn else None,
            "preset": str(snap.get("preset") or "") if is_conn else "",
            "default_model": snap.get("default_model") if is_conn else None,
            "routable": bool(snap.get("routable")) if is_conn else False,
            "groups": list(snap.get("groups") or []) if is_conn else [],
            "routable_providers": list(snap.get("routable_providers") or []) if is_conn else [],
            "presets": list(snap.get("presets") or []) if is_conn else [],
            "plugins": list(snap.get("plugins") or []) if is_conn else [],
            "skills": list(snap.get("skills") or []) if is_conn else [],
            "commands": list(snap.get("commands") or []) if is_conn else [],
            "builtin_tools": dict(TOOL_LABELS),
            "error": err,
        }

    def select_model(self, provider: str, model: str, reasoning_effort: str | None = None) -> dict:
        if not self.connected:
            raise host_disconnected_error()
        payload = {"provider": provider, "model": model}
        if reasoning_effort:
            payload["reasoningEffort"] = reasoning_effort
        res = self._call_ws("select_model", payload, timeout=15.0)
        if not res.get("ok"):
            code = str(res.get("code") or "")
            status = int(res.get("status") or 500)
            msg = redact_secrets(str(res.get("error") or res.get("message") or "")).strip()[:400] or None
            if code == "model_unconfigured":
                raise HarnessError("model_unconfigured", message=msg)
            if status == 400 or code == "invalid_argument":
                raise HarnessError("invalid_argument", message=msg)
            raise HarnessError("model_error", message=msg)
        data = res.get("data")
        if isinstance(data, dict):
            with self._lock:
                self._host_status = dict(data)
        status_snap = self.status(wait=False)
        self._publish_host_status()
        return status_snap

    def complete_llm(
        self,
        messages: list[dict],
        *,
        system_prompt: str = "",
        images: list[tuple[str, bytes]] = (),
        max_tokens: int = 8192,
        temperature: float | None = None,
        timeout: float = 180.0,
        provider: str | None = None,
        model: str | None = None,
        cancel: threading.Event | None = None,
    ) -> dict:
        self.ensure_started()
        encoded_images = _prepare_bridge_images(images)
        payload = {
            "system_prompt": system_prompt,
            "messages": messages,
            "images": encoded_images,
            "max_tokens": max_tokens,
            **({"temperature": temperature} if temperature is not None else {}),
            **({"provider": provider} if provider else {}),
            **({"model": model} if model else {}),
        }
        res = self._call_ws("llm", payload, timeout=max(5.0, float(timeout)) + 10.0, cancel=cancel)
        if not res.get("ok"):
            code = str(res.get("code") or "")
            if code == "model_unconfigured":
                raise HarnessError("model_unconfigured")
            msg = redact_secrets(str(res.get("error") or res.get("message") or "")).strip()[:400]
            raise LlmError(502, msg or "助手端模型调用失败")
        data = res.get("data")
        if not isinstance(data, dict):
            raise LlmError(502, "助手端返回格式异常")
        return data

    def complete_llm_if_ready(
        self,
        messages: list[dict],
        *,
        system_prompt: str = "",
        images: list[tuple[str, bytes]] = (),
        max_tokens: int = 8192,
        temperature: float | None = None,
        timeout: float = 180.0,
        provider: str | None = None,
        model: str | None = None,
        cancel: threading.Event | None = None,
    ) -> dict | None:
        if not self.enabled or not self.connected:
            return None
        if not provider and not self.has_routable_model():
            return None
        return self.complete_llm(
            messages,
            system_prompt=system_prompt,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            provider=provider,
            model=model,
            cancel=cancel,
        )

    def run_turn(
        self,
        editor,
        session_id: str,
        turn_id: str,
        message: str,
        history: list[dict],
        emit,
        cancel: threading.Event,
        *,
        context_note: str = "",
        turn_instructions: str = "",
        command: dict | None = None,
        provider: str | None = None,
        model: str | None = None,
        timeout_seconds: float = TURN_IDLE_SECONDS,
        max_seconds: float = TURN_MAX_SECONDS,
        images=(),
        local_history=(),
        interactive_questions: bool = False,
        deadline: TurnDeadline | None = None,
    ) -> str:
        _ensure_not_in_event_loop("DshBridge.run_turn")
        if not self.enabled or not self.connected:
            raise _disconnect_error(False)
        bridge = self.ensure_started()
        if cancel.is_set():
            raise HarnessError("turn_stopped")
        idle_seconds = max(0.1, float(timeout_seconds))
        cap_seconds = max(idle_seconds, float(max_seconds))
        payload = {
            "session_id": session_id,
            "turn_id": turn_id,
            "message": message,
            "history": history,
            **({"local_history": local_history} if local_history else {}),
            # Hosts treat timeout_seconds as a hard cap; the studio enforces the idle window itself
            # (stop_turn on silence), so hosts only need a backstop just past the absolute cap.
            "timeout_seconds": cap_seconds + HOST_DEADLINE_MARGIN_SECONDS,
            "interactive_questions": interactive_questions,
            **({"context_note": context_note} if context_note else {}),
            **({"command": command} if command else {}),
            **({"provider": provider} if provider else {}),
            **({"model": model} if model else {}),
        }
        if turn_instructions:
            if self.has_capability("native_context"):
                payload["turn_instructions"] = turn_instructions
            else:
                # Existing 1.5/1.6 hosts only consume context_note. Keep the
                # message field clean and degrade inside the protocol boundary.
                payload["context_note"] = "\n".join(filter(None, (context_note, turn_instructions)))
        if images:
            with self._lock:
                supports_images = self._host_status.get("prompt_chat")
            if not supports_images:
                raise HarnessError("plugin_unavailable", message="请更新助手端 ColabReel 插件以发送聊天参考图")
            payload["images"] = _prepare_bridge_images(images)

        ev_queue: queue.Queue = queue.Queue()
        with self._lock:
            ws, send_lock, loop = self._ws, self._ws_lock, self._loop
            host_profile = str(self._host_meta.get("host_profile") or "")
            host_pid = self._host_meta.get("pid")
            token_gen = self._token_generation
        if ws is None or send_lock is None or loop is None or loop.is_closed():
            raise _disconnect_error(False)

        req_id = uuid.uuid4().hex
        fut: concurrent.futures.Future = concurrent.futures.Future()
        active_turn = _ActiveTurn(req_id, session_id, turn_id, ws, fut, ev_queue, host_profile, host_pid, token_gen)
        with self._lock:
            if self._closing or self._ws is not ws:
                raise _disconnect_error(False)
            self._pending_stops.discard((session_id, None))
            self._pending_rpcs[req_id] = (ws, fut)
            self._stream_queues[req_id] = (ws, ev_queue)
            self._active_turns[req_id] = active_turn

        waiting: set[str] = set()
        turn_deadline = deadline or TurnDeadline(
            idle_seconds, grace_seconds=2.0, clock=self._clock, max_seconds=cap_seconds,
        )
        turn_dispatched = False
        try:
            with bridge.bind(editor, emit, cancel, session_id=session_id, turn_id=turn_id):
                frame = {"type": "request", "req_id": req_id, "op": "turn", "payload": payload}
                send_fut = asyncio.run_coroutine_threadsafe(self._send_json(ws, send_lock, frame), loop)
                send_fut.result(timeout=10.0)
                turn_dispatched = True
                return self._consume_turn_event_stream(
                    session_id=session_id,
                    turn_id=turn_id,
                    ev_queue=ev_queue,
                    get_owner_ws=lambda: active_turn.ws,
                    emit=emit,
                    cancel=cancel,
                    turn_deadline=turn_deadline,
                    waiting=waiting,
                    interactive_questions=interactive_questions,
                    has_images=bool(images),
                    fut=fut,
                )
        except HarnessError:
            raise
        except Exception as exc:
            if cancel.is_set():
                raise HarnessError("turn_stopped") from exc
            if not self.connected:
                raise _disconnect_error(turn_dispatched) from exc
            raise HarnessError("model_error") from exc
        finally:
            cleared_appr = False
            with self._lock:
                self._active_turns.pop(req_id, None)
                self._pending_rpcs.pop(req_id, None)
                self._stream_queues.pop(req_id, None)
                for question_id in waiting:
                    self._questions.pop((session_id, turn_id, question_id), None)
                if isinstance(self._host_approval, dict) and self._host_approval.get("turn_id") == turn_id:
                    self._host_approval = None
                    cleared_appr = True
            if cleared_appr:
                self._publish_host_status()

    def _handle_inbound_host_turn(self, websocket: WebSocket, msg: dict) -> None:
        session_id = msg.get("session_id")
        turn_id = msg.get("turn_id")
        raw_seq = msg.get("seq")
        event = msg.get("event")
        if (
            not isinstance(session_id, str)
            or not SESSION_ID_RE.fullmatch(session_id)
            or not isinstance(turn_id, str)
            or not TURN_ID_HEX_RE.fullmatch(turn_id)
            or not isinstance(event, dict)
            or not isinstance(event.get("type"), str)
        ):
            return
        seq = raw_seq if (isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 0) else None
        ev_type = event["type"]
        spawn_stream: _HostTurnStream | None = None
        enqueue_stream: _HostTurnStream | None = None
        with self._lock:
            if self._closing or self._ws is not websocket:
                return
            existing = self._host_turns.get((session_id, turn_id))
            if ev_type == "started":
                if existing is not None:
                    if existing.ws is websocket and seq is not None and seq > existing.last_seq:
                        existing.last_seq = seq
                    return
                if len(self._host_turns) >= MAX_ACTIVE_HOST_TURNS:
                    return
                user = str(event.get("user") or "").strip()[:4000] or "继续对话"
                raw_origin = event.get("origin")
                origin = raw_origin if raw_origin in ("goal", "host", "retry") else "host"
                model = str(event.get("model") or "").strip()[:200]
                raw_cmd = event.get("command")
                command = None
                if isinstance(raw_cmd, dict) and isinstance(raw_cmd.get("name"), str) and raw_cmd["name"].strip():
                    command = {
                        "name": raw_cmd["name"].strip()[:120],
                        "args": str(raw_cmd.get("args") or "")[:2000],
                        "source": str(raw_cmd.get("source") or "command")[:80],
                    }
                started_info: dict = {"user": user, "origin": origin, "model": model, "command": command}
                _extract_dsh_meta(event, started_info)
                host_profile = str(self._host_meta.get("host_profile") or "")
                host_pid = self._host_meta.get("pid")
                stream = _HostTurnStream(
                    session_id=session_id,
                    turn_id=turn_id,
                    ws=websocket,
                    ev_queue=queue.Queue(),
                    ready_event=threading.Event(),
                    cancel=threading.Event(),
                    dropped=threading.Event(),
                    host_profile=host_profile,
                    host_pid=host_pid,
                    token_gen=self._token_generation,
                    started_event=started_info,
                    last_seq=seq if seq is not None else 0,
                )
                self._pending_stops.discard((session_id, None))
                self._host_turns[(session_id, turn_id)] = stream
                spawn_stream = stream
            else:
                if existing is None or existing.ws is not websocket or existing.finished:
                    return
                if seq is not None:
                    if seq <= existing.last_seq:
                        return
                    existing.last_seq = seq
                if ev_type in ("done", "error"):
                    existing.finished = True
                enqueue_stream = existing
        if enqueue_stream is not None:
            enqueue_stream.ev_queue.put(event)
        if spawn_stream is not None:
            self._spawn_host_turn_worker(spawn_stream)

    def _spawn_host_turn_worker(self, stream: _HostTurnStream) -> None:
        from . import copilot

        def _target() -> None:
            try:
                copilot.run_projected_host_turn(self.runtime, stream)
            except Exception:
                log.debug("Projected host turn %s exited with unexpected error", stream.turn_id, exc_info=True)
            finally:
                self.drop_host_turn(stream.session_id, stream.turn_id)

        try:
            threading.Thread(target=_target, name="studio-host-turn", daemon=True).start()
        except BaseException:
            self.drop_host_turn(stream.session_id, stream.turn_id)
            raise

    def consume_host_turn(
        self,
        editor,
        session_id: str,
        turn_id: str,
        emit,
        cancel: threading.Event,
        *,
        timeout_seconds: float = TURN_IDLE_SECONDS,
        max_seconds: float = TURN_MAX_SECONDS,
        interactive_questions: bool = True,
        deadline: TurnDeadline | None = None,
    ) -> str:
        _ensure_not_in_event_loop("DshBridge.consume_host_turn")
        with self._lock:
            stream = self._host_turns.get((session_id, turn_id))
        if stream is None:
            raise _disconnect_error(True)
        if cancel.is_set() or stream.cancel.is_set():
            self.stop_turn(session_id, turn_id)
            raise HarnessError("turn_stopped")
        idle_seconds = max(0.1, float(timeout_seconds))
        cap_seconds = max(idle_seconds, float(max_seconds))
        turn_deadline = deadline or TurnDeadline(
            idle_seconds, grace_seconds=2.0, clock=self._clock, max_seconds=cap_seconds,
        )
        waiting: set[str] = set()
        initial_meta: dict[str, int] = {}
        _extract_dsh_meta(stream.started_event, initial_meta)
        try:
            with self._bridge.bind(editor, emit, cancel, session_id=session_id, turn_id=turn_id):
                stream.ready_event.set()
                return self._consume_turn_event_stream(
                    session_id=session_id,
                    turn_id=turn_id,
                    ev_queue=stream.ev_queue,
                    get_owner_ws=lambda: stream.ws,
                    emit=emit,
                    cancel=cancel,
                    turn_deadline=turn_deadline,
                    waiting=waiting,
                    interactive_questions=interactive_questions,
                    has_images=False,
                    fut=None,
                    initial_dsh_meta=initial_meta,
                )
        except HarnessError:
            raise
        except Exception as exc:
            if cancel.is_set() or stream.cancel.is_set():
                raise HarnessError("turn_stopped") from exc
            if not self.connected:
                raise _disconnect_error(True) from exc
            raise HarnessError("model_error") from exc
        finally:
            stream.ready_event.set()
            self.drop_host_turn(session_id, turn_id)

    def _consume_turn_event_stream(
        self,
        *,
        session_id: str,
        turn_id: str,
        ev_queue: queue.Queue,
        get_owner_ws: Callable[[], WebSocket | None],
        emit,
        cancel: threading.Event,
        turn_deadline: TurnDeadline,
        waiting: set[str],
        interactive_questions: bool,
        has_images: bool,
        fut: concurrent.futures.Future | None,
        initial_dsh_meta: dict[str, int] | None = None,
    ) -> str:
        answer = ""
        host_approval_waiting = 0
        stats = {"events": 0, "tools": 0, "last": ""}
        disconnect_since: float | None = None
        reattach_deadline: float | None = None
        dsh_meta: dict[str, int] = dict(initial_dsh_meta or {})
        try:
            while True:
                if cancel.is_set():
                    self.stop_turn(session_id, turn_id)
                    raise HarnessError("turn_stopped")
                if fut is not None and fut.done() and ev_queue.empty():
                    res = fut.result()
                    if isinstance(res, dict):
                        _extract_dsh_meta(res.get("data"), dsh_meta)
                    if not res.get("ok"):
                        raise _turn_error(
                            str(res.get("code") or "model_error"),
                            res.get("error") or res.get("message"),
                            has_images=has_images,
                        )
                    return answer
                now = self._clock()
                grace_limit = (disconnect_since + self._reconnect_grace_seconds) if disconnect_since is not None else None
                if reattach_deadline is not None:
                    grace_limit = min(grace_limit, reattach_deadline) if grace_limit is not None else reattach_deadline
                if grace_limit is not None and now >= grace_limit:
                    self.stop_turn(session_id, turn_id)
                    raise _disconnect_error(True)
                is_paused = bool(waiting) or host_approval_waiting > 0
                if not is_paused and turn_deadline.expired():
                    log.warning(
                        "Host turn %s timed out (%s limit): elapsed=%.1fs events=%d tools=%d open_tools=%d last=%s",
                        turn_id, turn_deadline.reason(), turn_deadline.elapsed(), stats["events"],
                        stats["tools"], turn_deadline.open_tools, stats["last"] or "-",
                    )
                    self.stop_turn(session_id, turn_id)
                    raise HarnessError("turn_timeout")

                remaining = 0.25 if is_paused else max(0.05, min(0.25, turn_deadline.remaining()))
                if grace_limit is not None:
                    remaining = max(0.02, min(remaining, max(0.0, grace_limit - now)))
                try:
                    ev = ev_queue.get(timeout=remaining)
                except queue.Empty:
                    continue

                if ev.get("_bridge_response_ready"):
                    continue
                if ev.get("_bridge_disconnected"):
                    if cancel.is_set():
                        self.stop_turn(session_id, turn_id)
                        raise HarnessError("turn_stopped")
                    if fut is not None and fut.done() and not fut.cancelled() and fut.exception() is None:
                        continue
                    raise _disconnect_error(True)
                if ev.get("_bridge_blip"):
                    if fut is not None and fut.done() and not fut.cancelled() and fut.exception() is None:
                        continue
                    if waiting:
                        raise _disconnect_error(True)
                    disconnect_since = disconnect_since or float(ev.get("at") or self._clock())
                    reattach_deadline = None
                    continue
                if ev.get("_bridge_reconnected"):
                    if ev.get("confirmed"):
                        disconnect_since = reattach_deadline = None
                        turn_deadline.touch()
                    else:
                        reconn_at = float(ev.get("at") or self._clock())
                        disconnect_since = disconnect_since or reconn_at
                        reattach_deadline = reconn_at + self._reattach_confirm_seconds
                    continue
                if disconnect_since is not None or reattach_deadline is not None:
                    disconnect_since = reattach_deadline = None

                kind = ev.get("type")
                stats["events"] += 1
                tool_name = ev.get("name") if kind in ("tool_call", "tool_result") else None
                stats["last"] = f"{kind}:{tool_name}"[:64] if isinstance(tool_name, str) else str(kind or "")[:32]
                # Transport liveness alone cannot extend the model's idle deadline.
                if kind in ("heartbeat", "keepalive"):
                    continue
                call_key = ev.get("call_id") if isinstance(ev.get("call_id"), str) else None
                if kind == "tool_call" and call_key:
                    stats["tools"] += 1
                    turn_deadline.tool_started(call_key)
                elif kind == "tool_result" and call_key:
                    turn_deadline.tool_finished(call_key)
                else:
                    turn_deadline.touch()
                if kind == "progress":
                    continue
                if kind == "question":
                    if not interactive_questions:
                        self.stop_turn(session_id, turn_id)
                        raise HarnessError("model_error", message="请在工作台对话中回答助手的问题")
                    question_id = ev.get("request_id")
                    questions = ev.get("questions")
                    if not isinstance(question_id, str) or not question_id or not isinstance(questions, list) or not questions:
                        raise HarnessError("internal_error")
                    if not waiting and host_approval_waiting == 0:
                        turn_deadline.pause()
                    waiting.add(question_id)
                    with self._lock:
                        owner_ws = get_owner_ws()
                        if owner_ws is None:
                            raise _disconnect_error(True)
                        self._questions.setdefault((session_id, turn_id, question_id), (owner_ws, False))
                    emit({"type": "question", "request_id": question_id, "questions": questions})
                elif kind == "question_resolved":
                    question_id = ev.get("request_id")
                    if question_id not in waiting:
                        continue
                    waiting.remove(question_id)
                    with self._lock:
                        self._questions.pop((session_id, turn_id, question_id), None)
                    if not waiting and host_approval_waiting == 0:
                        turn_deadline.resume()
                    emit({k: ev[k] for k in ("type", "request_id", "outcome", "answers") if k in ev})
                elif kind == "host_approval":
                    appr_state = ev.get("state")
                    if appr_state not in ("waiting", "resolved"):
                        continue
                    appr_kind = str(ev.get("kind") or "").strip()[:64] or None
                    appr_summary = redact_secrets(str(ev.get("summary") or "")).strip()[:240] or None
                    appr_event: dict = {"type": "host_approval", "state": appr_state}
                    if appr_kind:
                        appr_event["kind"] = appr_kind
                    if appr_summary:
                        appr_event["summary"] = appr_summary
                    if appr_state == "waiting":
                        if not waiting and host_approval_waiting == 0:
                            turn_deadline.pause()
                        host_approval_waiting += 1
                        with self._lock:
                            self._host_approval = {
                                "state": "waiting",
                                "session_id": session_id,
                                "turn_id": turn_id,
                                **({"kind": appr_kind} if appr_kind else {}),
                                **({"summary": appr_summary} if appr_summary else {}),
                            }
                        self._publish_host_status()
                    else:
                        host_approval_waiting = max(0, host_approval_waiting - 1)
                        if not waiting and host_approval_waiting == 0:
                            turn_deadline.resume()
                        if host_approval_waiting == 0:
                            cleared_appr = False
                            with self._lock:
                                if isinstance(self._host_approval, dict) and self._host_approval.get("turn_id") == turn_id:
                                    self._host_approval = None
                                    cleared_appr = True
                            if cleared_appr:
                                self._publish_host_status()
                    emit(appr_event)
                elif kind == "session":
                    _extract_dsh_meta(ev, dsh_meta)
                    emit({"type": "session", "state": ev.get("state", "new"), "process_id": ev.get("process_id", 0),
                          "model": ev.get("model", "")})
                elif kind == "usage":
                    emit({"type": "_usage", "hit": int(ev.get("hit") or 0), "miss": int(ev.get("miss") or 0)})
                elif kind == "tool_call":
                    name = ev.get("name")
                    call_id = ev.get("call_id")
                    if isinstance(name, str) and name not in TOOLS and isinstance(call_id, str):
                        emit(tool_event(name, ev.get("args"), call_id, None))
                elif kind == "tool_result":
                    name = ev.get("name")
                    call_id = ev.get("call_id")
                    if isinstance(name, str) and name not in TOOLS and isinstance(call_id, str):
                        event = tool_event(name, ev.get("args"), call_id, bool(ev.get("ok")))
                        if ev.get("ok"):
                            summary_val = redact_secrets(str(ev.get("summary") or "")).strip()[:240]
                            if summary_val:
                                event["summary"] = summary_val
                        else:
                            event["code"] = "internal_error"
                            err_val = redact_secrets(str(ev.get("error") or "")).strip()[:240]
                            if err_val:
                                event["error"] = err_val
                        emit(event)
                elif kind in ("text_delta", "thinking_delta", "thinking", "assistant_segment") and isinstance(ev.get("text"), str):
                    block_id = ev.get("block_id")
                    out_ev: dict = {"type": kind, "text": ev["text"]}
                    if isinstance(block_id, str) and block_id:
                        out_ev["block_id"] = block_id[:120]
                    emit(out_ev)
                elif kind == "plan" and isinstance(ev.get("items"), list):
                    plan_items = []
                    for item in ev["items"][:64]:
                        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
                            continue
                        plan_entry: dict = {
                            "content": redact_secrets(item["content"]).strip()[:300],
                            "status": str(item.get("status") or "pending")[:32],
                        }
                        if isinstance(item.get("id"), str) and item["id"].strip():
                            plan_entry["id"] = item["id"].strip()[:64]
                        plan_items.append(plan_entry)
                    emit({"type": "plan", "items": plan_items})
                elif kind == "done":
                    _extract_dsh_meta(ev, dsh_meta)
                    answer = str(ev.get("message") or "")
                    if fut is None:
                        return answer
                    continue
                elif kind == "error":
                    _extract_dsh_meta(ev, dsh_meta)
                    if fut is not None and fut.done() and not fut.cancelled() and fut.exception() is None:
                        res_err = fut.result()
                        if isinstance(res_err, dict):
                            _extract_dsh_meta(res_err.get("data"), dsh_meta)
                    code = str(ev.get("code") or "model_error")
                    msg = ev.get("message") or ev.get("error") or ev.get("reason")
                    raise _turn_error(code, msg, has_images=has_images)
        finally:
            if dsh_meta:
                try:
                    emit({"type": "_dsh_meta", **dsh_meta})
                except Exception:
                    log.debug("Failed to emit _dsh_meta", exc_info=True)

    def answer_question(self, session_id: str, turn_id: str, request_id: str, answers: list[dict]) -> dict:
        key = (session_id, turn_id, request_id)
        with self._lock:
            entry = self._questions.get(key)
            if not entry or entry[0] is None or self._ws is None or entry[0] is not self._ws or entry[1]:
                raise _turn_error("question_expired")
            owner = entry[0]
            self._questions[key] = (owner, True)
        try:
            res = self._call_ws("answer_question", {
                "session_id": session_id, "turn_id": turn_id, "request_id": request_id, "answers": answers,
            }, timeout=15.0, owner=owner)
            if not res.get("ok"):
                raise _turn_error(str(res.get("code") or "model_error"))
        except Exception:
            with self._lock:
                if self._questions.get(key) == (owner, True):
                    self._questions[key] = (owner, False)
            raise
        return {"accepted": True}

    def stop_turn(self, session_id: str, turn_id: str | None = None) -> bool:
        if not self.connected:
            with self._lock:
                if not self._closing and len(self._pending_stops) < 32:
                    self._pending_stops.add((session_id, turn_id))
            return False
        try:
            payload = {"session_id": session_id, **({"turn_id": turn_id} if turn_id else {})}
            res = self._call_ws("stop", payload, timeout=3.0)
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            return data.get("state") in {"cancelled", "idle"}
        except HarnessError as exc:
            if exc.code == "host_disconnected":
                with self._lock:
                    if not self._closing and len(self._pending_stops) < 32:
                        self._pending_stops.add((session_id, turn_id))
            return False

    def stop_if_active(self, session_id: str, *, raise_on_disconnect: bool = False, turn_id: str | None = None) -> bool:
        """Stop an armed /goal or unleased host turn on `session_id`; return True only if host cancelled/paused."""
        if not self.connected:
            if raise_on_disconnect:
                raise HarnessError(
                    "host_disconnected",
                    status=503,
                    message="助手端离线，无法确认已停止远端任务，请连上助手端后再切换目标",
                    details={"reason": "host_disconnected"},
                )
            return False
        try:
            payload = {"session_id": session_id}
            if turn_id:
                payload.update(turn_id=turn_id, allow_armed_goal=True)
            res = self._call_ws("stop", payload, timeout=3.0)
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            return data.get("state") == "cancelled"
        except HarnessError as exc:
            if raise_on_disconnect and (exc.code in ("host_disconnected", "turn_timeout") or not self.connected):
                raise HarnessError(
                    "host_disconnected",
                    status=503,
                    message="助手端离线，无法确认已停止远端任务，请连上助手端后再切换目标",
                    details={"reason": "host_disconnected"},
                ) from exc
            return False

    def sync_session(
        self,
        dsh_session_id: str,
        *,
        since_seq: int | None = None,
        expected_created_at: int | None = None,
        max_turns: int = 60,
        timeout: float = 12.0,
    ) -> dict:
        """Pull missed DSH turns for ``dsh_session_id`` via host ``sync_session`` RPC."""
        _ensure_not_in_event_loop("DshBridge.sync_session")
        if not self.connected:
            raise host_disconnected_error()
        if not self.has_capability("session_sync"):
            raise HarnessError("plugin_unavailable", message="当前助手插件不支持离线对话补录")
        clamped = max(1, min(int(max_turns), 60))
        payload: dict[str, object] = {
            "session_id": dsh_session_id,
            "since_seq": opt_nonneg_int(since_seq),
            "expected_created_at": opt_nonneg_int(expected_created_at),
            "max_turns": clamped,
        }
        res = self._call_ws("sync_session", payload, timeout=max(1.0, float(timeout)))
        if not res.get("ok"):
            code = str(res.get("code") or "model_error")
            msg = redact_secrets(str(res.get("error") or res.get("message") or "")).strip()[:400] or None
            status = int(res.get("status") or 502)
            if status == 403 or code == "forbidden":
                raise HarnessError("forbidden", status=403, message=msg)
            if status == 404 or code == "not_found":
                raise HarnessError("not_found", status=404, message=msg)
            if status == 400 or code == "invalid_argument":
                raise HarnessError("invalid_argument", message=msg)
            raise _turn_error(code, msg)
        data = res.get("data")
        if not isinstance(data, dict):
            raise HarnessError("model_error", message="助手端同步返回格式异常")
        return data

    def fork_session_info(self, session_id: str, *, at_seq: int | None = None) -> dict | None:
        """Fork a host DSH session and return ``{session_id, dsh_created_at, last_dsh_seq}``."""
        _ensure_not_in_event_loop("DshBridge.fork_session")
        if not self.connected:
            return None
        payload: dict[str, object] = {"session_id": session_id}
        if at_seq is not None:
            payload["at_seq"] = at_seq
        try:
            res = self._call_ws("fork", payload, timeout=15.0)
        except HarnessError as exc:
            log.debug("Host fork skipped for %s (%s)", session_id, exc.code)
            return None
        if not res.get("ok"):
            log.debug("Host fork rejected for %s (%s)", session_id, res.get("code") or res.get("error"))
            return None
        data = res.get("data") if isinstance(res.get("data"), dict) else {}
        child_id = data.get("session_id")
        if isinstance(child_id, str) and child_id.strip():
            return {
                "session_id": child_id.strip(),
                "dsh_created_at": opt_nonneg_int(data.get("dsh_created_at")),
                "last_dsh_seq": opt_nonneg_int(data.get("last_dsh_seq")),
            }
        return None

    def fork_session(self, session_id: str, *, at_seq: int | None = None) -> str | None:
        info = self.fork_session_info(session_id, at_seq=at_seq)
        return info["session_id"] if info is not None else None

    def forget(self, session_id: str) -> bool:
        self._bridge.forget_ephemeral(session_id)
        if not self.connected:
            return False
        try:
            res = self._call_ws("forget", {"session_id": session_id}, timeout=3.0)
        except HarnessError:
            log.debug("Host forget skipped for %s", session_id)
            return False
        if not isinstance(res, dict) or not res.get("ok"):
            return False
        store = getattr(self.runtime, "harness_store", None)
        if store is not None and callable(getattr(store, "clear_pending_dsh_forget", None)):
            try:
                store.clear_pending_dsh_forget(session_id)
            except Exception:
                log.debug("Failed to clear pending_dsh_forget for %s", session_id, exc_info=True)
        return True

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            ws, loop = self._ws, self._loop
            self._ws = self._ws_lock = None
            self._host_approval = None
            self._pending_stops.clear()
            self._reconnect_skip_dsh_ids.clear()
            tasks = list(self._bg_tasks)
        self._fail_socket_waiters(ws, permanent=True, include_detached=True)
        if loop is not None and not loop.is_closed():
            for task in tasks:
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    break
        if ws is not None and loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(ws.close(code=1001, reason="server shutting down"), loop)
            except RuntimeError:
                log.debug("Bridge loop already closed on shutdown")


DshWebDaemon = DshBridge
