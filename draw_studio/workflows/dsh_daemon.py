"""Manage the authenticated reverse WebSocket bridge to host DSH instances."""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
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
from .agent_tools import TOOL_LABELS, TOOLS
from .harness_errors import HarnessError, host_disconnected_error

log = logging.getLogger(__name__)
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MAX_BRIDGE_IMAGES_BYTES = 10 * 1024 * 1024
HELLO_TIMEOUT_SECONDS = 10.0
# Host turns: allowed silence between host events, and the absolute cap for one turn.
TURN_IDLE_SECONDS = 180.0
TURN_MAX_SECONDS = 1800.0
# Hosts get a slightly later hard cap so the studio always stops the turn first with a valid cancel.
HOST_DEADLINE_MARGIN_SECONDS = 30.0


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
    whole turn regardless of activity. Waiting on interactive questions pauses both clocks.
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
    """Return fixed-order Studio tool schemas for the ColabReel bridge plugin."""
    return [
        {"name": name, "description": desc, "parameters": schema}
        for name, (desc, schema) in TOOLS.items()
    ]


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _turn_error(code: str, message: str | None = None, *, has_images: bool = False) -> HarnessError:
    clean_msg = redact_secrets(str(message or "")).strip()[:400] or None
    if code == "host_disconnected":
        return host_disconnected_error()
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
            message="当前模型未回应或不支持图片附件，请切换支持视觉的模型或在设置中配置兜底视觉模型",
            details=details,
        )
    return HarnessError("model_error", details=details)


class DshBridge:
    """Own the authenticated reverse WebSocket bridge to an external host DSH instance."""

    def __init__(self, runtime, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.runtime = runtime
        self.root = Path(runtime.root).resolve()
        self.enabled = os.environ.get("QP_DSH_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
        self._clock = clock
        self._lock = threading.RLock()
        self._rotate_lock = threading.Lock()
        self._token_path = self.root / "private" / "dsh-bridge.json"
        self._bridge_token = self._load_or_create_token()
        self._token_generation: int = 0

        self._bridge = ToolBridge(runtime=self.runtime)

        self._ws: WebSocket | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._host_meta: dict = {}
        self._host_status: dict = {}
        self._last_error: str = ""
        self._closing = False

        self._pending_rpcs: dict[str, tuple[WebSocket, concurrent.futures.Future]] = {}
        self._stream_queues: dict[str, tuple[WebSocket, queue.Queue]] = {}
        self._inbound_rpc_cancels: dict[tuple[WebSocket, str], threading.Event] = {}
        self._questions: dict[tuple[str, str, str], tuple[WebSocket, bool]] = {}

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
                self._last_error = ""
        if old_ws is not None:
            self._fail_socket_waiters(old_ws)
            if old_loop is not None and not old_loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(old_ws.close(code=4001, reason="token rotated"), old_loop)
                except RuntimeError:
                    log.debug("Bridge loop already closed during token rotation")
        return self.status(wait=False)

    def _fail_socket_waiters(self, target_ws: WebSocket) -> None:
        with self._lock:
            rpc_items = [(rid, fut) for rid, (sock, fut) in self._pending_rpcs.items() if sock is target_ws]
            for rid, _ in rpc_items:
                self._pending_rpcs.pop(rid, None)
            q_items = [(rid, q) for rid, (sock, q) in self._stream_queues.items() if sock is target_ws]
            for rid, _ in q_items:
                self._stream_queues.pop(rid, None)
            for key in [key for key in self._inbound_rpc_cancels if key[0] is target_ws]:
                self._inbound_rpc_cancels.pop(key).set()
            for qkey in [qkey for qkey, (sock, _) in self._questions.items() if sock is target_ws]:
                self._questions.pop(qkey, None)
        for _rid, fut in rpc_items:
            if not fut.done():
                fut.set_exception(host_disconnected_error())
        for _rid, q in q_items:
            q.put({"_bridge_disconnected": True})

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
        try:
            if path == "/tool" and isinstance(body, dict) and body.get("name") == "studio_rewrite_prompt":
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
            if path == "/tool" and isinstance(body, dict) and body.get("name") == "studio_inspect_asset":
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
        host_meta = {
            "host_profile": str(hello.get("host_profile") or status_snapshot.get("host_profile") or "web"),
            "host_version": str(hello.get("host_version") or status_snapshot.get("host_version") or ""),
            "plugin_version": str(hello.get("plugin_version") or status_snapshot.get("plugin_version") or ""),
            "pid": hello.get("pid") or status_snapshot.get("pid"),
            "web_url": hello.get("web_url") if hello.get("web_url") is not None else status_snapshot.get("web_url"),
            "connected_at": _now_iso(),
        }

        stale_token = False
        closing = False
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
                self._last_error = ""
                registered = True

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

        if old_ws is not None and old_ws is not websocket:
            self._fail_socket_waiters(old_ws)
            if old_loop is not None and not old_loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(old_ws.close(code=4001, reason="superseded"), old_loop)
                except RuntimeError:
                    log.debug("Previous bridge loop closed while superseding socket")

        try:
            await self._send_json(websocket, send_lock, {"type": "hello_ack", "ok": True, "tools": tools_payload()})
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
                        with self._lock:
                            if self._ws is websocket:
                                self._host_status = snap
                                if snap.get("web_url") is not None:
                                    self._host_meta["web_url"] = snap.get("web_url")
                                if snap.get("host_profile"):
                                    self._host_meta["host_profile"] = str(snap["host_profile"])
                elif mtype == "stream":
                    req_id = msg.get("req_id")
                    event = msg.get("event")
                    if isinstance(req_id, str) and isinstance(event, dict):
                        with self._lock:
                            entry = self._stream_queues.get(req_id)
                        if entry is not None and entry[0] is websocket:
                            entry[1].put(event)
                elif mtype == "response":
                    req_id = msg.get("req_id")
                    if isinstance(req_id, str):
                        with self._lock:
                            entry = self._pending_rpcs.pop(req_id, None)
                        if entry is not None and entry[0] is websocket and not entry[1].done():
                            entry[1].set_result(msg)
                elif mtype == "rpc_to_studio":
                    req_id = msg.get("req_id")
                    if not isinstance(req_id, str) or not req_id:
                        continue
                    rpc_cancel = threading.Event()
                    with self._lock:
                        if self._ws is not websocket or (websocket, req_id) in self._inbound_rpc_cancels:
                            continue
                        self._inbound_rpc_cancels[(websocket, req_id)] = rpc_cancel
                    asyncio.create_task(self._handle_inbound_rpc(websocket, send_lock, msg, rpc_cancel))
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
                with self._lock:
                    if self._ws is websocket:
                        self._ws = None
                        self._ws_lock = None
                        self._host_meta = {}
                        self._host_status = {}
                        cleared = True
                if cleared or old_ws is websocket:
                    self._fail_socket_waiters(websocket)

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

    def start_async(self) -> None:
        return None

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
            except HarnessError:
                log.debug("Host status refresh skipped due to transient bridge error")

        is_conn = ws is not None and self.enabled
        is_ready = bool(is_conn and snap.get("ready", True))
        return {
            "enabled": self.enabled,
            "connected": is_conn,
            "running": is_conn,
            "ready": is_ready,
            "host": "127.0.0.1",
            "port": None,
            "host_profile": meta.get("host_profile") if is_conn else None,
            "host_version": meta.get("host_version", "") if is_conn else "",
            "plugin_version": meta.get("plugin_version", "") if is_conn else "",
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
        return self.status(wait=False)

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
            "idle_timeout_seconds": idle_seconds,
            "interactive_questions": interactive_questions,
            **({"context_note": context_note} if context_note else {}),
            **({"command": command} if command else {}),
            **({"provider": provider} if provider else {}),
            **({"model": model} if model else {}),
        }
        if images:
            with self._lock:
                supports_images = self._host_status.get("prompt_chat")
            if not supports_images:
                raise HarnessError("plugin_unavailable", message="请更新助手端 ColabReel 插件以发送聊天参考图")
            payload["images"] = _prepare_bridge_images(images)

        ev_queue: queue.Queue = queue.Queue()
        with self._lock:
            ws = self._ws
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
            self._stream_queues[req_id] = (ws, ev_queue)

        answer = ""
        waiting: set[str] = set()
        turn_deadline = deadline or TurnDeadline(
            idle_seconds, grace_seconds=2.0, clock=self._clock, max_seconds=cap_seconds,
        )
        stats = {"events": 0, "tools": 0, "last": ""}
        try:
            with bridge.bind(editor, emit, cancel, session_id=session_id):
                frame = {"type": "request", "req_id": req_id, "op": "turn", "payload": payload}
                send_fut = asyncio.run_coroutine_threadsafe(self._send_json(ws, send_lock, frame), loop)
                send_fut.result(timeout=10.0)

                while True:
                    if cancel.is_set():
                        self.stop_turn(session_id)
                        raise HarnessError("turn_stopped")
                    if not waiting and turn_deadline.expired():
                        log.warning(
                            "Host turn %s timed out (%s limit): elapsed=%.1fs events=%d tools=%d open_tools=%d last=%s",
                            turn_id, turn_deadline.reason(), turn_deadline.elapsed(), stats["events"],
                            stats["tools"], turn_deadline.open_tools, stats["last"] or "-",
                        )
                        self.stop_turn(session_id)
                        raise HarnessError("turn_timeout")

                    remaining = 0.25 if waiting else max(0.05, min(0.25, turn_deadline.remaining()))
                    try:
                        ev = ev_queue.get(timeout=remaining)
                    except queue.Empty:
                        if fut.done():
                            if ev_queue.empty():
                                res = fut.result()
                                if not res.get("ok"):
                                    code = str(res.get("code") or "model_error")
                                    msg = res.get("error") or res.get("message")
                                    raise _turn_error(code, msg, has_images=bool(images))
                                return answer
                        continue

                    if ev.get("_bridge_disconnected"):
                        if cancel.is_set():
                            raise HarnessError("turn_stopped")
                        raise host_disconnected_error()

                    kind = ev.get("type")
                    stats["events"] += 1
                    tool_name = ev.get("name") if kind in ("tool_call", "tool_result") else None
                    stats["last"] = f"{kind}:{tool_name}"[:64] if isinstance(tool_name, str) else str(kind or "")[:32]
                    call_key = ev.get("call_id") if isinstance(ev.get("call_id"), str) else None
                    if kind == "tool_call" and call_key:
                        stats["tools"] += 1
                        turn_deadline.tool_started(call_key)
                    elif kind == "tool_result" and call_key:
                        turn_deadline.tool_finished(call_key)
                    else:
                        turn_deadline.touch()
                    if kind == "question":
                        if not interactive_questions:
                            self.stop_turn(session_id)
                            raise HarnessError("model_error", message="请在工作台对话中回答助手的问题")
                        question_id = ev.get("request_id")
                        questions = ev.get("questions")
                        if not isinstance(question_id, str) or not question_id or not isinstance(questions, list) or not questions:
                            raise HarnessError("internal_error")
                        if not waiting:
                            turn_deadline.pause()
                        waiting.add(question_id)
                        with self._lock:
                            self._questions.setdefault((session_id, turn_id, question_id), (ws, False))
                        emit({"type": "question", "request_id": question_id, "questions": questions})
                    elif kind == "question_resolved":
                        question_id = ev.get("request_id")
                        if question_id not in waiting:
                            continue
                        waiting.remove(question_id)
                        with self._lock:
                            self._questions.pop((session_id, turn_id, question_id), None)
                        if not waiting:
                            turn_deadline.resume()
                        emit({k: ev[k] for k in ("type", "request_id", "outcome", "answers") if k in ev})
                    elif kind == "session":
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
                            if not ev.get("ok"):
                                event["code"] = "internal_error"
                            emit(event)
                    elif kind == "text_delta" and isinstance(ev.get("text"), str):
                        emit({"type": "text_delta", "text": ev["text"]})
                    elif kind == "done":
                        answer = str(ev.get("message") or "")
                        continue
                    elif kind == "error":
                        code = str(ev.get("code") or "model_error")
                        msg = ev.get("message") or ev.get("error") or ev.get("reason")
                        raise _turn_error(code, msg, has_images=bool(images))
        except HarnessError:
            raise
        except Exception as exc:
            if cancel.is_set():
                raise HarnessError("turn_stopped") from exc
            if not self.connected:
                raise host_disconnected_error() from exc
            raise HarnessError("model_error") from exc
        finally:
            with self._lock:
                self._pending_rpcs.pop(req_id, None)
                self._stream_queues.pop(req_id, None)
                for question_id in waiting:
                    self._questions.pop((session_id, turn_id, question_id), None)

    def answer_question(self, session_id: str, turn_id: str, request_id: str, answers: list[dict]) -> dict:
        key = (session_id, turn_id, request_id)
        with self._lock:
            entry = self._questions.get(key)
            if not entry or entry[0] is not self._ws or entry[1]:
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

    def stop_turn(self, session_id: str) -> bool:
        if not self.connected:
            return False
        try:
            res = self._call_ws("stop", {"session_id": session_id}, timeout=3.0)
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            return data.get("state") in {"cancelled", "idle"}
        except HarnessError:
            return False

    def forget(self, session_id: str) -> None:
        self._bridge.forget_ephemeral(session_id)
        if not self.connected:
            return
        try:
            self._call_ws("forget", {"session_id": session_id}, timeout=3.0)
        except HarnessError:
            log.debug("Host forget skipped for %s", session_id)

    def notify_providers_changed(self) -> None:
        if self.connected:
            try:
                self.status(wait=True)
            except HarnessError:
                log.debug("Host provider notification skipped")

    def shutdown(self) -> None:
        self._closing = True
        with self._lock:
            ws = self._ws
            loop = self._loop
            self._ws = None
            self._ws_lock = None
        if ws is not None:
            self._fail_socket_waiters(ws)
            if loop is not None and not loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(ws.close(code=1001, reason="server shutting down"), loop)
                except RuntimeError:
                    log.debug("Bridge loop already closed on shutdown")


DshWebDaemon = DshBridge
