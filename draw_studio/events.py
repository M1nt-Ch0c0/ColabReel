"""Process-local thread-safe SSE EventBus for real-time studio synchronization."""
from __future__ import annotations

import asyncio
import collections
import json
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

SSE_TOPICS: frozenset[str] = frozenset({
    "run",
    "operation",
    "proposal",
    "question",
    "exchange",
    "composer",
    "host",
    "studio",
    "round",
})

DEFAULT_HISTORY_SIZE = 512
DEFAULT_QUEUE_SIZE = 256
DEFAULT_HEARTBEAT_SECONDS = 20.0

_OVERFLOW = object()


@dataclass(frozen=True, slots=True)
class BusEvent:
    seq: int
    topic: str
    key: str | None
    ts: float
    data_json: str

    def format_sse(self) -> str:
        return f"id: {self.seq}\nevent: {self.topic}\ndata: {self.data_json}\n\n"


@dataclass(slots=True)
class _Subscriber:
    sub_id: int
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[Any]
    topics: frozenset[str] | None
    overflowed: bool = False
    closed: bool = False


def _format_control_event(event_name: str, seq: int, extra: dict[str, Any] | None = None) -> str:
    body: dict[str, Any] = {"seq": seq, "topic": event_name, "ts": round(time.time(), 3)}
    if extra:
        body.update(extra)
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"id: {seq}\nevent: {event_name}\ndata: {encoded}\n\n"


class EventBus:
    """Thread-safe in-process pub/sub bus with bounded replay buffer and SSE delivery.

    Locking contract: ``self._lock`` is an isolated leaf lock. Callers MUST call
    ``publish()`` only after releasing domain state locks (WorkflowEngine, Studio,
    Store, HarnessStore). Serialization of payloads happens outside ``self._lock``.
    """

    def __init__(
        self,
        *,
        history_size: int = DEFAULT_HISTORY_SIZE,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history_size = max(1, int(history_size))
        self._queue_size = max(1, int(queue_size))
        self.heartbeat_seconds = max(0.05, float(heartbeat_seconds))
        self._history: collections.deque[BusEvent] = collections.deque(maxlen=self._history_size)
        self._subscribers: dict[int, _Subscriber] = {}
        self._next_sub_id = 0
        self._closing = False

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def oldest_seq(self) -> int | None:
        with self._lock:
            return self._history[0].seq if self._history else None

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish(self, topic: str, payload: dict[str, Any], *, key: str | None = None) -> int:
        """Publish an entity snapshot event from any thread; returns assigned monotonic seq."""
        ts = round(time.time(), 3)
        payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        topic_json = json.dumps(topic, ensure_ascii=False)
        key_json = json.dumps(key, ensure_ascii=False)

        with self._lock:
            if self._closing:
                return self._seq
            self._seq += 1
            seq = self._seq
            wire_json = f'{{"seq":{seq},"topic":{topic_json},"key":{key_json},"ts":{ts},"data":{payload_json}}}'
            event = BusEvent(seq=seq, topic=topic, key=key, ts=ts, data_json=wire_json)
            self._history.append(event)
            targets = [
                sub
                for sub in self._subscribers.values()
                if not sub.closed and (sub.topics is None or topic in sub.topics)
            ]

        for sub in targets:
            if sub.loop.is_closed():
                continue
            try:
                sub.loop.call_soon_threadsafe(self._deliver_on_loop, sub, event)
            except RuntimeError:
                pass
        return seq

    @staticmethod
    def _deliver_on_loop(sub: _Subscriber, event: BusEvent) -> None:
        if sub.closed or sub.overflowed:
            return
        try:
            sub.queue.put_nowait(event)
        except asyncio.QueueFull:
            sub.overflowed = True
            while not sub.queue.empty():
                try:
                    sub.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                sub.queue.put_nowait(_OVERFLOW)
            except asyncio.QueueFull:
                pass

    @staticmethod
    def _close_on_loop(sub: _Subscriber) -> None:
        sub.closed = True
        while not sub.queue.empty():
            try:
                sub.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            sub.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def _register(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        since: int | None,
        topics: frozenset[str] | None,
    ) -> tuple[_Subscriber, str, int, Any]:
        with self._lock:
            self._next_sub_id += 1
            sub = _Subscriber(
                sub_id=self._next_sub_id,
                loop=loop,
                queue=asyncio.Queue(maxsize=self._queue_size),
                topics=topics,
                closed=self._closing,
            )
            head = self._seq
            oldest = self._history[0].seq if self._history else None
            if self._closing:
                return sub, "closed", head, None
            self._subscribers[sub.sub_id] = sub
            if since is None or since == head:
                return sub, "ready", head, None
            if since > head:
                return sub, "reset", head, {"reason": "server_restarted", "oldest_seq": oldest, "latest_seq": head}
            if oldest is not None and since + 1 >= oldest:
                replay = [
                    ev
                    for ev in self._history
                    if ev.seq > since and (topics is None or ev.topic in topics)
                ]
                return sub, "replay", head, replay
            return sub, "reset", head, {"reason": "history_gap", "oldest_seq": oldest, "latest_seq": head}

    def _unregister(self, sub: _Subscriber) -> None:
        sub.closed = True
        with self._lock:
            self._subscribers.pop(sub.sub_id, None)

    async def stream(
        self,
        *,
        since: int | None = None,
        topics: frozenset[str] | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield formatted SSE text frames for one client subscription."""
        loop = asyncio.get_running_loop()
        sub, mode, head, extra = self._register(loop, since=since, topics=topics)
        if mode == "closed":
            return
        last_sent_seq = head
        try:
            if mode == "ready":
                yield _format_control_event("ready", head)
            elif mode == "reset":
                yield _format_control_event("reset", head, extra)
            elif mode == "replay":
                replayed: list[BusEvent] = extra
                if replayed:
                    for ev in replayed:
                        yield ev.format_sse()
                        if ev.seq > last_sent_seq:
                            last_sent_seq = ev.seq
                else:
                    yield _format_control_event("ready", head)

            while True:
                if is_disconnected is not None and await is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(sub.queue.get(), timeout=self.heartbeat_seconds)
                except TimeoutError:
                    if is_disconnected is not None and await is_disconnected():
                        break
                    yield ": ping\n\n"
                    continue
                if item is None:
                    break
                if item is _OVERFLOW:
                    sub.overflowed = False
                    latest = self.seq
                    oldest = self.oldest_seq
                    last_sent_seq = latest
                    yield _format_control_event(
                        "reset",
                        latest,
                        {"reason": "queue_overflow", "oldest_seq": oldest, "latest_seq": latest},
                    )
                    continue
                if isinstance(item, BusEvent):
                    if item.seq <= last_sent_seq:
                        continue
                    last_sent_seq = item.seq
                    yield item.format_sse()
        finally:
            self._unregister(sub)

    def close(self) -> None:
        """Close all active SSE subscribers so ASGI shutdown completes promptly."""
        with self._lock:
            self._closing = True
            subs = list(self._subscribers.values())
            self._subscribers.clear()
        for sub in subs:
            if sub.loop.is_closed():
                sub.closed = True
                continue
            try:
                sub.loop.call_soon_threadsafe(self._close_on_loop, sub)
            except RuntimeError:
                sub.closed = True
