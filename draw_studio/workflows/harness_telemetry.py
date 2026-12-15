"""Record bounded tool metadata. Arguments and tool results stay outside telemetry."""
from __future__ import annotations

import re
import threading
import time

from .agent_tools import TOOLS
from .harness_errors import AGENT_ERROR_CODES

_SQLITE_INT64_MAX = (1 << 63) - 1


def _clamp_token_count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        n = int(value)
    except (ValueError, OverflowError):
        return 0
    if n <= 0:
        return 0
    return min(n, _SQLITE_INT64_MAX)


def safe_model(name, secrets=()):
    if (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}", name)
            and "://" not in name and not name.lower().startswith(("sk-", "hf_", "bearer", "ghp_", "xoxb-"))
            and not any(isinstance(secret, str) and secret and secret in name for secret in secrets)):
        return name
    return ""


class TurnTelemetry:
    def __init__(self, runtime, turn_id, scope, model, *, secrets=()):
        self.store = getattr(runtime, "harness_store", None)
        self.log = runtime.log if hasattr(runtime, "log") else lambda _: None
        self.secrets = (*getattr(runtime, "secret", {}).values(), *secrets)
        self.turn_id = safe_model(turn_id, self.secrets)
        self.scope = safe_model(scope, self.secrets)
        self.record_model(model)
        self.started = {}
        self.failed = set()
        self.sequence = 0
        self.last_metric_id = None
        self.hit = self.miss = 0
        self.closed = False
        self.lock = threading.Lock()

    def observe(self, event):
        if not self.store:
            return
        with self.lock:
            if self.closed:
                return
            if event["type"] == "_usage":
                self.hit = min(_SQLITE_INT64_MAX, self.hit + _clamp_token_count(event.get("hit")))
                self.miss = min(_SQLITE_INT64_MAX, self.miss + _clamp_token_count(event.get("miss")))
                return
            call_id = event["call_id"]
            if event["ok"] is None:
                name = event["name"]
                allowed = TOOLS.get(name, (None, {}))[1].get("properties", {}).get("op", {}).get("enum", ())
                op = event.get("op")
                op = op if op in allowed else None
                name = name if name in TOOLS else "plugin"
                self.sequence += 1
                self.started[call_id] = (self.sequence, name, op, time.monotonic(), (name, op) in self.failed)
            else:
                self._complete(call_id, event["ok"], event.get("code"), event.get("_proposal_id"))

    def _complete(self, call_id, ok, code, proposal_id=None):
        if (call := self.started.pop(call_id, None)) is None:
            return
        sequence, name, op, started_at, retry = call
        if ok:
            self.failed.discard((name, op))
        else:
            self.failed.add((name, op))
        try:
            self.last_metric_id = self.store.tool_metric(
                turn_id=self.turn_id, conversation_key=self.scope, call_seq=sequence, model=self.model,
                tool_name=name, op=op, ok=ok, error_code=None if ok else code if code in AGENT_ERROR_CODES else "internal_error",
                retry_in_turn=int(retry), latency_ms=max(0, round(1000 * (time.monotonic() - started_at))),
                proposal_id=proposal_id,
            )
        except Exception as exc:
            self.log(f"助手统计写入失败 ({type(exc).__name__})")

    def record_model(self, model, key=None):
        self.model = safe_model(model, (*self.secrets, key))

    def finish(self, error_code=None):
        if not self.store:
            return
        with self.lock:
            try:
                for call_id in list(self.started):
                    self._complete(call_id, False, error_code)
                hit = _clamp_token_count(self.hit)
                miss = _clamp_token_count(self.miss)
                if hit or miss:
                    try:
                        if self.last_metric_id is not None:
                            self.store.tool_usage(self.last_metric_id, hit, miss)
                        elif hasattr(self.store, "turn_usage"):
                            self.store.turn_usage(
                                turn_id=self.turn_id,
                                conversation_key=self.scope,
                                model=self.model,
                                hit=hit,
                                miss=miss,
                                error_code=error_code if error_code in AGENT_ERROR_CODES else None,
                            )
                    except Exception as exc:
                        self.log(f"助手统计写入失败 ({type(exc).__name__})")
            except Exception as exc:
                self.log(f"助手统计收尾失败 ({type(exc).__name__})")
            finally:
                self.closed = True
