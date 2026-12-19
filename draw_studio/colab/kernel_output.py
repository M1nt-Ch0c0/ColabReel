"""Decode scoped notebook output. All legacy text formats terminate at this boundary."""
from __future__ import annotations

from collections.abc import Callable
import json
import math
import re
from typing import Any

from ..errors import JobCanceled
from ..logs import redact_secrets
from .worker_events import INFERENCE_ERROR, PREFIX, REF_MISMATCH, VERSION, WorkerFailure

MAX_LINE = 65536
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TQDM_RE = re.compile(
    r"^(?:(?P<label>[^|\r\n]*?)\s*:?\s*)?(?P<pct>\d{1,3})%\|[^|\r\n]*\|\s*(?P<detail>[^\[\r\n]*?)\s*(?P<rate>\[[^\]\r\n]*\])?\s*$"
)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_tqdm_line(raw: str) -> dict[str, Any] | None:
    """Parse a single tqdm progress bar line (diffusers / huggingface_hub / hf_xet)."""
    clean = strip_ansi(raw).strip()
    if not clean or "%|" not in clean:
        return None
    m = TQDM_RE.match(clean)
    if not m:
        return None
    pct = max(0, min(100, int(m.group("pct"))))
    label = (m.group("label") or "").strip(" :\t")[:80]
    detail = (m.group("detail") or "").strip()[:80]
    rate = (m.group("rate") or "").strip("[] ")[:60]
    return {"label": label, "pct": pct, "detail": detail, "rate": rate}


def remote_failure(status: dict) -> WorkerFailure:
    message = redact_secrets(str(status.get("error") or "远端执行失败"))
    code = status.get("code")
    # Before v1 the scope was the matching REST marker / Jupyter error.
    # Only an exact legacy error prefix carries retry authority.
    if code is None and re.match(r"^(?:(?:RuntimeError|ReferenceMismatch):\s*)?REF_HASH_MISMATCH(?:[:\s]|$)", message):
        code = REF_MISMATCH
    return WorkerFailure(f"Colab 执行报错：{message}", code=REF_MISMATCH if code == REF_MISMATCH else INFERENCE_ERROR)


def _safe_text(value: Any, maximum: int) -> str:
    return redact_secrets(strip_ansi(str(value or "")))[:maximum]


def _progress(data: dict) -> dict | None:
    pct = data.get("pct")
    if type(pct) not in (int, float) or not 0 <= pct <= 100 or not math.isfinite(pct):
        return None
    result = {
        "pct": round(pct), "label": _safe_text(data.get("label"), 80),
        "detail": _safe_text(data.get("detail"), 80), "rate": _safe_text(data.get("rate"), 60),
    }
    if data.get("stage"):
        result["stage"] = _safe_text(data["stage"], 40)
    return result


class KernelOutput:
    """Bounded incremental line decoder for one execution, including Jupyter stream fragments."""

    def __init__(self, job_id: str | None, log: Callable[[str], None], progress: Callable[[dict], None] | None):
        self.job_id = job_id or ""
        self.log = log
        self._progress = progress
        self.observed_start = False
        self._sequence = 0
        self._buffer = ""
        self._discarding = False
        self._completed: tuple[str, str] | None = None
        self._scoped = False
        self._terminal: dict | None = None
        self._error = ""
        self._structured_progress = False
        self._telemetry_seq: dict[str, int] = {}

    def _notify(self, payload: dict) -> None:
        if self._progress:
            try:
                self._progress(payload)
            except (TypeError, ValueError, RuntimeError, KeyError):
                # A UI progress callback is not an inference failure.
                pass

    def _event(self, kind: str, data: dict) -> None:
        if kind == "status":
            if data.get("state") in ("done", "error", "canceled"):
                self._terminal = data
        elif kind == "progress":
            clean = _progress(data)
            if clean:
                self._structured_progress = True
                self._notify(clean)
        elif kind == "telemetry":
            seq, attempt, event = data.get("seq"), data.get("attempt"), data.get("event")
            if (data.get("v") != 2 or type(seq) is not int or not isinstance(attempt, str)
                    or not isinstance(event, str) or seq <= self._telemetry_seq.get(attempt, -1)):
                return
            self._telemetry_seq[attempt] = seq
            self._structured_progress = True
            self._notify({"h3_event": data})
            if event in ("plan", "oom", "finish"):
                summary = data.get("signature") or data.get("status") or data.get("stage")
                self.log(f"H3 {event} · {_safe_text(summary, 240)}")

    def _record(self, line: str, prefix: str, legacy_kind: str = "") -> None:
        try:
            value = json.loads(line[len(prefix):])
        except (ValueError, RecursionError):
            return
        if not isinstance(value, dict) or self._terminal is not None:
            return
        if legacy_kind:
            if not self._sequence:
                self.observed_start = True
                self._event(legacy_kind, value)
            return
        self._scoped = True
        if (value.get("v") != VERSION or value.get("job_id") != self.job_id
                or type(value.get("seq")) is not int or value["seq"] <= self._sequence
                or value.get("kind") not in ("progress", "telemetry", "status")
                or not isinstance(value.get("data"), dict)):
            return
        self._sequence = value["seq"]
        self.observed_start = True
        self._event(value["kind"], value["data"])

    def _line(self, text: str) -> None:
        line = strip_ansi(text).strip()
        if not line:
            return
        for prefix, legacy in ((PREFIX, ""), ("H3METRIC ", "telemetry"), ("IMGPROGRESS ", "progress")):
            if line.startswith(prefix):
                self._record(line, prefix, legacy)
                return
        if "hf_" in line.lower() and "token" in line.lower():
            return
        clean = redact_secrets(line)
        info = parse_tqdm_line(clean)
        if info is None:
            self.log(clean[-400:])
        else:
            if not self._structured_progress and not self._terminal:
                self._notify(info)
            key = (info["label"], info["detail"])
            if info["pct"] == 100 and key != self._completed:
                self._completed = key
                self.log(clean[-300:])

    def feed(self, text: str) -> None:
        fragments = text.replace("\r", "\n").split("\n")
        for idx, fragment in enumerate(fragments):
            if not self._discarding:
                if len(self._buffer) + len(fragment) > MAX_LINE:
                    self._discarding = True
                    self._buffer = ""
                else:
                    self._buffer += fragment
            if idx < len(fragments) - 1:
                if not self._discarding:
                    self._line(self._buffer)
                self._discarding = False
                self._buffer = ""
        # Third-party tqdm can omit the trailing carriage return.
        if "%|" in self._buffer and not self._buffer.startswith(PREFIX) and parse_tqdm_line(self._buffer):
            self._line(self._buffer)
            self._buffer = ""

    @staticmethod
    def _summary(out: dict) -> str:
        return _safe_text(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}", 1600)

    def accept(self, out: dict) -> None:
        if out.get("output_type") == "stream":
            self.feed(str(out.get("text") or ""))
        elif out.get("output_type") == "error":
            self._error = self._summary(out)
            self.log("ERR " + self._error[:350])
            for raw in (out.get("traceback") or [])[-4:]:
                for line in strip_ansi(str(raw)).splitlines():
                    if line.strip():
                        self.log("  " + redact_secrets(line.strip())[-350:])

    @property
    def missing_completion(self) -> bool:
        return bool(self.job_id and self._scoped and not self._terminal)

    def finish(self, outputs: list[dict]) -> None:
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ""
        if self._terminal:
            if self._terminal["state"] == "error":
                raise remote_failure(self._terminal)
            if self._terminal["state"] == "canceled":
                raise JobCanceled("任务已取消")
        error = next((self._summary(out) for out in outputs if out.get("output_type") == "error"), self._error)
        if error:
            raise remote_failure({"error": error})
