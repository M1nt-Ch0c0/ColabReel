"""Image bytes and an isolated in-memory Colab backend for queue and storage tests."""
from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


def _make_png(size=(96, 96), color=(20, 80, 180), mode="RGB") -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    if len(raw) < 1200:
        # Pad via PNG metadata chunk so studio's >1024B sanity check passes.
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        info.add_text("pad", "x" * 1200)
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=info)
        raw = buf.getvalue()
    return raw


class _StubColab:
    def __init__(self, *, release_gate: threading.Event | None = None, release_started: threading.Event | None = None):
        self.release_gate = release_gate
        self.release_started = release_started
        self.transport = None
        self.ensure_calls = 0
        self.uploaded: list[str] = []
        self.uploaded_jobs: list[dict] = []
        self.executed_code: list[str] = []
        self.interrupted = 0
        self.released_all = 0

    def set_transport(self, transport):
        self.transport = transport

    def has_credentials(self):
        return True

    def status_report(self, force=False, blocking=True):
        return {"authed": True, "ok": True, "sessions": [], "any_running": False}

    def ensure_session(self, **kw):
        self.ensure_calls += 1
        return SimpleNamespace(endpoint="ep-test", accelerator="A100", machine_shape="HIGH_RAM", url="https://ep.invalid")

    def upload_file(self, session, local: Path, remote: str):
        self.uploaded.append(remote)
        if remote == "content/job.json":
            self.uploaded_jobs.append(json.loads(local.read_text(encoding="utf-8")))

    def get_hf_token(self, fb=""):
        return fb

    def execute_code(self, session, code, cancel_check=None, idle_timeout=0.0, progress_cb=None, job_id=None):
        self.executed_code.append(code)
        if progress_cb:
            progress_cb({"label": "图像去噪", "pct": 50, "detail": "1/2", "rate": "1.0s/step"})

    def download_file(self, session, remote: str, local: Path):
        if remote.endswith("thumb.jpg"):
            raise RuntimeError("no thumb")
        local.write_bytes(_make_png((512, 512), (240, 20, 20)))

    def invalidate_status(self):
        pass

    def interrupt_active(self, endpoint=None):
        self.interrupted += 1

    def release_all(self):
        if self.release_started is not None:
            self.release_started.set()
        if self.release_gate is not None:
            assert self.release_gate.wait(5.0)
        self.released_all += 1
        return ["ep-test"]
