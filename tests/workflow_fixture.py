"""Studio, store, sample media and fake Colab for end-to-end workflow tests."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
import zlib
from pathlib import Path

from draw_studio.gallery import Store
from draw_studio.generation.studio import Studio
from draw_studio.logs import LogBuffer
from draw_studio.workflows.engine import WorkflowEngine


def make_png(width: int = 256, height: int = 256, color: tuple[int, int, int] = (80, 140, 220)) -> bytes:
    """Create a valid minimal RGB PNG image of given dimensions using stdlib only."""
    raw = bytearray()
    row = bytes(color) * width
    for _ in range(height):
        raw.append(0)
        raw.extend(row)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 1))
        + chunk(b"IEND", b"")
    )


def make_mp4_via_ffmpeg(path: Path, color: str = "blue", dur_s: float = 1.0, with_audio: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg required"
    if with_audio:
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x240:r=24:d={dur_s}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path),
        ]
    else:
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x240:r=24:d={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-300:]


class FakeSession:
    endpoint = "ep-h100"
    accelerator = "H100"
    machine_shape = "hm"


class FakeColab:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.uploaded_jobs: list[dict] = []
        self.uploaded_ref_counts: list[int] = []
        self._png = make_png(256, 256)
        self._mp4 = b"\x00\x00\x00\x20ftypisom" + (b"\x00" * 4096)

    def has_credentials(self) -> bool:
        return True

    def get_hf_token(self, fallback: str = "") -> str:
        return fallback

    def invalidate_status(self) -> None:
        pass

    def status_report(self, force: bool = False, blocking: bool = True) -> dict:
        return {"authed": True, "ok": True, "balance": 100.0, "sessions": [{"gpu": "H100", "endpoint": FakeSession.endpoint}], "eligible_gpus": ["A100", "H100"]}

    def held_gpu_sessions(self, *, cancel_check=None):
        return {FakeSession.endpoint: FakeSession()}

    def ensure_session(self, **kwargs):
        return FakeSession()

    def upload_file(self, session, local_path: Path, remote_path: str) -> None:
        if remote_path == "content/job.json":
            data = json.loads(Path(local_path).read_text(encoding="utf-8"))
            self.uploaded_jobs.append(data)
            self.uploaded_ref_counts.append(int(data.get("ref_count") or 0))

    def execute_code(self, session, code: str, **kwargs) -> None:
        cb = kwargs.get("progress_cb")
        if cb:
            cb({"pct": 50, "label": "mock", "detail": "1/2"})

    def download_file(self, session, remote_path: str, local_path: Path) -> None:
        if remote_path.endswith(".mp4"):
            Path(local_path).write_bytes(self._mp4)
        elif remote_path.endswith(".png"):
            Path(local_path).write_bytes(self._png)
        else:
            raise FileNotFoundError(remote_path)

    def interrupt_active(self, endpoint=None) -> None:
        pass

    def release_all(self) -> list[str]:
        return []


class WorkflowStudioCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="qp-wf-test-"))
        self.log = LogBuffer()
        self.store = Store(self.tmp / "out", self.log)
        self.colab = FakeColab(self.tmp)
        self.secret = {"password": "pw", "token": "tok"}
        self.studio = Studio(self.tmp, self.secret, self.colab, self.store, self.log, 600)
        self.wf = WorkflowEngine(self.tmp, self.studio, self.store, self.log)

    def tearDown(self) -> None:
        self.studio.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _wait_run_not_running(self, run_id: str, timeout: float = 20.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.wf.get_run(run_id)
            if r and r["status"] != "running":
                return r
            time.sleep(0.05)
        raise AssertionError("Workflow run timed out")

    def _make_tiny_mp4(self, name: str) -> Path:
        p = self.tmp / name
        p.write_bytes(b"\x00\x00\x00\x20ftypisom" + (b"\x01" * 1024))
        return p
