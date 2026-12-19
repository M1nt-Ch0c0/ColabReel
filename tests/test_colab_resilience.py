"""Regression tests for Colab WebSocket resilience (#133) and non-destructive multi-card grab (#139)."""
from __future__ import annotations

import base64
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests

from colab_cli.client import Accelerator, AssignmentVariant, ColabRequestError, ListedAssignment, RuntimeProxyInfo, Shape
from colab_cli.state import SessionState
from draw_studio.generation.gpu_leases import Acquisition
from draw_studio.colab import client as cb
from draw_studio.colab import jupyter_transport as jt
from draw_studio.colab import worker
from draw_studio.errors import JobCanceled
from draw_studio.gallery import Store
from draw_studio.generation.studio import SESSION_NAME, Studio
from draw_studio.logs import LogBuffer


def _live_assignment(endpoint: str, accelerator: str, url: str = "https://runtime.invalid") -> ListedAssignment:
    return ListedAssignment(
        accelerator=Accelerator[accelerator],
        endpoint=endpoint,
        variant=AssignmentVariant.GPU,
        machineShape=Shape.HIGH_RAM,
        runtimeProxyInfo=RuntimeProxyInfo(
            token=f"tok-{endpoint}",
            tokenExpiresInSeconds=3600,
            url=url,
        ),
    )


def _session(endpoint: str = "ep-l4", accelerator: str = "L4", name: str = SESSION_NAME) -> SessionState:
    return SessionState(
        name=name,
        endpoint=endpoint,
        token=f"tok-{endpoint}",
        url=f"https://{endpoint}.invalid",
        token_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        variant="GPU",
        accelerator=accelerator,
        machine_shape="HIGH_RAM",
        kernel_id=f"k-{endpoint}",
        session_id=f"s-{endpoint}",
    )


def _http_503() -> ColabRequestError:
    resp = requests.Response()
    resp.status_code = 503
    resp._content = b"Error 503 (Service Unavailable)"
    return ColabRequestError("503", request=None, response=resp, response_body=resp.text)


def _http_412() -> ColabRequestError:
    resp = requests.Response()
    resp.status_code = 412
    resp._content = b"Too many assignments"
    return ColabRequestError("412", request=None, response=resp, response_body=resp.text)


# ── Issue #133: WebSocket hardening, observability & REST marker recovery ─────


def test_routed_ws_client_fails_fast_on_handshake_error_and_logs_redacted_detail(monkeypatch):
    logs: list[str] = []

    class FailingWSApp:
        def __init__(self, url, **kwargs):
            self.url = url
            self.on_error = kwargs.get("on_error")
            self.on_close = kwargs.get("on_close")
            self.closed = False

        def run_forever(self, **kwargs):
            if self.on_error:
                self.on_error(self, RuntimeError("bad handshake token=hf_secret12345678901234567890"))
            if self.on_close:
                self.on_close(self, 1006, "abnormal closure")

        def close(self):
            self.closed = True

    monkeypatch.setattr(jt, "_RoutedWebSocketApp", FailingWSApp)
    ws = jt.RoutedKernelWebSocketClient(
        "wss://runtime.invalid/api/kernels/k1/channels",
        token="secret-proxy-tok",
        timeout=30.0,
        ping_interval=20.0,
        ping_timeout=10.0,
        reconnect_interval=0,
        on_log=logs.append,
    )
    t0 = time.monotonic()
    with pytest.raises(jt.KernelConnectionLostError) as exc_info:
        ws.start_channels()
    elapsed = time.monotonic() - t0

    assert elapsed < 3.0, f"expected fail-fast handshake failure, waited {elapsed:.2f}s"
    assert "hf_secret12345678901234567890" not in str(exc_info.value)
    assert all("hf_secret12345678901234567890" not in ln for ln in logs)
    assert any("1006" in ln for ln in logs)
    assert jt.is_ws_connection_lost(exc_info.value)
    assert cb._is_transient_network_error(exc_info.value)


def test_routed_ws_client_passes_ping_timeout_and_zero_reconnect(monkeypatch):
    run_kwargs: list[dict] = []

    class ReadyWSApp:
        def __init__(self, url, **kwargs):
            self.url = url
            self.on_open = kwargs.get("on_open")

        def run_forever(self, **kwargs):
            run_kwargs.append(kwargs)
            if self.on_open:
                self.on_open(self)

        def close(self):
            pass

    monkeypatch.setattr(jt, "_RoutedWebSocketApp", ReadyWSApp)
    ws = jt.RoutedKernelWebSocketClient(
        "wss://runtime.invalid/api/kernels/k1/channels",
        timeout=jt.WS_CONNECT_TIMEOUT,
        ping_interval=jt.WS_PING_INTERVAL,
        ping_timeout=jt.WS_PING_TIMEOUT,
        reconnect_interval=0,
    )
    ws.start_channels(shell=False, iopub=False, stdin=False, hb=False, control=False)
    ws.stop_channels()

    assert len(run_kwargs) == 1
    assert run_kwargs[0]["ping_interval"] == 20.0
    assert run_kwargs[0]["ping_timeout"] == 10.0
    assert run_kwargs[0]["reconnect"] == 0


def test_routed_contents_client_read_json_handles_formats_and_404():
    contents = jt.RoutedContentsClient(_session())

    with patch.object(contents, "_request", side_effect=FileNotFoundError("missing")):
        assert contents.read_json(jt.REMOTE_JOB_STATUS_PATH) is None

    payload = {"job_id": "j123", "state": "done"}
    b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    with patch.object(contents, "_request", return_value={"type": "file", "format": "base64", "content": b64}):
        assert contents.read_json(jt.REMOTE_JOB_STATUS_PATH) == payload

    with patch.object(contents, "_request", return_value={"type": "file", "format": "text", "content": json.dumps(payload)}):
        assert contents.read_json(jt.REMOTE_JOB_STATUS_PATH) == payload

    with patch.object(contents, "_request", return_value={"type": "file", "format": "text", "content": "{bad json"}):
        assert contents.read_json(jt.REMOTE_JOB_STATUS_PATH) is None


def test_execute_code_retries_bare_connection_was_lost_in_preflight(tmp_path):
    logs: list[str] = []
    backend = cb.ColabBackend(tmp_path, logs.append)
    sess = _session()
    runtimes = []

    def make_runtime(*args, **kwargs):
        rt = Mock()
        idx = len(runtimes)
        runtimes.append(rt)
        if idx < 2:
            rt.execute_code.side_effect = RuntimeError("Connection was lost.")
        else:
            rt.execute_code.side_effect = [[], [{"output_type": "stream", "text": "ok\n"}]]
        return rt

    with patch.object(cb, "ColabRuntime", side_effect=make_runtime), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_sleep_with_cancel"):
        out = backend.execute_code(sess, "print('ok')")

    assert out == [{"output_type": "stream", "text": "ok\n"}]
    assert len(runtimes) == 3
    for rt in runtimes:
        rt.stop.assert_called_once_with(shutdown_kernel=False)
    assert any("重试" in ln for ln in logs)


def test_execute_code_recovers_mid_run_ws_drop_via_rest_polling_without_reexecuting(tmp_path):
    logs: list[str] = []
    backend = cb.ColabBackend(tmp_path, logs.append)
    sess = _session()
    main_calls = 0

    class DroppingRuntime:
        def __init__(self, *args, **kwargs):
            self.stopped = 0

        def execute_code(self, code, output_hook=None, timeout=None):
            nonlocal main_calls
            if output_hook is None:
                return []
            main_calls += 1
            raise RuntimeError("Connection was lost.")

        def stop(self, shutdown_kernel=False):
            self.stopped += 1

    statuses = iter([
        {"job_id": "j001", "state": "running"},
        {"job_id": "j001", "state": "done", "output": "generated.png"},
    ])
    kstates = iter(["busy", "idle"])
    refresh_forces: list[bool] = []

    def fake_refresh(s, *, force: bool = False):
        refresh_forces.append(force)
        return s

    fake_contents = Mock()
    fake_contents.read_json.side_effect = lambda *_a, **_kw: next(statuses)

    with patch.object(cb, "ColabRuntime", DroppingRuntime), \
         patch.object(backend, "refresh_session", side_effect=fake_refresh), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_probe_kernel_state", side_effect=lambda _s: next(kstates)), \
         patch.object(backend, "_contents_client", return_value=fake_contents), \
         patch.object(backend, "_sleep_with_cancel"):
        out = backend.execute_code(sess, "run()", job_id="j001")

    assert out == []
    assert main_calls == 1, "must wait for in-flight remote job instead of executing twice"
    assert refresh_forces == [False, True, False]
    assert any("正在等待完成并回收结果" in ln for ln in logs)
    assert any("直接拉回结果" in ln for ln in logs)


def test_execute_code_retries_safely_when_ws_drops_and_remote_kernel_is_idle(tmp_path):
    logs: list[str] = []
    backend = cb.ColabBackend(tmp_path, logs.append)
    sess = _session()
    main_calls = 0

    class FlakyOnceRuntime:
        def __init__(self, *args, **kwargs):
            pass

        def execute_code(self, code, output_hook=None, timeout=None):
            nonlocal main_calls
            if output_hook is None:
                return []
            main_calls += 1
            if main_calls == 1:
                raise RuntimeError("Connection was lost.")
            return [{"output_type": "stream", "text": "done\n"}]

        def stop(self, shutdown_kernel=False):
            pass

    fake_contents = Mock()
    fake_contents.read_json.return_value = {"job_id": "j-previous", "state": "done"}

    with patch.object(cb, "ColabRuntime", FlakyOnceRuntime), \
         patch.object(backend, "refresh_session", side_effect=lambda s, **_kw: s), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_probe_kernel_state", return_value="idle"), \
         patch.object(backend, "_contents_client", return_value=fake_contents), \
         patch.object(backend, "_sleep_with_cancel"):
        out = backend.execute_code(sess, "run()", job_id="j-current")

    assert main_calls == 2
    assert out == [{"output_type": "stream", "text": "done\n"}]
    assert any("自动重连执行" in ln for ln in logs)


def test_reconcile_lost_execution_edge_cases():
    logs: list[str] = []

    # 1. Running->idle race: re-reading status sees done and recovers cleanly.
    reads = iter([
        {"job_id": "j1", "state": "running"},
        {"job_id": "j1", "state": "done"},
    ])
    outcome = jt.reconcile_lost_execution(
        job_id="j1",
        refresh_session=lambda _force: None,
        kernel_state=lambda: "idle",
        read_status=lambda: next(reads),
        interrupt_kernel=lambda: None,
        sleep=lambda _d: None,
        cancel_check=lambda: False,
        log=logs.append,
    )
    assert outcome == "done"

    # 2. Remote error surfaces immediately (preserving REF_HASH_MISMATCH for caller retry).
    with pytest.raises(RuntimeError, match="REF_HASH_MISMATCH"):
        jt.reconcile_lost_execution(
            job_id="j2",
            refresh_session=lambda _force: None,
            kernel_state=lambda: "idle",
            read_status=lambda: {"job_id": "j2", "state": "error", "error": "RuntimeError: REF_HASH_MISMATCH"},
            interrupt_kernel=lambda: None,
            sleep=lambda _d: None,
            cancel_check=lambda: False,
            log=logs.append,
        )

    # 3. VM reclaimed raises RuntimeGoneError immediately on first refresh.
    refresh_calls = 0

    def gone(_force):
        nonlocal refresh_calls
        refresh_calls += 1
        raise jt.RuntimeGoneError("gone")

    with pytest.raises(jt.RuntimeGoneError):
        jt.reconcile_lost_execution(
            job_id="j3",
            refresh_session=gone,
            kernel_state=lambda: "idle",
            read_status=lambda: None,
            interrupt_kernel=lambda: None,
            sleep=lambda _d: None,
            cancel_check=lambda: False,
            log=logs.append,
        )
    assert refresh_calls == 1

    # 4. Cancel during REST sleep interrupts remote kernel before raising JobCanceled.
    interrupted = []
    with pytest.raises(JobCanceled):
        jt.reconcile_lost_execution(
            job_id="j4",
            refresh_session=lambda _force: None,
            kernel_state=lambda: "busy",
            read_status=lambda: {"job_id": "j4", "state": "running"},
            interrupt_kernel=lambda: interrupted.append(True),
            sleep=lambda _d: (_ for _ in ()).throw(JobCanceled("canceled")),
            cancel_check=lambda: False,
            log=logs.append,
        )
    assert interrupted == [True]

    # 5. Kernel stays busy without matching marker past grace period -> fails safe without double-run.
    with pytest.raises(jt.KernelConnectionLostError, match="避免重复执行"):
        jt.reconcile_lost_execution(
            job_id="j5",
            refresh_session=lambda _force: None,
            kernel_state=lambda: "busy",
            read_status=lambda: None,
            interrupt_kernel=lambda: None,
            sleep=lambda _d: None,
            cancel_check=lambda: False,
            log=logs.append,
            start_grace=0.0,
        )


def test_worker_run_job_cleans_stale_outputs_and_writes_status_markers(tmp_path, monkeypatch):
    status_path = tmp_path / ".job_status.json"
    stale_png = tmp_path / "generated.png"
    stale_mp4 = tmp_path / "generated.mp4"
    stale_thumb = tmp_path / "generated_thumb.jpg"
    job_file = tmp_path / "job.json"

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _idx: "NVIDIA L4",
            get_device_properties=lambda _idx: SimpleNamespace(total_memory=24 * 1024**3),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(worker, "JOB_STATUS_PATH", status_path)
    monkeypatch.setattr(worker, "STALE_OUTPUT_PATHS", (stale_png, stale_mp4, stale_thumb))
    monkeypatch.setattr(worker, "_comfy_free_vram", lambda: None)
    monkeypatch.setattr(worker, "ensure_env", lambda: None)

    # Case 1: Success cleans stale outputs and transitions running -> done.
    stale_png.write_bytes(b"old-shot")
    stale_mp4.write_bytes(b"old-vid")
    stale_thumb.write_bytes(b"old-thumb")
    observed_mid_status: list[dict] = []

    from draw_studio.colab import worker_image

    def fake_image_job(_worker, _job, _hf):
        assert not stale_png.exists() and not stale_mp4.exists() and not stale_thumb.exists()
        observed_mid_status.append(json.loads(status_path.read_text(encoding="utf-8")))

    monkeypatch.setattr(worker_image, "run", fake_image_job)
    job_file.write_text(json.dumps({"job_id": "j-ok", "mode": "image", "engine": "diffusers"}), encoding="utf-8")
    worker.run_job(str(job_file))
    assert observed_mid_status[0]["job_id"] == "j-ok" and observed_mid_status[0]["state"] == "running"
    done_status = json.loads(status_path.read_text(encoding="utf-8"))
    assert done_status["job_id"] == "j-ok" and done_status["state"] == "done" and done_status["output"] == "generated.png"

    # Case 2: Error records redacted error status (scrubs HF_TOKEN).
    monkeypatch.setenv("HF_TOKEN", "hf_supersecret_token_value_12345")
    monkeypatch.setattr(
        worker_image,
        "run",
        lambda _worker, _j, _h: (_ for _ in ()).throw(RuntimeError("boom with hf_supersecret_token_value_12345")),
    )
    job_file.write_text(json.dumps({"job_id": "j-err", "mode": "image", "engine": "diffusers"}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        worker.run_job(str(job_file))
    err_status = json.loads(status_path.read_text(encoding="utf-8"))
    assert err_status["job_id"] == "j-err" and err_status["state"] == "error"
    assert "hf_supersecret_token_value_12345" not in err_status["error"]
    assert "[REDACTED]" in err_status["error"]

    # Case 3: KeyboardInterrupt writes canceled status.
    def raise_interrupt(_worker, _j, _h):
        raise KeyboardInterrupt()

    monkeypatch.setattr(worker_image, "run", raise_interrupt)
    job_file.write_text(json.dumps({"job_id": "j-cancel", "mode": "image", "engine": "diffusers"}), encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        worker.run_job(str(job_file))
    cancel_status = json.loads(status_path.read_text(encoding="utf-8"))
    assert cancel_status["job_id"] == "j-cancel" and cancel_status["state"] == "canceled"


# ── Issue #139: Non-destructive multi-card grab ───────────────────────────────


def test_ensure_session_never_unassigns_held_gpu_on_503_and_preserves_local_state(tmp_path):
    logs: list[str] = []
    backend = cb.ColabBackend(tmp_path, logs.append)
    held_l4 = _session(endpoint="ep-l4", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4", "L4")]
    cloud._get_assignment.return_value = SimpleNamespace(token="xsrf")
    cloud._post_assignment.side_effect = _http_503()

    with patch.object(backend, "_client", return_value=cloud):
        with pytest.raises(RuntimeError):
            backend.ensure_session(
                gpu="A100",
                fallback_gpus=["H100", "G4"],
                session_name=SESSION_NAME,
                poll_rounds=1,
                allocate_new=True,
            )

    cloud.unassign.assert_not_called()
    stored = backend._local_sessions()
    assert SESSION_NAME in stored
    assert stored[SESSION_NAME].endpoint == "ep-l4"
    assert stored[SESSION_NAME].kernel_id == "k-ep-l4"
    assert any("保留现有 1 台运行中 GPU" in ln for ln in logs)


def test_ensure_session_appends_second_gpu_without_overwriting_existing_slot(tmp_path):
    backend = cb.ColabBackend(tmp_path, lambda _m: None)
    held_l4 = _session(endpoint="ep-l4", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4", "L4")]
    cloud._get_assignment.return_value = SimpleNamespace(token="xsrf")
    cloud._post_assignment.return_value = SimpleNamespace(
        endpoint="ep-a100",
        runtime_proxy_info=SimpleNamespace(
            token="tok-a100",
            url="https://ep-a100.invalid",
            expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
        ),
    )

    with patch.object(backend, "_client", return_value=cloud):
        new_sess = backend.ensure_session(
            gpu="A100",
            session_name=SESSION_NAME,
            allocate_new=True,
        )

    cloud.unassign.assert_not_called()
    assert new_sess.endpoint == "ep-a100"
    assert new_sess.name == "held-ep-a100"
    stored = backend._local_sessions()
    assert stored[SESSION_NAME].endpoint == "ep-l4"
    assert stored[SESSION_NAME].kernel_id == "k-ep-l4"
    assert stored["held-ep-a100"].endpoint == "ep-a100"


def test_manual_grab_with_overlapping_pool_allocates_new_card_instead_of_reusing_held_gpu(tmp_path):
    log = LogBuffer()
    backend = cb.ColabBackend(tmp_path, log)
    held_l4 = _session(endpoint="ep-l4-1", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4-1", "L4")]
    cloud._get_assignment.return_value = SimpleNamespace(token="xsrf")

    def post_assign(_nbh, _tok, _variant, acc, _shape):
        if acc == Accelerator.A100:
            raise _http_503()
        return SimpleNamespace(
            endpoint="ep-l4-2",
            runtime_proxy_info=SimpleNamespace(
                token="tok-l4-2",
                url="https://ep-l4-2.invalid",
                expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )

    cloud._post_assignment.side_effect = post_assign
    studio = Studio(tmp_path, {}, backend, Store(tmp_path / "out", log), log, 600)
    studio.active_gpu = "L4 (HIGH_RAM)"

    with patch.object(backend, "has_credentials", return_value=True), \
         patch.object(backend, "_client", return_value=cloud):
        studio.grab_card(["A100", "L4"], poll_rounds=1, poll_all_proxies=False)
        deadline = time.monotonic() + 5.0
        while studio._grabbing and time.monotonic() < deadline:
            time.sleep(0.02)

    cloud.unassign.assert_not_called()
    assert studio.phase == "ready"
    stored = backend._local_sessions()
    assert stored[SESSION_NAME].endpoint == "ep-l4-1"
    assert stored["held-ep-l4-2"].endpoint == "ep-l4-2"


def test_ensure_session_http_412_preserves_existing_gpu_and_reports_limit(tmp_path):
    backend = cb.ColabBackend(tmp_path, lambda _m: None)
    held_l4 = _session(endpoint="ep-l4", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4", "L4")]
    cloud._get_assignment.return_value = SimpleNamespace(token="xsrf")
    cloud._post_assignment.side_effect = _http_412()

    with patch.object(backend, "_client", return_value=cloud):
        with pytest.raises(RuntimeError) as exc_info:
            backend.ensure_session(gpu="A100", session_name=SESSION_NAME, allocate_new=True)

    cloud.unassign.assert_not_called()
    assert "412" in str(exc_info.value)
    assert "未受影响" in str(exc_info.value)
    assert backend._local_sessions()[SESSION_NAME].endpoint == "ep-l4"


def test_studio_grab_503_preserves_held_gpu_and_rearms_idle_timer(tmp_path):
    log = LogBuffer()
    backend = cb.ColabBackend(tmp_path, log)
    held_l4 = _session(endpoint="ep-l4", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4", "L4")]
    cloud._get_assignment.return_value = SimpleNamespace(token="xsrf")
    cloud._post_assignment.side_effect = _http_503()

    studio = Studio(tmp_path, {}, backend, Store(tmp_path / "out", log), log, 600)
    studio.active_gpu = "L4 (HIGH_RAM)"
    studio.gpu_leases.record(Acquisition(held_l4, True, 0))
    studio.set_idle_minutes(15)
    prev_timer = studio._idle_timer
    assert prev_timer is not None

    with patch.object(backend, "has_credentials", return_value=True), \
         patch.object(backend, "_client", return_value=cloud):
        studio.grab_card(["A100", "H100"], poll_rounds=1, poll_all_proxies=False)
        deadline = time.monotonic() + 5.0
        while studio._grabbing and time.monotonic() < deadline:
            time.sleep(0.02)

    cloud.unassign.assert_not_called()
    assert studio.phase == "error"
    assert studio.active_gpu == "L4 (HIGH_RAM)"
    assert studio._idle_timer is not None and studio._idle_timer is not prev_timer
    assert backend._local_sessions()[SESSION_NAME].endpoint == "ep-l4"
    studio.cancel_idle()


def test_job_execution_passes_job_id_and_recovers_artifact_after_mid_run_ws_drop(tmp_path):
    from draw_studio.generation.parameters import normalize_job

    log = LogBuffer()
    backend = cb.ColabBackend(tmp_path, log)
    studio = Studio(tmp_path, {}, backend, Store(tmp_path / "out", log), log, 600)
    sess = _session(endpoint="ep-l4", accelerator="L4")
    uploaded_job_json: dict = {}
    png_bytes = (
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048
    )

    def fake_upload(_s, local: Path, remote: str):
        if remote == "content/job.json":
            uploaded_job_json.update(json.loads(local.read_text(encoding="utf-8")))

    class DropMidRunRuntime:
        def __init__(self, *args, **kwargs):
            pass

        def execute_code(self, code, output_hook=None, timeout=None):
            if output_hook is None:
                return []
            raise RuntimeError("Connection was lost.")

        def stop(self, shutdown_kernel=False):
            pass

    def fake_download(_s, remote: str, local: Path):
        if remote == "content/generated_thumb.jpg":
            raise FileNotFoundError("no thumb")
        local.write_bytes(png_bytes)

    fake_contents = Mock()
    fake_contents.read_json.side_effect = lambda *_a, **_kw: {
        "job_id": uploaded_job_json["job_id"],
        "state": "done",
        "output": "generated.png",
    }

    with patch.object(backend, "has_credentials", return_value=True), \
         patch.object(backend, "ensure_session", return_value=sess), \
         patch.object(backend, "refresh_session", side_effect=lambda s, **_kw: s), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "remote_cached_refs", return_value=None), \
         patch.object(backend, "upload_file", side_effect=fake_upload), \
         patch.object(backend, "download_file", side_effect=fake_download), \
         patch.object(backend, "_probe_kernel_state", return_value="idle"), \
         patch.object(backend, "_contents_client", return_value=fake_contents), \
         patch.object(cb, "ColabRuntime", DropMidRunRuntime):
        job = studio.enqueue(normalize_job({"prompt": "cinematic harbor", "idle_minutes": 0}))[0]
        done = studio.wait_for_job(job["id"], timeout=5)

    assert done["status"] == "done", done
    assert uploaded_job_json["job_id"] == job["id"]
    assert done["round_id"] is not None
    studio.shutdown()


def test_auto_grab_plan_still_reuses_held_gpu_via_prefer_held(tmp_path):
    backend = cb.ColabBackend(tmp_path, lambda _m: None)
    held_l4 = _session(endpoint="ep-l4", accelerator="L4", name=SESSION_NAME)
    backend._save_session(held_l4)

    cloud = Mock(spec=cb.Client)
    cloud.session = Mock()
    cloud.list_assignments.return_value = [_live_assignment("ep-l4", "L4")]

    with patch.object(backend, "_client", return_value=cloud):
        reused = backend.ensure_session(
            gpu="A100",
            session_name=SESSION_NAME,
            prefer_held=True,
            allocate_new=False,
        )

    assert reused.endpoint == "ep-l4"
    cloud._post_assignment.assert_not_called()
    cloud.unassign.assert_not_called()



@pytest.mark.parametrize("drop", [True, False], ids=["ws-dropped", "terminal-event-lost"])
def test_observed_inference_cannot_be_repeated_or_treated_as_done_when_status_disappears(tmp_path, drop):
    from draw_studio.colab.worker_events import PREFIX

    backend = cb.ColabBackend(tmp_path, lambda _s: None)
    calls = []

    class Incomplete:
        def __init__(self, *args, **kwargs):
            pass

        def execute_code(self, code, output_hook=None, timeout=None):
            if output_hook is None:
                return []
            calls.append(code)
            event = {"v": 1, "job_id": "j-primary", "seq": 1, "kind": "status", "data": {"state": "running"}}
            output_hook({"output_type": "stream", "text": PREFIX + json.dumps(event) + "\n"})
            if drop:
                raise RuntimeError("Connection was lost.")
            return []

        def stop(self, shutdown_kernel=False):
            pass

    with patch.object(cb, "ColabRuntime", Incomplete), \
         patch.object(backend, "refresh_session", side_effect=lambda s, **_kw: s), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_probe_kernel_state", return_value="idle"), \
         patch.object(backend, "_contents_client") as content, patch.object(backend, "_sleep_with_cancel"):
        content.return_value.read_json.return_value = None
        with pytest.raises(jt.KernelOutcomeUnknown):
            backend.execute_code(_session(), "run()", job_id="j-primary")
        assert len(calls) == 1
        content.return_value.read_json.assert_called_once()
