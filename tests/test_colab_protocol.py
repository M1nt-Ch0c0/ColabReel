"""Replay the Colab control plane and Jupyter events through the actual app and ContentsClient."""
import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests
from fastapi import FastAPI, HTTPException, Request
from PIL import Image

from draw_studio.application import create_app
from draw_studio.colab import client
from draw_studio.generation.studio import SESSION_NAME
from tests.http_fixture import mp4, png, serving


@pytest.mark.parametrize(("kernel_error", "video", "broken_journal"), [
    (False, False, False), (True, False, False), (False, True, False), (True, True, False),
    (False, True, True), (True, True, True),
], ids=["save-and-release", "kernel-error-and-release", "h3-journal", "h3-interruption",
        "h3-success-with-journal-failure", "h3-interruption-with-journal-failure"])
def test_generate_through_colab_protocol(tmp_path, monkeypatch, kernel_error, video, broken_journal):
    if broken_journal:
        sink = Mock(side_effect=RuntimeError("fixture journal failure"))
        monkeypatch.setattr("draw_studio.generation.studio.append_event", sink)
    uploaded = {}
    returned = mp4(tmp_path / "clip.mp4", audio=True).read_bytes() if video else png()
    contents = FastAPI()

    @contents.get("/api/kernels")
    def kernels(request: Request):
        assert request.headers["X-Colab-Runtime-Proxy-Token"] == "fixture"
        return []

    @contents.put("/api/contents/{path:path}")
    def upload(path: str, body: dict, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == "fixture"
        assert body["path"] == path and body["format"] == "base64"
        uploaded[path] = base64.b64decode(body["content"], validate=True)
        return {"path": path}

    @contents.get("/api/contents/{path:path}")
    def download(path: str, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == "fixture"
        if path != ("content/generated.mp4" if video else "content/generated.png"):
            raise HTTPException(404)
        return {"type": "file", "format": "base64", "content": base64.b64encode(returned).decode()}

    def execute(code, *, output_hook=None, timeout=None):
        if output_hook is None:
            return []
        assert "colab_worker.run_job('/content/job.json')" in code
        assert json.loads(uploaded["content/job.json"])["prompt"] == "A harbour at dawn"
        assert b"def run_job(" in uploaded["content/colab_worker.py"]
        assert b"def fastest_feasible(" in uploaded["content/memory_planner.py"]
        assert b"def host_snapshot(" in uploaded["content/h3_telemetry.py"]
        if video:
            assert json.loads(uploaded["content/job.json"])["h3_precision"] == "int8_encoder"
            assert b"class Layout:" in uploaded["content/h3_execution.py"]
            payload = dict(v=2, attempt="test-h3", seq=1, event="plan", bucket="b", signature="chosen",
                           cache="checkpoint", stage_gib={"encode": 8}, alternatives=[{"model": "x" * 750}])
            record = "H3METRIC " + json.dumps(payload)
            for fragment in [record[:350], record[350:] + "\n", record + "\n"]:
                output_hook({"output_type": "stream", "text": fragment})
            if not kernel_error:
                output_hook({"output_type": "stream", "text": 'H3METRIC {"v":2,"attempt":"test-h3","seq":2,"event":"finish","status":"ok","gpu_peak":8.1}\n'})
        else:
            assert b"class ImageShape:" in uploaded["content/image_offload.py"]
            assert b"def stages(" in uploaded["content/qwen_image.py"]
            assert "image_offload" in code  # Re-import planners when the worker revision changes.
        for fragment in [" 50%|#####     | 1/2 [00:01<00:01", ", 1.00it/s]\r", "kernel completed\n"]:
            output_hook({"output_type": "stream", "text": fragment})
        if kernel_error:
            # Some transports deliver an error to the hook and an empty final result list.
            output_hook({"output_type": "error", "ename": "RuntimeError", "evalue": "fixture kernel failure"})
        return []

    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    app = create_app(root=tmp_path)
    with serving(contents) as gateway, serving(app) as origin, requests.Session() as http:
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture"
        rt = app.state.runtime
        cloud = Mock(spec=client.Client)
        cloud.list_assignments.return_value = []
        assignment = SimpleNamespace(endpoint="fixture-endpoint", runtime_proxy_info=SimpleNamespace(
            token="fixture", url=gateway, expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1)))
        with patch.object(rt.colab, "_client", return_value=cloud), patch.object(rt.colab, "has_credentials", return_value=True), \
             patch.object(rt.colab, "_assign_with_retries", return_value=assignment), patch.object(client, "ColabRuntime", autospec=True) as runtime:
            runtime.return_value.execute_code.side_effect = execute
            payload = {"prompt": "A harbour at dawn", "gpu": "T4", "auto_fallback": False, "idle_minutes": 0}
            if video:
                payload.update(mode="video", workflow="t2va", h3_precision="int8_encoder")
            response = http.post(origin + "/api/generate", json=payload, timeout=5)
            assert response.status_code == 202, response.text
            job = rt.studio.wait_for_job(response.json()["jobs"][0]["id"], timeout=15)
            assert job["status"] == ("error" if kernel_error else "done"), job
            if kernel_error:
                assert "fixture kernel failure" in job["error"]
                assert rt.store.latest() is None
            else:
                record = rt.store.latest()
                assert record["id"] == job["round_id"]
                media = rt.store.media_path(record["id"])[1]
                if not video:
                    with Image.open(media) as image:
                        assert image.size == (900, 600)
                assert media.read_bytes() == returned
            if broken_journal:
                assert sink.call_args.args[1]["event"] == "host_terminal"
            elif video:
                summary = http.get(origin + "/api/queue/" + job["id"] + "/memory", timeout=5).json()
                attempt, = summary["attempts"]
                assert attempt["status"] == ("error" if kernel_error else "ok")
                assert len(attempt["plan"]["alternatives"][0]["model"]) == 750
                journal = tmp_path / "out" / "telemetry" / "h3" / (job["id"] + ".jsonl")
                assert sum(json.loads(line)["event"] == "plan" for line in journal.read_text().splitlines()) == 1
            rt.colab.release_all(SESSION_NAME)
            cloud.unassign.assert_called_once_with("fixture-endpoint")
            assert rt.colab._store.get(SESSION_NAME) is None


def _make_session(url: str = "https://8080-gpu.prod.r.colab.dev") -> client.SessionState:
    return client.SessionState(
        name="colab-studio",
        token="fixture",
        url=url,
        endpoint="gpu-ep",
        token_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        variant="GPU",
        accelerator="G4",
        machine_shape="HIGH_RAM",
    )


def test_execute_code_retries_socks_ruleset_error_and_stops_failed_runtime(tmp_path):
    logs: list[str] = []
    backend = client.ColabBackend(tmp_path, logs.append)
    sess = _make_session()
    err_0x02 = requests.exceptions.ConnectionError(
        "SOCKSHTTPSConnectionPool(host='8080-gpu.prod.r.colab.dev', port=443): "
        "Failed to establish a new connection: 0x02: Connection not allowed by ruleset"
    )
    runtimes = []

    def make_runtime(*args, **kwargs):
        rt = Mock()
        idx = len(runtimes)
        runtimes.append(rt)
        if idx < 2:
            rt.execute_code.side_effect = err_0x02
        else:
            rt.execute_code.side_effect = [
                [],
                [{"output_type": "stream", "text": "done\n"}],
            ]
        return rt

    with patch.object(client, "ColabRuntime", side_effect=make_runtime), \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_sleep_with_cancel"):
        outputs = backend.execute_code(sess, "print('ok')")

    assert outputs == [{"output_type": "stream", "text": "done\n"}]
    assert len(runtimes) == 3
    runtimes[0].stop.assert_called_once_with(shutdown_kernel=False)
    runtimes[1].stop.assert_called_once_with(shutdown_kernel=False)
    runtimes[2].stop.assert_called_once_with(shutdown_kernel=False)
    assert any("重试" in ln for ln in logs)


def test_execute_code_raises_clear_message_when_socks_ruleset_persists(tmp_path):
    logs: list[str] = []
    backend = client.ColabBackend(tmp_path, logs.append)
    sess = _make_session()
    err_0x02 = requests.exceptions.ConnectionError(
        "SOCKSHTTPSConnection(host='8080-gpu.prod.r.colab.dev', port=443): "
        "Failed to establish a new connection: 0x02: Connection not allowed by ruleset"
    )

    with patch.object(client, "ColabRuntime") as rt_cls, \
         patch.object(backend, "_ensure_kernel_idle"), \
         patch.object(backend, "_sleep_with_cancel"):
        rt_cls.return_value.execute_code.side_effect = err_0x02
        with pytest.raises(RuntimeError) as exc_info:
            backend.execute_code(sess, "print('ok')")

    msg = str(exc_info.value)
    assert "0x02" in msg and "代理并发连接数" in msg
    assert rt_cls.call_count == 4


def test_upload_file_retries_transient_connection_error(tmp_path):
    logs: list[str] = []
    backend = client.ColabBackend(tmp_path, logs.append)
    sess = _make_session()
    local_file = tmp_path / "payload.txt"
    local_file.write_text("hello", encoding="utf-8")

    attempts = {"n": 0}

    def fake_upload(_local, _remote):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise requests.exceptions.ConnectionError("0x02: Connection not allowed by ruleset")

    with patch.object(client, "ContentsClient") as cc_cls, \
         patch.object(backend, "_sleep_with_cancel"):
        cc_cls.return_value.upload.side_effect = fake_upload
        backend.upload_file(sess, local_file, "content/payload.txt")

    assert attempts["n"] == 2
    assert any("上传文件 payload.txt" in ln for ln in logs)


def test_client_sessions_are_closed_after_status_and_ensure_session(tmp_path):
    logs: list[str] = []
    backend = client.ColabBackend(tmp_path, logs.append)
    backend.token_path.write_text("{}", encoding="utf-8")

    status_session = Mock()
    status_client = Mock(spec=client.Client)
    status_client.session = status_session
    status_client.colab_domain = "https://colab.research.google.com"
    status_client._strip_xssi_prefix.return_value = "{}"
    status_client.get_consumption_user_info.return_value = SimpleNamespace(
        paid_compute_units_balance=10.0,
        consumption_rate_hourly=1.0,
        assignments_count=0,
    )
    status_client.list_assignments.return_value = []

    with patch.object(backend, "_client", return_value=status_client):
        rep = backend._fetch_status_sync()
    assert rep["ok"] is True
    status_session.close.assert_called_once()

    ensure_session = Mock()
    ensure_client = Mock(spec=client.Client)
    ensure_client.session = ensure_session
    ensure_client.list_assignments.return_value = []
    ensure_client._get_assignment.return_value = SimpleNamespace(token="xsrf")
    ensure_client._post_assignment.return_value = SimpleNamespace(
        endpoint="ep-1",
        runtime_proxy_info=SimpleNamespace(
            token="tok",
            url="https://example.invalid",
            expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
        ),
    )

    with patch.object(backend, "_client", return_value=ensure_client):
        sess = backend.ensure_session(gpu="G4", high_mem=True)
    assert sess.endpoint == "ep-1"
    ensure_session.close.assert_called_once()
