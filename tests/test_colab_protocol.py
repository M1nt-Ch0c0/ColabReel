"""Replay the Colab control plane and Jupyter events through the actual app and ContentsClient."""
import base64
import json
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests
from fastapi import FastAPI, HTTPException, Request, WebSocket
from PIL import Image

from draw_studio.application import create_app
from draw_studio.colab import client
from draw_studio.generation.parameters import normalize_job
from draw_studio.generation.studio import SESSION_NAME
from draw_studio.runtime import Runtime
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


def _live_assignment(ep, url, gpu="A100", variant="GPU"):
    return SimpleNamespace(endpoint=ep, accelerator=client.Accelerator[gpu],
                           variant=SimpleNamespace(name=variant), machine_shape=client.Shape.HIGH_RAM,
                           runtime_proxy_info=SimpleNamespace(url=url + "/" + ep, token="token-" + ep,
                               expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1)))


def test_operation_held_only_uses_live_endpoints_and_preserves_legacy_allocation(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=test\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)
    app = create_app(root=tmp_path, services=rt)
    cloud = Mock(spec=client.Client)
    cloud.list_assignments.return_value = []
    cached_status = {
        **rt.colab._unauthed_report(),
        "authed": True,
        "any_running": True,
        "sessions": [{"endpoint": "gone", "name": "fixture", "gpu": "H100", "shape": "High-RAM"}],
    }
    legacy_card = _make_session("https://gpu-ep.invalid")
    legacy_card.accelerator = "H100"
    scope = "cr_" + "a" * 32
    with (
        patch.object(rt.colab, "has_credentials", return_value=True),
        patch.object(rt.colab, "status_report", return_value=cached_status),
        patch.object(rt.colab, "_client", return_value=cloud),
        patch.object(rt.colab, "ensure_session", return_value=legacy_card) as allocate,
        patch.object(rt.colab, "remote_cached_refs", return_value=set()),
        patch.object(rt.colab, "upload_file"),
        patch.object(rt.colab, "execute_code"),
        patch.object(rt.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(png())),
        serving(app) as origin,
        requests.Session() as http,
    ):
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture"
        status = http.get(origin + "/api/status", timeout=5)
        assert status.status_code == 200, status.text
        assert status.json()["colab"]["sessions"][0]["endpoint"] == "gone"
        operation = rt.operations.create(scope, "held-approval", normalize_job({"prompt": "City walk", "count": 2}))
        base = f"{origin}/api/workflows/agent/operations/{operation['operation_id']}"

        response = http.post(base + "/approve", json={"held_only": True}, timeout=5)
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        assert len(items) == 2
        for item in items:
            job = rt.studio.wait_for_job(item["job_id"], timeout=5)
            assert job["status"] == "error" and job["held_only"], job
            assert "没有已持有的 GPU" in job["error"]
        allocate.assert_not_called()

        cloud.list_assignments.return_value = [
            _live_assignment("left", "http://127.0.0.1", "A100"),
            _live_assignment("right", "http://127.0.0.1", "G4"),
        ]
        response = http.post(base + "/retry-failed", json={"held_only": True, "item_keys": [i["item_key"] for i in items]},
                             timeout=5)
        assert response.status_code == 200, response.text
        jobs = [rt.studio.wait_for_job(item["job_id"], timeout=8) for item in response.json()["items"]]
        assert all(job["status"] == "done" and job["held_only"] for job in jobs), jobs
        assert {job["runtime_endpoint"] for job in jobs} == {"left", "right"}
        allocate.assert_not_called()

        cloud.list_assignments.return_value = []
        legacy = rt.operations.create(scope, "legacy-approval", normalize_job({"prompt": "City portrait"}))
        response = http.post(f"{origin}/api/workflows/agent/operations/{legacy['operation_id']}/approve", timeout=5)
        assert response.status_code == 200, response.text
        item, = response.json()["items"]
        job = rt.studio.wait_for_job(item["job_id"], timeout=5)
        assert (job["status"], job["held_only"], job["runtime_endpoint"]) == ("done", False, legacy_card.endpoint), job
        allocate.assert_called_once()
        assert allocate.call_args.kwargs["gpu"] == "H100"


@pytest.mark.parametrize("approval_body", [None, {"held_only": True, "wait_for_gpu": True}],
                         ids=["legacy-client", "workbench-client"])
def test_prestart_joins_one_grab_through_503_and_runs_the_frozen_jobs(tmp_path, monkeypatch, approval_body):
    secret = tmp_path / "secret.env"
    secret.write_text("password=test\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("COLAB_CLI_RETRY_BACKOFF", "10")
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)
    app = create_app(root=tmp_path, services=rt)
    cloud = Mock(spec=client.Client)
    live = []
    cloud.list_assignments.side_effect = lambda: list(live)
    cloud._get_assignment.return_value = SimpleNamespace(token="grant")
    busy = requests.Response()
    busy.status_code = 503
    busy._content = b"Fixture capacity unavailable"
    acquired = _live_assignment("allocated", "http://127.0.0.1", "G4")
    waiting, proceed = threading.Event(), threading.Event()
    observed = []

    def assign(*_args):
        if not waiting.is_set():
            raise client.ColabRequestError("Service unavailable", request=None, response=busy)
        live.append(acquired)
        return acquired

    def backoff(delay, cancel_check):
        assert delay == 10 and not cancel_check()
        waiting.set()
        assert proceed.wait(8)

    def upload(session, local, remote):
        if remote.endswith("reference.bin"):
            observed.append((session.endpoint, local.read_bytes()))

    cloud._post_assignment.side_effect = assign
    old_ref = png((32, 32), "red")
    with serving(app) as origin, requests.Session() as http, \
         patch.object(rt.colab, "has_credentials", return_value=True), patch.object(rt.colab, "_client", return_value=cloud), \
         patch.object(rt.colab, "_sleep_with_cancel", side_effect=backoff), patch.object(rt.colab, "upload_file", side_effect=upload), \
         patch.object(rt.colab, "execute_code"), patch.object(rt.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(png())):
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture"
        rt.studio.set_ref("first", old_ref, "fixture")
        operation = rt.operations.create("cr_" + "a" * 32, "prestart-test", normalize_job({"prompt": "Evening light"}))
        path = f"{origin}/api/workflows/agent/operations/{operation['operation_id']}/approve"
        response = http.post(origin + "/api/generate", json={"prompt": "A quiet harbour", "has_image": True,
                             "grab": {"gpu_pool": ["G4"], "poll_rounds": 2}}, timeout=5)
        assert response.status_code == 202, response.text
        direct, = response.json()["jobs"]
        try:
            assert waiting.wait(5)
            assert direct["stage"] == "waiting_for_gpu"
            rt.studio.set_ref("first", png((32, 32), "green"), "replacement")
            response = http.post(path, json=approval_body, timeout=5)
            assert response.status_code == 200, response.text
            approved = response.json()
            assert approved["state"] == "queued"
            assistant, = approved["items"]
            assert http.post(path, json=approval_body, timeout=5).json()["items"] == approved["items"]
            snapshot = rt.studio.snapshot()
            assert snapshot["current"] is None and snapshot["grab"]["round"] == 1
            assert [j["id"] for j in snapshot["queue"]] == [direct["id"], assistant["job_id"]]
        finally:
            proceed.set()
        for jid in (direct["id"], assistant["job_id"]):
            job = rt.studio.wait_for_job(jid, timeout=8)
            assert (job["status"], job["runtime_endpoint"]) == ("done", acquired.endpoint), job
        assert rt.operations.get(operation["operation_id"])["state"] == "done"
        assert observed == [(acquired.endpoint, old_ref)]
        assert cloud._post_assignment.call_count == 2
        cloud.unassign.assert_not_called()


@pytest.mark.parametrize("resume", ["manual-grab", "legacy-job"])
def test_exhausted_grab_restores_queue_and_accepts_new_allocation(tmp_path, monkeypatch, resume):
    secret = tmp_path / "secret.env"
    secret.write_text("password=test\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    rt = Runtime.open(tmp_path)
    options = {"gpu_pool": ["G4"], "poll_rounds": 2, "poll_all_proxies": False}
    with patch.object(rt.colab, "has_credentials", return_value=True), patch.object(rt.colab, "held_gpu_sessions", return_value={}), \
         patch.object(rt.colab, "ensure_session", side_effect=RuntimeError("HTTP 503")) as allocate:
        job, = rt.studio.enqueue(normalize_job({"prompt": "A lake at sunrise"}), grab=options)
        with rt.studio._work:
            assert rt.studio._work.wait_for(lambda: rt.studio.phase == "error" and not rt.studio._grabbing, timeout=5)
        assert rt.studio.find_job(job["id"])["stage"] == "waiting_for_gpu"
        assert json.loads(rt.studio.queue_state_path.read_text())["grab_plan"] is None
        allocate.assert_called_once()
    rt.shutdown()

    restarted = Runtime.open(tmp_path)
    card = _make_session()
    held = {}

    def acquire(**_kwargs):
        held[card.endpoint] = card
        return card

    try:
        with patch.object(restarted.colab, "has_credentials", return_value=True), \
             patch.object(restarted.colab, "held_gpu_sessions", side_effect=lambda: dict(held)), \
             patch.object(restarted.colab, "ensure_session", side_effect=acquire) as allocate, \
             patch.object(restarted.colab, "upload_file"), patch.object(restarted.colab, "execute_code"), \
             patch.object(restarted.colab, "download_file", side_effect=lambda s, r, p: p.write_bytes(png())):
            assert restarted.studio.recover()["queued"] == 1
            assert restarted.studio.find_job(job["id"])["stage"] == "waiting_for_gpu"
            allocate.assert_not_called()
            if resume == "manual-grab":
                restarted.studio.grab_card(**options)
            else:
                legacy, = restarted.studio.enqueue(normalize_job({"prompt": "Another lake", "gpu": "G4"}))
                result = restarted.studio.wait_for_job(legacy["id"], timeout=8)
                assert (result["status"], result["runtime_endpoint"]) == ("done", card.endpoint), result
            finished = restarted.studio.wait_for_job(job["id"], timeout=8)
            assert (finished["status"], finished["runtime_endpoint"]) == ("done", card.endpoint), finished
            allocate.assert_called_once()
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("stop_only", [False, True], ids=["remove-last-task", "stop-grab"])
def test_cancel_prestart_discards_a_late_allocation(tmp_path, monkeypatch, stop_only):
    secret = tmp_path / "secret.env"
    secret.write_text("password=test\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    rt = Runtime.open(tmp_path)
    card = _live_assignment("late-card", "http://127.0.0.1", "G4")
    cloud = Mock(spec=client.Client)
    cloud.list_assignments.return_value = []
    cloud._get_assignment.return_value = SimpleNamespace(token="grant")
    pending, respond = threading.Event(), threading.Event()

    def assign(*_args):
        pending.set()
        assert respond.wait(5)
        return card

    cloud._post_assignment.side_effect = assign
    try:
        with patch.object(rt.colab, "has_credentials", return_value=True), patch.object(rt.colab, "_client", return_value=cloud):
            job, = rt.studio.enqueue(normalize_job({"prompt": "A red lighthouse"}),
                                     grab={"gpu_pool": ["G4"], "poll_rounds": 1, "poll_all_proxies": False})
            try:
                assert pending.wait(4)
                if stop_only:
                    rt.studio.cancel_grab()
                else:
                    assert rt.studio.remove_queued(job["id"])
            finally:
                respond.set()
            with rt.studio._work:
                assert rt.studio._work.wait_for(lambda: not rt.studio._grabbing, timeout=5)
            cloud.unassign.assert_called_once_with(card.endpoint)
            assert rt.studio.phase == "idle"
            assert rt.studio.find_job(job["id"])["status"] == ("queued" if stop_only else "canceled")
    finally:
        rt.shutdown()


@pytest.mark.parametrize("action", ["finish-both", "cancel-image", "release-all"])
def test_two_held_endpoints_overlap_on_kernel_wire(tmp_path, monkeypatch, action):
    """Both Jupyter servers must receive the worker execute_request before either can reply."""
    import asyncio
    import shutil
    import threading
    import time
    from uuid import uuid4

    from fastapi import WebSocketDisconnect
    from draw_studio.runtime import Runtime

    sockets = FastAPI()
    files = {"left": {}, "right": {}}
    progress = {"left": 23, "right": 67}
    gates = {ep: threading.Event() for ep in files}
    barrier = threading.Barrier(3)
    remote_jobs = []
    interrupted = []
    image_bytes = png()
    video_bytes = mp4(tmp_path / "video.mp4").read_bytes()

    def kernel(ep):
        return {"id": "kernel-" + ep, "name": "python3", "execution_state": "idle", "connections": 1,
                "last_activity": "2026-01-01T00:00:00Z"}

    @sockets.get("/{ep}/api/kernels")
    def kernels(ep: str, request: Request):
        assert request.headers["X-Colab-Runtime-Proxy-Token"] == "token-" + ep
        return [kernel(ep)]

    @sockets.get("/{ep}/api/kernels/{kid}")
    def model(ep: str, kid: str):
        assert kid == kernel(ep)["id"]
        return kernel(ep)

    @sockets.post("/{ep}/api/kernels/{kid}/interrupt")
    def interrupt(ep: str, kid: str):
        assert kid == kernel(ep)["id"]
        interrupted.append(ep)
        gates[ep].set()
        return {}

    @sockets.put("/{ep}/api/contents/{path:path}")
    def upload(ep: str, path: str, body: dict, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == "token-" + ep
        files[ep][path] = base64.b64decode(body["content"], validate=True)
        return {"path": path}

    @sockets.get("/{ep}/api/contents/{path:path}")
    def download(ep: str, path: str, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == "token-" + ep
        if path != ("content/generated.png" if ep == "left" else "content/generated.mp4"):
            raise HTTPException(404)
        media = image_bytes if ep == "left" else video_bytes
        return {"type": "file", "format": "base64", "content": base64.b64encode(media).decode()}

    @sockets.websocket("/{ep}/api/kernels/{kid}/channels")
    async def channels(ws: WebSocket, ep: str, kid: str):
        assert ep in gates and kid == kernel(ep)["id"]
        assert ws.headers["X-Colab-Runtime-Proxy-Token"] == "token-" + ep
        await ws.accept()
        try:
            while True:
                request = await ws.receive_json()
                parent = request["header"]

                async def reply(channel, kind, content):
                    mid = uuid4().hex
                    await ws.send_json(dict(channel=channel, msg_type=kind, msg_id=mid,
                                            header=dict(parent, msg_id=mid, msg_type=kind), parent_header=parent,
                                            content=content, metadata={}, buffers=[]))

                if parent["msg_type"] == "kernel_info_request":
                    await reply("shell", "kernel_info_reply", {"status": "ok", "protocol_version": "5.3"})
                else:
                    assert parent["msg_type"] == "execute_request"
                    if "colab_worker.run_job('/content/job.json')" in request["content"]["code"]:
                        payload = json.loads(files[ep]["content/job.json"])
                        remote_jobs.append((ep, payload["prompt"]))
                        assert payload["runtime_endpoint"] == ep and payload["gpu"] == "A100"
                        await reply("iopub", "stream", {"name": "stdout", "text": f"sample: {progress[ep]}%|###| 1/4 [1s]\n"})
                        if payload["prompt"] != "follow-up":
                            await asyncio.to_thread(barrier.wait, 30)
                            assert await asyncio.to_thread(gates[ep].wait, 60)
                    await reply("shell", "execute_reply", {"status": "ok", "execution_count": 1})
                await reply("iopub", "status", {"execution_state": "idle"})
        except WebSocketDisconnect:
            pass

    secret = tmp_path / "secret.env"
    secret.write_text("password=test\ntoken=fixture\n")
    for key, value in {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0", "no_proxy": "127.0.0.1,localhost",
                       "NO_PROXY": "127.0.0.1,localhost"}.items():
        monkeypatch.setenv(key, value)
    app = create_app(root=tmp_path)
    with serving(sockets) as gateway, serving(app) as origin, requests.Session() as http:
        rt = app.state.runtime
        rt.studio.set_idle_minutes(0)
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture"
        live = [_live_assignment("cpu", gateway, "NONE", "DEFAULT"), _live_assignment("left", gateway),
                _live_assignment("right", gateway), _live_assignment("tpu", gateway, "V5E1", "TPU")]
        cloud = Mock(spec=client.Client)
        cloud.list_assignments.side_effect = lambda: list(live)
        cloud.unassign.side_effect = lambda ep: live.remove(next(a for a in live if a.endpoint == ep))

        def post(path, body):
            return http.post(origin + "/api/" + path, json=body, timeout=5)

        def submit(**payload):
            res = post("generate", payload)
            assert res.status_code == 202, res.text
            return res.json()["jobs"][0]["id"]

        with patch.object(rt.colab, "has_credentials", return_value=True), patch.object(rt.colab, "_client", return_value=cloud), \
             patch.object(rt.colab, "ensure_session", side_effect=AssertionError("held job attempted allocation")) as provision:
            try:
                rt.studio.set_ref("first", image_bytes, "test")
                left = submit(prompt="first image", has_image=True, workflow_run_id="wr_test", runtime_endpoint="left")
                after = submit(prompt="follow-up", has_image=True, held_only=True, runtime_endpoint="left")
                right = submit(prompt="video", mode="video", held_only=True, auto_fallback=True, poll_rounds=9)
                barrier.wait(30)
                assert set(remote_jobs) == {("left", "first image"), ("right", "video")}
                deadline = time.monotonic() + 8
                while True:
                    q = http.get(origin + "/api/queue", timeout=5).json()
                    seen = {j["id"]: j["progress"]["pct"] for j in q["running"] if j["progress"]}
                    if seen == {left: 23, right: 67} or time.monotonic() >= deadline:
                        break
                    time.sleep(.02)
                assert seen == {left: 23, right: 67}
                assert q["current"]["id"] == left and [j["id"] for j in q["queue"]] == [after]
                assert files["left"]["content/reference.bin"] == image_bytes
                assert "content/reference.bin" not in files["right"]
                assert "content/h3_execution.py" in files["right"] and "content/h3_execution.py" not in files["left"]

                # A crash with two live jobs retains both interrupts and the exact waiting reference.
                restart_root = tmp_path / "restart"
                shutil.copytree(rt.store.out, restart_root / "out")
                restarted = Runtime.open(restart_root)
                try:
                    restarted.studio.recover()
                    assert {j["id"]: j["status"] for j in restarted.studio.snapshot()["history"]} == {
                        left: "error", right: "error"}
                    assert restarted.studio.find_job(after)["runtime_endpoint"] == "left"
                    assert restarted.studio._ref_snapshot_path(after, "first").read_bytes() == image_bytes
                finally:
                    restarted.shutdown()

                conflict = post("release", {"endpoint": "left"})
                assert conflict.status_code == 409 and left in conflict.text
                assert post("release", {"endpoint": "right"}).status_code == 409
                if action == "release-all":
                    assert post("release", {}).ok
                    for jid in (left, after, right):
                        assert rt.studio.wait_for_job(jid, timeout=20)["status"] == "canceled"
                    with rt.studio._work:
                        assert rt.studio._work.wait_for(lambda: not rt.studio._releasing_all, 10)
                    assert rt.studio.snapshot()["phase"] == "idle"
                    assert set(interrupted) == {"left", "right"}
                    assert not live and not rt.studio.busy()
                    provision.assert_not_called()
                    return
                cancel_image = action == "cancel-image"
                if cancel_image:
                    assert post(f"queue/{left}/cancel", {}).ok
                else:
                    gates["left"].set()
                assert rt.studio.wait_for_job(left, timeout=20)["status"] == ("canceled" if cancel_image else "done")
                assert rt.studio.wait_for_job(after, timeout=20)["status"] == "done"
                assert rt.studio.find_job(right)["status"] == "running"
                assert remote_jobs[-1] == ("left", "follow-up")
                assert interrupted == (["left"] if cancel_image else [])

                assert post("release", {"endpoint": "left"}).json()["released"] is True
                assert post("release", {"endpoint": "left"}).json()["released"] is False
                cloud.unassign.assert_called_once_with("left")
                assert {s.endpoint for s in rt.colab._local_sessions().values()} == {"right"}
                gates["right"].set()
                assert rt.studio.wait_for_job(right, timeout=20)["status"] == "done"
                assert rt.store.media_path(rt.studio.find_job(right)["round_id"])[1].read_bytes() == video_bytes
                for ep in ("left", "cpu", "tpu", "colab-studio"):
                    missing = submit(prompt="exact target only", workflow_run_id="wr_test", runtime_endpoint=ep)
                    result = rt.studio.wait_for_job(missing, timeout=20)
                    assert result["status"] == "error" and ep in result["error"]
                live[:] = live[:1]
                empty = submit(prompt="GPU required", workflow_run_id="wr_test", auto_fallback=True)
                assert rt.studio.wait_for_job(empty, timeout=20)["status"] == "error"
                provision.assert_not_called()
                cloud.unassign.assert_called_once_with("left")
            finally:
                for gate in gates.values():
                    gate.set()
                barrier.abort()


def test_release_failure_retains_only_the_affected_endpoint_for_retry(tmp_path):
    backend = client.ColabBackend(tmp_path, lambda line: None)
    live = [_live_assignment(ep, "http://fixture") for ep in ("left", "right")]
    cloud = Mock(spec=client.Client)
    cloud.list_assignments.side_effect = lambda: list(live)
    for assignment in live:
        backend._save_session(backend._held_session(assignment, None, "saved-" + assignment.endpoint))
    backend._status_cache = {"sessions": [{"endpoint": a.endpoint} for a in live], "any_running": True}

    def unassign(ep):
        if ep == "left":
            raise RuntimeError("provider refused")
        live[:] = [a for a in live if a.endpoint != ep]

    cloud.unassign.side_effect = unassign
    with patch.object(backend, "_client", return_value=cloud), patch.object(backend, "has_credentials", return_value=True):
        with pytest.raises(RuntimeError, match="provider refused"):
            backend.release_endpoint("left")
        assert len(backend._local_sessions()) == 2
        assert len(backend._status_cache["sessions"]) == 2
        with pytest.raises(RuntimeError, match="left"):
            backend.release_all()
        assert [s.endpoint for s in backend._local_sessions().values()] == ["left"]
        assert backend._status_cache["sessions"] == [{"endpoint": "left"}]
        # The assignment can expire between listing it and sending unassign.
        response = requests.Response()
        response.status_code = 404
        cloud.unassign.side_effect = client.ColabRequestError("gone", None, response)
        assert backend.release_endpoint("left") == (False, [])
        assert not backend._local_sessions() and not backend._status_cache["any_running"]

        # A just-completed assignment may not appear in list_assignments yet.
        cloud.list_assignments.side_effect = AssertionError("late cleanup must use the assignment response")
        cloud.unassign.side_effect = None
        backend.discard_acquired_session(_make_session())
        cloud.unassign.assert_called_with("gpu-ep")


def test_studio_vision_fallback_and_clean_rewrite(tmp_path, monkeypatch):
    from draw_studio.errors import LlmError
    from draw_studio.generation.studio import Studio
    from draw_studio.gallery import Store
    from draw_studio.logs import LogBuffer
    from draw_studio.workflows.harness_errors import HarnessError
    from draw_studio.workflows.prompt_rules import PromptConversation

    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    backend = client.ColabBackend(tmp_path, log)
    studio = Studio(tmp_path, {}, backend, store, log, 600)

    # 1. clean_rewrite preserves English MiniMax-H3 alignment headers (including inside fences)
    # and normalizes localized Chinese I2VA alignment headers.
    en_i2va = (
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
        "integrated_multimodal_description: [Shot 1] Rainy harbor.\n"
        "overall_soundscape: Gentle rain.\n"
        "non_diegetic_music: Soft piano."
    )
    assert studio.clean_rewrite(f"```text\n{en_i2va}\n```") == en_i2va
    zh_i2va = (
        "对于目标视频，在视频的 0.00 秒处，<Picture 1>（出自 [Shot 1]）被完全参考。\n\n"
        "integrated_multimodal_description: [Shot 1] Rainy harbor.\n"
        "overall_soundscape: Gentle rain.\n"
        "non_diegetic_music: Soft piano."
    )
    assert studio.clean_rewrite(zh_i2va) == en_i2va

    # 2. DSH rejects vision turn -> without configured self.llm, clear error is raised.
    class FakeDsh:
        connected = True

        def status(self, wait=False):
            return {"routable": True, "default_model": {"provider": "ollma", "model": "kimi-k3.1-pro"}, "routable_providers": []}

        def complete_llm(self, *args, **kwargs):
            raise HarnessError("model_error", message="image input not supported")

    studio.dsh = FakeDsh()
    calls = []

    def fake_prompt_turn(conv, guide, user, images, model, *, timeout, direct=None, native_provider=None):
        calls.append((model, direct is not None, len(images)))
        if direct is None:
            raise HarnessError("model_error", message="model rejected image attachment")
        return direct([]), model

    studio.prompt_turn = fake_prompt_turn
    sample_img = [("图1", png())]
    with pytest.raises(HarnessError, match="未配置可用的本地改写模型作为回退"):
        studio.write_prompt_rich("看图写提示词", override_images=sample_img)

    # 3. With self.llm configured, DSH vision failure falls back automatically to self.llm.
    studio.llm.save(kind="openai", name="VisionFallback", base_url_value="http://127.0.0.1:9999/v1",
                    api_key="sk-test", models=["gpt-4o-mini"])
    with patch("draw_studio.generation.studio.chat", return_value=en_i2va) as chat_mock:
        res = studio.write_prompt_rich("看图写提示词", mode="video", workflow="fl2va", override_images=sample_img)
    assert res["prompt"] == en_i2va
    assert res["model"] == "gpt-4o-mini"
    assert calls[-2:] == [("kimi-k3.1-pro", False, 1), ("gpt-4o-mini", True, 1)]
    assert chat_mock.call_count == 1

    # call_llm with images also falls back from DSH complete_llm to self.llm.
    with patch("draw_studio.generation.studio.chat", return_value="fallback vision ok") as chat_mock2:
        out_txt, out_model = studio.call_llm(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "describe"}],
            images=sample_img,
        )
    assert (out_txt, out_model) == ("fallback vision ok", "gpt-4o-mini")
    assert chat_mock2.call_count == 1

    # 4. If both DSH and fallback fail, clear combined error is propagated with secrets redacted.
    with patch("draw_studio.generation.studio.chat", side_effect=LlmError(502, "proxy https://user:secretpass@proxy.invalid failed")):
        with pytest.raises(LlmError) as fb_err:
            studio.write_prompt_rich("看图写提示词", override_images=sample_img)
    assert "回退模型 VisionFallback / gpt-4o-mini 也失败" in str(fb_err.value)
    assert "secretpass" not in str(fb_err.value) and "https://***@proxy.invalid" in str(fb_err.value)

    # 5. Cancelled / turn_stopped turn must NOT fall back.
    cancel_ev = threading.Event()
    cancel_ev.set()

    def stopped_turn(*args, **kwargs):
        raise HarnessError("turn_stopped")

    studio.prompt_turn = stopped_turn
    with pytest.raises(HarnessError) as exc_info:
        studio.write_prompt_rich("cancel", override_images=sample_img,
                                 conversation=PromptConversation("cr_" + "0" * 32, "image", "t", cancel=cancel_ev))
    assert exc_info.value.code == "turn_stopped"


def test_grab_status_exposed_in_colab_status_report(tmp_path):
    from draw_studio.generation.studio import Studio
    from draw_studio.gallery import Store
    from draw_studio.logs import LogBuffer

    log = LogBuffer()
    backend = client.ColabBackend(tmp_path, log)
    backend.token_path.write_text("{}", encoding="utf-8")
    studio = Studio(tmp_path, {}, backend, Store(tmp_path / "out", log), log, 600)

    entered = threading.Event()
    release = threading.Event()

    def fake_ensure(**kwargs):
        on_attempt = kwargs.get("on_attempt")
        if on_attempt:
            on_attempt("A100", 2, "sg")
        entered.set()
        assert release.wait(3)
        return _make_session()

    with patch.object(backend, "ensure_session", side_effect=fake_ensure), \
         patch.object(backend, "_fetch_status_sync", return_value={**backend._unauthed_report(), "authed": True, "ok": True}):
        idle_rep = backend.status_report(force=True, blocking=True)
        assert idle_rep["grabbing"] is False and idle_rep["grab_gpu"] is None
        studio.grab_card(["A100", "H100"], 3, False)
        assert entered.wait(3)
        active_rep = backend.status_report(blocking=False)
        assert active_rep["grabbing"] is True
        assert active_rep["grab_gpu"] == "A100"
        assert active_rep["grab_round"] == 2
        assert active_rep["grab_rounds"] == 3
        assert active_rep["grab_route"] == "sg"
        release.set()
        deadline = threading.Event()
        while studio._grabbing and not deadline.is_set():
            deadline.wait(0.02)
        done_rep = backend.status_report(blocking=False)
        assert done_rep["grabbing"] is False and done_rep["grab_gpu"] is None


def test_consecutive_jobs_reuse_ref_cache_and_report_step_progress(tmp_path, monkeypatch):
    from draw_studio.generation.parameters import normalize_job
    from draw_studio.generation.studio import Studio, _h3_progress
    from draw_studio.gallery import Store
    from draw_studio.logs import LogBuffer

    log = LogBuffer()
    backend = client.ColabBackend(tmp_path, log)
    studio = Studio(tmp_path, {}, backend, Store(tmp_path / "out", log), log, 600)
    sess = _make_session()
    img_a = png((32, 32), "red")
    img_b = png((32, 32), "blue")
    studio.set_ref("first", img_a, "upload")
    studio.add_ref(img_b, "upload")

    uploads_per_job: list[list[str]] = []
    job_configs: list[dict] = []
    observed_progress: list[dict | None] = []
    cur_uploads: list[str] = []

    def fake_upload(s, local, remote):
        cur_uploads.append(remote)
        if remote == "content/job.json":
            job_configs.append(json.loads(local.read_text(encoding="utf-8")))

    def fake_execute(s, code, cancel_check=None, idle_timeout=0.0, progress_cb=None):
        uploads_per_job.append(list(cur_uploads))
        cur_uploads.clear()
        if progress_cb:
            progress_cb({"stage": "image_denoise", "label": "图像去噪", "pct": 50, "detail": "2/4", "rate": "1.5s/step"})
            observed_progress.append(studio.snapshot()["current"]["progress"])
            # Unlabeled native tqdm must not clobber callback_on_step_end's labeled progress.
            progress_cb({"label": "", "pct": 50, "detail": "2/4", "rate": "1.5s/it"})
            observed_progress.append(studio.snapshot()["current"]["progress"])

    with patch.object(backend, "has_credentials", return_value=True), \
         patch.object(backend, "ensure_session", return_value=sess), \
         patch.object(backend, "remote_cached_refs", return_value=None), \
         patch.object(backend, "upload_file", side_effect=fake_upload), \
         patch.object(backend, "execute_code", side_effect=fake_execute), \
         patch.object(backend, "download_file", side_effect=lambda s, r, p: p.write_bytes(png())):
        j1 = studio.enqueue(normalize_job({"prompt": "shot 1", "has_image": True, "idle_minutes": 0}))[0]
        assert studio.wait_for_job(j1["id"], timeout=5)["status"] == "done"
        j2 = studio.enqueue(normalize_job({"prompt": "shot 2", "has_image": True, "idle_minutes": 0}))[0]
        assert studio.wait_for_job(j2["id"], timeout=5)["status"] == "done"

    assert "content/reference_0.bin" in uploads_per_job[0]
    assert "content/reference_1.bin" in uploads_per_job[0]
    assert not any("reference" in path for path in uploads_per_job[1]), uploads_per_job[1]
    assert job_configs[0]["ref_hashes"] == job_configs[1]["ref_hashes"] and len(job_configs[0]["ref_hashes"]) == 2
    assert observed_progress[0] == {"stage": "image_denoise", "label": "图像去噪", "pct": 50, "detail": "2/4", "rate": "1.5s/step"}
    assert observed_progress[1] == observed_progress[0]

    # Verify H3 denoise progress emits s/step rate when step_s or elapsed_s is present.
    h3_prog = _h3_progress(
        {"event": "heartbeat", "stage": "denoise.denoise", "forwards_finished": 2, "step_s": 115.4, "eta_remaining_s": 2308},
        24,
    )
    assert h3_prog == {"label": "H3 去噪", "pct": 8, "detail": "2/24", "rate": "115.4s/step · 推理约剩 38分28秒"}


def test_release_all_named_includes_held_and_external_cards(tmp_path):
    backend = client.ColabBackend(tmp_path, lambda _line: None)
    live = [
        _live_assignment("ep-held", "http://fixture", "A100"),
        _live_assignment("ep-ext", "http://fixture", "G4"),
        _live_assignment("ep-local", "http://fixture", "L4"),
    ]
    cloud = Mock(spec=client.Client)
    cloud.list_assignments.side_effect = lambda: list(live)
    cloud.unassign.side_effect = lambda ep: live.remove(next(a for a in live if a.endpoint == ep))

    backend._save_session(backend._held_session(live[2], None, "colab-studio"))
    with patch.object(backend, "_client", return_value=cloud), patch.object(backend, "has_credentials", return_value=True):
        # Release a held-* card that is not stored in local sessions
        rel_held = backend.release_all(session_name="held-ep-held")
        assert rel_held == ["A100 (ep-held)"]
        assert [a.endpoint for a in live] == ["ep-ext", "ep-local"]

        # Release remaining external cards (not in local store)
        rel_ext = backend.release_all(session_name="external")
        assert rel_ext == ["G4 (ep-ext)"]
        assert [a.endpoint for a in live] == ["ep-local"]

        # Local named session still works cleanly
        rel_local = backend.release_all(session_name="colab-studio")
        assert rel_local == ["L4 (ep-local)"]
        assert live == []


def test_jupyter_transport_route_isolation_and_reconnect_fresh_sockets(tmp_path, monkeypatch):
    import os
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import DIRECT_ROUTE, RouteSnapshot

    # Ensure pure bypass & route resolution never mutate os.environ
    env_before = dict(os.environ)
    route = RouteSnapshot(
        profile_id="sg",
        revision=3,
        http="socks5h://u:p@proxy.invalid:1080",
        https="socks5h://u:p@proxy.invalid:1080",
        bypass=("127.0.0.1", "localhost", ".internal.test"),
    )
    assert jt.should_bypass_route("http://127.0.0.1:8188/api", route) is True
    assert jt.should_bypass_route("https://sub.internal.test/ws", route) is True
    assert jt.should_bypass_route("wss://8080-gpu.prod.r.colab.dev/api/kernels/k/channels", route) is False
    assert jt.proxy_url_for("wss://8080-gpu.prod.r.colab.dev/api", route=route) == "socks5h://u:p@proxy.invalid:1080"
    assert jt.proxy_url_for("wss://8080-gpu.prod.r.colab.dev/api", route=DIRECT_ROUTE) == ""
    assert dict(os.environ) == env_before

    # Verify _RoutedWebSocketApp dials a fresh socket on every connect & sets redirect_limit=0
    dialed_calls = []

    class FakeSock:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False

        def close(self):
            self.closed = True

    def fake_dial(url, *, route=None, transport=None, timeout=None, sockopt=None, sslopt=None):
        s = FakeSock(len(dialed_calls) + 1)
        dialed_calls.append((url, route, s))
        return s

    monkeypatch.setattr(jt, "dial_websocket_socket", fake_dial)
    app = jt._RoutedWebSocketApp("wss://runtime.invalid/channels", route=route, connect_timeout=5.0)
    seen_options = []

    for _attempt in range(2):
        fake_ws = SimpleNamespace(sock_opt=SimpleNamespace(sockopt=None, sslopt=None))

        def fake_connect(url, **opts):
            seen_options.append((url, opts))

        fake_ws.connect = fake_connect
        app.sock = fake_ws
        app.sock.connect("wss://runtime.invalid/channels")

    assert len(dialed_calls) == 2
    assert dialed_calls[0][2] is not dialed_calls[1][2]
    assert all(call[1] == route for call in dialed_calls)
    assert all(opts["redirect_limit"] == 0 and opts["http_no_proxy"] == ["*"] for _, opts in seen_options)
    assert seen_options[0][1]["socket"] is dialed_calls[0][2]
    assert seen_options[1][1]["socket"] is dialed_calls[1][2]

    # Verify ColabBackend.ensure_session binds immutable winning RouteSnapshot without env writes
    # and respects the proxy_routes + on_route_selected contract.
    backend = client.ColabBackend(tmp_path, lambda _line: None)
    assert backend.transport is None
    seen_routes = []
    selected_routes = []

    def fake_client(route=None):
        seen_routes.append(route)
        m = Mock(spec=client.Client)
        m.session = Mock()
        m.list_assignments.return_value = []
        m._get_assignment.return_value = SimpleNamespace(token="xsrf")
        if route and route.profile_id == "r1":
            raise requests.exceptions.ConnectionError("r1 down")
        m._post_assignment.return_value = SimpleNamespace(
            endpoint="ep-routed",
            runtime_proxy_info=SimpleNamespace(
                token="tok",
                url="https://ep-routed.invalid",
                expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        return m

    r1 = RouteSnapshot(profile_id="r1", revision=1, http="http://p1.invalid:8080", https="http://p1.invalid:8080")
    r2 = RouteSnapshot(profile_id="r2", revision=1, http="socks5h://p2.invalid:1080", https="socks5h://p2.invalid:1080")
    with patch.object(backend, "_client", side_effect=fake_client):
        sess = backend.ensure_session(
            gpu="G4",
            proxy_routes=[("R1", r1), ("R2", r2)],
            on_route_selected=selected_routes.append,
        )
    assert sess.endpoint == "ep-routed"
    assert selected_routes == [r2]
    assert backend._route_for(sess) == r2
    assert dict(os.environ) == env_before


def test_shadow_denoise_cannot_report_an_unknown_total_or_stale_eta():
    from draw_studio.generation.studio import _h3_progress

    event = dict(event="heartbeat", stage="denoise.denoise", forwards_finished=4, eta_remaining_s=500)
    assert _h3_progress(event, 0) == dict(label="H3 去噪", pct=None, detail="已完成 4 轮", rate="")
    assert _h3_progress(dict(event, stage="denoise.prepare_layout"), 39)["label"] == "H3 准备去噪"


def test_websocket_socks_dialer_ipv6_fallback_and_cleanup(monkeypatch):
    import socket
    import socks
    import websocket._exceptions as ws_exc
    import websocket._http as ws_http
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot

    created = []

    class FakeSocksSocket:
        def __init__(self, family=socket.AF_INET, socktype=socket.SOCK_STREAM, proto=0):
            self.family = family
            self.socktype = socktype
            self.proto = proto
            self.timeout = None
            self.sockopts = []
            self.proxy_args = None
            self.connected = None
            self.closed = False
            created.append(self)

        def settimeout(self, t):
            self.timeout = t

        def setsockopt(self, *args):
            self.sockopts.append(args)

        def set_proxy(self, ptype, host, port, rdns=True, username=None, password=None):
            self.proxy_args = (ptype, host, port, rdns, username, password)

        def connect(self, addr):
            if self.proxy_args[1] == "2001:db8::1":
                raise socks.ProxyConnectionError("v6 unreachable")
            self.connected = addr

        def close(self):
            self.closed = True

    # 1. SOCKS5H remote DNS + percent-encoded credentials + TLS wrapping.
    route_v4 = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://u%401:p%402@proxy.example:12324",
        https="socks5h://u%401:p%402@proxy.example:12324",
        bypass=("localhost", "127.0.0.1"),
    )
    addr_v4 = [(socket.AF_INET, socket.SOCK_STREAM, socket.SOL_TCP, "", ("198.51.100.10", 12324))]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_v4) as gai, \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host, opts)) as wrap_ssl:
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_v4, timeout=12)
        assert wrapped[0] == "TLS" and wrapped[2] == "gpu.colab.dev"
        assert wrapped[3]["check_hostname"] is True
        fake = wrapped[1]
        assert fake.family == socket.AF_INET
        assert fake.timeout == 12
        assert fake.proxy_args == (socks.SOCKS5, "198.51.100.10", 12324, True, "u@1", "p@2")
        assert fake.connected == ("gpu.colab.dev", 443)
        gai.assert_called_once_with("proxy.example", 12324, 0, socket.SOCK_STREAM, socket.SOL_TCP)
        wrap_ssl.assert_called_once()

    # 2. IPv6 SOCKS5 proxy address + local DNS (rdns=False).
    created.clear()
    route_v6 = RouteSnapshot(profile_id="s5", https="socks5://[::1]:1080")
    addr_v6 = [(socket.AF_INET6, socket.SOCK_STREAM, socket.SOL_TCP, "", ("::1", 1080, 0, 0))]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_v6) as gai_v6, \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host)):
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_v6)
        fake_v6 = wrapped[1]
        assert fake_v6.family == socket.AF_INET6
        assert fake_v6.proxy_args == (socks.SOCKS5, "::1", 1080, False, None, None)
        gai_v6.assert_called_once_with("::1", 1080, 0, socket.SOCK_STREAM, socket.SOL_TCP)

    # 3. Dual-stack fallback closes failed IPv6 socket before succeeding on IPv4.
    created.clear()
    route_dual = RouteSnapshot(profile_id="dual", https="socks5h://dual.example:1080")
    addr_dual = [
        (socket.AF_INET6, socket.SOCK_STREAM, socket.SOL_TCP, "", ("2001:db8::1", 1080, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, socket.SOL_TCP, "", ("198.51.100.20", 1080)),
    ]
    with patch.object(jt.socket, "getaddrinfo", return_value=addr_dual), \
         patch.object(socks, "socksocket", FakeSocksSocket), \
         patch.object(ws_http, "_ssl_socket", side_effect=lambda sk, opts, host: ("TLS", sk, host)):
        wrapped = jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=route_dual)
        assert len(created) == 2
        assert created[0].family == socket.AF_INET6 and created[0].closed is True
        assert wrapped[1] is created[1]
        assert created[1].family == socket.AF_INET and created[1].proxy_args[1] == "198.51.100.20"

    # 4. Bypassed host skips socksocket and dials direct TCP.
    with patch.object(socks, "socksocket", side_effect=AssertionError("should bypass no_proxy")), \
         patch.object(jt.socket, "getaddrinfo", return_value=[]):
        with pytest.raises(ws_exc.WebSocketException):
            jt.dial_websocket_socket("wss://localhost:8787/ws", route=route_v4)


def test_routed_session_no_socks_proxy_auth_leak_and_sticky_bypass_fix():
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot
    from draw_studio.network.transport import build_session, should_bypass_url

    # W1-P0-04: SOCKS5 credentials must NEVER leak into cleartext http:// Proxy-Authorization.
    socks_route = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://alice:supersecret@proxy.example:1080",
        https="socks5h://alice:supersecret@proxy.example:1080",
        bypass=("localhost", "127.0.0.1", "example.com:8080"),
    )
    with build_session(socks_route, url="http://origin.example/path") as sess:
        req = sess.prepare_request(requests.Request("GET", "http://origin.example/path"))
        proxies = sess.rebuild_proxies(req, None)
        assert proxies["http"] == "socks5h://alice:supersecret@proxy.example:1080"
        assert "Proxy-Authorization" not in req.headers

        # W1-P1-10: Sticky session.proxies must NEVER override bypass for localhost/127.0.0.1.
        merged = sess.merge_environment_settings("http://127.0.0.1:8000/v1", None, None, None, None)
        assert merged["proxies"] == {}
        req_local = sess.prepare_request(requests.Request("GET", "http://127.0.0.1:8000/v1"))
        assert sess.rebuild_proxies(req_local, proxies) == {}
        assert "Proxy-Authorization" not in req_local.headers

    # HTTP proxy credentials DO populate Proxy-Authorization for http:// (incl. empty password) and strip on https://.
    http_route = RouteSnapshot(
        profile_id="hp",
        http="http://bob:@proxy.example:8080",
        https="http://bob:@proxy.example:8080",
    )
    with build_session(http_route) as sess:
        req_http = sess.prepare_request(requests.Request("GET", "http://origin.example/a"))
        sess.rebuild_proxies(req_http, None)
        assert req_http.headers.get("Proxy-Authorization", "").startswith("Basic ")
        req_https = sess.prepare_request(requests.Request("GET", "https://origin.example/a"))
        req_https.headers["Proxy-Authorization"] = "Basic stale"
        sess.rebuild_proxies(req_https, None)
        assert "Proxy-Authorization" not in req_https.headers

    # W1-CL-01: Canonical bypass parity across transport and jupyter_transport (implicit 443 != :8080 rule).
    assert should_bypass_url("https://example.com/v1", socks_route) is False
    assert jt.should_bypass_route("https://example.com/v1", socks_route) is False
    assert should_bypass_url("https://example.com:8080/v1", socks_route) is True
    assert jt.should_bypass_route("https://example.com:8080/v1", socks_route) is True


def test_degraded_blocked_route_port_zero_and_wss_over_https_proxy_fail_closed(tmp_path, monkeypatch):
    import websocket._exceptions as ws_exc
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import LogBuffer
    from draw_studio.network.public_fetch import PinnedAdapter, ResolvedTarget, fetch_public_bytes
    from draw_studio.network.routes import ProxyBlockedError, RouteSnapshot
    from draw_studio.network.transport import build_session, proxies_for_url, should_bypass_url
    from draw_studio.proxy import ProxyProfiles

    # W1-P1-12: Blocked degraded route must fail closed EVEN with NO_PROXY=* and bypass_private=True!
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    priv = tmp_path / "private"
    priv.mkdir(parents=True)
    (priv / "proxies.json").write_text("{corrupt", encoding="utf-8")
    degraded = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())
    assert degraded.degraded is True
    snap = degraded.snapshot()
    assert snap.blocked is True and snap.configured is True
    assert should_bypass_url("http://127.0.0.1:8080/", snap, bypass_private=True) is False
    assert should_bypass_url("https://example.com/", RouteSnapshot(blocked=True, bypass=("*",))) is False
    assert jt.should_bypass_route("https://example.com/", RouteSnapshot(blocked=True, bypass=("*",))) is False

    for fn in (
        lambda: proxies_for_url("https://example.com/", snap),
        lambda: degraded.proxies_for("https://example.com/"),
        lambda: build_session(snap),
        lambda: jt.dial_websocket_socket("wss://gpu.colab.dev/channels", route=snap),
        lambda: fetch_public_bytes("https://93.184.216.34/a.png", max_bytes=128, transport=degraded),
    ):
        with pytest.raises(ProxyBlockedError) as exc_info:
            fn()
        assert isinstance(exc_info.value, RuntimeError)
        assert isinstance(exc_info.value, requests.exceptions.ProxyError)

    # Port-0 fail closed (never rewritten to 80 / 1080) in BOTH jupyter_transport and public_fetch.
    for bad_proxy in ("http://127.0.0.1:0", "socks5h://127.0.0.1:0"):
        bad_route = RouteSnapshot(profile_id="p0", http=bad_proxy, https=bad_proxy)
        with pytest.raises(ws_exc.WebSocketProxyException, match="port"):
            jt.dial_websocket_socket("wss://gpu.colab.dev/channels", route=bad_route)

    target = ResolvedTarget(
        url="http://93.184.216.34/a",
        scheme="http",
        hostname="93.184.216.34",
        port=80,
        authority="93.184.216.34",
        ip="93.184.216.34",
        ips=("93.184.216.34",),
    )
    adapter = PinnedAdapter(target)
    try:
        prep = requests.Request("GET", target.url).prepare()
        with pytest.raises(requests.exceptions.InvalidProxyURL, match="port"):
            adapter.get_connection_with_tls_context(prep, verify=True, proxies={"http": "http://127.0.0.1:0"})
    finally:
        adapter.close()

    # W1-P1-13: wss:// over https:// proxy explicitly fails closed before opening any socket.
    https_proxy_route = RouteSnapshot(profile_id="hp", https="https://proxy.example:443")
    with patch.object(jt, "_open_tcp", side_effect=AssertionError("must fail closed before TCP connect")):
        with pytest.raises(ws_exc.WebSocketProxyException, match="https://"):
            jt.dial_websocket_socket("wss://gpu.colab.dev/api/kernels/1/channels", route=https_proxy_route)


def test_public_fetch_single_hop_skips_3xx_body_and_rejects_missing_location(monkeypatch):
    from requests.adapters import BaseAdapter
    from draw_studio.network import public_fetch

    consumed = {"bytes": 0, "closed": False}

    class GiantRaw:
        def __init__(self, body: bytes):
            self._body = body
            self._pos = 0

        def read(self, amt=None, decode_content=True):
            if amt is None:
                chunk = self._body[self._pos:]
            else:
                chunk = self._body[self._pos:self._pos + amt]
            self._pos += len(chunk)
            consumed["bytes"] += len(chunk)
            return chunk

        def stream(self, amt=65536, decode_content=True):
            while self._pos < len(self._body):
                yield self.read(amt)

        def close(self):
            consumed["closed"] = True

        def release_conn(self):
            pass

    calls = {"n": 0}

    class FakeAdapter(BaseAdapter):
        def __init__(self, target):
            self.target = target

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            calls["n"] += 1
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            if request.url.endswith("/redirect"):
                resp.status_code = 302
                resp.headers["Location"] = "/final"
                resp.raw = GiantRaw(b"X" * 65537)
            elif request.url.endswith("/no-loc"):
                resp.status_code = 302
                resp.raw = GiantRaw(b"Y" * 1024)
            else:
                resp.status_code = 200
                resp.headers["Content-Type"] = "text/plain"
                resp.raw = GiantRaw(b"ok")
            return resp

        def close(self):
            pass

    monkeypatch.setattr(public_fetch, "PinnedAdapter", FakeAdapter)
    # W1-P0-05: 302 with 65,537B body must NOT be drained when max_bytes=8.
    data, ctype, final_url = public_fetch.fetch_public_bytes("http://93.184.216.34/redirect", max_bytes=8)
    assert data == b"ok" and ctype == "text/plain" and final_url.endswith("/final")
    assert consumed["bytes"] == 2, f"3xx redirect body was drained! total bytes read={consumed['bytes']}"
    assert consumed["closed"] is True

    # W1-P1-14: Location-less 3xx fails immediately on 1st request (not looping 9 times).
    calls["n"] = 0
    with pytest.raises(ValueError, match="Location"):
        public_fetch.fetch_public_bytes("http://93.184.216.34/no-loc", max_bytes=128)
    assert calls["n"] == 1


def test_colab_redaction_stripped_ws_logs_and_no_redirects(tmp_path):
    from colab_cli.state import SessionState
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import redact_secrets

    # W1-P0-06 + W2A-P0-08: colab-runtime-proxy-token, apiKey/apikey, and general auth/key/sig params & headers redacted.
    raw = (
        "403 for https://ep.colab.dev/api/contents/a?authuser=0&colab-runtime-proxy-token=SECRET_COLAB_999"
        "&auth=AUTH_888&key=KEY_777&sig=SIG_666&apiKey=DEMO_APIKEY&apikey=DEMO_LOWER&xApiKey=DEMO_XAPI&accessKey=DEMO_AK"
        "&download=true X-Colab-Runtime-Proxy-Token: HDR_SECRET_555"
    )
    masked = redact_secrets(raw)
    for leaked in (
        "SECRET_COLAB_999",
        "AUTH_888",
        "KEY_777",
        "SIG_666",
        "HDR_SECRET_555",
        "DEMO_APIKEY",
        "DEMO_LOWER",
        "DEMO_XAPI",
        "DEMO_AK",
    ):
        assert leaked not in masked
    assert "colab-runtime-proxy-token=***" in masked
    assert "apiKey=***" in masked and "apikey=***" in masked and "download=true" in masked

    # W1-P0-07: RoutedContentsClient & RoutedKernelHttpManager & ColabBackend._kernel_api disable redirects
    # and never leak colab-runtime-proxy-token in raised HTTPError messages.
    seen_allow_redirects = []

    class FakeSession:
        def __init__(self, status=302):
            self.status = status

        def request(self, method, url, **kwargs):
            seen_allow_redirects.append((method, url, kwargs.get("allow_redirects")))
            resp = requests.Response()
            resp.status_code = self.status
            resp.url = url + "?colab-runtime-proxy-token=TOPSECRET_TOK"
            resp.headers["Location"] = "https://evil.invalid/steal"
            return resp

        def close(self):
            pass

    sess_state = SessionState(
        name="s",
        endpoint="ep1",
        url="https://ep1.colab.invalid",
        token="TOPSECRET_TOK",
        accelerator="L4",
        machine_shape="STANDARD",
    )
    with patch.object(jt, "create_session", return_value=FakeSession(status=302)):
        rc = jt.RoutedContentsClient(sess_state)
        with pytest.raises(requests.HTTPError, match="redirect"):
            rc.list_dir("content")
        km = jt.RoutedKernelHttpManager(server_url="https://ep1.colab.invalid", token="TOPSECRET_TOK")
        with pytest.raises(requests.HTTPError, match="redirect"):
            km._routed_fetch("https://ep1.colab.invalid/api/kernels")

    with patch.object(jt, "create_session", return_value=FakeSession(status=403)):
        rc403 = jt.RoutedContentsClient(sess_state)
        with pytest.raises(requests.HTTPError) as err_ctx:
            rc403.list_dir("content")
        assert "TOPSECRET_TOK" not in str(err_ctx.value)

    backend = client.ColabBackend(tmp_path, lambda _m: None)
    with patch.object(client, "create_session", return_value=FakeSession(status=200)):
        backend._kernel_api(sess_state, "GET", "/api/kernels")

    assert seen_allow_redirects and all(flag is False for _, _, flag in seen_allow_redirects)

    # W1-P0-06: RoutedKernelWebSocketClient logs stripped URL without query string.
    assert jt._strip_url_query("wss://ep.colab.dev/api/kernels/1/channels?token=abc&colab-runtime-proxy-token=xyz") == (
        "wss://ep.colab.dev/api/kernels/1/channels"
    )


def test_oauth_and_resource_monitor_release_locks_during_http_and_guard_logout(tmp_path):
    import time
    from draw_studio.colab import resources

    backend = client.ColabBackend(tmp_path, lambda _m: None)
    backend.start_oauth()
    assert backend._pending_flow is not None
    # W1-P1-06: configure_session wraps oauth2session.send with bounded OAUTH_HTTP_TIMEOUT when timeout is None.
    orig_session = backend._pending_flow.oauth2session
    assert getattr(orig_session, "_colabs_timeout_wrapped", False) is True
    assert getattr(orig_session, "_colabs_default_timeout", None) == client.OAUTH_HTTP_TIMEOUT

    # Simulate stalled fetch_token while logout() runs concurrently:
    # logout() must NOT block on _auth_lock, and stale credentials must NEVER be written!
    entered = threading.Event()
    release = threading.Event()

    def slow_fetch_token(code=None):
        entered.set()
        assert release.wait(5.0)
        return {"access_token": "stale"}

    fake_creds = SimpleNamespace(token="stale", to_json=lambda: json.dumps({"token": "stale"}))
    with patch.object(backend._pending_flow, "fetch_token", side_effect=slow_fetch_token), \
         patch.object(type(backend._pending_flow), "credentials", property(lambda _s: fake_creds), create=True), \
         patch.object(backend, "_fetch_email", return_value="stale@example.com"):
        errs = []
        t = threading.Thread(target=lambda: errs.append(_capture_exc(backend.complete_oauth, "4/0A-code")))
        t.start()
        assert entered.wait(3.0)
        # logout() acquires _auth_lock immediately even while fetch_token is blocked!
        t0 = time.monotonic()
        backend.logout()
        assert time.monotonic() - t0 < 1.0
        release.set()
        t.join(timeout=5.0)
    assert errs and isinstance(errs[0], client.ColabOAuthError)
    assert not backend.token_path.exists()

    # Simulate stalled creds.refresh() in _load_credentials() while logout() runs concurrently:
    # logout() must NOT block on _auth_lock, and stale refreshed token must NEVER resurrect colab_token.json!
    backend.token_path.write_text(json.dumps({"token": "old", "refresh_token": "rtok"}), encoding="utf-8")
    ref_entered = threading.Event()
    ref_release = threading.Event()

    class FakeExpiredCreds:
        valid = False
        expired = True
        refresh_token = "rtok"
        token = "old"

        def refresh(self, _req):
            ref_entered.set()
            assert ref_release.wait(5.0)
            self.token = "refreshed"
            self.valid = True

        def to_json(self):
            return json.dumps({"token": self.token, "refresh_token": "rtok"})

    ref_errs = []
    with patch.object(client.Credentials, "from_authorized_user_info", return_value=FakeExpiredCreds()):
        t_ref = threading.Thread(target=lambda: ref_errs.append(_capture_exc(backend._load_credentials)))
        t_ref.start()
        assert ref_entered.wait(3.0)
        t0 = time.monotonic()
        backend.logout()
        assert time.monotonic() - t0 < 1.0
        ref_release.set()
        t_ref.join(timeout=5.0)
    assert ref_errs and isinstance(ref_errs[0], RuntimeError)
    assert not backend.token_path.exists()

    # Verify ResourceMonitor and _Sampler do not hold their locks across HTTP calls.
    mon = resources.ResourceMonitor()
    mon_entered = threading.Event()
    mon_release = threading.Event()
    lock_free_during_http = []

    def slow_client_factory():
        mon_entered.set()
        acquired = mon._lock.acquire(blocking=False)
        if acquired:
            mon._lock.release()
        lock_free_during_http.append(acquired)
        assert mon_release.wait(5.0)
        raise RuntimeError("done")

    t_mon = threading.Thread(target=lambda: mon.read("ep1", slow_client_factory))
    t_mon.start()
    assert mon_entered.wait(3.0)
    mon_release.set()
    t_mon.join(timeout=5.0)
    assert lock_free_during_http == [True]

    sampler = resources._Sampler()
    samp_lock_free = []

    def fake_read_json(proxy, path, **kwargs):
        acquired = sampler.lock.acquire(blocking=False)
        if acquired:
            sampler.lock.release()
        samp_lock_free.append(acquired)
        return (200, {"memory": {"totalBytes": 1024, "freeBytes": 512}, "gpus": []}) if "resources" in path else (200, [])

    with patch.object(resources, "_read_json", side_effect=fake_read_json):
        reading = sampler.read(SimpleNamespace(url="https://ep.invalid", token="t"))
    assert reading.status == "online"
    assert samp_lock_free == [True, True]


def _capture_exc(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        return exc
    return None


def test_masked_edit_extreme_aspect_bounded_letterbox_and_pixel_budget():
    import io
    from PIL import Image
    from draw_studio.generation.masked_edit import MAX_CANVAS_PIXELS, MaskedEdit, _pad_edge_replicate

    # W1-P1-22: 32768x128 crop with requested 512x512 must produce bounded 512x512 canvas (NOT 32768x32768!).
    buf = io.BytesIO()
    Image.new("RGB", (32768, 128), (20, 40, 60)).save(buf, format="PNG")
    mask = {"source_id": "001", "strokes": [{"size": 0.5, "points": [[0.0, 0.5], [1.0, 0.5]]}]}
    edit = MaskedEdit(buf.getvalue(), mask)
    sw, sh = edit.prepare_sampling(512, 512)
    assert (sw, sh) == (512, 512)
    assert edit.canvas_size == (512, 512)
    assert edit.canvas_size[0] * edit.canvas_size[1] <= MAX_CANVAS_PIXELS
    ref_img = Image.open(io.BytesIO(edit.reference()))
    assert ref_img.size == (512, 512)

    # _pad_edge_replicate enforces MAX_CANVAS_PIXELS directly.
    tiny = Image.new("RGB", (16, 16), (0, 0, 0))
    with pytest.raises(ValueError, match="安全上限"):
        _pad_edge_replicate(tiny, 8192, 8192)


def test_colab_execute_code_forwards_structured_imgprogress_stage(tmp_path):
    from colab_cli.state import SessionState

    backend = client.ColabBackend(tmp_path, lambda _m: None)
    sess = SessionState(
        name="s",
        endpoint="ep1",
        url="https://ep1.invalid",
        token="tok",
        accelerator="L4",
        machine_shape="STANDARD",
    )
    events = []

    class FakeRuntime:
        def __init__(self, *a, **kw):
            pass

        def execute_code(self, code, output_hook=None, timeout=None):
            if output_hook is not None:
                output_hook({
                    "output_type": "stream",
                    "text": 'IMGPROGRESS {"stage":"image_denoise","label":"图像去噪","pct":40,"detail":"4/10","rate":"1.0s/step"}\n',
                })
            return []

        def stop(self, shutdown_kernel=False):
            pass

    with patch.object(backend, "refresh_session", return_value=sess), \
         patch.object(backend, "_ensure_kernel_idle", return_value=None), \
         patch.object(client, "ColabRuntime", FakeRuntime):
        backend.execute_code(sess, "run()", progress_cb=events.append)

    assert len(events) == 1
    assert events[0]["stage"] == "image_denoise"
    assert events[0]["label"] == "图像去噪"
    assert events[0]["pct"] == 40


def test_proxy_fchmod_fd_cleanup_and_test_honors_ca_bundle(tmp_path, monkeypatch):
    import os
    from draw_studio.logs import LogBuffer
    from draw_studio.proxy import ProxyProfiles

    p = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())

    # W1-P2-05 (part 1): If os.fchmod raises before os.fdopen, raw fd MUST be closed cleanly.
    closed_fds = []
    real_close = os.close

    def track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    with patch("draw_studio.proxy.os.fchmod", side_effect=OSError("fchmod failed")), \
         patch("draw_studio.proxy.os.close", side_effect=track_close):
        with pytest.raises(OSError, match="fchmod failed"):
            p._write_file_atomic(tmp_path / "private" / "x.json", {"ok": True})
    assert len(closed_fds) == 1

    # W1-P2-05 (part 2): ProxyProfiles.test() uses build_session() and honors REQUESTS_CA_BUNDLE.
    ca_path = str(tmp_path / "custom-ca.pem")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", ca_path)
    saved = p.save("TestRoute", "http://proxy.example:8080")
    pid = saved["profiles"][0]["id"]
    seen_verify = []

    def fake_get(self, url, **kwargs):
        seen_verify.append(self.verify)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b"loc=US\ncolo=LAX\n"
        return resp

    with patch.object(requests.Session, "get", fake_get):
        res = p.test(pid)
    assert res["ok"] is True and res["loc"] == "US" and res["colo"] == "LAX"
    assert seen_verify == [ca_path]


def test_colab_backend_close_joins_bg_refresh_and_prevents_post_shutdown_token_write(tmp_path):
    # W2A-P0-05 (Contract #2): Tracked bg refresh thread is stopped & joined on close(),
    # and late credential refresh can never write colab_token.json post-shutdown.
    orig_token = json.dumps({"token": "old", "refresh_token": "rtok"})
    backend = client.ColabBackend(tmp_path, lambda _m: None)
    backend.token_path.write_text(orig_token, encoding="utf-8")

    entered = threading.Event()
    release = threading.Event()
    writes: list[tuple[object, str]] = []

    class SlowExpiredCreds:
        valid = False
        expired = True
        refresh_token = "rtok"
        token = "old"

        def refresh(self, _req):
            entered.set()
            assert release.wait(5.0)
            self.token = "refreshed"
            self.valid = True

        def to_json(self):
            return json.dumps({"token": self.token, "refresh_token": "rtok"})

    with patch.object(client.Credentials, "from_authorized_user_info", return_value=SlowExpiredCreds()), \
         patch.object(client, "_write_private", side_effect=lambda p, txt: writes.append((p, txt))):
        backend.status_report(blocking=False)
        assert entered.wait(3.0)
        bg = backend._status_thread
        assert isinstance(bg, threading.Thread) and bg.is_alive()

        # Case 1: close() unblocks/joins responsive refresh without writing colab_token.json.
        closer = threading.Thread(target=lambda: backend.close(timeout=5.0))
        closer.start()
        release.set()
        closer.join(timeout=5.0)
        assert not bg.is_alive()
        assert backend._status_thread is None
        assert writes == []
        assert backend.token_path.read_text(encoding="utf-8") == orig_token

        # Post-close background refresh admission must be refused (no new thread spawned).
        backend.status_report(blocking=False)
        assert backend._status_thread is None

    # Case 2: Even if a blocked refresh outlives close(timeout=...), it must NEVER write colab_token.json after close().
    backend2 = client.ColabBackend(tmp_path / "b2", lambda _m: None)
    backend2.token_path.parent.mkdir(parents=True, exist_ok=True)
    backend2.token_path.write_text(orig_token, encoding="utf-8")
    entered2 = threading.Event()
    release2 = threading.Event()
    writes2: list[tuple[object, str]] = []

    class HungExpiredCreds:
        valid = False
        expired = True
        refresh_token = "rtok"
        token = "old"

        def refresh(self, _req):
            entered2.set()
            assert release2.wait(5.0)
            self.token = "late-refreshed"
            self.valid = True

        def to_json(self):
            return json.dumps({"token": self.token, "refresh_token": "rtok"})

    with patch.object(client.Credentials, "from_authorized_user_info", return_value=HungExpiredCreds()), \
         patch.object(client, "_write_private", side_effect=lambda p, txt: writes2.append((p, txt))):
        backend2._trigger_bg_refresh()
        assert entered2.wait(3.0)
        bg2 = backend2._status_thread
        assert isinstance(bg2, threading.Thread)
        backend2.close(timeout=0.05)
        release2.set()
        bg2.join(timeout=5.0)
        assert not bg2.is_alive()
        assert writes2 == []
        assert backend2.token_path.read_text(encoding="utf-8") == orig_token


def test_routed_authorized_and_oauth_sessions_no_socks_leak_and_recompute_on_redirect():
    from requests.adapters import BaseAdapter
    from requests_oauthlib import OAuth2Session
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.network.routes import RouteSnapshot

    socks_route = RouteSnapshot(
        profile_id="s5h",
        http="socks5h://alice:supersecret@proxy.example:1080",
        https="socks5h://alice:supersecret@proxy.example:1080",
        bypass=("127.0.0.1", "localhost"),
    )

    class RedirectAdapter(BaseAdapter):
        def __init__(self, target_url: str):
            self.target_url = target_url
            self.seen: list[tuple[str, dict, dict]] = []

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            self.seen.append((str(request.url), dict(request.headers), dict(proxies or {})))
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            if str(request.url).startswith("https://start.example/"):
                resp.status_code = 302
                resp.headers["Location"] = self.target_url
                resp._content = b""
            else:
                resp.status_code = 200
                resp._content = b"ok"
            return resp

        def close(self):
            pass

    class DummyCreds:
        valid = True
        token = "tok"

        def before_request(self, _request, _method, _url, headers):
            headers["Authorization"] = "Bearer tok"

    # W2A-P0-07: Both _RoutedAuthorizedSession and configure_session(OAuth2Session)
    # must never leak SOCKS5 Proxy-Authorization and must recompute bypass/proxies on redirects & direct send().
    def make_sessions():
        auth_sess = client._RoutedAuthorizedSession(DummyCreds(), route=socks_route)
        oauth_sess = OAuth2Session(client_id="cid")
        jt.configure_session(oauth_sess, route=socks_route, default_timeout=(5.0, 10.0))
        return [auth_sess, oauth_sess]

    for target_url, expect_bypassed in (
        ("http://127.0.0.1:8080/local", True),
        ("http://other.example/plain", False),
    ):
        for sess in make_sessions():
            with sess:
                adapter = RedirectAdapter(target_url)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                resp = sess.get("https://start.example/go")
                assert resp.status_code == 200
                assert len(adapter.seen) == 2
                _, hop2_headers, hop2_proxies = adapter.seen[1]
                assert "Proxy-Authorization" not in hop2_headers
                if expect_bypassed:
                    assert hop2_proxies == {}
                else:
                    assert hop2_proxies["http"] == socks_route.http

                # Direct send() with non-empty stale proxies kwarg must STILL recompute bypass & strip auth!
                prep = sess.prepare_request(requests.Request("GET", "http://127.0.0.1:8080/direct"))
                prep.headers["Proxy-Authorization"] = "Basic stale"
                sess.send(prep, proxies={"http": "socks5h://stale:cred@evil.example:1080"})
                _, direct_headers, direct_proxies = adapter.seen[-1]
                assert direct_proxies == {}
                assert "Proxy-Authorization" not in direct_headers


def test_blocked_route_skips_dns_and_transport_rejects_port_zero_socks(tmp_path, monkeypatch):
    import websocket._exceptions as ws_exc
    from draw_studio.colab import jupyter_transport as jt
    from draw_studio.logs import LogBuffer
    from draw_studio.network import public_fetch
    from draw_studio.network.routes import ProxyBlockedError, RouteSnapshot
    from draw_studio.network.transport import build_session, proxies_for_url, system_route_snapshot
    from draw_studio.proxy import ProxyProfiles

    # W2A-P1-11 (part 1): Blocked route must fail closed BEFORE socket.getaddrinfo DNS lookup!
    priv = tmp_path / "private"
    priv.mkdir(parents=True)
    (priv / "proxies.json").write_text("{corrupt", encoding="utf-8")
    degraded = ProxyProfiles(tmp_path, {}, tmp_path / "queue.json", on_change=lambda: None, log=LogBuffer())
    assert degraded.degraded is True

    with patch("socket.getaddrinfo", side_effect=AssertionError("DNS must not run on blocked route")):
        with pytest.raises(ProxyBlockedError):
            public_fetch.fetch_public_bytes("https://blocked-host.example/a.png", max_bytes=128, transport=degraded)
        with pytest.raises(ProxyBlockedError):
            public_fetch.fetch_public_bytes(
                "https://blocked-host.example/a.png",
                max_bytes=128,
                route=RouteSnapshot(blocked=True),
            )

    # W2A-P1-11 (part 2): Ambient & explicit port-0 / invalid SOCKS & HTTP proxies are rejected fail-closed.
    for bad_proxy in (
        "socks5h://127.0.0.1:0",
        "socks5://127.0.0.1:0",
        "socks4a://127.0.0.1:0",
        "socks4://127.0.0.1:0",
        "http://127.0.0.1:0",
        "socks5h://127.0.0.1:",
        "socks5h://:1080",
    ):
        monkeypatch.setenv("HTTPS_PROXY", bad_proxy)
        monkeypatch.setenv("HTTP_PROXY", bad_proxy)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")
        snap = system_route_snapshot()
        with pytest.raises(requests.exceptions.InvalidProxyURL):
            proxies_for_url("https://example.com/resource", snap)
        with build_session(snap) as sess:
            with pytest.raises(requests.exceptions.InvalidProxyURL):
                sess.get("https://example.com/resource")
        with patch("socket.getaddrinfo", side_effect=AssertionError("DNS must not run for invalid proxy")):
            with pytest.raises(RuntimeError, match="port|host|Malformed"):
                public_fetch.fetch_public_bytes("https://example.com/a.png", max_bytes=128)
        with pytest.raises(ws_exc.WebSocketProxyException):
            jt.dial_websocket_socket("wss://gpu.colab.dev/channels")


def test_llm_single_hop_routed_session_does_not_drain_302_body(monkeypatch):
    from requests.adapters import BaseAdapter
    from draw_studio import llm
    from draw_studio.errors import LlmError
    from draw_studio.network.routes import DIRECT_ROUTE
    from draw_studio.network.transport import SingleHopRoutedSession, build_session

    assert isinstance(build_session(DIRECT_ROUTE, single_hop=True), SingleHopRoutedSession)

    consumed = {"bytes": 0, "closed": False}

    class GiantRaw:
        def __init__(self, body: bytes):
            self._body = body
            self._pos = 0

        def read(self, amt=None, decode_content=True):
            chunk = self._body[self._pos:] if amt is None else self._body[self._pos:self._pos + amt]
            self._pos += len(chunk)
            consumed["bytes"] += len(chunk)
            return chunk

        def stream(self, amt=65536, decode_content=True):
            while self._pos < len(self._body):
                yield self.read(amt)

        def close(self):
            consumed["closed"] = True

        def release_conn(self):
            pass

    class RedirectBodyAdapter(BaseAdapter):
        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            resp = requests.Response()
            resp.request = request
            resp.url = request.url
            resp.status_code = 302
            resp.headers["Location"] = "https://other.example/next"
            resp.raw = GiantRaw(b"Z" * 100_000)
            return resp

        def close(self):
            pass

    orig_init = SingleHopRoutedSession.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        adapter = RedirectBodyAdapter()
        self.mount("https://", adapter)
        self.mount("http://", adapter)

    monkeypatch.setattr(SingleHopRoutedSession, "__init__", patched_init)
    provider = llm.Provider(
        id="llm_1",
        kind="openai",
        name="test",
        base="https://api.example.invalid/v1",
        key="sk-test",
        models=["m1"],
        revision=1,
        legacy=False,
        enhanced_rewrite=False,
    )
    with pytest.raises(LlmError, match="HTTP 302"):
        llm._request(provider, "/models", route=DIRECT_ROUTE)
    assert consumed["bytes"] == 0, f"302 body was drained ({consumed['bytes']} bytes)!"
    assert consumed["closed"] is True


def test_kernel_api_callers_reject_302_redirects_and_keep_delete_404(tmp_path):
    backend = client.ColabBackend(tmp_path, lambda _m: None)
    sess = _make_session()
    sess.kernel_id = "k-123"

    def make_resp(status: int, body: bytes = b"[]") -> requests.Response:
        r = requests.Response()
        r.status_code = status
        r._content = body
        if 300 <= status < 400:
            r.headers["Location"] = "https://evil.invalid/redirect"
        return r

    # W2A-P1-13: 302 responses have resp.ok == True in requests, but kernel endpoints MUST reject them!
    with patch.object(backend, "_kernel_api", return_value=make_resp(302)):
        assert backend._list_kernels(sess) is None
        assert backend._shutdown_kernel(sess, "k-123") is False
        assert backend._interrupt_kernel(sess) is False
        assert backend._restart_kernel(sess, wait_s=0.01) is False

    # DELETE 404 remains an intentional success for _shutdown_kernel.
    with patch.object(backend, "_kernel_api", return_value=make_resp(404)):
        assert backend._shutdown_kernel(sess, "k-123") is True
        assert backend._interrupt_kernel(sess) is False
        assert backend._restart_kernel(sess, wait_s=0.01) is False

    # Explicit 2xx responses succeed.
    with patch.object(backend, "_kernel_api", return_value=make_resp(204, b"")):
        assert backend._shutdown_kernel(sess, "k-123") is True
        assert backend._interrupt_kernel(sess) is True
    with patch.object(backend, "_kernel_api", return_value=make_resp(200, b'[{"id":"k-123","execution_state":"idle"}]')):
        assert backend._list_kernels(sess) == [{"id": "k-123", "execution_state": "idle"}]
        assert backend._restart_kernel(sess, wait_s=0.01) is True

    # _fetch_email also rejects 302 redirect responses.
    fake_sess = Mock()
    fake_sess.get.return_value = make_resp(302, b'{"email":"spoof@example.com"}')
    with patch.object(client, "create_session", return_value=fake_sess):
        assert backend._fetch_email(SimpleNamespace(token="tok")) == ""


def test_3a_p1_01_colab_incomplete_drain_raises_shutdown_drain_error_and_blocks_late_session_mutation(tmp_path, monkeypatch):
    import asyncio
    from draw_studio.runtime import (
        ShutdownDrainError,
        _RETAINED_VOLUME_LOCKS,
        _RETAINED_VOLUME_LOCKS_GUARD,
        open_runtime,
    )

    # 1. Late _save_session / _forget_endpoint after close() MUST NEVER mutate a replacement owner's sessions.
    vol1 = tmp_path / "late_session_guard"
    vol1.mkdir()
    backend_old = client.ColabBackend(vol1, lambda _m: None)
    old_sess = _make_session("https://old.invalid")
    old_sess.endpoint = "ep-old"
    backend_old._save_session(old_sess)
    assert backend_old.close(timeout=1.0) is True

    # Replacement owner opens the same volume and saves a replacement session.
    backend_new = client.ColabBackend(vol1, lambda _m: None)
    new_sess = _make_session("https://new.invalid")
    new_sess.endpoint = "ep-old"
    backend_new._save_session(new_sess)

    # Old closed backend attempts late _forget_endpoint and _save_session -> BOTH must be no-ops!
    backend_old._forget_endpoint("ep-old")
    backend_old._save_session(old_sess)
    stored = backend_new._local_sessions()
    assert stored["colab-studio"].url == "https://new.invalid"

    # 2. Delayed session-store removal past close() timeout returns False -> Runtime.shutdown() raises
    #    ShutdownDrainError -> open_runtime() retains .studio.lock so a second owner cannot take over!
    vol2 = tmp_path / "colab_drain_lock"
    vol2.mkdir()
    secret = vol2 / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    rt = Runtime.open(vol2)
    rt.colab.token_path.write_text("{}", encoding="utf-8")
    rt.colab._save_session(old_sess)

    in_remove = threading.Event()
    release_remove = threading.Event()
    orig_remove = rt.colab._store.remove

    def slow_remove(name: str):
        in_remove.set()
        assert release_remove.wait(5.0)
        return orig_remove(name)

    fake_cloud = Mock(spec=client.Client)
    fake_cloud.session = Mock()
    fake_cloud.colab_domain = "https://colab.research.google.com"
    fake_cloud._strip_xssi_prefix.return_value = "{}"
    fake_cloud.get_consumption_user_info.return_value = SimpleNamespace(
        paid_compute_units_balance=5.0,
        consumption_rate_hourly=0.0,
        assignments_count=0,
    )
    fake_cloud.list_assignments.return_value = []

    monkeypatch.setattr(rt.colab, "_client", lambda route=None: fake_cloud)
    monkeypatch.setattr(rt.colab._store, "remove", slow_remove)
    orig_shutdown = rt.shutdown
    monkeypatch.setattr(rt, "shutdown", lambda: orig_shutdown(drain_timeout=0.05))
    orig_store_close = rt.harness_store.close

    retained_before = len(_RETAINED_VOLUME_LOCKS)
    try:
        async def run_with_slow_refresh():
            async with open_runtime(vol2, services=rt):
                rt.colab.status_report(blocking=False)
                assert in_remove.wait(3.0)

        with pytest.raises(ShutdownDrainError, match="studio"):
            asyncio.run(run_with_slow_refresh())

        # Second worker MUST be blocked from acquiring .studio.lock while slow refresh is still alive!
        async def contender():
            async with open_runtime(vol2):
                pass

        with pytest.raises(RuntimeError, match="一个 worker"):
            asyncio.run(contender())
    finally:
        release_remove.set()
        bg = rt.colab._status_thread
        if bg is not None:
            bg.join(timeout=5.0)
        with _RETAINED_VOLUME_LOCKS_GUARD:
            extra = _RETAINED_VOLUME_LOCKS[retained_before:]
            del _RETAINED_VOLUME_LOCKS[retained_before:]
        for conn in extra:
            conn.close()
        orig_store_close()


def test_3a_p1_02_shutdown_cancels_colab_retry_backoff_and_bounds_joins(tmp_path, monkeypatch):
    import time

    secret = tmp_path / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    rt = Runtime.open(tmp_path)
    rt.colab.token_path.write_text("{}", encoding="utf-8")

    # Simulate immediate assignment-list Timeouts in held_gpu_sessions() retry loop.
    timeout_hit = threading.Event()
    calls = {"n": 0}
    fake_cloud = Mock(spec=client.Client)
    fake_cloud.session = Mock()

    def immediate_timeout():
        calls["n"] += 1
        timeout_hit.set()
        raise requests.exceptions.Timeout("simulated assignment list timeout")

    fake_cloud.list_assignments.side_effect = immediate_timeout
    monkeypatch.setattr(rt.colab, "_client", lambda route=None: fake_cloud)

    # Enqueue a held_only job so run_loop calls held_gpu_sessions() -> _retry_transient().
    rt.studio.enqueue(normalize_job({"prompt": "held timeout", "held_only": True}))
    assert timeout_hit.wait(3.0)

    # shutdown(drain_timeout=0.05) MUST abort retry backoff immediately instead of taking 10.76s!
    t0 = time.monotonic()
    rt.shutdown(drain_timeout=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"shutdown took {elapsed:.2f}s (expected immediate cancel, not full retry backoff!)"
    assert calls["n"] < 4, f"expected retry backoff to abort early, got {calls['n']} attempts"

    # Also verify Studio.shutdown(drain_timeout=0.05) bounds uninterruptible threads and reports False.
    hung_dir = tmp_path / "hung_studio"
    hung_dir.mkdir(exist_ok=True)
    rt2 = Runtime.open(hung_dir)
    release_hung = threading.Event()
    hung_started = threading.Event()

    def stuck_worker():
        hung_started.set()
        release_hung.wait(10.0)

    t_hung = threading.Thread(target=stuck_worker, daemon=True)
    t_hung.start()
    assert hung_started.wait(2.0)
    with rt2.studio._work:
        rt2.studio._job_threads.add(t_hung)
    try:
        t1 = time.monotonic()
        drained = rt2.studio.shutdown(drain_timeout=0.05)
        elapsed2 = time.monotonic() - t1
        assert drained is False
        assert elapsed2 < 0.8, f"bounded Studio.shutdown took {elapsed2:.2f}s"
    finally:
        release_hung.set()
        t_hung.join(timeout=2.0)
        rt2.harness_store.close()


def test_ensure_session_optimistically_populates_status_cache_before_bg_refresh(tmp_path):
    import time

    backend = client.ColabBackend(tmp_path, lambda _line: None)
    backend.token_path.write_text("{}", encoding="utf-8")
    backend._status_cache = {
        "authed": True, "ok": True, "email": "u@example.com", "error": "",
        "checked_at": 1000, "balance": 100.0, "rate_per_hour": 0.0, "assignments_count": 0,
        "eligible_gpus": ["L4"], "eligible_tpus": [], "sessions": [], "any_running": False,
        "hf_token_set": False, "refreshing": False,
    }
    backend._status_at = time.time()

    live = _live_assignment("ep-l4-1", "https://l4.invalid", "L4")
    fake_cloud = Mock(spec=client.Client)
    fake_cloud.session = Mock()
    fake_cloud.list_assignments.return_value = [live]
    with patch.object(backend, "_client", return_value=fake_cloud), \
         patch.object(backend, "_trigger_bg_refresh"):
        sess = backend.ensure_session(gpu="L4", prefer_held=True)
        assert sess.endpoint == "ep-l4-1"
        # Even after grab_worker calls invalidate_status(), status_report(blocking=False)
        # immediately exposes the held session while background refresh is in flight.
        backend.invalidate_status()
        rep = backend.status_report(blocking=False)
        assert rep["refreshing"] is True
        assert rep["any_running"] is True
        assert [s["endpoint"] for s in rep["sessions"]] == ["ep-l4-1"]
        assert rep["sessions"][0]["gpu"] == "L4"

        # Stale optimistic write after a concurrent release must NOT resurrect or bump generation.
        gen_before_release = backend._status_generation
        backend._released_endpoint("ep-l4-1")
        gen_after_release = backend._status_generation
        backend._remember_session_in_status_cache(sess, expected_generation=gen_before_release)
        assert backend._status_generation == gen_after_release
        rep_after = backend.status_report(blocking=False)
        assert rep_after["sessions"] == [] and rep_after["any_running"] is False

        # Cold-boot cache (None) is populated immediately when generation matches.
        backend._status_cache = None
        gen_cold = backend._status_generation
        backend._remember_session_in_status_cache(sess, expected_generation=gen_cold)
        rep_cold = backend.status_report(blocking=False)
        assert [s["endpoint"] for s in rep_cold["sessions"]] == ["ep-l4-1"] and rep_cold["any_running"] is True


def test_h3_progress_handles_load_substages_vram_staging_and_step1_rate_guard():
    from draw_studio.generation.studio import _h3_progress

    load_ev = {
        "event": "progress", "stage": "load", "substage": "Fetching 12 files",
        "pct": 42, "detail": "21.0/50.0 GiB", "rate": "88.5 MB/s",
    }
    assert _h3_progress(load_ev, 29) == {
        "label": "H3 加载模型 · Fetching 12 files",
        "pct": 42, "detail": "21.0/50.0 GiB", "rate": "88.5 MB/s",
    }
    stage_ev = {
        "event": "progress", "stage": "denoise.stage_weights",
        "pct": 55, "detail": "34.0/61.7 GiB", "rate": "0.3 GiB/s",
    }
    assert _h3_progress(stage_ev, 29) == {
        "label": "H3 载入显存", "pct": 55, "detail": "34.0/61.7 GiB", "rate": "0.3 GiB/s",
    }
    # Step 1 without step_s must NOT synthesize a polluted fallback rate from denoise_start_s.
    step1 = {"event": "progress", "stage": "denoise.denoise", "forwards_finished": 1, "elapsed_s": 320.0}
    assert _h3_progress(step1, 29, denoise_start_s=20.0) == {
        "label": "H3 去噪", "pct": 3, "detail": "1/29", "rate": "",
    }
    # Step 2 fallback still works when step_s is absent.
    step2 = {"event": "heartbeat", "stage": "denoise.denoise", "forwards_finished": 2, "elapsed_s": 40.0}
    assert _h3_progress(step2, 29, denoise_start_s=20.0) == {
        "label": "H3 去噪", "pct": 7, "detail": "2/29", "rate": "10.0s/step",
    }
