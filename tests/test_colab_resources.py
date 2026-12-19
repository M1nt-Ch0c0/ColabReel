from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from fastapi.responses import RedirectResponse, Response

from draw_studio.generation.gpu_leases import Acquisition
from draw_studio.application import create_app
from draw_studio.colab import resources
from tests.http_fixture import png, serving
from tests.resource_fixture import resource_cloud


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    (tmp_path / "secret.env").write_text("password=test\ntoken=studio-fixture\n")
    monkeypatch.setenv("QP_SECRET", str(tmp_path / "secret.env"))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    clock = Mock()
    clock.monotonic.return_value = 100
    clock.time.return_value = 2500
    monkeypatch.setattr(resources, "time", clock)
    app = create_app(root=tmp_path)
    with serving(app) as origin, resource_cloud(app.state.runtime.colab) as cloud:
        url = origin + "/api/colab/resources"

        def read(endpoint=None):
            response = requests.get(url, params={"endpoint": endpoint}, headers={"Authorization": "Bearer studio-fixture"}, timeout=8)
            response.raise_for_status()
            assert response.headers["Cache-Control"] == "no-store"
            assert "proxy-" not in response.text and "control-fixture" not in response.text
            return response.json()

        yield SimpleNamespace(read=read, url=url, rt=app.state.runtime, cloud=cloud, clock=clock)


def test_only_reads_listed_endpoints_with_distinct_proxy_credentials(monitor):
    m = monitor
    assert requests.get(m.url, timeout=3).status_code == 401
    assert not m.cloud.calls
    assert m.read("https://unlisted.invalid/")["state"] == "released"
    assert m.cloud.calls == [("GET", "/tun/m/assignments")]
    first = m.read()
    assert [i["endpoint"] for i in first["instances"]] == ["east", "west"]
    assert first["endpoint"] == "east" and first["job_stage"] is None
    assert first["reading"] == {
        "status": "online", "kernel": "not_started", "sampled_at": 2500,
        "gpus": [{"name": "NVIDIA RTX PRO 6000", "utilization_percent": 100,
                  "used_bytes": 61216915456, "total_bytes": 102641958912}],
        "ram_used_bytes": 189928583168 - 11597832192, "ram_total_bytes": 189928583168,
    }
    second = m.read("west")["reading"]
    assert second["kernel"] == "busy" and second["ram_used_bytes"] == 1 << 30
    assert second["gpus"] == [{"name": None, "total_bytes": None, "used_bytes": 0, "utilization_percent": 0}]
    assert m.read("east") == first
    assert m.cloud.calls == [
        ("GET", "/tun/m/assignments"), ("GET", "/east/api/colab/resources"), ("GET", "/east/api/kernels"),
        ("GET", "/west/api/colab/resources"), ("GET", "/west/api/kernels"),
    ]
    assert not m.rt.colab.sessions_path.exists()


def test_partial_readings_loss_and_release(monitor):
    m = monitor
    m.read("east")
    m.clock.monotonic.return_value += 6
    m.clock.time.return_value += 6
    m.cloud.resources["east"] = {"memory": {"totalBytes": "403", "freeBytes": 404},
                                 "gpus": [{"gpuUtilization": "N/A", "memoryUsedBytes": False},
                                          {"gpuUtilization": 0.37, "memoryTotalBytes": "2048"}]}
    m.cloud.kernels["east"] = [{"id": "k", "execution_state": "idle"}]
    partial = m.read("east")["reading"]
    assert partial["kernel"] == "idle" and partial["sampled_at"] == 2506
    assert partial["ram_used_bytes"] is None and partial["ram_total_bytes"] == 403
    assert partial["gpus"][0]["used_bytes"] is None and partial["gpus"][0]["utilization_percent"] is None
    assert partial["gpus"][1]["utilization_percent"] == 37 and partial["gpus"][1]["total_bytes"] == 2048
    m.clock.monotonic.return_value += 6
    m.cloud.resources["east"] = RedirectResponse("/should-never-receive-the-token")
    missing = m.read("east")["reading"]
    assert missing["status"] == "metrics_unavailable" and missing["sampled_at"] == 2506
    assert not missing["gpus"] and missing["ram_total_bytes"] is None
    assert all("should-never" not in path for _, path in m.cloud.calls)
    m.clock.monotonic.return_value += 6
    m.cloud.kernels["east"] = Response(status_code=502)
    assert m.read("east")["reading"]["status"] == "unreachable"
    m.clock.monotonic.return_value += 6
    m.cloud.resources["east"] = Response(status_code=403)
    assert m.read("east")["reading"]["status"] == "access_denied"
    m.clock.monotonic.return_value += 6
    m.cloud.inventory_ok = False
    assert m.read("east")["state"] == "inventory_unavailable"
    m.clock.monotonic.return_value += 6
    m.cloud.inventory_ok = True
    m.cloud.held.clear()
    assert m.read()["state"] == "empty"
    gone = m.read("east")
    assert gone["state"] == "released" and gone["reading"] is None


def test_coalesces_same_card_without_blocking_other_cards(monitor):
    m = monitor
    m.cloud.slow = "east"
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(m.read, "east")
        assert m.cloud.entered.wait(3)
        repeat = pool.submit(m.read, "east")
        try:
            assert pool.submit(m.read, "west").result(3)["reading"]["ram_used_bytes"] == 1 << 30
        finally:
            m.cloud.resume.set()
        assert first.result(3) == repeat.result(3)
    assert m.cloud.calls.count(("GET", "/tun/m/assignments")) == 1
    assert m.cloud.calls.count(("GET", "/east/api/colab/resources")) == 1


def test_generating_job_is_attributed_only_to_its_endpoint(monitor, monkeypatch):
    m = monitor
    started, finish = Event(), Event()
    session = SimpleNamespace(accelerator="G4", machine_shape="STANDARD", endpoint="west")
    monkeypatch.setattr(m.rt.studio, "_acquire_session", lambda *args: Acquisition(session, False, 0))
    monkeypatch.setattr(m.rt.colab, "upload_file", lambda *args: None)
    monkeypatch.setattr(m.rt.colab, "download_file", lambda session, remote, local: local.write_bytes(png()))

    def execute(*args, **kwargs):
        started.set()
        assert finish.wait(8)
        return []

    monkeypatch.setattr(m.rt.colab, "execute_code", execute)
    submitted = requests.post(m.url.replace("/colab/resources", "/generate"),
                              headers={"Authorization": "Bearer studio-fixture"},
                              json={"prompt": "Harbour at dawn", "gpu": "G4", "auto_fallback": False, "idle_minutes": 0}, timeout=3)
    assert submitted.status_code == 202
    job_id = submitted.json()["jobs"][0]["id"]
    try:
        assert started.wait(3)
        assert m.read("west")["job_stage"] == "generating"
        assert m.read("east")["job_stage"] is None
        assert all(method == "GET" for method, _ in m.cloud.calls)
    finally:
        finish.set()
    assert m.rt.studio.wait_for_job(job_id, timeout=8)["status"] == "done"
    assert m.read("west")["job_stage"] is None


def test_account_change_does_not_reuse_same_named_endpoint(monitor):
    m = monitor
    assert m.read("east")["reading"]["ram_total_bytes"] == 189928583168
    m.rt.colab.logout()
    m.rt.colab.token_path.write_text("different-account-fixture")
    m.cloud.resources["east"] = {"memory": {"totalBytes": 0, "freeBytes": 0}}
    reading = m.read("east")["reading"]
    assert reading["status"] == "metrics_unavailable"
    assert reading["ram_total_bytes"] is None and reading["sampled_at"] is None
    assert m.cloud.calls.count(("GET", "/east/api/colab/resources")) == 2


def test_card_stage_uses_all_running_jobs_when_scheduler_reports_them(monitor, monkeypatch):
    jobs = [
        {"status": "running", "runtime_endpoint": "east", "stage": "downloading"},
        {"status": "running", "runtime_endpoint": "west", "stage": "generating"},
    ]
    monkeypatch.setattr(monitor.rt.studio, "snapshot", lambda: {"current": jobs[0], "running": jobs})
    assert monitor.read("east")["job_stage"] == "downloading"
    assert monitor.read("west")["job_stage"] == "generating"


def test_discards_inflight_sample_after_logout_or_release(monitor):
    m = monitor
    for logout in (False, True):
        m.cloud.slow = "east"
        m.cloud.held = ["east", "west"]
        m.cloud.entered.clear()
        m.cloud.resume.clear()
        m.clock.monotonic.return_value += 6
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(m.read, "east")
            assert m.cloud.entered.wait(3)
            try:
                if logout:
                    m.rt.colab.logout()
                    assert m.read()["state"] == "not_connected"
                else:
                    m.cloud.held.remove("east")
                    m.clock.monotonic.return_value += 6
                    assert m.read("east")["state"] == "released"
            finally:
                m.cloud.resume.set()
            result = pending.result(3)
            assert result["state"] == ("not_connected" if logout else "released") and result["reading"] is None


def test_busy_kernel_retains_last_good_metrics_within_grace_window(monitor):
    m = monitor
    first = m.read("west")["reading"]
    assert first["status"] == "online" and first["kernel"] == "busy"
    assert first["sampled_at"] == 2500 and first["ram_total_bytes"] == 16 << 30
    assert len(first["gpus"]) == 1

    # Simulate a transient timeout on /api/colab/resources while kernel remains busy.
    m.clock.monotonic.return_value += 6
    m.clock.time.return_value += 6
    m.cloud.resources["west"] = Response(status_code=504)
    during_grace = m.read("west")["reading"]
    assert during_grace["status"] == "online" and during_grace["kernel"] == "busy"
    assert during_grace["sampled_at"] == 2500
    assert during_grace["ram_total_bytes"] == 16 << 30
    assert during_grace["gpus"] == first["gpus"]

    # After the bounded grace window expires, drop to metrics_unavailable.
    m.clock.monotonic.return_value += resources.BUSY_GRACE_SECONDS
    m.clock.time.return_value += int(resources.BUSY_GRACE_SECONDS)
    expired = m.read("west")["reading"]
    assert expired["status"] == "metrics_unavailable" and expired["kernel"] == "busy"
    assert expired["sampled_at"] == 2500
    assert expired["gpus"] == [] and expired["ram_total_bytes"] is None


def test_sampler_uses_injected_proxy_transport():
    from draw_studio.network.routes import RouteSnapshot

    seen = []

    class FakeSession:
        def __init__(self, route):
            self.route = route
            self.closed = False

        def get(self, url, **kwargs):
            seen.append((self.route, url, kwargs["allow_redirects"]))
            resp = Mock()
            resp.status_code = 200
            resp.text = ")]}'\n{\"memory\":{\"totalBytes\":1024,\"freeBytes\":512},\"gpus\":[]}" if "resources" in url else "[]"
            resp.__enter__ = lambda s: s
            resp.__exit__ = lambda s, *a: None
            return resp

        def close(self):
            self.closed = True

    class FakeTransport:
        def __init__(self, snap):
            self._snap = snap
            self.sessions = []

        def snapshot(self):
            return self._snap

        def should_bypass(self, url, route=None):
            return False

        def proxies_for(self, url, route=None):
            return {"https": "http://proxy.invalid:8080"}

        def session(self, route=None, *, verify=True):
            s = FakeSession(route or self._snap)
            self.sessions.append(s)
            return s

    route = RouteSnapshot(profile_id="sg", revision=2, http="http://proxy.invalid:8080", https="http://proxy.invalid:8080")
    transport = FakeTransport(route)
    sampler = resources._Sampler(transport=transport)
    proxy_info = SimpleNamespace(url="https://runtime.invalid", token="tok")
    reading = sampler.read(proxy_info, route=route)
    assert reading.status == "online"
    assert reading.ram_total_bytes == 1024 and reading.ram_used_bytes == 512
    assert len(seen) == 2 and all(r == route and allow is False for r, _, allow in seen)
    assert len(transport.sessions) == 1 and transport.sessions[0].closed is True


def test_unreachable_grace_window_for_busy_kernel_active_job_and_inventory_blip(monitor, monkeypatch):
    m = monitor
    # 1. Previously busy kernel retains metrics when BOTH /resources and /kernels time out (unreachable).
    first = m.read("west")["reading"]
    assert first["status"] == "online" and first["kernel"] == "busy"
    m.clock.monotonic.return_value += 6
    m.clock.time.return_value += 6
    m.cloud.resources["west"] = Response(status_code=504)
    m.cloud.kernels["west"] = Response(status_code=504)
    during_grace = m.read("west")["reading"]
    assert during_grace["status"] == "online" and during_grace["kernel"] == "busy"
    assert during_grace["sampled_at"] == 2500 and during_grace["ram_total_bytes"] == 16 << 30

    # Transient inventory lookup failure preserves the sampler's last_online cache upon recovery.
    m.clock.monotonic.return_value += 6
    m.cloud.inventory_ok = False
    assert m.read("west")["state"] == "inventory_unavailable"
    m.clock.monotonic.return_value += 6
    m.cloud.inventory_ok = True
    still_in_grace = m.read("west")["reading"]
    assert still_in_grace["status"] == "online" and still_in_grace["kernel"] == "busy"

    # Once BUSY_GRACE_SECONDS expires, drops cleanly to unreachable.
    m.clock.monotonic.return_value += resources.BUSY_GRACE_SECONDS
    expired = m.read("west")["reading"]
    assert expired["status"] == "unreachable" and expired["kernel"] == "unknown"
    assert expired["gpus"] == [] and expired["ram_total_bytes"] is None

    # 2. Previously idle kernel with an active job stage (busy_hint) also survives a transient dual timeout.
    m.cloud.resources["east"] = {"memory": {"totalBytes": 16 << 30, "freeBytes": 8 << 30}, "gpus": []}
    m.cloud.kernels["east"] = [{"id": "k", "execution_state": "idle"}]
    east_ok = m.read("east")["reading"]
    assert east_ok["status"] == "online" and east_ok["kernel"] == "idle"
    monkeypatch.setattr(m.rt.studio, "job_stage_on", lambda ep: "generating" if ep == "east" else None)
    m.clock.monotonic.return_value += 6
    m.cloud.resources["east"] = Response(status_code=504)
    m.cloud.kernels["east"] = Response(status_code=504)
    east_grace = m.read("east")["reading"]
    assert east_grace["status"] == "online" and east_grace["kernel"] == "busy"
    assert east_grace["ram_total_bytes"] == 16 << 30
