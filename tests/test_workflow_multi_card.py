"""Exercise the workflow HTTP API, scheduler, generation queue, and per-card transfers together."""
import base64
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import requests
from colab_cli.client import ListedAssignment
from fastapi import FastAPI, HTTPException, Request

from draw_studio.application import create_app
from draw_studio.colab import client
from tests.http_fixture import mp4, png, serving


def test_independent_image_and_video_use_two_held_cards_then_feed_a_dependent_image(tmp_path, monkeypatch):
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture\n")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    image = png()
    video = mp4(tmp_path / "clip.mp4", duration=1).read_bytes()
    cards = {"card-a": {}, "card-b": {}}
    contents = FastAPI()
    assignments = []

    @contents.get("/tun/m/assignments")
    def list_assignments():
        return {"assignments": [a.model_dump(by_alias=True) for a in assignments]}

    @contents.get("/{card}/api/colab/resources")
    def resources(card: str, request: Request):
        assert request.headers["X-Colab-Runtime-Proxy-Token"] == card
        return {"memory": {"totalBytes": 8192, "freeBytes": 2048}, "gpus": [{
            "name": "A100", "gpuUtilization": .25 if card == "card-a" else .75,
            "memoryUsedBytes": 512, "memoryTotalBytes": 2048}]}

    @contents.get("/{card}/api/kernels")
    def kernels(card: str, request: Request):
        assert request.headers["X-Colab-Runtime-Proxy-Token"] == card
        return []

    @contents.put("/{card}/api/contents/{path:path}")
    def upload(card: str, path: str, body: dict, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == card
        cards[card][path] = base64.b64decode(body["content"], validate=True)
        return {"path": path}

    @contents.get("/{card}/api/contents/{path:path}")
    def download(card: str, path: str, request: Request):
        assert request.query_params["colab-runtime-proxy-token"] == card
        if path == "content/generated.png":
            data = image
        elif path == "content/generated.mp4":
            data = video
        else:
            raise HTTPException(404)
        return {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}

    entered = {name: threading.Event() for name in ("image", "clip", "detail")}
    finish = threading.Event()
    dispatched = {}

    def kernel(url, token, **kwargs):
        card = url.rsplit("/", 1)[-1]
        assert token == card

        def execute(code, *, output_hook=None, timeout=None):
            if output_hook is not None:
                assert "colab_worker.run_job(" in code
                payload = json.loads(cards[card]["content/job.json"])
                step = payload["workflow_step_id"]
                dispatched[step] = (card, payload["mode"], payload["ref_count"])
                entered[step].set()
                assert finish.wait(20), "The workflow test did not release the two kernels"
            return []

        runtime = Mock()
        runtime.execute_code.side_effect = execute
        return runtime

    cloud = Mock(spec=client.Client)
    cloud.get_consumption_user_info.return_value = SimpleNamespace(
        paid_compute_units_balance=100, consumption_rate_hourly=2, assignments_count=2)
    monkeypatch.setattr(client, "ColabRuntime", kernel)
    app = create_app(root=tmp_path)
    with serving(contents) as gateway, serving(app) as origin, requests.Session() as http:
        http.trust_env = False
        http.headers["Authorization"] = "Bearer fixture"
        rt = app.state.runtime
        cloud.colab_domain = gateway
        cloud.session = requests.Session()
        monkeypatch.setattr(rt.colab, "_client", lambda: cloud)
        monkeypatch.setattr(rt.colab, "has_credentials", lambda: True)
        monkeypatch.setattr(rt.colab, "_fetch_eligible_accelerators", lambda _: (["A100"], []))
        for card in cards:
            proxy = {"token": card, "tokenExpiresInSeconds": 3600, "url": f"{gateway}/{card}"}
            assignment = ListedAssignment(accelerator="A100", endpoint=card, variant=1,
                                          machineShape=1, runtimeProxyInfo=proxy)
            assignments.append(assignment)
            rt.colab._store.add(client.SessionState(
                name=card, endpoint=card, accelerator="A100", variant="GPU", machine_shape="HIGH_RAM",
                token=card, url=proxy["url"], token_expires_at=assignment.runtime_proxy_info.expires_at()))
        cloud.list_assignments.return_value = assignments

        workflow = {"name": "Two cameras", "steps": [
            {"id": "detail", "type": "image_gen", "config": {
                "scenes_from": "", "ref_sources": ["image"], "runtime_endpoint": "card-a"}},
            {"id": "clip", "type": "video_gen", "config": {
                "workflow": "t2va", "scenes_from": "", "keyframe_from": "", "prompts_from": "",
                "extra_ref_sources": [], "runtime_endpoint": "card-b"}},
            {"id": "image", "type": "image_gen", "config": {
                "scenes_from": "", "ref_sources": [], "runtime_endpoint": "card-a"}},
        ]}
        runs = origin + "/api/workflows/runs"
        created = http.post(runs, json={"topic": "Harbour at dawn", "workflow": workflow}, timeout=5)
        assert created.status_code == 201, created.text
        run_url = runs + "/" + created.json()["run"]["id"]
        response = http.post(run_url + "/start", json={}, timeout=5)
        assert response.status_code == 202, response.text
        try:
            overlap = entered["image"].wait(8) and entered["clip"].wait(8)
            observed = http.get(run_url, timeout=5).json()["run"]["step_states"]
            too_early = entered["detail"].is_set()
            if overlap:
                for card, percent in (("card-a", 25), ("card-b", 75)):
                    report = http.get(origin + "/api/colab/resources", params={"endpoint": card}, timeout=5).json()
                    assert (report["endpoint"], report["job_stage"]) == (card, "generating")
                    assert report["reading"]["gpus"][0]["utilization_percent"] == percent
                busy = http.post(origin + "/api/release", json={"endpoint": "card-b"}, timeout=5)
                assert busy.status_code == 409, busy.text
        finally:
            finish.set()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = http.get(run_url, timeout=5).json()["run"]
            if run["status"] != "running":
                break
            time.sleep(.05)
        assert overlap, (dispatched, run["logs"])
        assert observed["image"]["status"] == observed["clip"]["status"] == "running"
        assert not too_early
        assert run["status"] == "done", run["logs"]
        assert dispatched == {"image": ("card-a", "image", 0), "clip": ("card-b", "video", 0),
                              "detail": ("card-a", "image", 1)}
        assert cards["card-a"]["content/reference_0.bin"] == image
        for step, (_, mode, _) in dispatched.items():
            rid, = run["step_states"][step]["output"]["round_ids"]
            assert rt.store.media_path(rid)[1].read_bytes() == (image if mode == "image" else video)
        cloud._get_assignment.assert_not_called()
        cloud.unassign.assert_not_called()
