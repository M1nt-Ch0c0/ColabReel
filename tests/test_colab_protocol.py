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
from tests.http_fixture import png, serving


@pytest.mark.parametrize("kernel_error", [False, True], ids=["save-and-release", "kernel-error-and-release"])
def test_generate_through_colab_protocol(tmp_path, monkeypatch, kernel_error):
    uploaded = {}
    returned = png()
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
        if path != "content/generated.png":
            raise HTTPException(404)
        return {"type": "file", "format": "base64", "content": base64.b64encode(returned).decode()}

    def execute(code, *, output_hook=None, timeout=None):
        if output_hook is None:
            return []
        assert "colab_worker.run_job('/content/job.json')" in code
        assert json.loads(uploaded["content/job.json"])["prompt"] == "A harbour at dawn"
        assert b"def run_job(" in uploaded["content/colab_worker.py"]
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
            response = http.post(origin + "/api/generate", json={"prompt": "A harbour at dawn", "gpu": "T4",
                                 "auto_fallback": False, "idle_minutes": 0}, timeout=5)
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
                with Image.open(media) as image:
                    assert image.size == (900, 600)
                assert media.read_bytes() == returned
            rt.colab.release_all(SESSION_NAME)
            cloud.unassign.assert_called_once_with("fixture-endpoint")
            assert rt.colab._store.get(SESSION_NAME) is None
