"""Colab control plane plus two independently authenticated Jupyter proxies."""
import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import requests
from colab_cli.client import Client, Prod
from fastapi import FastAPI, Request
from fastapi.responses import Response

from tests.http_fixture import serving


def xssi(data):
    return Response(")]}'\n" + json.dumps(data), media_type="application/json")


@contextmanager
def resource_cloud(backend):
    app = FastAPI()
    # First G4 row from benchmarks/h3/results/g4-2026-12-01/external-samples.csv.gz,
    # reconstructed in the upstream ResourceUsageHandler envelope.
    g4 = {"memory": {"totalBytes": 189928583168, "freeBytes": 11597832192},
          "gpus": [{"name": "NVIDIA RTX PRO 6000", "memoryUsedBytes": 61216915456,
                    "memoryTotalBytes": 102641958912, "gpuUtilization": 1.0}]}
    cloud = SimpleNamespace(
        held=["east", "west"], inventory_ok=True, calls=[],
        resources={"east": g4, "west": {"memory": {"totalBytes": 16 << 30, "freeBytes": 15 << 30},
                                        "gpus": [{"gpuUtilization": 0, "memoryUsedBytes": 0}]}},
        kernels={"east": [], "west": [{"id": "running-kernel", "execution_state": "busy"}]},
        slow=None, entered=threading.Event(), resume=threading.Event(),
    )

    @app.middleware("http")
    async def record(request, call_next):
        cloud.calls.append((request.method, request.url.path))
        return await call_next(request)

    @app.get("/tun/m/ccu-info")
    def usage():
        return xssi({"currentBalance": 20, "consumptionRateHourly": 1, "assignmentsCount": len(cloud.held)})

    @app.get("/tun/m/assignments")
    def assignments(request: Request):
        assert request.headers["Authorization"] == "Bearer control-fixture"
        assert request.query_params["authuser"] == "0"
        if not cloud.inventory_ok:
            return Response(status_code=503)
        return xssi({"assignments": [
            {"accelerator": "G4", "endpoint": ep, "variant": 1, "machineShape": 0,
             "runtimeProxyInfo": {"token": "proxy-" + ep, "tokenExpiresInSeconds": 3600, "url": origin + "/" + ep}}
            for ep in cloud.held
        ]})

    def check_proxy(ep, request):
        assert request.headers["X-Colab-Runtime-Proxy-Token"] == "proxy-" + ep
        assert "Authorization" not in request.headers and not request.query_params

    @app.get("/{ep}/api/colab/resources")
    def resources(ep: str, request: Request):
        check_proxy(ep, request)
        data = cloud.resources[ep]
        if ep == cloud.slow:
            cloud.entered.set()
            assert cloud.resume.wait(8)
        return data if isinstance(data, Response) else xssi(data)

    @app.get("/{ep}/api/kernels")
    def kernels(ep: str, request: Request):
        check_proxy(ep, request)
        return cloud.kernels[ep]

    def client(*, route=None):
        session = requests.Session()
        session.trust_env = False
        session.headers["Authorization"] = "Bearer control-fixture"
        return Client(Prod(domain=origin), session)

    with serving(app) as origin, patch.object(backend, "_client", side_effect=client):
        backend.token_path.write_text("fixture")
        try:
            yield cloud
        finally:
            cloud.resume.set()
