"""Disposable old -> candidate -> old acceptance on a Docker test host.

Pass --ssh-host and an existing --runtime-image sha256 digest for the prior
release. The Dockerfile runtime, OS and Python requirements must match the
candidate. Build web/dist locally first. No checkout or data from a running
service is used. A fresh volume, loopback binding and SSH tunnel are mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import secrets
import shlex
import socket
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AGENT = "/api/workflows/agent"
RUNS = "/api/workflows/runs"
LOCAL = "127.0.0.1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def snapshot():
    """Ship only tracked application files and built web assets."""
    files = [ROOT / p for p in git("ls-files", "--", "app.py", "draw_studio").splitlines()]
    files.extend(f for f in (ROOT / "web/dist").rglob("*") if f.is_file())
    assert ROOT / "web/dist/index.html" in files
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for f in sorted(files):
            if f.is_symlink() or not f.is_file():
                raise ValueError(f"Expected a regular file at {f}")
            archive.add(f, arcname=f.relative_to(ROOT).as_posix(), recursive=False)
    return data.getvalue()


class TestHost:
    def __init__(self, args):
        if not re.fullmatch("sha256:[a-f0-9]{64}", args.runtime_image):
            raise ValueError("Use the immutable sha256 image ID, never a floating tag")
        self.image = args.runtime_image
        self.commit = git("rev-parse", "--short=12", "HEAD")
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ExitOnForwardFailure=yes"]
        if args.ssh_host.startswith("-"):
            raise ValueError("Invalid SSH destination")
        self.destination = args.ssh_host
        self.name = "cr-check-" + secrets.token_hex(8)
        self.token = secrets.token_hex(24)
        self.password = secrets.token_hex(18)
        self.bridge = secrets.token_hex(28)

    def command(self, cmd, stdin=None):
        return subprocess.check_output([*self.ssh, self.destination, "set -eu; " + cmd],
                                       input=stdin, timeout=90).decode().strip()

    @contextmanager
    def fixture(self):
        self.command(f"docker image inspect {self.image} --format '{{{{.Id}}}}' | grep -Fx {self.image}")
        root = self.command("mktemp -d /var/tmp/colabreel-candidate.XXXXXXXXXX")
        if not re.fullmatch(r"/var/tmp/colabreel-candidate\.[a-zA-Z0-9]{10}", root):
            raise ValueError("Could not confirm a new scratch directory")
        self.root = root
        try:
            self.command(f"cd {root} && mkdir source data && tar -xzf - -C source && chmod -R a+rX source", snapshot())
            self.command(f"cd {root}; umask 077; cat >data/secret.env; chown -R 1000:1000 data",
                         f"password={self.password}\ntoken={self.token}\n".encode())
            self.command(f"cd {root}; umask 077; cat >runtime.env",
                         f"QP_DSH_ENABLED=1\nQP_DSH_BRIDGE_TOKEN={self.bridge}\n".encode())
            yield
        finally:
            self.cleanup_container()
            self.command(f"rm -rf -- {root} && test ! -e {root}")

    def cleanup_container(self):
        # Both the random name and the per-fixture label have to match.
        self.command(f"""id=$(docker ps -aq --filter 'name=^/{self.name}$' --filter 'label=cr-check={self.name}')
if test -n "$id"; then
  docker stop -t 12 "$id" >/dev/null
  docker rm "$id" >/dev/null
fi
test -z "$(docker ps -aq --filter 'label=cr-check={self.name}')" """)

    @contextmanager
    def run(self, candidate):
        cmd = ["docker", "run", "--pull=never", "--detach", "--name", self.name, "--label", f"cr-check={self.name}",
               "--cpus=1", "--memory=640m", "--pids-limit=192", "--env-file", f"{self.root}/runtime.env",
               "--publish", f"{LOCAL}::8787", "--mount", f"type=bind,src={self.root}/data,dst=/data"]
        if candidate:
            for name in ["app.py", "draw_studio", "web/dist"]:
                cmd.extend(["--mount", f"type=bind,src={self.root}/source/{name},dst=/app/{name},readonly"])
            cmd.extend(["-e", "QP_BUILD_ID=candidate-" + self.commit, "-e", "QP_RELEASE_VERSION=1.0-local"])
        cmd.append(self.image)
        self.command(shlex.join(cmd))
        try:
            target = self.command(f"docker port {self.name} 8787/tcp")
            if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", target):
                raise ValueError("Test port is not private")
            with socket.socket() as sock:
                sock.bind((LOCAL, 0))
                port = sock.getsockname()[1]
            with subprocess.Popen([*self.ssh, "-NT", "-L", f"{LOCAL}:{port}:{target}", self.destination]) as tunnel:
                try:
                    with requests.Session() as http:
                        http.trust_env = False
                        api = Api(http, f"http://{LOCAL}:{port}")
                        for _ in range(125):
                            if tunnel.poll() is not None:
                                raise RuntimeError("SSH forward closed")
                            try:
                                health = api.request("/healthz", timeout=2)
                                if health["ok"]:
                                    break
                            except (requests.ConnectionError, requests.Timeout):
                                pass
                            time.sleep(.25)
                        else:
                            raise TimeoutError("Test server did not start")
                        assert (health["build_id"] == "candidate-" + self.commit) == candidate
                        assert api.request("/api/config", expected=401)["code"] == "unauthorized"
                        http.headers["Authorization"] = "Bearer " + self.token
                        api.request("/api/config")
                        print("Ready", health["version"], health["build_id"], flush=True)
                        yield api
                finally:
                    tunnel.terminate()
        finally:
            self.cleanup_container()


class Api:
    def __init__(self, http, url):
        self.http = http
        self.url = url

    def request(self, path, data=None, *, method=None, expected=None, raw=False, timeout=20):
        payload = {"data": data, "headers": {"Content-Type": "image/png"}} if isinstance(data, bytes) else {"json": data}
        response = self.http.request(method or ("GET" if data is None else "POST"), self.url + path,
                                     **payload, timeout=timeout, allow_redirects=False)
        if expected is not None:
            assert expected == response.status_code, (path, response.status_code, response.text[:140])
        else:
            response.raise_for_status()
        return response.content if raw else response.json()


def seed(api):
    run = api.request(RUNS, {"workflow": {"name": "Migration", "steps": [
        {"id": "story", "type": "llm_script"}]}, "topic": "before"})["run"]
    target = {"kind": "workflow_run", "run_id": run["id"]}
    session = api.request(AGENT + "/sessions", {"target": target, "title": "Upgrade fixture"})
    media = {}
    for i, color in enumerate(("#336677", "#ffaa22")):
        png = io.BytesIO()
        Image.new("RGB", (256, 256), color).save(png, "PNG")
        rid = api.request("/api/rounds/import?kind=image", png.getvalue())["id"]
        path = "/api/rounds/" + rid
        media[path] = hashlib.sha256(api.request(path, raw=True)).hexdigest()
        api.request(path + "/use", {"slot": "first", "append": bool(i)})
    refs = api.request("/api/status")["references"]
    return {"id": run["id"], "session": session["key"], "media": media, "refs": refs, "revision": run["editor_revision"]}


def check(api, fixture, topic):
    run = api.request(RUNS + "/" + fixture["id"])["run"]
    assert run["topic"] == topic and run["workflow"]["steps"][0]["id"] == "story"
    assert run["editor_revision"] == fixture["revision"]
    sessions = api.request(AGENT + "/sessions")["sessions"]
    session = next(row for row in sessions if row["key"] == fixture["session"])
    assert session["target"]["run_id"] == fixture["id"]
    for path, digest in fixture["media"].items():
        assert hashlib.sha256(api.request(path, raw=True)).hexdigest() == digest
    assert api.request("/api/status")["references"] == fixture["refs"]


def verify(args):
    host = TestHost(args)
    result = {"candidate": host.commit}
    with host.fixture():
        with host.run(False) as api:
            fixture = seed(api)
            check(api, fixture, "before")
            result["old"] = api.request("/healthz")["version"]
        with host.run(True) as api:
            check(api, fixture, "before")
            result["upgraded"] = True
            path = RUNS + "/" + fixture["id"]
            patch = {"topic": "after", "if_revision": fixture["revision"]}
            changed = api.request(path, patch, method="PATCH")["run"]
            stale = api.request(path, dict(patch, topic="old-overwrite"), method="PATCH", expected=409)
            assert stale["code"] == "revision_conflict" and isinstance(stale["details"], dict)
            fixture["revision"] = changed["editor_revision"]
            result["conflict_rejected"] = True
            check(api, fixture, "after")
            process = subprocess.run([sys.executable, str(ROOT / "benchmarks/bridge/verify_native.py"),
                                      "--dsh-bin", str(args.dsh_bin), "--plugin", str(args.plugin),
                                      "--fixture-url", api.url], check=True, timeout=150,
                                     input=json.dumps({"token": host.token, "bridge": host.bridge}),
                                     text=True, stdout=subprocess.PIPE)
            result["native"] = json.loads(process.stdout.splitlines()[-1])
        with host.run(False) as api:
            check(api, fixture, "after")
            result["rolled_back"] = True
            sessions = api.request(AGENT + "/sessions")["sessions"]
            native, = [row for row in sessions if row["target"]["kind"] == "image"]
            rows = api.request(f"{AGENT}/conversations/{native['key']}/timeline?sync=false")["exchanges"]
            assert any(t.get("call_id") == result["native"]["tool_id"] for row in rows for t in row["tools"])
            result["rollback_turns"] = len(rows)
    return dict(result, cleaned=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--runtime-image", required=True)
    parser.add_argument("--dsh-bin", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args()), ensure_ascii=False))
