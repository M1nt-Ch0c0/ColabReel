"""Drive a local DSH web profile against a disposable ColabReel server.

Usage: python benchmarks/bridge/verify_native.py --dsh-bin /path/to/dsh/lib/bin.js --plugin /path/to/plugin
The DSH app, native agent loop, scoped plugin, WebSocket, tool and Studio API
are real. Only the model is replaced with deterministic, loopback responses.
An isolated remote fixture may be forwarded to localhost and passed using
--fixture-url with ephemeral credentials and a seeded workflow on stdin.
Use benchmarks/acceptance/verify_upgrade.py to manage the remote fixture.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import select
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import requests

ROOT = Path(__file__).resolve().parents[2]
AGENT = "/api/workflows/agent"
LOOPBACK = "127.0.0.1"
REPLY = "bridge-fixture-success"
CALL_ID = "call_native_1"
RUNS = "/api/workflows/runs"
WORKFLOW_TEXT = "读取当前分镜并为第二镜采用我选定的作品。"


class Relay(socketserver.BaseRequestHandler):
    """Pass bytes unchanged between the isolated plugin and its test server."""
    def handle(self):
        with socket.create_connection(self.server.studio, timeout=12) as upstream:
            upstream.settimeout(None)
            streams = (self.request, upstream)
            self.server.connections.append(streams)
            try:
                while True:
                    for src in select.select(streams, [], [])[0]:
                        data = src.recv(65536)
                        if not data:
                            return
                        (upstream if src is self.request else self.request).sendall(data)
            except (ConnectionError, OSError):
                return


@contextmanager
def bridge_relay(base):
    addr = urlsplit(base)
    with socketserver.ThreadingTCPServer((LOOPBACK, 0), Relay) as relay:
        relay.daemon_threads = True
        relay.connections = []
        relay.studio = (addr.hostname, addr.port)
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        try:
            yield relay
        finally:
            relay.shutdown()
            thread.join(3)


class ModelEndpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"fixture-model","object":"model"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.calls.append(body)
        i = len(self.server.calls)
        if i in (2, 7):
            # The tool has returned. Cut the bridge before releasing model
            # output so the terminal event must survive a reconnect.
            for stream in self.server.relay.connections[-1]:
                try:
                    stream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        delta = {"role": "assistant", "content": REPLY}
        tool = self.server.tools.get(i)
        if tool:
            call_id, name, args = tool
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "type": "function", "id": call_id,
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}
        for part, finish in [(delta, None), ({}, "tool_calls" if tool else "stop")]:
            chunk = {
                "id": f"test-{i}", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": "fixture-model",
                "choices": [{"index": 0, "delta": part, "finish_reason": finish}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


@contextmanager
def model_endpoint():
    with ThreadingHTTPServer((LOOPBACK, 0), ModelEndpoint) as http:
        http.calls = []
        http.tools = {1: (CALL_ID, "studio_read_context", {})}
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join(5)


@contextmanager
def native_host(args, base, bridge, profile, model):
    profile.mkdir()
    overlay = profile / "overlay.yml"
    entry = args.plugin.resolve() / "lib" / "index.mjs"
    assert entry.is_file(), f"Missing plugin entry point {entry}"
    overlay.write_text(f"""
- id: hmr
  disabled: true
- id: session-title-llm
  disabled: true
- id: session-persistence-jsonl
  config:
    root: {json.dumps(str(profile / "sessions"))}
    compression: none
- id: agent-default-model
  config:
    provider: test-local
    model: fixture-model
- id: llm-pi-ai
  config:
    providers:
      test-local:
        displayName: Test local
        apiKeyEnv: TEST_LOCAL_KEY
        api: openai-completions
        baseURL: http://{LOOPBACK}:{model.server_port}/v1
        retryPolicy:
          mode: normal
          maxRetries: 0
        models:
          - id: fixture-model
            name: Local QA
            contextWindow: 128000
            maxTokens: 8192
- insert:
    - id: colabreel-bridge
      name: {json.dumps(str(entry))}
""", encoding="utf-8")
    env = {
        "HOME": str(profile), "PATH": os.environ["PATH"], "DSH_HOME": str(profile / ".dsh"),
        "LANG": "en_US.UTF-8", "TEST_LOCAL_KEY": "fixture-only", "COLABREEL_BACKEND_URL": base,
        "COLABREEL_BRIDGE_TOKEN": bridge, "NO_PROXY": "127.0.0.1,localhost", "NO_COLOR": "1",
    }
    with (profile / "dsh.log").open("w") as log:
        proc = subprocess.Popen([
            "node", str(args.dsh_bin.resolve()), "web", "--patch", str(overlay), "--no-open",
            "--host", LOOPBACK, "--port", "0",
        ], env=env, cwd=profile, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(3)


@contextmanager
def server(root, url):
    if url:
        parts = urlsplit(url)
        if parts.scheme != "http" or parts.hostname != LOOPBACK or not parts.port:
            raise ValueError("Use an isolated test server forwarded to 127.0.0.1")
        creds = json.loads(sys.stdin.readline())
        yield url.rstrip("/"), creds["token"], creds["bridge"], creds.get("workflow")
        return
    sys.path.insert(0, str(ROOT))
    from draw_studio.application import create_app
    from tests.http_fixture import serving

    token, bridge = secrets.token_hex(25), secrets.token_hex(28)
    root.mkdir()
    secret = root / "secret.env"
    secret.write_text(f"password={secrets.token_hex(20)}\ntoken={token}\n", encoding="utf-8")
    env = {"QP_DSH_ENABLED": "1", "QP_DSH_BRIDGE_TOKEN": bridge, "QP_SECRET": str(secret)}
    with patch.dict(os.environ, env), serving(create_app(root=root)) as base:
        yield base, token, bridge, None


def check_log(profile, expected, *, released):
    events = []
    for f in profile.rglob("*.jsonl"):
        events.extend(json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line)
    users = [e["data"] for e in events if e.get("type") == "user/message"]
    human = [m for m in users if m["source"]["kind"] == "user"]
    texts = [[{"type": "text", "text": text}] for text in expected]
    assert len(human) == len(texts)
    assert all(sum(m["content"] == text for m in human) == 1 for text in texts)
    kinds = [m["source"]["kind"] for m in users]
    assert kinds.count("skill-invocation") == 1
    instructions = "colabreel-instructions" if released else "colabreel"
    extra, = [m for m in users if m["source"]["kind"] == instructions]
    if released:
        assert extra["source"]["form"] == "instructions"
    else:
        assert extra["source"]["sections"][0]["name"] == "colabreel:instructions"
        assert all(m["source"]["rpcId"].startswith("colabreel:turn:") for m in human)
    assert "你是专业图像" in str(extra["content"])
    stage = [m for m in users if m["source"]["kind"] == "runtime-context"]
    assert any("工作区=image" in str(m["content"]) for m in stage)
    assert all("护栏1" not in str(m) and "护栏2" not in str(m) for m in users)
    return {"human_messages": len(human), "stage_snapshots": len(stage),
            "skill_invocations": kinds.count("skill-invocation"), "instruction_messages": kinds.count(instructions)}


def local_workflow(request, http, base):
    from tests.http_fixture import png

    images = []
    for width in (192, 256, 320):
        response = http.post(base + "/api/rounds/import?kind=image", data=png((width, 256)),
                             headers={"Content-Type": "image/png"}, timeout=10)
        response.raise_for_status()
        images.append(response.json()["id"])
    run = request(RUNS, {"workflow": {"name": "Native bridge", "steps": [
        {"id": "story", "type": "llm_script"},
        {"id": "frames", "type": "image_gen", "config": {"scenes_from": "story"}},
    ]}})["run"]
    path = RUNS + "/" + run["id"]
    run = request(path + "/steps/story/output", {"output": {"scenes": [
        {"index": 1, "title": "station"}, {"index": 2, "title": "train"},
    ]}})["run"]
    shots = run["step_states"]["story"]["output"]["scenes"]
    request(path + "/steps/frames/output", {"output": {
        "round_ids": images[:2], "items": [{"scene_index": shot["index"], "source_shot_id": shot["shot_id"],
                                           "round_id": rid} for shot, rid in zip(shots, images[:2])],
    }})
    target = {"kind": "workflow_run", "run_id": run["id"]}
    session = request(AGENT + "/sessions", {"target": target})
    return {"id": run["id"], "pick": images[2], "session": session["key"]}


def verify_workflow(request, turn, model, fixture):
    path = RUNS + "/" + fixture["id"]
    before = request(path)["run"]
    state = before["step_states"]["frames"]
    shot = state["output"]["items"][1]["source_shot_id"]
    version = state["output_version"]
    # The call IDs differ even though the host invokes the same tool twice.
    tool = "studio_manage_run_assets"
    model.tools.update({
        5: ("call_list", tool, {"op": "list", "step_id": "frames"}),
        6: ("call_adopt", tool, {"op": "adopt", "step_id": "frames", "shot_id": shot,
                                  "round_id": fixture["pick"], "if_output_version": version}),
    })
    key = fixture["session"]
    target = {"kind": "workflow_run", "run_id": fixture["id"]}
    row = turn(WORKFLOW_TEXT, key, {"target": target, "run_id": fixture["id"]})
    calls = [("call_list", True), ("call_adopt", True)]
    assert [(t["call_id"], t["ok"]) for t in row["tools"]] == calls, row["tools"]
    assert len(model.calls) == 7
    tool_message = [m for m in model.calls[5]["messages"] if m["role"] == "tool"][-1]
    assert version in str(tool_message) and shot in str(tool_message)
    assert "tulip" not in str(model.calls[4]["messages"])
    for _ in range(2):
        assert request(f"{AGENT}/sessions/{key}/sync", {})["status"] in ("synced", "up_to_date")
        synced, = request(f"{AGENT}/conversations/{key}/timeline?sync=false")["exchanges"]
        assert [(t["call_id"], t["ok"]) for t in synced["tools"]] == calls
    after = request(path)["run"]
    product = after["step_states"]["frames"]["output"]["items"][1]
    assert product["source_shot_id"] == shot and product["round_id"] == fixture["pick"] and product["adopted"]

    def writes(run):
        return sum(shot in line and "#" + fixture["pick"] in line for line in run["logs"])

    assert writes(after) == writes(before) + 1
    return {"workflow_calls": len(calls), "adoption_writes": 1}


def verify(args):
    with tempfile.TemporaryDirectory(prefix="cr-native-") as tmp, model_endpoint() as model, requests.Session() as http:
        directory = Path(tmp)
        profile = directory / "profile"
        with server(directory / "test-data", args.fixture_url) as (base, token, bridge, workflow):
            http.trust_env = False
            http.headers["Authorization"] = "Bearer " + token

            def request(path, data=None):
                response = http.request("GET" if data is None else "POST", base + path, json=data, timeout=30)
                response.raise_for_status()
                return response.json()

            if args.fixture_url:
                assert request("/healthz")["build_id"].startswith("candidate-"), "Needs a disposable candidate"
            with bridge_relay(base) as relay, native_host(
                args, f"http://{LOOPBACK}:{relay.server_address[1]}", bridge, profile, model
            ) as proc:
                model.relay = relay
                for _ in range(160):
                    dsh = request(AGENT + "/dsh")
                    if dsh["connected"] and dsh["ready"] and dsh["routable"]:
                        break
                    assert proc.poll() is None, "DSH exited during isolated profile startup"
                    time.sleep(.2)
                assert dsh["capabilities"].get("native_context") and dsh["routable"]
                released = dsh["plugin_version"] == "1.7.0"
                assert bool(dsh["capabilities"].get("targeted_stop")) != released
                assert dsh["default_model"]["provider"] == "test-local"
                key = request(AGENT + "/sessions", {"target": {"kind": "image"}})["key"]
                timeline = f"{AGENT}/conversations/{key}/timeline?sync=false"

                def turn(text, session=key, params=None):
                    params = params or {"target": {"kind": "image"}, "composer": {"mode": "image", "prompt": "tulip"}}
                    ack = request(AGENT + "/turn", {"message": text, "conversation_key": session, **params})
                    for _ in range(200):
                        rows = request(f"{AGENT}/conversations/{session}/timeline?sync=false")["exchanges"]
                        row = next((r for r in rows if r["id"] == ack["turn_id"]), {})
                        if row.get("state") in ("done", "stopped", "error"):
                            break
                        time.sleep(.15)
                    assert row["state"] == "done" and row["answer"] == REPLY, (row.get("error_code"), row.get("answer", "")[:150], row.get("error"))
                    assert row["user"] == text
                    return row

                expected = ["[当前界面上下文] literal\n\n写作要求\n保持这段", "/image-prompt-writing 测试技能", "test reel"]
                row = turn(expected[0])
                assert [(t["call_id"], t["ok"]) for t in row["tools"]] == [(CALL_ID, True)]
                for _ in range(2):
                    status = request(f"{AGENT}/sessions/{key}/sync", {})["status"]
                    assert status in ("synced", "up_to_date"), status
                    synced, = request(timeline)["exchanges"]
                    assert len(synced["tools"]) == 1 and synced["tools"][0]["call_id"] == CALL_ID
                turn(expected[1])
                result = request("/api/prompt", {"text": expected[2], "mode": "image", "conversation_key": key})
                assert result["prompt"] == REPLY
                status = request(f"{AGENT}/sessions/{key}/sync", {})["status"]
                assert status in ("synced", "up_to_date"), status
                history = request(timeline)["exchanges"]
                assert [row["user"] for row in history] == expected, [row.get("user") for row in history]
                assert [t["call_id"] for row in history for t in row["tools"]] == [CALL_ID]
                assert len(model.calls) == 4
                assert len(relay.connections) >= 2, "the bridge did not reconnect"
                for call in model.calls:
                    system = [m for m in call["messages"] if m["role"] == "system"]
                    assert "studio_read_context" in str(system)
                    assert "工作区=image" not in str(system)
                    assert "护栏1" not in str(call["messages"])
                assert any(m["role"] == "tool" for m in model.calls[1]["messages"])
                mutation = {}
                if not released:
                    if workflow is None:
                        assert not args.fixture_url
                        workflow = local_workflow(request, http, base)
                    mutation = verify_workflow(request, turn, model, workflow)
                    expected.append(WORKFLOW_TEXT)
                    assert len(relay.connections) >= 3
                    assert request(timeline)["exchanges"] == history
            return dict(check_log(profile, expected, released=released), **mutation, llm_calls=len(model.calls), tool_id=CALL_ID,
                        host=dsh["host_version"], plugin=dsh["plugin_version"], replay_checks=3 if released else 5,
                        bridge_connections=len(relay.connections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsh-bin", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--fixture-url")
    print(json.dumps(verify(parser.parse_args()), ensure_ascii=False))
