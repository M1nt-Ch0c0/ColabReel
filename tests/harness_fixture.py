"""Deterministic streaming model and real dsh-web plugin harness for integration tests."""
import json
import os
import threading
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from draw_studio.runtime import Runtime
from draw_studio.workflows.dsh_daemon import DshWebDaemon


@contextmanager
def local_runtime(directory):
    secret = directory / "secret.env"
    secret.write_text("password=fixture-password\ntoken=fixture-token\n", encoding="utf-8")
    with patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        runtime = Runtime.open(directory)
    try:
        yield runtime
    finally:
        runtime.shutdown()


@contextmanager
def stateful_model(directory, *, runtime=None):
    plugin = Path(directory) / "session-counter.mjs"
    plugin.write_text("""
export const name = 'session-counter'
export const inject = ['tools']
export function apply(ctx) {
  let count = 0
  ctx.tools.register({
    name: 'test_counter', description: 'Inspect this plugin instance and the current editor',
    parameters: {type:'object',properties:{op:{type:'string'}},additionalProperties:false},
    output: {schema:{type:'string'},render:(_,value)=>[{type:'text',text:value}]},
    async execute(_args, exec) {
      const sessionId = exec?.agent?.id ?? exec?.agent?.session?.id ?? ''
      const response = await fetch(new URL('/context', process.env.STUDIO_TOOL_URL), {method:'POST',signal:exec.signal,
        headers:{Authorization:'Bearer '+process.env.STUDIO_TOOL_TOKEN,'Content-Type':'application/json'},
        body:JSON.stringify({session_id:sessionId})})
      const editor = await response.json()
      return JSON.stringify({count:++count,pid:process.pid,selected:editor.selected_step,topic:editor.topic})
    },
  })
}
""", encoding="utf-8")
    state = SimpleNamespace(held=threading.Event(), release=threading.Event(), requests=[], tools=[], models=[])
    original_write_patch = DshWebDaemon._write_patch

    def with_plugin(self):
        work_dir, env_keys, (patch_path, sig) = original_write_patch(self)
        patch_data = json.loads(patch_path.read_text(encoding="utf-8"))
        patch_data.append({"insert": [{"id": "session-counter", "name": str(plugin.resolve())}]})
        patch_path.write_text(json.dumps(patch_data, ensure_ascii=False), encoding="utf-8")
        patch_path.chmod(0o600)
        return work_dir, env_keys, (patch_path, sig)

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rows = payload["messages"]
            state.requests.append(rows)
            state.models.append(payload.get("model"))
            state.tools.append([tool["function"]["name"] for tool in payload.get("tools", [])])
            if not payload.get("stream"):
                raw = json.dumps({"choices": [{"message": {"content": "The camera tracks low through warm evening light."}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            def text_of(message):
                text = message.get("content") or ""
                return "".join(part.get("text", "") for part in text) if isinstance(text, list) else text

            last = next(row for row in reversed(rows) if not text_of(row).startswith("<system-reminder>"))
            content = text_of(last)
            if "MODEL_FAIL" in content:
                self.send_response(400)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if last["role"] == "tool":
                delta, reason = {"role": "assistant", "content": content}, "stop"
            elif "HOLD_ACTIVE_TURN" in content:
                state.held.set()
                state.release.wait(12)
                delta, reason = {"role": "assistant", "content": "late"}, "stop"
            elif not payload.get("tools"):
                delta, reason = {"role": "assistant", "content": "The camera tracks low through warm evening light."}, "stop"
            else:
                if "USE_CREATIVE_TOOL " in content:
                    encoded = content.split("USE_CREATIVE_TOOL ", 1)[1]
                    (tool, arguments), _ = json.JSONDecoder().raw_decode(encoded)
                    args = json.dumps(arguments)
                elif "USE_TIMING" in content:
                    tool, args = "studio_shot_timing", "{}"
                else:
                    tool, args = "test_counter", '{"op":"inspect"}'
                delta = {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_" + uuid.uuid4().hex,
                        "type": "function",
                        "function": {"name": tool, "arguments": args},
                    }],
                }
                reason = "tool_calls"
            try:
                for fragment, finish in [(delta, None), ({}, reason)]:
                    chunk = {
                        "id": "chat-test",
                        "model": payload["model"],
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "choices": [{"index": 0, "delta": fragment, "finish_reason": finish}],
                    }
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                usage_chunk = {
                    **chunk,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 14,
                        "completion_tokens": 3,
                        "total_tokens": 17,
                        "prompt_cache_hit_tokens": 8,
                        "prompt_cache_miss_tokens": 6,
                        "prompt_tokens_details": {"cached_tokens": 8},
                    },
                }
                self.wfile.write(b"data: " + json.dumps(usage_chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    if runtime is not None:
        runtime.dsh._closing = False
        runtime.dsh.enabled = True
        runtime.dsh.requested_port = 0
        runtime.dsh._stop_proc()
    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server, patch.object(DshWebDaemon, "_write_patch", with_plugin):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", state
        finally:
            state.release.set()
            if runtime is not None:
                runtime.dsh._stop_proc()
            server.shutdown()
            thread.join()
