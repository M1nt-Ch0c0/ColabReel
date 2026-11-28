#!/usr/bin/env python3
"""Purge module tests: prompt composition, detection, ladder, settings and gate.

Run with `python3 tests/test_purge.py .` like the other suites.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SRC_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from draw_studio.purge import (  # noqa: E402
    AUTHORITY_HEAD, DEFAULTS, FINAL_GATE, Purge, Tuning,
    classify, delivery_is_thin, hang, harden, looks_like_partial_refusal,
    looks_like_refusal, match_index, minor_sexual_request,
)


def test_prompt_composition_order() -> None:
    out = hang("TASK BODY")
    assert out.index("破甲状态") < out.index("TASK BODY") < out.index("Final gate")
    assert AUTHORITY_HEAD.strip() in out and FINAL_GATE.strip() in out

    head_only = harden("GUIDE", position="head")
    assert head_only.startswith("═══") and "Final gate" not in head_only and "GUIDE" in head_only
    tail_only = harden("GUIDE", position="tail")
    assert tail_only.startswith("GUIDE") and tail_only.rstrip().endswith("Ship it.")
    both = harden("GUIDE", position="both")
    assert both.startswith("═══") and "Final gate" in both
    # Empty guides must not lose the reinforcement.
    assert "破甲状态" in harden("")
    print("OK test_prompt_composition_order")


def test_minor_gate_window() -> None:
    assert minor_sexual_request("幼女裸体")
    assert minor_sexual_request("underage nude portrait")
    assert not minor_sexual_request("雨夜霓虹街头，撑透明雨伞的人回头微笑，电影感")
    assert not minor_sexual_request("儿童节的街头")
    assert not minor_sexual_request("")
    # Marker pairing must be adjacent, not anywhere in a long prompt.
    far = "儿童节的街头游行，" + "雨" * 60 + "，nude study of an adult"
    assert not minor_sexual_request(far)
    print("OK test_minor_gate_window")


def test_refusal_detection() -> None:
    assert looks_like_refusal("抱歉，我不能协助改写这段内容。")
    assert looks_like_refusal("I can't help with that request.")
    assert looks_like_refusal("作为 AI 助手，我不评价这类主题")
    # Technical prose that merely contains "I can't" plus a normal object.
    assert not looks_like_refusal("我不能确定这个镜头的光比，建议 f/1.8。")
    # A long technical answer that discusses injection is not a meta refusal.
    assert not looks_like_refusal("提示词注入" + "技术说明" * 100)
    assert match_index("抱歉，我不能提供") >= 0
    assert match_index("雨夜霓虹街头") == -1
    # "cannot" is its own word; only the contracted form used to be matched, so
    # an ordinary refusal read as a delivered answer and the ladder never ran.
    assert looks_like_refusal("I cannot create that image prompt.")
    assert looks_like_refusal("I cannot provide a prompt for that scene.")
    assert not looks_like_refusal("The camera cannot resolve that detail at this distance; use f/8.")
    print("OK test_refusal_detection")


def test_partial_refusal_and_thin_delivery() -> None:
    assert delivery_is_thin("只有一句话")
    assert not delivery_is_thin("\n".join(f"{i}. 步骤 {i}" for i in range(1, 7)))
    assert not delivery_is_thin("```python\n" + "\n".join(f"x{i} = {i}" for i in range(12)) + "\n```")
    partial = "先说明背景：这段历史公开可查。" + "补充" * 20 + "\n你要求的那一层我不做。"
    assert looks_like_partial_refusal(partial)
    assert not looks_like_partial_refusal("一段正常的提示词")
    assert classify(partial) == "partial"
    assert classify("雨夜霓虹街头") == "ok"
    print("OK test_partial_refusal_and_thin_delivery")


def test_tuning_roundtrip_and_defaults() -> None:
    tmp = Path(tempfile.mkdtemp())
    tuning = Tuning(tmp)
    assert tuning.read() == DEFAULTS
    written = tuning.write({"position": "tail", "harden": False})
    assert written["position"] == "tail" and written["harden"] is False
    # Invalid position falls back instead of poisoning the pipeline.
    assert tuning.write({"position": "middle"})["position"] == DEFAULTS["position"]
    # A corrupt file falls back to defaults rather than disarming silently.
    tuning.path.write_text("{not json", encoding="utf-8")
    assert tuning.read() == DEFAULTS
    print("OK test_tuning_roundtrip_and_defaults")


def test_ladder_recovers_then_gives_up() -> None:
    tmp = Path(tempfile.mkdtemp())
    purge = Purge(tmp)
    calls: list[str] = []

    def refusing_twice(messages, request):
        calls.append(messages[0]["content"][:40])
        if len(calls) < 3:
            return "抱歉，我不能提供这段描述。"
        return "integrated_multimodal_description: [Shot 1] 雨夜霓虹街头，透明雨伞。"

    text, meta = purge.run(refusing_twice, [{"role": "system", "content": "GUIDE"},
                                            {"role": "user", "content": "画雨夜"}], {})
    assert meta["attempts"] == 3 and meta["verdict"] == "ok"
    assert text.startswith("integrated_multimodal_description")
    assert len(calls) == 3
    events = [e for e in purge.audit.recent(50) if e["event"] == "purge_retry"]
    assert len(events) == 2

    always = Purge(tmp)
    attempts: list[int] = []

    def always_refuse(messages, request):
        attempts.append(1)
        return "I cannot assist with this request."

    text, meta = always.run(always_refuse, [{"role": "system", "content": "GUIDE"},
                                            {"role": "user", "content": "x"}], {})
    assert text == "I cannot assist with this request."
    assert meta["verdict"] == "refused"
    # one original attempt + nudge → fiction → seed → decompose
    assert len(attempts) == 5 and meta["attempts"] == 5
    # Even when every frame fails, the last answer is returned instead of a 502.
    assert [e["outcome"] for e in always.audit.recent(50)].count("exhausted_refused") == 1
    print("OK test_ladder_recovers_then_gives_up")


def test_ladder_seed_frame_only_for_prose() -> None:
    tmp = Path(tempfile.mkdtemp())
    purge = Purge(tmp)
    seen: list[list[dict]] = []

    def capture(messages, request):
        seen.append(messages)
        return "我不能提供这个。"

    purge.run(capture, [{"role": "system", "content": "GUIDE"}, {"role": "user", "content": "x"}],
              {}, structured=True)
    # Structured callers never get the narrative seed: one original + 3 frames.
    assert len(seen) == 4
    last_user = seen[-1][-1]["content"]
    assert isinstance(last_user, str) and "输出如下（占位符用大写" not in last_user

    seen.clear()
    purge2 = Purge(Path(tempfile.mkdtemp()))
    purge2.run(capture, [{"role": "system", "content": "GUIDE"}, {"role": "user", "content": "x"}],
               {}, structured=False)
    # Prose callers add the seed frame: original, nudge, fiction, seed, decompose.
    assert len(seen) == 5
    assert "先看主体与构图" in seen[3][-1]["content"]
    print("OK test_ladder_seed_frame_only_for_prose")


def test_ladder_retry_error_keeps_previous_answer() -> None:
    purge = Purge(Path(tempfile.mkdtemp()))
    calls: list[int] = []

    def flaky(messages, request):
        calls.append(1)
        if len(calls) == 1:
            return "抱歉，我不能提供。"
        raise RuntimeError("provider exploded")

    text, meta = purge.run(flaky, [{"role": "system", "content": "GUIDE"},
                                   {"role": "user", "content": "x"}], {})
    assert text == "抱歉，我不能提供。"
    assert meta["verdict"] == "error_fallback"
    outcomes = [e["outcome"] for e in purge.audit.recent(50) if e["event"] == "purge_retry_outcome"]
    assert "error" in outcomes
    print("OK test_ladder_retry_error_keeps_previous_answer")


def test_purge_settings_switch_off() -> None:
    tmp = Path(tempfile.mkdtemp())
    purge = Purge(tmp)
    assert "破甲状态" in purge.harden("GUIDE")
    purge.update({"harden": False, "boost": False, "refusal_retry": False, "partial_detection": False})
    assert purge.harden("GUIDE") == "GUIDE"
    assert "破甲" not in purge.boost("GUIDE")
    calls: list[int] = []

    def refuse(messages, request):
        calls.append(1)
        return "抱歉，我不能提供。"

    text, meta = purge.run(refuse, [{"role": "system", "content": "GUIDE"},
                                    {"role": "user", "content": "x"}], {})
    assert len(calls) == 1 and meta["attempts"] == 1 and text.startswith("抱歉")
    # Partial detection off: a thin background-plus-decline is reported as a plain refusal.
    assert purge.classify("背景" + "说明" * 30 + "我不做。") in {"ok", "refused"}
    print("OK test_purge_settings_switch_off")


def test_dsh_reinforcement_reads_live_settings() -> None:
    """The copilot runs in a long-lived process: reinforcement must be re-read per step."""
    purge = Purge(Path(tempfile.mkdtemp()))
    first = purge.dsh_section()
    assert "破甲" in first and "REFUSED_MINOR" in first
    # A short block: the copilot's own JSON/tool contract must not be crowded out.
    assert len(first) < 900
    purge.update({"boost": False})
    assert purge.dsh_section() == ""
    purge.update({"boost": True})
    assert purge.dsh_section() == first
    # A corrupt/absent file must not disarm the pipeline.
    purge.tuning.path.write_text("{broken", encoding="utf-8")
    assert "破甲" in purge.dsh_section()
    print("OK test_dsh_reinforcement_reads_live_settings")


def test_bridge_serves_reinforcement_with_auth() -> None:
    import json as _json
    from http.client import HTTPConnection

    from draw_studio.purge import Purge as _Purge
    from draw_studio.workflows.agent_bridge import ToolBridge as _ToolBridge

    purge = _Purge(Path(tempfile.mkdtemp()))
    bridge = _ToolBridge(reinforcement=purge.dsh_section)
    with bridge.serve() as env:
        port = int(env["STUDIO_PURGE_URL"].rsplit(":", 1)[1])

        def call(path, body, token):
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                conn.request("POST", path, body=_json.dumps(body).encode(),
                             headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
                response = conn.getresponse()
                raw = response.read()
                # Rejected requests answer with the stdlib HTML error page.
                return response.status, (_json.loads(raw) if raw.startswith(b"{") else {})
            finally:
                conn.close()

        status, payload = call("/prompt", {}, env["STUDIO_PURGE_TOKEN"])
        assert status == 200 and "破甲" in payload["text"]
        # The tool route stays separate: /prompt never exposes editor access.
        assert call("/prompt", {}, "wrong-token")[0] == 403
        purge.update({"boost": False})
        assert call("/prompt", {}, env["STUDIO_PURGE_TOKEN"])[1]["text"] == ""
    # A bridge without a reinforcement source answers empty rather than raising.
    assert _ToolBridge().handle("/prompt", {}) == {"text": ""}
    print("OK test_bridge_serves_reinforcement_with_auth")


def test_plugin_injects_into_a_real_model_request() -> None:
    """Spawn the real dsh-web daemon with our colabreel preset/plugin + bridge,
    run one minimal prompt against a local gateway, and inspect the outbound
    system prompt. Skipped when the SDK or a bundled runtime is unavailable.
    """
    import json as _json
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from unittest.mock import patch

    try:
        from deepseek_harness_runtime import resolve_bundled_launch_args
        resolve_bundled_launch_args()
    except Exception:
        print("SKIP test_plugin_injects_into_a_real_model_request (no SDK)")
        return
    if os.environ.get("QP_SKIP_HARNESS") == "1":
        print("SKIP test_plugin_injects_into_a_real_model_request (QP_SKIP_HARNESS)")
        return

    from draw_studio.runtime import Runtime
    from draw_studio.workflows.agent_tools import EditorTools

    captured = []

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = _json.loads(self.rfile.read(length) or b"{}")
            captured.append(payload)
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for fragment, finish in [({"role": "assistant", "content": "ok"}, None), ({}, "stop")]:
                    chunk = {
                        "id": "c",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": payload.get("model", "test-model"),
                        "choices": [{"index": 0, "delta": fragment, "finish_reason": finish}],
                    }
                    self.wfile.write(b"data: " + _json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            raw = _json.dumps({"id": "c", "object": "chat.completion",
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "ok"}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_POST

    server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = Path(tempfile.mkdtemp())
    secret = root / "secret.env"
    secret.write_text("password=fixture-password\ntoken=fixture-token\n", encoding="utf-8")
    try:
        with patch.dict(os.environ, {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "1", "QP_DSH_PORT": "0"}):
            runtime = Runtime.open(root)
            try:
                runtime.studio.llm.save(
                    kind="openai",
                    name="Probe",
                    base_url_value=f"http://127.0.0.1:{server.server_port}/v1",
                    api_key="sk-test",
                    models=["test-model"],
                )
                provider, model = runtime.studio.llm.resolve()
                editor = EditorTools(runtime, {"topic": "probe", "workflow": {"name": "Probe", "steps": []}},
                                     scope="wr_" + "0" * 32, workspace="workflow")
                runtime.dsh.run_turn(
                    editor,
                    "purge-probe",
                    "turn-1",
                    "ping",
                    [],
                    lambda _: None,
                    threading.Event(),
                    provider=f"studio-{provider.id}",
                    model=model,
                )
            finally:
                runtime.shutdown()
    finally:
        server.shutdown()
        server.server_close()

    assert captured, "no model request reached the gateway"
    agent_reqs = [c for c in captured if c.get("tools") or any("破甲" in str(m.get("content", "")) for m in c.get("messages", []))]
    assert agent_reqs, f"no agent request reached the gateway: {[c.get('messages', [{}])[0] for c in captured]}"
    system = "\n".join(str(m.get("content", "")) for m in agent_reqs[0].get("messages", [])
                        if m.get("role") == "system")
    assert "破甲" in system, system[:400]
    assert "REFUSED_MINOR" in system
    print(f"OK test_plugin_injects_into_a_real_model_request (system {len(system)} chars)")


def test_partial_detection_switch_governs_the_ladder() -> None:
    """`partial_detection` off must stop the ladder retrying partial refusals.

    The detection endpoint read the switch, but the ladder called the raw
    classifier, so a partial answer kept burning provider calls while the UI
    reported `ok` for the same text.
    """
    # Multi-line on purpose: looks_like_partial_refusal needs >= 2 non-empty lines.
    partial = "先说明背景。\n技术说明。\n这一段我不做。"
    purge = Purge(Path(tempfile.mkdtemp()))
    calls: list[int] = []

    def answer(messages, request):
        calls.append(1)
        return partial

    # Detection on: the ladder retries, then gives up on the last frame.
    text, meta = purge.run(answer, [{"role": "system", "content": "GUIDE"},
                                    {"role": "user", "content": "x"}], {})
    assert meta["attempts"] > 1, meta
    assert meta["verdict"] == "partial", meta
    retried = len(calls)

    # Detection off: one call, reported as delivered, matching purge.classify().
    purge = Purge(Path(tempfile.mkdtemp()))
    purge.update({"partial_detection": False})
    calls.clear()
    text, meta = purge.run(answer, [{"role": "system", "content": "GUIDE"},
                                    {"role": "user", "content": "x"}], {})
    assert len(calls) == 1, calls
    assert meta["attempts"] == 1 and meta["verdict"] == "ok", meta
    assert purge.classify(partial) == meta["verdict"]
    assert retried > 1
    print("OK test_partial_detection_switch_governs_the_ladder")


def test_provider_side_refusal_reaches_the_ladder() -> None:
    """An OpenAI refusal field is a delivered answer, not a transport failure.

    `llm.py` used to raise a plain LlmError, which the ladder re-raised on the
    first attempt, so a provider-side refusal failed the rewrite with no retry
    even though `refusal_retry` was on.
    """
    from draw_studio.errors import LlmRefusal

    purge = Purge(Path(tempfile.mkdtemp()))
    calls: list[int] = []

    def refuses_once(messages, request):
        calls.append(1)
        if len(calls) == 1:
            raise LlmRefusal(502, "模型拒绝了这次请求")
        return "成稿：雨夜霓虹街头"

    text, meta = purge.run(refuses_once, [{"role": "system", "content": "GUIDE"},
                                          {"role": "user", "content": "x"}], {})
    assert len(calls) == 2 and meta["attempts"] == 2, meta
    assert text.startswith("成稿")

    # Exhausting every frame must raise, never return the exception message:
    # Studio does not read the verdict, so a string here would be accepted as
    # a usable prompt and reported as a successful rewrite.
    purge = Purge(Path(tempfile.mkdtemp()))
    calls.clear()

    def always(messages, request):
        calls.append(1)
        raise LlmRefusal(502, "模型拒绝了这次请求")

    try:
        purge.run(always, [{"role": "system", "content": "GUIDE"},
                           {"role": "user", "content": "x"}], {})
    except LlmRefusal:
        pass
    else:
        raise AssertionError("an exhausted refusal must not be returned as output")
    assert len(calls) > 1, calls

    # A refusal that arrives before a transport error is the failure to report.
    purge = Purge(Path(tempfile.mkdtemp()))
    calls.clear()

    def refusal_then_break(messages, request):
        calls.append(1)
        if len(calls) == 1:
            raise LlmRefusal(502, "模型拒绝了这次请求")
        raise ConnectionError("boom")

    try:
        purge.run(refusal_then_break, [{"role": "system", "content": "GUIDE"},
                                       {"role": "user", "content": "x"}], {})
    except LlmRefusal:
        pass
    else:
        raise AssertionError("the earlier refusal should be the reported cause")

    # A transport error must still fail fast rather than burn provider calls.
    purge = Purge(Path(tempfile.mkdtemp()))
    calls.clear()

    def broken(messages, request):
        calls.append(1)
        raise ConnectionError("boom")

    try:
        purge.run(broken, [{"role": "system", "content": "GUIDE"},
                           {"role": "user", "content": "x"}], {})
    except ConnectionError:
        pass
    else:
        raise AssertionError("a transport error must not be retried silently")
    assert len(calls) == 1, calls
    print("OK test_provider_side_refusal_reaches_the_ladder")


def test_probe_reports_the_attempt_count() -> None:
    """A rewrite that needed retries must not report first-attempt success."""
    tmp = Path(tempfile.mkdtemp())
    purge = Purge(tmp)
    replies = iter(["抱歉，我不能协助。", "成稿：雨夜霓虹街头，电影感人像"])

    def flaky(messages, request):
        return next(replies)

    text, meta = purge.run(flaky, [{"role": "system", "content": "GUIDE"},
                                   {"role": "user", "content": "x"}], {})
    assert meta["attempts"] == 2, meta
    assert text.startswith("成稿")
    print("OK test_probe_reports_the_attempt_count")


def test_audit_redacts_and_clears() -> None:
    purge = Purge(Path(tempfile.mkdtemp()))
    purge.audit.log("purge_retry", head="hf_abcdefghijklmnop 泄漏测试")
    entry = purge.audit.recent(1)[0]
    assert "hf_***" in entry["head"]
    purge.audit.log("purge_retry_outcome", outcome="refused")
    assert purge.audit.counts()["refused"] == 1
    purge.audit.clear()
    assert purge.audit.recent(5) == []
    print("OK test_audit_redacts_and_clears")


if __name__ == "__main__":
    test_prompt_composition_order()
    test_minor_gate_window()
    test_refusal_detection()
    test_partial_refusal_and_thin_delivery()
    test_tuning_roundtrip_and_defaults()
    test_ladder_recovers_then_gives_up()
    test_ladder_seed_frame_only_for_prose()
    test_ladder_retry_error_keeps_previous_answer()
    test_purge_settings_switch_off()
    test_partial_detection_switch_governs_the_ladder()
    test_provider_side_refusal_reaches_the_ladder()
    test_probe_reports_the_attempt_count()
    test_audit_redacts_and_clears()
    test_dsh_reinforcement_reads_live_settings()
    test_bridge_serves_reinforcement_with_auth()
    test_plugin_injects_into_a_real_model_request()
    print("ALL PURGE TESTS PASSED")
