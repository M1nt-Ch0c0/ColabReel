"""Deterministic reverse WebSocket host bridge simulator for integration tests."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, contextmanager
import json
import os
import threading
import time
import uuid
from types import SimpleNamespace

from fastapi import FastAPI, WebSocket
import websockets

from draw_studio.runtime import Runtime
from tests.http_fixture import serving


@contextmanager
def local_runtime(directory):
    secret = directory / "secret.env"
    secret.write_text("password=fixture-password\ntoken=fixture-token\n", encoding="utf-8")
    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        runtime = Runtime.open(directory)
    try:
        yield runtime
    finally:
        runtime.shutdown()


@contextmanager
def patch_env(values: dict[str, str]):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _ws_bridge_url(http_url: str) -> str:
    clean = http_url.rstrip("/")
    if clean.startswith("https://"):
        return "wss://" + clean[len("https://"):] + "/api/workflows/agent/dsh/bridge"
    return "ws://" + clean[len("http://"):] + "/api/workflows/agent/dsh/bridge"


@contextmanager
def stateful_model(
    directory,
    *,
    runtime=None,
    url: str | None = None,
    turn_reply=None,
    plugin_version: str = "1.7.0",
    capabilities: dict[str, bool] | None = None,
):
    """Connect a stateful simulated host DSH plugin over real WebSocket to `runtime.dsh`."""
    del directory
    eff_capabilities = (
        {
            "dynamic_system_prompt": True,
            "native_context": True,
            "thinking_stream": True,
            "assistant_segments": True,
            "plan_events": True,
            "host_approval": True,
            "host_turn_stream": True,
            "session_sync": True,
        }
        if capabilities is None
        else dict(capabilities)
    )
    state = SimpleNamespace(
        held=threading.Event(),
        release=threading.Event(),
        connected=threading.Event(),
        requests=[],
        turn_notes=[],
        turn_instructions=[],
        turn_payloads=[],
        hello_ack=None,
        registered_tools=[],
        tools=[],
        models=[],
        commands=[],
        sessions_seen=set(),
        session_history={},
        session_created_at={},
        session_turns={},
        session_seq={},
        sync_requests=[],
        forget_requests=[],
        sync_handler=None,
        fail_forget_once=False,
        counter=0,
        fork_counter=0,
        default_model={"provider": "openai", "model": "test"},
        active_cancels={},
        armed_goals=set(),
        paused_goals=[],
        question_requests=[],
        answers=[],
        pending_questions={},
        fail_answer_once=False,
        cancel_lock=threading.Lock(),
    )

    prev_enabled = runtime.dsh.enabled if runtime is not None else True
    if runtime is not None:
        runtime.dsh._closing = False
        runtime.dsh.enabled = True

    def build_status() -> dict:
        groups = [
            {
                "id": "openai",
                "name": "OpenAI (Fixture)",
                "models": [{"id": "test", "name": "test"}, {"id": "test-v2", "name": "test-v2"}],
            },
        ]
        routable_providers = [g["id"] for g in groups]
        dm = state.default_model
        routable = bool(
            dm
            and dm.get("provider") in routable_providers
            and any(m["id"] == dm.get("model") for g in groups if g["id"] == dm["provider"] for m in g["models"])
        )
        return {
            "connected": True,
            "ready": True,
            "pid": os.getpid(),
            "prompt_chat": True,
            "host_profile": "web",
            "host_version": "0.1.0-fixture",
            "plugin_version": plugin_version,
            "web_url": "http://127.0.0.1:3080/?token=fixture-dsh-token",
            "preset": "standard",
            "busy": False,
            "default_model": dm,
            "routable": routable,
            "groups": groups,
            "routable_providers": routable_providers,
            "presets": [{"id": "custom", "order": 20.1}, {"id": "standard", "order": 1}],
            "plugins": [
                {
                    "name": "colabreel-dsh-plugin",
                    "title": "ColabReel 助手插件",
                    "version": plugin_version,
                    "description": "ColabReel 工作台会话的创作工具与提示词技能",
                    "enabled": True,
                    "installed": True,
                    "official": False,
                    "removable": True,
                }
            ],
            "skills": [
                {"name": "h3-prompt-writing", "description": "MiniMax-H3 视频提示词写作技巧", "source": "colabreel"},
                {"name": "image-prompt-writing", "description": "图像生成提示词写作技巧", "source": "colabreel"},
            ],
            "commands": [
                {"name": "compact", "description": "压缩当前对话上下文", "args_hint": "", "source": "command"},
                {"name": "h3-prompt-writing", "description": "编写 MiniMax-H3 视频提示词", "args_hint": "<画面描述>", "source": "skill:colabreel"},
            ],
        }

    with ExitStack() as stack:
        target_url = url
        if target_url is None:
            if runtime is None:
                raise ValueError("stateful_model requires runtime when url is omitted")
            ws_app = FastAPI()

            @ws_app.websocket("/api/workflows/agent/dsh/bridge")
            async def _bridge_ws(websocket: WebSocket):
                await runtime.dsh.handle_websocket(websocket)

            target_url = stack.enter_context(serving(ws_app))

        ws_url = _ws_bridge_url(target_url)
        token = runtime.dsh.bridge_token if runtime is not None else "fixture-token"
        stop_flag = threading.Event()
        thread_error: list[BaseException] = []

        async def run_client() -> None:
            send_lock = asyncio.Lock()
            pending_studio: dict[str, asyncio.Future] = {}

            async def send_frame(sock, payload: dict) -> None:
                async with send_lock:
                    await sock.send(json.dumps(payload, ensure_ascii=False))

            async def rpc_to_studio(sock, path: str, body: dict) -> dict:
                req_id = uuid.uuid4().hex
                fut = asyncio.get_running_loop().create_future()
                pending_studio[req_id] = fut
                try:
                    await send_frame(sock, {"type": "rpc_to_studio", "req_id": req_id, "path": path, "body": body})
                    msg = await asyncio.wait_for(fut, timeout=15.0)
                    if not msg.get("ok"):
                        raise RuntimeError(json.dumps(msg.get("error") or {}, ensure_ascii=False))
                    return msg.get("result") or {}
                finally:
                    pending_studio.pop(req_id, None)

            async def handle_turn(sock, req_id: str, payload: dict) -> None:
                session_id = str(payload.get("session_id") or "")
                message = str(payload.get("message") or "")
                state.turn_notes.append(payload.get("context_note", ""))
                state.turn_instructions.append(payload.get("turn_instructions", ""))
                state.turn_payloads.append(dict(payload))
                model = str(payload.get("model") or (state.default_model or {}).get("model") or "test")
                command = payload.get("command")
                if command:
                    state.commands.append(command)
                state.models.append(model)
                is_reused = session_id in state.sessions_seen
                state.sessions_seen.add(session_id)

                hist = state.session_history.setdefault(session_id, [])
                full_msgs = [
                    *hist,
                    {"role": "user", "content": message},
                ]
                state.requests.append(full_msgs)
                studio_tool_names = [
                    str(tool["name"])
                    for tool in state.registered_tools
                    if isinstance(tool, dict) and isinstance(tool.get("name"), str)
                ]
                state.tools.append([*studio_tool_names, "skill", "working_directory", "test_counter"])

                cancel_ev = threading.Event()
                with state.cancel_lock:
                    state.active_cancels[session_id] = cancel_ev

                async def emit(ev: dict) -> None:
                    await send_frame(sock, {"type": "stream", "req_id": req_id, "event": ev})

                created_at = state.session_created_at.setdefault(session_id, int(time.time() * 1000))
                start_seq = state.session_seq.get(session_id, 0) + 1
                state.session_seq[session_id] = start_seq

                try:
                    await emit({
                        "type": "session",
                        "state": "reused" if is_reused else "new",
                        "process_id": os.getpid(),
                        "dsh_created_at": created_at,
                        "dsh_start_seq": start_seq,
                    })

                    if "SESSION_ARCHIVED" in message:
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False,
                                               "status": 409, "code": "session_archived"})
                        return

                    if "ASK_QUESTION" in message:
                        question_id = uuid.uuid4().hex
                        future = asyncio.get_running_loop().create_future()
                        state.pending_questions[question_id] = (payload, future)
                        event = {"type": "question", "request_id": question_id, "questions": [
                            {"id": "style", "question": "你希望画面采用哪种风格？", "options": [
                                {"label": "写实", "description": "自然光线与真实材质"},
                                {"label": "动画", "description": "鲜明色彩与夸张造型"}], "multi_select": False},
                            {"id": "elements", "question": "画面中需要哪些元素？", "options": [
                                {"label": "雨"}, {"label": "夜景"}], "multi_select": True},
                            {"id": "note", "question": "还有什么需要补充？", "options": [], "multi_select": False},
                        ]}
                        state.question_requests.append({**event, "session_id": session_id, "turn_id": payload.get("turn_id")})
                        await emit(event)
                        try:
                            while not future.done() and not cancel_ev.is_set() and not state.release.is_set():
                                await asyncio.sleep(0.01)
                            if cancel_ev.is_set():
                                await emit({"type": "error", "code": "turn_stopped", "message": "已停止"})
                                return
                            answers = future.result() if future.done() else None
                            await emit({"type": "question_resolved", "request_id": question_id,
                                        "outcome": "answered" if answers is not None else "cancelled",
                                        **({"answers": answers} if answers is not None else {})})
                            await emit({"type": "done", "message": "已收到回答，继续制作。" if answers is not None else "问题已结束。"})
                            await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200})
                            return
                        finally:
                            state.pending_questions.pop(question_id, None)

                    if "MODEL_FAIL" in message:
                        await emit({"type": "error", "code": "model_error", "message": "Model request failed"})
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"settled": True}})
                        return

                    if message == "HOST_BLOCKED_RPC":
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "code": "turn_blocked"})
                        return
                    if message in {"HOST_BLOCKED", "LEGACY_EMPTY_REPLY"}:
                        if message == "HOST_BLOCKED":
                            await emit({"type": "error", "code": "turn_blocked"})
                        else:
                            await emit({"type": "done", "message": ""})
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "data": {"settled": True}})
                        return

                    if "HOLD_ACTIVE_TURN" in message:
                        state.held.set()
                        deadline = time.monotonic() + float(payload.get("timeout_seconds") or 12.0)
                        while not cancel_ev.is_set() and not state.release.is_set() and time.monotonic() < deadline:
                            await asyncio.sleep(0.03)
                        if cancel_ev.is_set():
                            await emit({"type": "error", "code": "turn_stopped", "message": "已停止"})
                        elif time.monotonic() >= deadline and not state.release.is_set():
                            await emit({"type": "error", "code": "turn_timeout", "message": "本轮对话超时"})
                        else:
                            await emit({"type": "done", "message": "late"})
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"settled": True}})
                        return

                    await emit({"type": "usage", "hit": 8, "miss": 6})
                    if turn_reply is not None:
                        answer = await turn_reply(payload, emit)
                    elif message == "EMPTY_AFTER_REWRITE_MATERIALS":
                        await rpc_to_studio(sock, "/tool", {
                            "session_id": session_id, "name": "studio_rewrite_prompt", "args": {"instruction": "暖光"},
                        })
                        answer = ""
                    elif "USE_CREATIVE_TOOL " in message:
                        encoded = message.split("USE_CREATIVE_TOOL ", 1)[1]
                        (tool_name, arguments), _ = json.JSONDecoder().raw_decode(encoded)
                        rpc_res = await rpc_to_studio(sock, "/tool", {
                            "session_id": session_id,
                            "name": tool_name,
                            "args": arguments,
                        })
                        if tool_name == "studio_rewrite_prompt" and "plan_id" in rpc_res:
                            rpc_res = await rpc_to_studio(sock, "/tool", {
                                "session_id": session_id, "name": tool_name,
                                "args": {"plan_id": rpc_res["plan_id"],
                                         "texts": ["The camera tracks low through warm evening light." for task in rpc_res["tasks"]]},
                            })
                        answer = json.dumps(rpc_res, ensure_ascii=False)
                        await emit({"type": "usage", "hit": 8, "miss": 6})
                    elif "\n\n写作要求\n" in message or "\n\n写作要求\n" in str(payload.get("turn_instructions") or ""):
                        combined_prompt = f"{message}\n{payload.get('turn_instructions') or ''}"
                        answer = ('{"scenes":[{"keyframe_prompt":"空舞台的全景","audio_notes":"风声"}]}'
                                  if '"scenes"' in combined_prompt else "The camera tracks low through warm evening light.")
                    else:
                        ctx = await rpc_to_studio(sock, "/context", {"session_id": session_id})
                        call_id = "call_" + uuid.uuid4().hex
                        await emit({"type": "tool_call", "name": "test_counter", "call_id": call_id, "args": {"op": "inspect"}})
                        state.counter += 1
                        counter_val = {
                            "count": state.counter,
                            "pid": os.getpid(),
                            "selected": ctx.get("selected_step", ""),
                            "topic": ctx.get("topic", ""),
                        }
                        await emit({"type": "tool_result", "name": "test_counter", "call_id": call_id, "args": {"op": "inspect"}, "ok": True})
                        answer = json.dumps(counter_val, ensure_ascii=False)
                        await emit({"type": "usage", "hit": 8, "miss": 6})

                    hist.append({"role": "user", "content": message})
                    hist.append({"role": "assistant", "content": answer})
                    end_seq = state.session_seq.get(session_id, start_seq) + 1
                    state.session_seq[session_id] = end_seq
                    state.session_turns.setdefault(session_id, []).append({
                        "rpc_id": payload.get("turn_id"),
                        "user": message,
                        "answer": answer,
                        "tools": [],
                        "blocks": [{"type": "text", "text": answer}] if answer else [],
                        "state": "done",
                        "origin": "studio",
                        **({"command": command} if command else {}),
                        "dsh_created_at": created_at,
                        "dsh_start_seq": start_seq,
                        "dsh_end_seq": end_seq,
                    })
                    await emit({
                        "type": "done",
                        "message": answer,
                        "dsh_created_at": created_at,
                        "dsh_start_seq": start_seq,
                        "dsh_end_seq": end_seq,
                    })
                    await send_frame(sock, {
                        "type": "response",
                        "req_id": req_id,
                        "ok": True,
                        "status": 200,
                        "data": {
                            "settled": True,
                            "dsh_created_at": created_at,
                            "dsh_start_seq": start_seq,
                            "dsh_end_seq": end_seq,
                        },
                    })
                except Exception as exc:
                    await emit({"type": "error", "code": "model_error", "message": str(exc)})
                    await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "status": 502, "code": "model_error", "error": str(exc)})
                finally:
                    with state.cancel_lock:
                        if state.active_cancels.get(session_id) is cancel_ev:
                            state.active_cancels.pop(session_id, None)

            async def handle_request(sock, msg: dict) -> None:
                req_id = msg["req_id"]
                op = msg.get("op")
                payload = msg.get("payload") or {}
                if op == "status":
                    await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": build_status()})
                elif op == "answer_question":
                    pending = state.pending_questions.get(payload.get("request_id"))
                    code = None
                    if not pending or pending[1].done() or any(pending[0].get(k) != payload.get(k) for k in ("session_id", "turn_id")):
                        code = "question_expired"
                    elif state.fail_answer_once:
                        state.fail_answer_once = False
                        code = "internal_error"
                    if code:
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "status": 409, "code": code})
                    else:
                        state.answers.append(payload)
                        pending[1].set_result(payload["answers"])
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"accepted": True}})
                elif op == "select_model":
                    provider = str(payload.get("provider") or "").strip()
                    model = str(payload.get("model") or "").strip()
                    st = build_status()
                    group = next((g for g in st["groups"] if g["id"] == provider), None)
                    if not group or not any(m["id"] == model for m in group["models"]):
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "status": 400, "code": "model_unconfigured", "error": "Model not configured"})
                        return
                    state.default_model = {"provider": provider, "model": model}
                    await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": build_status()})
                elif op == "stop":
                    sid = str(payload.get("session_id") or "")
                    paused_goal = False
                    with state.cancel_lock:
                        ev = state.active_cancels.get(sid)
                        if sid in state.armed_goals:
                            state.armed_goals.discard(sid)
                            state.paused_goals.append(sid)
                            paused_goal = True
                    if ev is not None:
                        ev.set()
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"state": "cancelled"}})
                    elif paused_goal:
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"state": "cancelled"}})
                    else:
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"state": "idle"}})
                elif op == "fork":
                    sid = str(payload.get("session_id") or "")
                    state.fork_counter += 1
                    child_id = f"dsh-fork-{state.fork_counter:03d}"
                    state.sessions_seen.add(child_id)
                    state.session_history[child_id] = list(state.session_history.get(sid, ()))
                    child_created = int(time.time() * 1000)
                    state.session_created_at[child_id] = child_created
                    parent_seq = state.session_seq.get(sid)
                    if parent_seq is not None:
                        state.session_seq[child_id] = parent_seq
                    state.session_turns[child_id] = list(state.session_turns.get(sid, ()))
                    await send_frame(sock, {
                        "type": "response",
                        "req_id": req_id,
                        "ok": True,
                        "status": 200,
                        "data": {
                            "session_id": child_id,
                            "dsh_created_at": child_created,
                            "last_dsh_seq": parent_seq,
                        },
                    })
                elif op == "forget":
                    sid = str(payload.get("session_id") or "")
                    state.forget_requests.append(sid)
                    if state.fail_forget_once:
                        state.fail_forget_once = False
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "status": 500, "code": "internal_error"})
                        return
                    state.sessions_seen.discard(sid)
                    state.session_history.pop(sid, None)
                    state.session_created_at.pop(sid, None)
                    state.session_turns.pop(sid, None)
                    state.session_seq.pop(sid, None)
                    with state.cancel_lock:
                        state.armed_goals.discard(sid)
                    await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {"ok": True}})
                elif op == "sync_session":
                    state.sync_requests.append(dict(payload))
                    if callable(state.sync_handler):
                        custom = state.sync_handler(payload)
                        if custom.get("_error"):
                            await send_frame(sock, {
                                "type": "response",
                                "req_id": req_id,
                                "ok": False,
                                "status": custom.get("status", 502),
                                "code": custom.get("code", "model_error"),
                                "error": custom.get("error", ""),
                            })
                        else:
                            await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": custom})
                        return
                    sid = str(payload.get("session_id") or "")
                    if sid not in state.sessions_seen and sid not in state.session_turns:
                        await send_frame(sock, {
                            "type": "response", "req_id": req_id, "ok": True, "status": 200,
                            "data": {"status": "not_found", "dsh_created_at": None, "cursor": None, "epoch_reset": False,
                                     "in_progress": False, "truncated": False, "skipped_turns": 0, "turns": []},
                        })
                        return
                    created_at = state.session_created_at.get(sid)
                    exp_created = payload.get("expected_created_at")
                    since_seq = payload.get("since_seq")
                    max_turns = max(1, min(int(payload.get("max_turns") or 60), 60))
                    epoch_reset = exp_created is not None and created_at is not None and exp_created != created_at
                    all_turns = list(state.session_turns.get(sid, ()))
                    if epoch_reset or since_seq is None:
                        selected = all_turns
                    else:
                        selected = [t for t in all_turns if int(t.get("dsh_end_seq", -1)) > int(since_seq)]
                    skipped = max(0, len(selected) - max_turns)
                    truncated = skipped > 0
                    if truncated:
                        selected = selected[-max_turns:]
                    cursor = state.session_seq.get(sid)
                    if selected:
                        cursor = max(int(t["dsh_end_seq"]) for t in selected)
                    status = "epoch_reset" if epoch_reset else ("synced" if selected else "up_to_date")
                    await send_frame(sock, {
                        "type": "response", "req_id": req_id, "ok": True, "status": 200,
                        "data": {
                            "status": status,
                            "dsh_created_at": created_at,
                            "cursor": cursor,
                            "epoch_reset": epoch_reset,
                            "in_progress": False,
                            "truncated": truncated,
                            "skipped_turns": skipped,
                            "turns": selected,
                        },
                    })
                elif op == "llm":
                    model = str(payload.get("model") or (state.default_model or {}).get("model") or "test")
                    provider = str(payload.get("provider") or (state.default_model or {}).get("provider") or "openai")
                    state.models.append(model)
                    state.requests.append(list(payload.get("messages") or []))
                    joined = json.dumps(payload.get("messages") or [], ensure_ascii=False)
                    if "MODEL_FAIL" in joined:
                        await send_frame(sock, {"type": "response", "req_id": req_id, "ok": False, "status": 502, "code": "model_error", "error": "fixture failure"})
                        return
                    await send_frame(sock, {"type": "response", "req_id": req_id, "ok": True, "status": 200, "data": {
                        "text": "The camera tracks low through warm evening light.",
                        "model": model,
                        "provider": provider,
                        "finish_reason": "stop",
                    }})
                elif op == "turn":
                    asyncio.create_task(handle_turn(sock, req_id, payload))

            async with websockets.connect(ws_url) as sock:
                init_status = build_status()
                await send_frame(sock, {
                    "type": "hello",
                    "token": token,
                    "protocol": 1,
                    "host_profile": "web",
                    "host_version": "0.1.0-fixture",
                    "plugin_version": plugin_version,
                    "capabilities": eff_capabilities,
                    "pid": os.getpid(),
                    "web_url": init_status["web_url"],
                    "status": init_status,
                })
                ack = json.loads(await sock.recv())
                if not ack.get("ok"):
                    raise RuntimeError(f"Fixture bridge rejected hello: {ack}")
                state.hello_ack = ack
                state.registered_tools = list(ack.get("tools") or [])
                loop = asyncio.get_running_loop()

                def tool(session_id, name, args, turn_epoch=1):
                    call = rpc_to_studio(sock, "/tool", {"session_id": session_id, "name": name, "args": args,
                                                         "turn_epoch": turn_epoch})
                    return asyncio.run_coroutine_threadsafe(call, loop).result(timeout=16)

                def emit_host_turn(session_id: str, turn_id: str, seq: int, event: dict) -> None:
                    coro = send_frame(sock, {
                        "type": "host_turn",
                        "session_id": session_id,
                        "turn_id": turn_id,
                        "seq": seq,
                        "event": event,
                    })
                    asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=10)

                def register_host_question(session_id: str, turn_id: str, request_id: str):
                    done_ev = threading.Event()
                    box: list = []

                    async def _reg():
                        fut = loop.create_future()
                        state.pending_questions[request_id] = ({"session_id": session_id, "turn_id": turn_id}, fut)

                        def _on_done(f):
                            if not f.cancelled() and f.exception() is None:
                                box.append(f.result())
                            done_ev.set()

                        fut.add_done_callback(_on_done)

                    asyncio.run_coroutine_threadsafe(_reg(), loop).result(timeout=5)
                    return done_ev, box

                state.tool = tool
                state.emit_host_turn = emit_host_turn
                state.register_host_question = register_host_question
                state.connected.set()

                async def watchdog() -> None:
                    while not stop_flag.is_set():
                        await asyncio.sleep(0.05)
                    await sock.close()

                wd_task = asyncio.create_task(watchdog())
                try:
                    async for raw in sock:
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        if mtype == "ping":
                            await send_frame(sock, {"type": "pong", "ts": msg.get("ts")})
                        elif mtype == "rpc_from_studio":
                            fut = pending_studio.get(msg.get("req_id"))
                            if fut and not fut.done():
                                fut.set_result(msg)
                        elif mtype == "request":
                            asyncio.create_task(handle_request(sock, msg))
                except websockets.exceptions.ConnectionClosed:
                    pass
                finally:
                    wd_task.cancel()

        def worker() -> None:
            try:
                asyncio.run(run_client())
            except BaseException as exc:
                thread_error.append(exc)
            finally:
                state.connected.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        if not state.connected.wait(10.0):
            raise RuntimeError("Fixture WebSocket bridge failed to connect within 10s")
        if thread_error:
            raise thread_error[0]

        # Wait briefly until DshBridge finishes registering self._ws before yielding.
        if runtime is not None:
            deadline = time.monotonic() + 5.0
            while not runtime.dsh.connected and time.monotonic() < deadline:
                time.sleep(0.01)

        try:
            yield f"{target_url}/v1", state
        finally:
            state.release.set()
            stop_flag.set()
            thread.join(timeout=5.0)
            if runtime is not None:
                runtime.dsh.enabled = prev_enabled
