"""Unit and ASGI integration tests for the real-time SSE EventBus and GET /api/events."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import requests

from draw_studio.application import create_app
from draw_studio.events import EventBus
from draw_studio.generation.parameters import normalize_job
from draw_studio.workflows.shot_service import RewriteInput, apply_shot_edits, finish_rewrite, prepare_rewrite, read_shots
from tests.harness_fixture import stateful_model
from tests.http_fixture import png, serving


def _decode_frame(frame: str) -> tuple[str, int | None, dict]:
    event_name = ""
    event_id: int | None = None
    data_lines: list[str] = []
    for line in frame.splitlines():
        if line.startswith("event:"):
            event_name = line[len("event:"):].strip()
        elif line.startswith("id:"):
            event_id = int(line[len("id:"):].strip())
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
    return event_name, event_id, json.loads("\n".join(data_lines))


def test_event_bus_publish_replay_gaps_and_close():
    bus = EventBus(history_size=4, queue_size=3, heartbeat_seconds=0.2)

    async def scenario():
        # Publish 2 events before subscribing.
        s1 = bus.publish("studio", {"phase": "idle"}, key="studio")
        s2 = bus.publish("round", {"action": "upsert", "round_id": "001"}, key="001")
        assert (s1, s2) == (1, 2)
        assert bus.seq == 2

        # Replay from since=1 delivers only seq=2.
        replay_gen = bus.stream(since=1)
        try:
            ev_name, ev_id, payload = _decode_frame(await asyncio.wait_for(replay_gen.__anext__(), timeout=2.0))
            assert (ev_name, ev_id, payload["key"]) == ("round", 2, "001")
        finally:
            await replay_gen.aclose()

        # Publish from another OS thread and receive live on the asyncio loop.
        live_gen = bus.stream(since=2)
        try:
            ready_name, ready_id, _ = _decode_frame(await asyncio.wait_for(live_gen.__anext__(), timeout=2.0))
            assert (ready_name, ready_id) == ("ready", 2)

            def _bg():
                bus.publish("run", {"id": "wr_1", "status": "running"}, key="wr_1")

            t = threading.Thread(target=_bg, daemon=True)
            t.start()
            t.join(timeout=2.0)
            ev_name, ev_id, payload = _decode_frame(await asyncio.wait_for(live_gen.__anext__(), timeout=2.0))
            assert (ev_name, ev_id, payload["key"]) == ("run", 3, "wr_1")
        finally:
            await live_gen.aclose()

        # Overflow ring buffer (history_size=4) so seq=1 is evicted -> history_gap reset.
        for i in range(4, 9):
            bus.publish("studio", {"n": i}, key="studio")
        gap_gen = bus.stream(since=1)
        try:
            ev_name, _, payload = _decode_frame(await asyncio.wait_for(gap_gen.__anext__(), timeout=2.0))
            assert ev_name == "reset" and payload["reason"] == "history_gap"
            assert payload["latest_seq"] == 8
        finally:
            await gap_gen.aclose()

        # Client cursor ahead of server seq (e.g. after server restart) -> server_restarted reset.
        restart_gen = bus.stream(since=999)
        try:
            ev_name, _, payload = _decode_frame(await asyncio.wait_for(restart_gen.__anext__(), timeout=2.0))
            assert ev_name == "reset" and payload["reason"] == "server_restarted"
        finally:
            await restart_gen.aclose()

        # Slow subscriber queue overflow -> queue_overflow reset.
        slow_gen = bus.stream(since=8)
        try:
            ready_name, _, _ = _decode_frame(await asyncio.wait_for(slow_gen.__anext__(), timeout=2.0))
            assert ready_name == "ready"
            for i in range(10):
                bus.publish("round", {"n": i}, key=f"r{i}")
            await asyncio.sleep(0.02)
            ev_name, _, payload = _decode_frame(await asyncio.wait_for(slow_gen.__anext__(), timeout=2.0))
            assert ev_name == "reset" and payload["reason"] == "queue_overflow"
        finally:
            await slow_gen.aclose()

        # close() terminates waiting stream generators cleanly.
        wait_gen = bus.stream(since=bus.seq)
        assert _decode_frame(await asyncio.wait_for(wait_gen.__anext__(), timeout=2.0))[0] == "ready"
        next_task = asyncio.create_task(wait_gen.__anext__())
        await asyncio.sleep(0.02)
        bus.close()
        try:
            await asyncio.wait_for(next_task, timeout=1.0)
            raise AssertionError("stream should have terminated on EventBus.close()")
        except StopAsyncIteration:
            pass

    asyncio.run(scenario())


def _parse_sse_lines(response, *, stop_when, timeout: float = 8.0) -> list[tuple[str, str | None, dict]]:
    """Read SSE frames from a streaming requests.Response until stop_when(events) is True."""
    events: list[tuple[str, str | None, dict]] = []
    cur_event: str | None = None
    cur_id: str | None = None
    data_lines: list[str] = []
    deadline = time.monotonic() + timeout
    for raw_line in response.iter_lines(decode_unicode=True):
        if time.monotonic() > deadline:
            break
        if raw_line is None:
            continue
        if raw_line == "":
            if cur_event and data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((cur_event, cur_id, payload))
                if stop_when(events):
                    break
            cur_event, cur_id, data_lines = None, None, []
            continue
        if raw_line.startswith(":"):
            continue
        if raw_line.startswith("event:"):
            cur_event = raw_line[len("event:"):].strip()
        elif raw_line.startswith("id:"):
            cur_id = raw_line[len("id:"):].strip()
        elif raw_line.startswith("data:"):
            data_lines.append(raw_line[len("data:"):].strip())
    return events


def test_sse_endpoint_auth_and_domain_delivery(tmp_path: Path):
    secret = tmp_path / "secret.env"
    secret.write_text("password=sse-pass\ntoken=sse-token\n", encoding="utf-8")
    app = create_app(root=tmp_path)
    headers = {"Authorization": "Bearer sse-token"}

    with patch.dict("os.environ", {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}), serving(app) as base:
        # Unauthenticated SSE request must fail with 401 ErrorEnvelope.
        unauth = requests.get(f"{base}/api/events", timeout=5)
        assert unauth.status_code == 401
        assert unauth.json()["code"] == "unauthorized"

        rt = app.state.runtime
        collected: list[tuple[str, str | None, dict]] = []
        ready_ev = threading.Event()
        err_holder: list[BaseException] = []

        wanted_topics = {"ready", "round", "studio", "run", "operation", "proposal", "host"}

        def reader():
            try:
                with requests.get(f"{base}/api/events", headers=headers, stream=True, timeout=(5, 6)) as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers.get("content-type", "")

                    def _check(evs):
                        if any(t == "ready" for t, _, _ in evs):
                            ready_ev.set()
                        return wanted_topics.issubset({t for t, _, _ in evs})

                    collected.extend(_parse_sse_lines(resp, stop_when=_check, timeout=6.0))
            except BaseException as exc:
                err_holder.append(exc)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            assert ready_ev.wait(5.0), f"SSE stream did not emit ready: {err_holder}"

            # 1. Gallery round + studio event
            img_file = tmp_path / "sample.png"
            img_file.write_bytes(png())
            rid = rt.store.save(img_file, "image", {"prompt": "harbor"})
            rt.store.set_star(rid, True)

            # 2. Workflow run + proposal event
            wf = {"name": "SSE Flow", "steps": [{"id": "script", "type": "llm_script"}]}
            run = rt.workflows.create_run({"topic": "Harbor", "workflow": wf})
            rt.workflows.update_step_output(run["id"], "script", {"scenes": [{"title": "S1", "keyframe_prompt": "Old"}]})
            shot = read_shots(rt, run["id"])[0]
            prop, _ = prepare_rewrite(
                rt,
                RewriteInput(shot_ids=[shot["shot_id"]], instruction="Golden hour"),
                scope=run["id"],
                run_id=run["id"],
                step_id="script",
            )
            finish_rewrite(rt, prop, ["Golden harbor"], "test")
            apply_shot_edits(rt, proposal_id=prop["proposal_id"])

            # 3. Operation event
            op = rt.operations.create(
                "cr_" + "1" * 32,
                "sse-op-1",
                normalize_job({"mode": "image", "prompt": "dawn", "count": 1, "seed": 7}),
            )
            rt.operations.cancel(op["operation_id"])

            # 4. Host event via real WS connect
            with stateful_model(tmp_path, runtime=rt, url=base):
                pass

            t.join(timeout=6.0)
            assert not err_holder, f"SSE reader error: {err_holder}"
            topics = {ev[0] for ev in collected}
            assert wanted_topics.issubset(topics), f"Missing SSE topics: {wanted_topics - topics}, got {topics}"
            studio_frames = [payload for topic, _, payload in collected if topic == "studio"]
            assert studio_frames and "proxy" in studio_frames[-1]["data"], "studio SSE snapshot must include proxy state"

            status_resp = requests.get(f"{base}/api/status", headers=headers, timeout=5)
            assert status_resp.status_code == 200
            status_body = status_resp.json()
            assert isinstance(status_body.get("event_seq"), int) and status_body["event_seq"] >= 1

            # Verify Last-Event-ID replay delivers buffered events strictly after first_round_id.
            first_round_id = next(eid for topic, eid, _ in collected if topic == "round" and eid)
            with requests.get(
                f"{base}/api/events",
                headers={**headers, "Last-Event-ID": first_round_id},
                stream=True,
                timeout=(5, 5),
            ) as replay_resp:
                assert replay_resp.status_code == 200
                replayed = _parse_sse_lines(
                    replay_resp,
                    stop_when=lambda evs: len(evs) >= 3,
                    timeout=3.0,
                )
                assert len(replayed) >= 3
                assert all(int(eid) > int(first_round_id) for _, eid, _ in replayed if eid)
        finally:
            rt.events.close()
            t.join(timeout=3.0)


def test_graceful_uvicorn_shutdown_with_active_sse_subscriber(tmp_path: Path):
    import socket
    import uvicorn
    from app import GracefulUvicornServer

    secret = tmp_path / "secret.env"
    secret.write_text("password=sse-pass\ntoken=sse-token\n", encoding="utf-8")
    app = create_app(root=tmp_path)
    headers = {"Authorization": "Bearer sse-token"}

    with patch.dict("os.environ", {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            config = uvicorn.Config(
                app,
                log_level="error",
                access_log=False,
                timeout_graceful_shutdown=5,
            )
            server = GracefulUvicornServer(config)
            server_thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            server_thread.start()
            deadline = time.monotonic() + 10.0
            while not server.started:
                assert server_thread.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)

            ready_ev = threading.Event()
            reader_done = threading.Event()

            def _reader():
                try:
                    with requests.get(
                        f"http://127.0.0.1:{port}/api/events",
                        headers=headers,
                        stream=True,
                        timeout=(5, 10),
                    ) as resp:
                        assert resp.status_code == 200
                        for line in resp.iter_lines(decode_unicode=True):
                            if line and line.startswith("event: ready"):
                                ready_ev.set()
                except requests.RequestException:
                    pass
                finally:
                    reader_done.set()

            client_thread = threading.Thread(target=_reader, daemon=True)
            client_thread.start()
            try:
                assert ready_ev.wait(5.0), "SSE subscriber did not receive ready event"
                # Trigger server shutdown WITHOUT manually calling rt.events.close().
                t0 = time.monotonic()
                server.should_exit = True
                server_thread.join(timeout=3.0)
                elapsed = time.monotonic() - t0
                assert not server_thread.is_alive(), "GracefulUvicornServer stalled on active SSE subscriber"
                assert elapsed < 2.0, f"Shutdown took too long with active SSE client: {elapsed:.2f}s"
                assert reader_done.wait(2.0), "SSE client stream was not woken/closed on server shutdown"
            finally:
                server.should_exit = True
                server_thread.join(timeout=3.0)
                client_thread.join(timeout=2.0)


def test_start_run_started_gate_never_blocks_on_exception(tmp_path: Path):
    import pytest
    from draw_studio.runtime import Runtime

    secret = tmp_path / "secret.env"
    secret.write_text("password=gate-pass\ntoken=gate-token\n", encoding="utf-8")
    with patch.dict("os.environ", {"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        rt = Runtime.open(tmp_path)
    try:
        engine = rt.workflows
        run = engine.create_run({"workflow": {"name": "gate-safety", "steps": [{"id": "s1", "type": "asset_input"}]}})
        rid = run["id"]

        # 1. Error in list_assets BEFORE thread start rolls back state cleanly with no leaked worker.
        with patch.object(engine._repo, "list_assets", side_effect=OSError("disk error")):
            with pytest.raises(OSError, match="disk error"):
                engine.start_run(rid)
        assert engine._active_run_id is None
        assert engine._active_thread is None
        assert engine.get_run(rid)["status"] == "draft"

        # 2. Error in _notify_run AFTER thread start still releases started_gate in finally so worker completes.
        orig_notify = engine._notify_run
        called = [0]

        def fail_first_notify(run_id, payload):
            called[0] += 1
            if called[0] == 1:
                raise RuntimeError("boom on start notify")
            orig_notify(run_id, payload)

        with patch.object(engine, "_notify_run", side_effect=fail_first_notify):
            with pytest.raises(RuntimeError, match="boom on start notify"):
                engine.start_run(rid)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.get_run(rid)["status"] == "running":
            time.sleep(0.05)
        assert engine.get_run(rid)["status"] == "done"
        assert engine._active_thread is None or not engine._active_thread.is_alive()
    finally:
        rt.shutdown(drain_timeout=3.0)


