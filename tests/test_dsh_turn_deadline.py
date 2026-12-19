"""Host turn deadline: idle window re-armed by host activity, suspended by open tools, capped in total."""
import asyncio
import threading

from draw_studio.workflows.agent_tools import EditorTools
from draw_studio.workflows.dsh_daemon import (
    HOST_DEADLINE_MARGIN_SECONDS,
    TURN_IDLE_SECONDS,
    TURN_MAX_SECONDS,
    TurnDeadline,
)
from draw_studio.workflows.harness_errors import HarnessError
from tests.harness_fixture import local_runtime, stateful_model

KEY = "cr_" + "f" * 32


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_activity_rearms_idle_window_until_absolute_cap():
    clock = Clock()
    deadline = TurnDeadline(10, grace_seconds=0, clock=clock, max_seconds=25)
    for _ in range(4):  # 4 × 6s of steady activity outlives a fixed 10s deadline
        clock.now += 6
        assert not deadline.expired()
        deadline.touch()
    clock.now += 0.9
    assert not deadline.expired()  # t=24.9: still inside both limits
    clock.now += 0.2
    assert deadline.expired() and deadline.reason() == "max"


def test_silence_trips_idle_and_open_tools_suspend_it():
    clock = Clock()
    deadline = TurnDeadline(10, grace_seconds=0, clock=clock, max_seconds=100)
    deadline.tool_started("call-1")
    clock.now += 60  # a slow tool call is not silence
    assert not deadline.expired() and deadline.open_tools == 1
    deadline.tool_finished("call-1")
    clock.now += 9.9
    assert not deadline.expired()
    clock.now += 0.2
    assert deadline.expired() and deadline.reason() == "idle"
    assert round(deadline.elapsed(), 1) == 70.1


def test_questions_pause_both_limits_and_legacy_fixed_deadline_is_unchanged():
    clock = Clock()
    deadline = TurnDeadline(10, grace_seconds=0, clock=clock, max_seconds=20)
    clock.now += 5
    deadline.pause()
    clock.now += 500
    assert not deadline.expired()
    deadline.resume()
    clock.now += 4.9
    assert not deadline.expired()
    clock.now += 0.2
    assert deadline.expired() and deadline.reason() == "idle"

    fixed = TurnDeadline(0.1, grace_seconds=2.0, clock=clock)
    clock.now += 2.0
    assert not fixed.expired()
    clock.now += 0.2
    assert fixed.expired()
    assert TURN_IDLE_SECONDS < TURN_MAX_SECONDS


def test_long_active_turn_completes_and_silent_turn_times_out(tmp_path):
    payloads = []

    async def reply(payload, emit):
        payloads.append(payload)
        if payload["message"] == "SILENT":
            # An open socket alone is not evidence of model progress.
            for _ in range(7):
                await asyncio.sleep(.08)
                await emit({"type": "heartbeat"})
            return "too late"
        await emit({"type": "tool_call", "name": "bash", "call_id": "c1", "args": {}})
        await asyncio.sleep(0.6)  # open tool: longer than the idle window
        await emit({"type": "tool_result", "name": "bash", "call_id": "c1", "args": {}, "ok": True})
        for _ in range(4):  # steady deltas: total silence never exceeds the idle window
            await asyncio.sleep(0.15)
            await emit({"type": "text_delta", "text": "."})
        return "finished"

    with local_runtime(tmp_path) as rt, stateful_model(tmp_path, runtime=rt, turn_reply=reply):
        ed = EditorTools(rt, {"workflow": {"name": "", "steps": []}, "topic": ""}, scope=KEY, workspace="workflow")
        events = []
        answer = rt.dsh.run_turn(
            ed, KEY, "1" * 32, "BUSY", [], events.append, threading.Event(),
            deadline=TurnDeadline(0.3, grace_seconds=0),
        )
        assert answer == "finished"
        assert any(e["type"] == "text_delta" for e in events)
        # Hosts get a backstop just past the absolute cap. Only Studio owns the idle window.
        assert payloads[0]["timeout_seconds"] == TURN_MAX_SECONDS + HOST_DEADLINE_MARGIN_SECONDS
        assert "idle_timeout_seconds" not in payloads[0]

        try:
            rt.dsh.run_turn(
                ed, KEY, "2" * 32, "SILENT", [], lambda _: None, threading.Event(),
                deadline=TurnDeadline(0.3, grace_seconds=0),
            )
        except HarnessError as exc:
            assert exc.code == "turn_timeout"
        else:
            raise AssertionError("silent turn should time out")
