"""Command effects belong to one invocation and travel with its result."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from draw_studio.workflows.agent_tools import EditorTools, editor_revision
from tests.harness_fixture import local_runtime


def editor(rt):
    run = rt.workflows.create_run({"topic": "v1", "workflow": {"name": "Effects", "steps": [
        {"id": "script", "type": "llm_script"},
    ]}})
    return EditorTools(rt, run, run_id=run["id"], revision=editor_revision(run))


def test_two_identical_requests_are_two_explicit_effects_not_one_editor_diff(tmp_path):
    with local_runtime(tmp_path) as rt:
        tools = editor(rt)
        for _ in range(2):
            result = tools.execute("studio_request_run", {"step_id": "script", "single_step": True})
            assert result.value["requested"]
            assert result.effects.run_request == {"step_id": "script", "single_step": True}
            assert result.direct_reply()["run_request"] == result.effects.run_request
        read = tools.execute("studio_read_workflow", {})
        assert read.effects.run_request is None
        assert not read.effects.updates()


def test_concurrent_read_cannot_inherit_an_editors_refresh_or_proposal(tmp_path):
    with local_runtime(tmp_path) as rt:
        tools = editor(rt)
        ready, release = threading.Event(), threading.Event()
        read = tools._context

        def paused(*args, **kwargs):
            ready.set()
            assert release.wait(4)
            return read(*args, **kwargs)

        with patch.object(tools, "_context", side_effect=paused), ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(tools.execute, "studio_read_workflow", {})
            assert ready.wait(2)
            try:
                command = tools.execute("studio_edit_workflow", {
                    "operations": [{"op": "set_topic", "text": "new"}],
                }, commit=True)
            finally:
                release.set()
            assert command.value["state"] == "saved"
            assert command.effects.updates() == {"refresh_run": True, "refresh_library": True}
            assert pending.result(timeout=3).effects.updates() == {}
        assert tools.refresh_run and tools.refresh_library


def test_commit_conflict_never_reports_a_successful_write(tmp_path):
    with local_runtime(tmp_path) as rt:
        tools = editor(rt)
        rt.workflows.update_run_config(tools.run_id, {"topic": "browser"})
        result = tools.execute("studio_edit_workflow", {
            "operations": [{"op": "set_topic", "text": "assistant"}],
        }, commit=True)
        assert result.value["state"] == "conflict"
        assert result.value["error_code"] == "revision_conflict"
        assert not result.effects.updates()
        assert rt.workflows.get_run(tools.run_id)["topic"] == "browser"


def test_conflict_is_visible_to_the_host_and_the_tool_timeline(tmp_path):
    from draw_studio.workflows.agent_bridge import ToolBridge
    from draw_studio.workflows.tool_trace import merge_tool
    with local_runtime(tmp_path) as rt:
        tools = editor(rt)
        rt.workflows.update_run_config(tools.run_id, {"topic": "won"})
        events = []
        bridge = ToolBridge(runtime=rt)
        with bridge.bind(tools, events.append, threading.Event()):
            result = bridge.handle("/tool", {"name": "studio_edit_workflow", "call_id": "lost",
                                           "args": {"operations": [{"op": "set_topic", "text": "stale"}]}})
        assert result["state"] == "conflict"
        assert events[-1]["call_id"] == "lost"
        assert events[-1]["ok"] is False and events[-1]["code"] == "revision_conflict"
        replay = merge_tool(events[-1], {"name": "studio_edit_workflow", "call_id": "lost", "ok": True})
        assert replay["ok"] is False and replay["code"] == "revision_conflict"
