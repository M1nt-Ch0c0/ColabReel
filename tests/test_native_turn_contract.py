"""Public turn content, identity and retry contracts shared with the DSH bridge."""
from types import SimpleNamespace

import pytest

from draw_studio.workflows import copilot, prompt_rules
from draw_studio.workflows.agent_bridge import tool_event
from draw_studio.workflows.session_sync import merge_synced_turns
from tests.harness_fixture import local_runtime, stateful_model


def test_separate_writing_context_survives_the_real_websocket(tmp_path):
    with local_runtime(tmp_path) as runtime, stateful_model(tmp_path, runtime=runtime) as (_, host):
        conversation = prompt_rules.PromptConversation.composer("image")
        request = "[当前界面上下文] 这是原文\n\n写作要求\n保留这段"
        copilot.run_prompt_turn(runtime, conversation, "guidance-only", request, [], "test", timeout=10)
        assert host.requests[-1][-1] == {"role": "user", "content": request}
        assert host.turn_instructions[-1] == "guidance-only"
        assert "guidance-only" not in host.turn_notes[-1]
        assert "护栏1" not in host.turn_notes[-1]
        assert {s["name"] for s in host.hello_ack["skills"]} == {"image-prompt-writing", "h3-prompt-writing"}


def sync(rows, **payload):
    turn = dict(rpc_id="a" * 32, user="原文", state="done", origin="studio",
                dsh_start_seq=1, dsh_end_seq=10, answer="ok", **payload)
    return merge_synced_turns(rows, [turn], dsh_session_id="test-session",
                              dsh_created_at=42, session_last_dsh_seq=0)


def test_tool_identity_survives_live_record_persistence_and_replay(tmp_path):
    record = copilot._TurnRecorder(runtime=None, editor=SimpleNamespace(), lease=None,
                                  exchange_id="a" * 32, session_key="session", conversation_key=None,
                                  prompt="原文", workspace="workflow", command=None)
    tools = []
    for i in range(2):
        event = tool_event("studio_edit_workflow", {"op": "patch"}, f"call-{i}", None)
        record.handle_event(event, None)
        result = dict(event, ok=False, code="revision_conflict")
        record.handle_event(result, None)
        record.handle_event(result, None)  # duplicate delivery of the very same completion
        record.handle_event(event, None)  # a late start cannot undo completion
        tools.extend((dict(result, code="internal_error"), event))
    record.row.update(state="error", error_code="host_disconnected")
    copilot._remember(tmp_path, "session", record.row)
    old = copilot._load_recent_exchanges_strict(tmp_path, "session")
    assert [t["call_id"] for t in old[0]["tools"]] == ["call-0", "call-1"]
    merged = sync(old, tools=tools, blocks=tools)
    assert len(merged.rows) == 1
    for field in ("tools", "blocks"):
        actual = [t for t in merged.rows[0][field] if field == "tools" or t["type"] == "tool"]
        assert [t["call_id"] for t in actual] == ["call-0", "call-1"]
        assert [t["code"] for t in actual] == ["revision_conflict"] * 2
    assert not sync(merged.rows, tools=tools, blocks=tools).changed


@pytest.mark.parametrize("tail", [True, False])
def test_last_shot_in_a_single_video_is_not_the_workflow_position(tail):
    text = "integrated_multimodal_description: [Shot 1] Beach.\n[Shot 2] At 00:02.000, lighthouse."
    kwargs = dict(workflow="fl2va", num_frames=124, has_first_image=tail, has_last_image=True)
    result = prompt_rules.normalize_h3_prompt(text, **kwargs)
    assert ("from Shot 2" if tail else "from [Shot 2]") in result.splitlines()[0]
    assert result.endswith(text)
    assert prompt_rules.normalize_h3_prompt(result, **kwargs) == result


def test_host_projection_preserves_distinct_long_ids_and_folds_repeated_events():
    ids = ["call_" + "x" * 128 + suffix for suffix in ("1", "2")]
    calls = []
    for cid in ids:
        start = tool_event("studio_edit_workflow", {"op": "patch"}, cid, None)
        done = dict(start, ok=True)
        calls.extend([start, done, done, start])
    row, = sync([], tools=calls, blocks=calls).rows
    assert [t["call_id"] for t in row["tools"]] == ids
    assert [t["call_id"] for t in row["blocks"] if t["type"] == "tool"] == ids
    assert all(t["ok"] for t in row["tools"])


def test_bound_tool_replay_runs_once_and_cannot_enter_another_turn(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from draw_studio.workflows.agent_bridge import ToolBridge
    from draw_studio.workflows.agent_tools import EditorTools
    from draw_studio.workflows.harness_errors import HarnessError

    with local_runtime(tmp_path) as runtime:
        bridge = ToolBridge(runtime=runtime)
        sid = "bridge-studio"
        editor = EditorTools(runtime, {"workflow": {"name": "W", "steps": []}}, scope=sid)
        events = []
        post = dict(session_id=sid, turn_id="1" * 32, call_id="cr-native-tool",
                    name="studio_edit_workflow", args={"operations": [
                        {"op": "add_step", "step_id": "s1", "step_type": "asset_input"}
                    ]})
        with bridge.bind(editor, events.append, Event(), session_id=sid, turn_id=post["turn_id"]):
            with ThreadPoolExecutor(max_workers=4) as pool:
                replies = list(pool.map(lambda _: bridge.handle("/tool", post), range(4)))
            assert all(reply == replies[0] for reply in replies)
            assert editor.calls == [post["name"]]
            assert [e["ok"] for e in events if e["type"] == "tool"] == [None, True]
            with pytest.raises(HarnessError) as collision:
                bridge.handle("/tool", dict(post, args={"operations": []}))
            assert collision.value.code == "invalid_argument"
            with pytest.raises(HarnessError) as wrong_turn:
                bridge.handle("/context", dict(post, turn_id="0" * 32))
            assert wrong_turn.value.code == "turn_stopped"
        with pytest.raises(HarnessError) as stale:
            bridge.handle("/tool", post)
        assert stale.value.code == "turn_stopped"
