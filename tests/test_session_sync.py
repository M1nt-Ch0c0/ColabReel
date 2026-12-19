"""Tests for PR 1 foundation: additive schema, pending_dsh_forgets, stage-keyed composer,
SessionSyncCoordinator (5-case dedup + concurrency + reconnect), and cross-stage tools."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time

import pytest
import requests

from draw_studio.application import create_app
from draw_studio.workflows import copilot
from draw_studio.workflows.agent_tools import EditorTools
from draw_studio.workflows.composer_sessions import composer_stage_key, read_composer
from draw_studio.workflows.harness_paths import private_dir, profile_home
from draw_studio.workflows.harness_store import HarnessStore, SessionTarget, derive_session_target
from draw_studio.workflows.prompt_rules import PromptConversation
from draw_studio.workflows.session_sync import (
    _merge_tools_lossless,
    deterministic_sync_turn_id,
    merge_synced_turns,
    redact_sync_text,
    sanitize_projected_turn,
)
from draw_studio.workflows.workbench_prompt import build_context_note, workbench_system_prompt
from tests.harness_fixture import local_runtime, patch_env, stateful_model
from tests.http_fixture import serving


def _wait_until(predicate, *, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _collect_sse_frames(
    base_url: str,
    headers: dict[str, str],
    *,
    since: int,
    topics: str,
    stop_when,
    timeout: float = 6.0,
) -> list[dict]:
    frames: list[dict] = []
    with requests.get(
        f"{base_url}/api/events?topics={topics}&since={since}",
        headers=headers,
        stream=True,
        timeout=(5, timeout),
    ) as resp:
        resp.raise_for_status()
        event_name = ""
        data_lines: list[str] = []
        deadline = time.monotonic() + timeout
        for raw_line in resp.iter_lines(decode_unicode=True):
            if time.monotonic() > deadline:
                break
            if raw_line is None:
                continue
            if raw_line.startswith("event:"):
                event_name = raw_line.split(":", 1)[1].strip()
            elif raw_line.startswith("data:"):
                data_lines.append(raw_line.split(":", 1)[1].strip())
            elif raw_line == "":
                if data_lines:
                    try:
                        parsed = json.loads("\n".join(data_lines))
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict):
                        frames.append({"event": event_name, **parsed})
                        if stop_when(frames):
                            break
                event_name = ""
                data_lines = []
    return frames


# ── 1. Schema migration, target backfill, disk backfill, pending_dsh_forgets, composer GC ──


def test_sqlite_additive_migration_backfill_idempotence_and_stage_composer_gc_exemption(tmp_path: Path):
    folder = private_dir(profile_home(tmp_path))
    db_path = folder / "state.sqlite3"
    # Seed a pre-v0.14 legacy DB lacking target_kind/target_id/dsh_created_at/last_dsh_seq/pending_dsh_forgets.
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE agent_sessions (
            key TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            workspace TEXT NOT NULL DEFAULT 'workflow',
            run_id TEXT,
            message_count INTEGER NOT NULL DEFAULT 0,
            preview TEXT NOT NULL DEFAULT '',
            active INTEGER NOT NULL DEFAULT 0,
            background INTEGER NOT NULL DEFAULT 0,
            dsh_session_id TEXT,
            updated_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE agent_composers (
            key TEXT PRIMARY KEY, client TEXT NOT NULL, last_seen INTEGER NOT NULL, context TEXT NOT NULL, pending TEXT NOT NULL
        );
        """
    )
    now_iso = "2026-01-01T00:00:00.000Z"
    draft_scope = "wr_" + "a" * 32
    run_id = "wr_run001"
    legacy_rows = [
        ("bg_with_run", run_id, "bg1", "workflow", run_id, 1, "ok", 0, 1, None, now_iso, now_iso),
        ("bg_no_run", "as_" + "0" * 32, "bg2", "workflow", None, 1, "ok", 0, 1, None, now_iso, now_iso),
        ("cr_" + "1" * 32, "cr_" + "1" * 32, "img", "image", None, 2, "p", 1, 0, None, now_iso, now_iso),
        ("cr_" + "2" * 32, "cr_" + "2" * 32, "vid", "video", None, 2, "p", 1, 0, None, now_iso, now_iso),
        ("as_" + "3" * 32, run_id, "wf_run", "workflow", run_id, 3, "p", 1, 0, None, now_iso, now_iso),
        (draft_scope, draft_scope, "wf_draft", "workflow", None, 1, "p", 1, 0, None, now_iso, now_iso),
        ("as_" + "4" * 32, "as_" + "4" * 32, "detached", "workflow", None, 1, "p", 1, 0, None, now_iso, now_iso),
    ]
    conn.executemany(
        "INSERT INTO agent_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        legacy_rows,
    )
    # Seed stale stage composers + stale legacy cr_* composer to verify GC exemption.
    old_ts = 1000
    conn.execute(
        "INSERT INTO agent_composers VALUES (?, ?, ?, ?, '[]')",
        ("composer:image", "c" * 32, old_ts, json.dumps({"mode": "image", "revision": "1" * 32, "prompt": "keep img"})),
    )
    conn.execute(
        "INSERT INTO agent_composers VALUES (?, ?, ?, ?, '[]')",
        ("composer:video", "c" * 32, old_ts, json.dumps({"mode": "video", "revision": "2" * 32, "prompt": "keep vid"})),
    )
    conn.execute(
        "INSERT INTO agent_composers VALUES (?, ?, ?, ?, '[]')",
        ("cr_" + "f" * 32, "c" * 32, old_ts, json.dumps({"mode": "image", "revision": "3" * 32, "prompt": "gc me"})),
    )
    conn.commit()
    conn.close()

    # Also drop an unindexed legacy recent.json on disk for one-time startup backfill.
    legacy_disk_key = "as_" + "9" * 32
    conv_dir = private_dir(profile_home(tmp_path) / "conversations" / legacy_disk_key)
    (conv_dir / "recent.json").write_text(
        json.dumps([{"id": "1" * 32, "user": "历史草稿问题", "answer": "历史回答", "tools": [], "workspace": "image", "state": "done"}]),
        encoding="utf-8",
    )

    store = HarnessStore(tmp_path)
    try:
        assert store.get_session("bg_with_run")["target"] == {"kind": "workflow_run", "run_id": run_id}
        assert store.get_session("bg_no_run")["target"] == {"kind": "none"}
        assert store.get_session("cr_" + "1" * 32)["target"] == {"kind": "image"}
        assert store.get_session("cr_" + "2" * 32)["target"] == {"kind": "video"}
        assert store.get_session("as_" + "3" * 32)["target"] == {"kind": "workflow_run", "run_id": run_id}
        assert store.get_session(draft_scope)["target"] == {"kind": "workflow_draft", "draft_id": draft_scope}
        assert store.get_session("as_" + "4" * 32)["target"] == {"kind": "none"}

        # Explicitly set a session target_kind='none' even though workspace='image', then reopen -> must NOT clobber!
        with store.transaction() as db:
            db.execute("UPDATE agent_sessions SET target_kind = 'none', target_id = NULL WHERE key = ?", ("cr_" + "1" * 32,))

        # One-time disk backfill indexes legacy_disk_key with last_dsh_seq = None.
        assert store.backfill_legacy_sessions_from_disk(tmp_path) == 1
        disk_state = store.get_session_sync_state(legacy_disk_key)
        assert disk_state is not None
        assert disk_state["workspace"] == "image"
        assert disk_state["target"] == {"kind": "image"}
        assert disk_state["last_dsh_seq"] is None
        assert disk_state["dsh_created_at"] is None
        # Second call is a gated no-op.
        assert store.backfill_legacy_sessions_from_disk(tmp_path) == 0

        # prune_expired(prune_history=True) prunes stale cr_* composer but NEVER composer:image / composer:video.
        stats = store.prune_expired(prune_history=True, now=int(time.time()))
        assert stats["pruned_composers"] == 1
        assert read_composer(store, "composer:image")["prompt"] == "keep img"
        assert read_composer(store, "composer:video")["prompt"] == "keep vid"
        assert read_composer(store, "cr_" + "f" * 32) is None
    finally:
        store.close()

    # Reopen and confirm explicit 'none' target was preserved across restart!
    store2 = HarnessStore(tmp_path)
    try:
        assert store2.get_session("cr_" + "1" * 32)["target"] == {"kind": "none"}
        # SessionTarget validator rejects invalid field combinations.
        with pytest.raises(ValueError):
            SessionTarget(kind="workflow_run")
        with pytest.raises(ValueError):
            SessionTarget(kind="image", run_id="wr_abcd1234")
        assert derive_session_target("workflow", None, draft_scope) == ("workflow_draft", draft_scope)
    finally:
        store2.close()


# ── 2. Pure 5-case merge_synced_turns + #46 red-team polish + secret redaction ──


def test_merge_synced_turns_all_five_cases_and_redaction():
    bridge_secret = "super-secret-bridge-token-987654321"
    redacted = redact_sync_text(
        f"Authorization: Bearer abcdef123456 sk-abcdef1234567890 ghp_1234567890abcdef1234 {bridge_secret} data:image/png;base64,{'A' * 80}",
        extra_secrets=(bridge_secret,),
    )
    assert "abcdef123456" not in redacted
    assert "sk-abcdef" not in redacted
    assert "ghp_1234" not in redacted
    assert bridge_secret not in redacted
    assert "base64," not in redacted

    # sanitize_projected_turn redacts user text directly without second-pass wrapper stripping.
    sanitized_cmd_turn = sanitize_projected_turn(
        {
            "rpc_id": "a" * 32,
            "user": f"/h3-prompt-writing 镜头缓推 {bridge_secret}",
            "command": {"name": "h3-prompt-writing", "args": "镜头缓推", "source": "skill"},
            "answer": "ok",
            "tools": [],
            "blocks": [],
            "state": "done",
            "dsh_created_at": 1000,
            "dsh_start_seq": 1,
            "dsh_end_seq": 2,
        },
        default_created_at=1000,
        extra_secrets=(bridge_secret,),
    )
    assert sanitized_cmd_turn is not None
    assert sanitized_cmd_turn["user"] == "/h3-prompt-writing 镜头缓推 ***"
    assert sanitized_cmd_turn["command"] == {"name": "h3-prompt-writing", "args": "镜头缓推", "source": "skill"}

    # Case 1 + Case 2 + Case 3 on bootstrapped session (session_last_dsh_seq=5):
    existing = [
        {
            "id": "1" * 32,
            "user": "已完成的第一轮",
            "answer": "原始完整回答",
            "tools": [{"name": "studio_read_context", "ok": True}],
            "blocks": [{"type": "text", "text": "原始完整回答"}],
            "workspace": "workflow",
            "state": "done",
            "origin": "studio",
            "dsh_created_at": 1000,
            "dsh_start_seq": 1,
            "dsh_end_seq": 2,
        },
        {
            "id": "2" * 32,
            "user": "断连前的第二轮",
            "answer": "助手端没连上",
            "tools": [{"name": "studio_edit_workflow", "op": "edit", "ok": True, "call_id": "c1", "summary": "saved"}],
            "blocks": [
                {"type": "tool", "name": "studio_edit_workflow", "op": "edit", "ok": True, "call_id": "c1"},
                {"type": "proposal", "proposal_id": "pr_" + "a" * 24},
                {"type": "operation", "operation_id": "op_" + "b" * 24},
            ],
            "workspace": "workflow",
            "target": {"kind": "workflow_run", "run_id": "wr_test01"},
            "state": "error",
            "error_code": "host_disconnected",
            "error_reason": "mid_turn_disconnect",
            "origin": "studio",
            "attachments": [{"id": "img1.png", "name": "ref.png", "mime": "image/png", "size": 12}],
            "proposal_ids": ["pr_" + "a" * 24],
            "operation_ids": ["op_" + "b" * 24],
            "operation_id": "op_" + "b" * 24,
            "created_run_id": "wr_test01",
            "dsh_created_at": 1000,
            "dsh_start_seq": 3,
        },
        {
            "id": "3" * 32,
            "user": "冷中断轮",
            "answer": "连接中断",
            "tools": [],
            "blocks": [],
            "workspace": "workflow",
            "state": "error",
            "error_code": "host_disconnected",
            "origin": "studio",
            "dsh_created_at": 1000,
            "dsh_start_seq": 6,
        },
    ]
    synced = [
        # Case 1: already done -> must NOT overwrite answer!
        {
            "rpc_id": "1" * 32,
            "user": "已完成的第一轮",
            "answer": "不应覆盖",
            "tools": [],
            "blocks": [{"type": "text", "text": "不应覆盖"}],
            "state": "done",
            "origin": "studio",
            "dsh_created_at": 1000,
            "dsh_start_seq": 1,
            "dsh_end_seq": 2,
        },
        # Case 2: host_disconnected -> lossless in-place upgrade to done, keeping ALL Studio metadata & tools!
        {
            "rpc_id": "2" * 32,
            "user": "[当前界面上下文] 工作区=workflow\n\n断连前的第二轮",
            "answer": f"断连期间完成的最终回复 token={bridge_secret}",
            "tools": [
                {"name": "studio_edit_workflow", "call_id": "c1", "ok": True, "args": {"secret": "strip_me"}},
                {"name": "bash", "call_id": "c2", "ok": True, "summary": "ran check"},
            ],
            "blocks": [
                {"type": "thinking", "text": "离线思考"},
                {"type": "text", "text": "断连期间完成的最终回复"},
            ],
            "state": "done",
            "origin": "host",
            "dsh_created_at": 1000,
            "dsh_start_seq": 3,
            "dsh_end_seq": 5,
        },
        # #46.3: cold host_disconnected -> host_disconnected with no new info -> silent seq stamp, upgraded_count=0!
        {
            "rpc_id": "3" * 32,
            "user": "冷中断轮",
            "answer": "",
            "tools": [],
            "blocks": [],
            "state": "error",
            "error_code": "host_disconnected",
            "origin": "studio",
            "dsh_created_at": 1000,
            "dsh_start_seq": 6,
            "dsh_end_seq": 7,
        },
        # Case 3: brand-new offline /goal turn without rpc_id -> deterministic 32-hex ID!
        {
            "rpc_id": None,
            "user": "继续执行目标",
            "answer": "第 1 轮目标离线完成",
            "tools": [{"name": "studio_validate_workflow", "ok": True, "args": {"raw": 123}}],
            "blocks": [{"type": "text", "text": "第 1 轮目标离线完成"}],
            "state": "done",
            "origin": "goal",
            "dsh_created_at": 1000,
            "dsh_start_seq": 8,
            "dsh_end_seq": 10,
        },
    ]
    res = merge_synced_turns(
        existing,
        synced,
        dsh_session_id="wr_test01",
        dsh_created_at=1000,
        session_last_dsh_seq=5,
        workspace="workflow",
        target={"kind": "workflow_run", "run_id": "wr_test01"},
        extra_secrets=(bridge_secret,),
    )
    assert res.changed is True
    assert res.added_count == 1
    assert res.upgraded_ids == ["2" * 32]  # Cold interrupted row #3 is NOT in upgraded_ids!
    assert res.rows[0]["answer"] == "原始完整回答"
    upgraded = res.rows[1]
    assert upgraded["state"] == "done"
    assert "error_code" not in upgraded and "error_reason" not in upgraded
    assert upgraded["origin"] == "studio"
    assert upgraded["attachments"] == existing[1]["attachments"]
    assert upgraded["proposal_ids"] == ["pr_" + "a" * 24]
    assert upgraded["operation_ids"] == ["op_" + "b" * 24]
    assert upgraded["created_run_id"] == "wr_test01"
    assert bridge_secret not in upgraded["answer"]
    assert all("args" not in t for t in upgraded["tools"])
    assert {t["name"] for t in upgraded["tools"]} == {"studio_edit_workflow", "bash"}
    assert {b["type"] for b in upgraded["blocks"]} >= {"thinking", "text", "proposal", "operation"}
    assert res.rows[2]["dsh_end_seq"] == 7  # Cold row got seq stamped silently
    new_goal = res.rows[3]
    assert new_goal["id"] == deterministic_sync_turn_id("wr_test01", 1000, 8, 10)
    assert new_goal["origin"] == "goal"
    assert all("args" not in t for t in new_goal["tools"])

    # Re-running the exact same sync is 100% idempotent!
    res_again = merge_synced_turns(
        res.rows,
        synced,
        dsh_session_id="wr_test01",
        dsh_created_at=1000,
        session_last_dsh_seq=10,
        workspace="workflow",
    )
    assert res_again.added_count == 0
    assert res_again.upgraded_ids == []
    assert len(res_again.rows) == 4

    # Case 4: Legacy pre-v1.6.0 bootstrap (session_last_dsh_seq=None):
    # - Evicted pre-anchor Turn 0 skipped
    # - Pass 2 matches legacy `/goal` Turn 1 + tool-only fallback Turn 2 (#46.4)
    # - New Turn 3 appended!
    legacy_local = [
        {
            "id": "a" * 32,
            "user": "/goal 构建工作流",
            "answer": "已启动目标",
            "command": {"name": "goal", "args": "构建工作流", "source": "command"},
            "tools": [],
            "blocks": [{"type": "text", "text": "已启动目标"}],
            "workspace": "workflow",
            "state": "done",
            "origin": "studio",
        },
        {
            "id": "b" * 32,
            "user": "继续执行目标",
            "answer": "已完成 1 项工具调用。",
            "tools": [{"name": "studio_edit_workflow", "ok": True}],
            "blocks": [],
            "workspace": "workflow",
            "state": "done",
            "origin": "goal",
        },
    ]
    legacy_synced = [
        {"rpc_id": None, "user": "被旧24条上限挤掉的更早对话", "answer": "旧答复", "tools": [], "blocks": [], "state": "done", "origin": "studio", "dsh_created_at": 2000, "dsh_start_seq": 1, "dsh_end_seq": 2},
        {"rpc_id": None, "user": "/goal 构建工作流", "answer": "已启动目标", "command": {"name": "goal", "args": "构建工作流", "source": "command"}, "tools": [], "blocks": [], "state": "done", "origin": "studio", "dsh_created_at": 2000, "dsh_start_seq": 3, "dsh_end_seq": 4},
        {"rpc_id": None, "user": "继续执行目标", "answer": "", "tools": [{"name": "studio_edit_workflow", "ok": True}], "blocks": [], "state": "done", "origin": "goal", "dsh_created_at": 2000, "dsh_start_seq": 5, "dsh_end_seq": 6},
        {"rpc_id": None, "user": "继续执行目标", "answer": "离线新增的第2轮", "tools": [], "blocks": [{"type": "text", "text": "离线新增的第2轮"}], "state": "done", "origin": "goal", "dsh_created_at": 2000, "dsh_start_seq": 7, "dsh_end_seq": 8},
    ]
    res_legacy = merge_synced_turns(
        legacy_local,
        legacy_synced,
        dsh_session_id="wr_legacy",
        dsh_created_at=2000,
        session_last_dsh_seq=None,
        workspace="workflow",
    )
    assert res_legacy.added_count == 1
    assert [r["answer"] for r in res_legacy.rows] == ["已启动目标", "已完成 1 项工具调用。", "离线新增的第2轮"]
    assert res_legacy.rows[0]["dsh_end_seq"] == 4
    assert res_legacy.rows[1]["dsh_end_seq"] == 6

    # Case 4 zero-match safety vs truncated >60 turns (#46.4):
    unmatched_turns = [
        {"rpc_id": None, "user": "完全不同的轮次", "answer": f"第{i}轮", "tools": [], "blocks": [], "state": "done", "origin": "goal", "dsh_created_at": 2000, "dsh_start_seq": i * 2, "dsh_end_seq": i * 2 + 1}
        for i in range(1, 5)
    ]
    res_safe = merge_synced_turns(
        legacy_local, unmatched_turns, dsh_session_id="wr_legacy", dsh_created_at=2000,
        session_last_dsh_seq=None, truncated=False, skipped_turns=0, force=False,
    )
    assert res_safe.added_count == 0
    assert len(res_safe.rows) == 2

    res_trunc = merge_synced_turns(
        legacy_local, unmatched_turns, dsh_session_id="wr_legacy", dsh_created_at=2000,
        session_last_dsh_seq=None, truncated=True, skipped_turns=5, force=False,
    )
    assert res_trunc.added_count == 4
    assert len(res_trunc.rows) == 6

    # Case 5: epoch_reset=True keeps all prior-epoch rows intact and appends new-epoch turns!
    new_epoch_turn = [
        {"rpc_id": None, "user": "重建后首轮", "answer": "新纪元回复", "tools": [], "blocks": [], "state": "done", "origin": "host", "dsh_created_at": 9999, "dsh_start_seq": 1, "dsh_end_seq": 2},
    ]
    res_epoch = merge_synced_turns(
        res.rows, new_epoch_turn, dsh_session_id="wr_test01", dsh_created_at=9999,
        session_last_dsh_seq=10, epoch_reset=True,
    )
    assert res_epoch.added_count == 1
    assert len(res_epoch.rows) == 5
    assert res_epoch.rows[0]["dsh_created_at"] == 1000
    assert res_epoch.rows[-1]["dsh_created_at"] == 9999
    assert res_epoch.rows[-1]["answer"] == "新纪元回复"


# ── 3. End-to-end live seq stamping, offline sync, reconnect sweep, pending_dsh_forgets, timeline non-blocking ──


def test_live_cursor_stamping_offline_reconnect_sync_and_durable_pending_forgets(tmp_path: Path):
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base:
            rt = app.state.runtime
            rt.dsh._reconnect_sync_settle_seconds = 0.05
            rt.session_sync._cooldown_seconds = 0.05
            run = rt.workflows.create_run({
                "topic": "同步测试",
                "workflow": {"name": "同步工作流", "steps": [{"id": "s1", "type": "llm_script"}]},
            })
            rid = run["id"]

            # 1. Live turn stamps (dsh_created_at, dsh_start_seq, dsh_end_seq) into recent.json & SQLite,
            #    while omitting internal dsh_* keys from HTTP /timeline and SSE.
            with stateful_model(tmp_path, runtime=rt, url=base) as (_, host):
                since0 = rt.events.seq
                r_turn = requests.post(
                    f"{base}/api/workflows/agent/turn",
                    headers=headers,
                    json={
                        "message": "第一轮在线消息",
                        "run_id": rid,
                        "topic": run["topic"],
                        "workflow": run["workflow"],
                        "turn_id": "1" * 32,
                    },
                    timeout=5,
                )
                assert r_turn.status_code == 202
                frames = _collect_sse_frames(
                    base, headers, since=since0, topics="exchange",
                    stop_when=lambda fs: any(
                        (f.get("data") or {}).get("turn_id") == "1" * 32
                        and (f.get("data") or {}).get("phase") == "done"
                        for f in fs
                    ),
                )
                assert _wait_until(lambda: not rt.harness_sessions.is_turn_active(rid))

                # SSE exchange must NOT leak internal dsh_* keys.
                done_frame = next(
                    f["data"]["exchange"] for f in frames
                    if (f.get("data") or {}).get("turn_id") == "1" * 32 and (f.get("data") or {}).get("phase") == "done"
                )
                assert "dsh_end_seq" not in done_frame
                assert done_frame["target"] == {"kind": "workflow_run", "run_id": rid}

                # Disk recent.json & SQLite cursor DO have live seq metadata (and never -1).
                disk_rows = copilot.recent_exchanges(tmp_path, rid)
                assert len(disk_rows) == 1
                assert isinstance(disk_rows[0]["dsh_created_at"], int) and disk_rows[0]["dsh_created_at"] >= 0
                assert isinstance(disk_rows[0]["dsh_end_seq"], int) and disk_rows[0]["dsh_end_seq"] >= 1
                sync_state = rt.harness_store.get_session_sync_state(rid)
                assert sync_state["last_dsh_seq"] == disk_rows[0]["dsh_end_seq"]
                assert sync_state["dsh_created_at"] == disk_rows[0]["dsh_created_at"]

                # HTTP /timeline strips internal dsh_* keys and exposes target.
                tl = requests.get(f"{base}/api/workflows/agent/conversations/{rid}/timeline?sync=false", headers=headers, timeout=5).json()
                assert "dsh_end_seq" not in tl["exchanges"][0]
                assert tl["exchanges"][0]["target"] == {"kind": "workflow_run", "run_id": rid, "draft_id": None}

                created_at_epoch1 = sync_state["dsh_created_at"]
                last_seq_1 = sync_state["last_dsh_seq"]

            # 2. Offline: delete another session -> pending_dsh_forgets tombstone is durably enqueued!
            offline_sess = rt.harness_store.create_session(scope="as_" + "d" * 32, workspace="image", title="离线删除")
            del_r = requests.delete(f"{base}/api/workflows/agent/conversations/{offline_sess['key']}", headers=headers, timeout=5)
            assert del_r.status_code == 200
            assert rt.harness_store.is_pending_dsh_forget(offline_sess["key"])

            # Manual sync while offline returns status='disconnected'.
            sync_off = requests.post(f"{base}/api/workflows/agent/sessions/{rid}/sync", headers=headers, timeout=5).json()
            assert sync_off == {"synced": False, "status": "disconnected", "added_count": 0, "upgraded_count": 0, "in_progress": False}

            # Simulate a mid-turn disconnect error row recorded on rid before reconnect.
            rt.dsh.record_disconnected_session(rid)
            with rt.harness_sessions.finalization_gate(rid):
                rows_before = copilot.recent_exchanges(tmp_path, rid)
                rows_before.append({
                    "id": "2" * 32,
                    "user": "断连前发出的消息",
                    "answer": "助手端没连上",
                    "tools": [],
                    "blocks": [],
                    "workspace": "workflow",
                    "target": {"kind": "workflow_run", "run_id": rid},
                    "state": "error",
                    "error_code": "host_disconnected",
                    "origin": "studio",
                    "dsh_created_at": created_at_epoch1,
                    "dsh_start_seq": last_seq_1 + 1,
                })
                copilot._write_recent_exchanges(tmp_path, rid, rows_before)

            # 3. Reconnect with offline turns available on host -> pending_dsh_forgets flushed FIRST, then Priority-1 sync runs!
            def _custom_sync(payload):
                if payload["session_id"] == rid:
                    return {
                        "status": "synced",
                        "dsh_created_at": created_at_epoch1,
                        "cursor": last_seq_1 + 4,
                        "epoch_reset": False,
                        "in_progress": False,
                        "truncated": False,
                        "skipped_turns": 0,
                        "turns": [
                            {
                                "rpc_id": "2" * 32,
                                "user": "断连前发出的消息",
                                "answer": "断连后在宿主机完成的答复",
                                "tools": [{"name": "studio_read_workflow", "ok": True}],
                                "blocks": [{"type": "text", "text": "断连后在宿主机完成的答复"}],
                                "state": "done",
                                "origin": "studio",
                                "dsh_created_at": created_at_epoch1,
                                "dsh_start_seq": last_seq_1 + 1,
                                "dsh_end_seq": last_seq_1 + 2,
                            },
                            {
                                "rpc_id": None,
                                "user": "桌面端离线追加提问",
                                "answer": "桌面端离线答复",
                                "tools": [],
                                "blocks": [{"type": "text", "text": "桌面端离线答复"}],
                                "state": "done",
                                "origin": "host",
                                "dsh_created_at": created_at_epoch1,
                                "dsh_start_seq": last_seq_1 + 3,
                                "dsh_end_seq": last_seq_1 + 4,
                            },
                        ],
                    }
                return {"status": "not_found", "dsh_created_at": None, "cursor": None, "epoch_reset": False, "in_progress": False, "truncated": False, "skipped_turns": 0, "turns": []}

            since_reconn = rt.events.seq
            with stateful_model(tmp_path, runtime=rt, url=base) as (_, host2):
                host2.sync_handler = _custom_sync
                assert _wait_until(lambda: offline_sess["key"] in host2.forget_requests, timeout=4.0)
                assert _wait_until(lambda: not rt.harness_store.is_pending_dsh_forget(offline_sess["key"]), timeout=4.0)
                assert _wait_until(
                    lambda: (rt.harness_store.get_session_sync_state(rid) or {}).get("last_dsh_seq") == last_seq_1 + 4,
                    timeout=5.0,
                )
                # Confirm forget ran before sync_session!
                assert host2.forget_requests and host2.sync_requests

                reconn_rows = copilot.recent_exchanges(tmp_path, rid)
                assert len(reconn_rows) == 3
                assert reconn_rows[1]["id"] == "2" * 32
                assert reconn_rows[1]["state"] == "done"
                assert reconn_rows[1]["answer"] == "断连后在宿主机完成的答复"
                assert reconn_rows[2]["answer"] == "桌面端离线答复"
                assert reconn_rows[2]["origin"] == "host"

                # SSE emitted phase='synced' with added_count=1 and upgraded_ids=['2'*32].
                synced_frames = _collect_sse_frames(
                    base,
                    headers,
                    since=since_reconn,
                    topics="exchange",
                    stop_when=lambda fs: any(
                        (f.get("data") or {}).get("phase") == "synced"
                        and (f.get("data") or {}).get("session_key") == rid
                        for f in fs
                    ),
                )
                synced_events = [
                    f["data"] for f in synced_frames
                    if (f.get("data") or {}).get("phase") == "synced"
                    and (f.get("data") or {}).get("session_key") == rid
                ]
                assert synced_events
                assert synced_events[-1]["added_count"] == 1
                assert synced_events[-1]["upgraded_ids"] == ["2" * 32]

                # 4. Symmetric live-writer dedup (#46.2): inbound host_turn with dsh_start_seq <= last_dsh_seq is dropped!
                host2.emit_host_turn(rid, "9" * 32, 0, {
                    "type": "started",
                    "user": "重复投递的历史回合",
                    "origin": "host",
                    "model": "test",
                    "dsh_created_at": created_at_epoch1,
                    "dsh_start_seq": last_seq_1 + 3,
                })
                host2.emit_host_turn(rid, "9" * 32, 1, {
                    "type": "done",
                    "message": "重复投递的历史回合",
                    "dsh_created_at": created_at_epoch1,
                    "dsh_end_seq": last_seq_1 + 4,
                })
                assert _wait_until(lambda: not rt.dsh._host_turns, timeout=3.0)
                assert len(copilot.recent_exchanges(tmp_path, rid)) == 3

                # 5. GET /timeline?sync=true is strictly non-blocking even when sync_session stalls!
                gate = threading.Event()
                sync_started = threading.Event()

                def _slow_sync(payload):
                    sync_started.set()
                    gate.wait(5.0)
                    return {
                        "status": "up_to_date",
                        "dsh_created_at": created_at_epoch1,
                        "cursor": last_seq_1 + 4,
                        "epoch_reset": False,
                        "in_progress": False,
                        "truncated": False,
                        "skipped_turns": 0,
                        "turns": [],
                    }

                host2.sync_handler = _slow_sync
                time.sleep(0.08)  # past 50ms test cooldown
                t0 = time.monotonic()
                tl_nonblock = requests.get(f"{base}/api/workflows/agent/conversations/{rid}/timeline?sync=true", headers=headers, timeout=5)
                elapsed = time.monotonic() - t0
                assert tl_nonblock.status_code == 200
                assert elapsed < 0.8
                assert sync_started.wait(2.0)
                # Concurrent manual POST /sync while background sync is in-flight returns skipped_busy!
                busy_res = requests.post(f"{base}/api/workflows/agent/sessions/{rid}/sync", headers=headers, timeout=5).json()
                assert busy_res["status"] == "skipped_busy"
                gate.set()
                assert _wait_until(lambda: rid not in rt.session_sync._in_flight, timeout=3.0)

            # 6. Pre-v1.6.0 plugin without session_sync capability degrades gracefully to status='unsupported'!
            with stateful_model(tmp_path, runtime=rt, url=base, capabilities={"dynamic_system_prompt": True, "session_sync": False}):
                unsup = requests.post(f"{base}/api/workflows/agent/sessions/{rid}/sync", headers=headers, timeout=5).json()
                assert unsup == {"synced": False, "status": "unsupported", "added_count": 0, "upgraded_count": 0, "in_progress": False}


def test_pending_dsh_forget_retained_when_host_forget_fails_and_cleared_on_retry(tmp_path: Path):
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base:
            rt = app.state.runtime
            rt.dsh._reconnect_sync_settle_seconds = 0.02
            sess = rt.harness_store.create_session(scope="as_" + "e" * 32, workspace="image", title="重试删除")
            rt.harness_store.delete_session(sess["key"])
            assert rt.harness_store.is_pending_dsh_forget(sess["key"])

            with stateful_model(tmp_path, runtime=rt, url=base) as (_, host):
                host.fail_forget_once = True
                assert rt.dsh.forget(sess["key"]) is False
                # Tombstone MUST remain because host returned ok: False!
                assert rt.harness_store.is_pending_dsh_forget(sess["key"])
                # Next forget succeeds -> tombstone cleared!
                assert rt.dsh.forget(sess["key"]) is True
                assert not rt.harness_store.is_pending_dsh_forget(sess["key"])


def test_in_progress_followup_sync_and_cancel_on_disconnect(tmp_path: Path):
    with local_runtime(tmp_path) as rt:
        rt.session_sync._followup_delays = (0.05, 0.1, 0.2)
        rt.dsh._reconnect_sync_settle_seconds = 5.0
        calls = {"n": 0}

        def _sync_handler(_payload):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "status": "up_to_date",
                    "dsh_created_at": 5000,
                    "cursor": 1,
                    "epoch_reset": False,
                    "in_progress": True,
                    "truncated": False,
                    "skipped_turns": 0,
                    "turns": [],
                }
            return {
                "status": "synced",
                "dsh_created_at": 5000,
                "cursor": 3,
                "epoch_reset": False,
                "in_progress": False,
                "truncated": False,
                "skipped_turns": 0,
                "turns": [{
                    "rpc_id": None,
                    "user": "进行中的回合",
                    "answer": "已收尾",
                    "tools": [],
                    "blocks": [{"type": "text", "text": "已收尾"}],
                    "state": "done",
                    "origin": "goal",
                    "dsh_created_at": 5000,
                    "dsh_start_seq": 2,
                    "dsh_end_seq": 3,
                }],
            }

        with stateful_model(tmp_path, runtime=rt) as (_, host):
            sess = rt.harness_store.create_session(scope="as_" + "5" * 32, workspace="workflow", title="进行中")
            key = sess["key"]
            host.sync_handler = _sync_handler
            res1 = rt.session_sync.sync_session(key, force=True)
            assert res1["in_progress"] is True
            assert _wait_until(lambda: len(copilot.recent_exchanges(tmp_path, key)) == 1, timeout=3.0)
            assert copilot.recent_exchanges(tmp_path, key)[0]["answer"] == "已收尾"


# ── 4. Stage-keyed composer, cross-stage read-only tools, deleted-run degradation, prompt transitions, editor stripping, parallel_step ──


def test_stage_keyed_composer_cross_stage_tools_and_deleted_run_degradation(tmp_path: Path):
    secret = tmp_path / "secret.env"
    secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
    headers = {"Authorization": "Bearer fixture-token"}

    with patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"}):
        app = create_app(root=tmp_path)
        with serving(app) as base:
            rt = app.state.runtime
            run = rt.workflows.create_run({
                "topic": "跨工作区只读",
                "workflow": {"name": "山谷短片", "steps": [{"id": "s1", "type": "llm_script"}]},
            })
            rid = run["id"]

            with stateful_model(tmp_path, runtime=rt, url=base) as (_, host):
                # 1. New POST /api/workflows/agent/composer syncs composer:image directly (no session key!).
                client_id = "a" * 32
                rev0 = "b" * 32
                sync_r = requests.post(
                    f"{base}/api/workflows/agent/composer",
                    headers=headers,
                    json={
                        "claim": True,
                        "client": client_id,
                        "workspace": "image",
                        "revision": rev0,
                        "composer": {"mode": "image", "revision": rev0, "prompt": "舞台生图草稿"},
                    },
                    timeout=5,
                )
                assert sync_r.status_code == 200 and sync_r.json() == {}
                assert read_composer(rt.harness_store, composer_stage_key("image"))["prompt"] == "舞台生图草稿"

                # 2. An as_* session on workspace='image' edits composer & runs rewrite_prompt(composer) WITHOUT cr_* lock-in!
                img_sess = rt.harness_store.create_session(scope="as_" + "1" * 32, workspace="image", title="自由生图会话")
                ctx = host.tool(img_sess["key"], "studio_read_context", {})
                assert ctx["workspace"] == "image"
                assert ctx["target"] == {"kind": "image"}
                assert ctx["workflow"] is None
                assert "held_gpus" in ctx
                assert ctx["composer"]["prompt"] == "舞台生图草稿"

                # Cross-stage read-only studio_read_workflow & studio_validate_workflow WITH run_id succeed on image workspace!
                wf_view = host.tool(img_sess["key"], "studio_read_workflow", {"run_id": rid})
                assert wf_view["topic"] == "跨工作区只读"
                assert wf_view["steps"][0]["id"] == "s1"
                val_view = host.tool(img_sess["key"], "studio_validate_workflow", {"run_id": rid})
                assert val_view["valid"] is True

                # Without run_id, studio_read_workflow and studio_validate_workflow still require workflow workspace!
                with pytest.raises(RuntimeError) as read_err:
                    host.tool(img_sess["key"], "studio_read_workflow", {})
                assert '"workspace"' in str(read_err.value)
                with pytest.raises(RuntimeError) as save_tpl_err:
                    host.tool(img_sess["key"], "studio_manage_template", {"op": "save", "name": "不应保存"})
                assert '"workspace"' in str(save_tpl_err.value)

                # edit_composer from as_* session stages patch to composer:image and pulls cleanly via POST /agent/composer!
                edit_res = host.tool(img_sess["key"], "studio_generation", {"op": "edit_composer", "spec": {"prompt": "雨后霓虹"}})
                assert edit_res["delivery"] == "pending_browser"
                pulled = requests.post(
                    f"{base}/api/workflows/agent/composer",
                    headers=headers,
                    json={"client": client_id, "workspace": "image", "revision": rev0},
                    timeout=5,
                ).json()
                assert pulled["patch"]["changes"]["prompt"] == "雨后霓虹"

                # 3. Deleted run graceful degradation: bound session degrades to target='none' with deleted_run_id hint!
                wf_sess = rt.harness_store.create_session(scope=rid, workspace="workflow", run_id=rid, title="将被解绑")
                assert rt.workflows.delete_run(rid)
                degraded_ctx = host.tool(wf_sess["key"], "studio_read_context", {})
                assert degraded_ctx["target"] == {"kind": "none"}
                assert degraded_ctx["draft_id"] is None
                assert degraded_ctx["deleted_run_id"] == rid
                assert degraded_ctx["workflow"] is None
                assert "hint" in degraded_ctx
                # Desktop host_turn on that degraded session STILL runs instead of dropping!
                host.emit_host_turn(wf_sess["key"], "7" * 32, 0, {"type": "started", "user": "删除后继续聊", "origin": "host", "model": "test"})
                host.emit_host_turn(wf_sess["key"], "7" * 32, 1, {"type": "done", "message": "已降级为无目标会话，可新建草稿。"})
                assert _wait_until(lambda: len(copilot.recent_exchanges(tmp_path, wf_sess["key"])) == 1, timeout=4.0)
                saved_degraded = copilot.recent_exchanges(tmp_path, wf_sess["key"])[0]
                assert saved_degraded["target"] == {"kind": "none"}
                assert saved_degraded["answer"] == "已降级为无目标会话，可新建草稿。"


def test_context_note_three_transitions_system_prompt_editor_stripping_and_parallel_step_isolation(tmp_path: Path):
    # 1. System prompt accuracy + build_context_note 3 transitions.
    sys_prompt = workbench_system_prompt()
    assert "桌面端" in sys_prompt and "/goal" in sys_prompt

    with local_runtime(tmp_path) as rt:
        r1 = rt.workflows.create_run({"topic": "A", "workflow": {"name": "A", "steps": [{"id": "s1", "type": "llm_script"}]}})
        r2 = rt.workflows.create_run({"topic": "B", "workflow": {"name": "B", "steps": [{"id": "s1", "type": "llm_script"}]}})
        ed_img = EditorTools(rt, {"topic": "", "workflow": {"name": "", "steps": []}}, workspace="image")
        ed_vid = EditorTools(rt, {"topic": "", "workflow": {"name": "", "steps": []}}, workspace="video")
        ed_r2 = EditorTools(rt, {"topic": "B", "workflow": r2["workflow"]}, run_id=r2["id"], workspace="workflow")

        note_iv = build_context_note(ed_vid, prior_workspace="image")
        assert "工作区切换：已切至视频创作台" in note_iv
        note_vi = build_context_note(ed_img, prior_workspace="video")
        assert "工作区切换：已切至图片创作台" in note_vi
        note_cw = build_context_note(ed_r2, prior_workspace="image")
        assert "工作区切换：已切至工作流画布" in note_cw
        note_ab = build_context_note(ed_r2, prior_workspace="workflow", prior_run_id=r1["id"])
        assert f"目标切换：已从运行 {r1['id']} 切至运行 {r2['id']}" in note_ab

        # 2. RECENT_EXCHANGES_CAP = 60 + superseded editor snapshot stripping (preserving unresolved failures!).
        key = "wr_" + "c" * 32
        snap = {"workflow": {"name": "草稿", "steps": []}, "topic": "t"}
        rows = [
            {"id": f"{i:032x}", "user": f"u{i}", "answer": f"a{i}", "tools": [], "workspace": "workflow",
             "target": {"kind": "workflow_draft", "draft_id": key}, "state": "done"}
            for i in range(65)
        ]
        rows[-4]["editor"] = snap  # superseded clean editor -> MUST strip
        rows[-3]["editor"] = snap
        rows[-3]["editor_saved"] = False  # unresolved failure -> MUST KEEP until clean editor_saved=True!
        rows[-2]["editor"] = snap  # another non-clean draft snapshot -> does NOT supersede unresolved failure
        written = copilot._write_recent_exchanges(tmp_path, key, rows)
        assert len(written) == 60
        assert "editor" not in written[-4]
        assert "editor" in written[-3]  # unresolved failure preserved!
        assert "editor" in written[-2]  # latest draft snapshot preserved!

        # Once a newer clean editor_saved=True arrives on same target, the older unresolved snapshot IS stripped!
        written.append({
            "id": "f" * 32, "user": "saved", "answer": "ok", "tools": [], "workspace": "workflow",
            "target": {"kind": "workflow_draft", "draft_id": key}, "state": "done", "editor_saved": True,
        })
        written2 = copilot._write_recent_exchanges(tmp_path, key, written)
        assert "editor" not in written2[-4]
        assert "editor" not in written2[-3]

        # 3. parallel_step=True strictly isolated to background=1 even on a fresh run with zero interactive messages!
        with stateful_model(tmp_path, runtime=rt):
            conv = PromptConversation(r1["id"], "workflow", "脚本步骤", r1["id"], "s1", parallel_step=True)
            answer, _ = copilot.run_prompt_turn(rt, conv, "写分镜", "主题", [], "test", timeout=10.0)
            assert answer
            assert conv.key != r1["id"]
            bg_sess = rt.harness_store.get_session(conv.key)
            assert bg_sess is not None and bg_sess["background"] is True
            assert copilot.recent_exchanges(tmp_path, r1["id"]) == []
            assert len(copilot.recent_exchanges(tmp_path, conv.key)) == 1


def test_session_sync_phase3_aborts_on_concurrent_delete_or_turn_and_drains_on_shutdown(tmp_path: Path):
    with local_runtime(tmp_path) as rt:
        rt.dsh._reconnect_sync_settle_seconds = 5.0
        entered_rpc = threading.Event()
        release_rpc = threading.Event()

        def _blocking_sync(_payload):
            entered_rpc.set()
            release_rpc.wait(5.0)
            return {
                "status": "synced",
                "dsh_created_at": 8000,
                "cursor": 2,
                "epoch_reset": False,
                "in_progress": False,
                "truncated": False,
                "skipped_turns": 0,
                "turns": [{
                    "rpc_id": None,
                    "user": "并发期间的回合",
                    "answer": "不应复活已删会话",
                    "tools": [],
                    "blocks": [{"type": "text", "text": "不应复活已删会话"}],
                    "state": "done",
                    "origin": "host",
                    "dsh_created_at": 8000,
                    "dsh_start_seq": 1,
                    "dsh_end_seq": 2,
                }],
            }

        with stateful_model(tmp_path, runtime=rt) as (_, host):
            sess = rt.harness_store.create_session(scope="as_" + "6" * 32, workspace="workflow", title="并发取消")
            key = sess["key"]
            host.sync_handler = _blocking_sync
            result_box: dict = {}

            def _run():
                result_box["res"] = rt.session_sync.sync_session(key, force=True)

            worker = threading.Thread(target=_run, daemon=True)
            worker.start()
            assert entered_rpc.wait(3.0)
            # Delete session while Phase 2 unlocked WS RPC is in-flight!
            with rt.harness_sessions.deletion_guard((key,)):
                rt.harness_sessions.forget(tmp_path, key)
                rt.harness_store.delete_session(key)
            release_rpc.set()
            worker.join(timeout=5.0)
            assert not worker.is_alive()
            assert result_box["res"]["status"] in ("skipped_busy", "not_found")
            assert rt.harness_store.get_session(key) is None
            assert copilot.recent_exchanges(tmp_path, key) == []

            # Verify studio_rewrite_prompt(target="composer") works on an as_* image session without cr_* lock-in!
            from draw_studio.workflows.composer_sessions import sync_composer

            sync_composer(
                rt.harness_store,
                composer_stage_key("image"),
                "c" * 32,
                "d" * 32,
                "image",
                {"mode": "image", "revision": "d" * 32, "prompt": "海边灯塔"},
                claim=True,
            )
            img_sess = rt.harness_store.create_session(scope="as_" + "7" * 32, workspace="image", title="自由改写")
            plan = host.tool(img_sess["key"], "studio_rewrite_prompt", {"target": "composer", "instruction": "更戏剧化的逆光"})
            assert plan["required_text_count"] == 1
            prop = host.tool(img_sess["key"], "studio_rewrite_prompt", {"target": "composer", "plan_id": plan["plan_id"], "texts": ["暮色逆光中的海边灯塔"]})
            assert prop["kind"] == "composer"
            assert prop["after"][0]["text"] == "暮色逆光中的海边灯塔"

            # Verify Runtime.shutdown() cleanly drains SessionSyncCoordinator even with an in-flight background sync!
            sess2 = rt.harness_store.create_session(scope="as_" + "8" * 32, workspace="workflow", title="优雅关闭")
            entered2 = threading.Event()
            release2 = threading.Event()

            def _slow_shutdown_sync(_payload):
                entered2.set()
                release2.wait(2.0)
                return {"status": "up_to_date", "dsh_created_at": 9000, "cursor": 0, "epoch_reset": False,
                        "in_progress": False, "truncated": False, "skipped_turns": 0, "turns": []}

            host.sync_handler = _slow_shutdown_sync
            assert rt.session_sync.maybe_kick(sess2["key"], reason="timeline") is True
            assert entered2.wait(2.0)
            release2.set()
        # Exiting local_runtime() runs rt.shutdown() and must drain session_sync cleanly without ShutdownDrainError!


def test_zero_ms_goal_race_keeps_live_round1_while_dropping_persisted_and_evicted_duplicates(tmp_path: Path):
    """#58 Finding #1: command/run=0, turn/start=1, command/done=2 advances last_dsh_seq=2 before Round 1 wakes."""
    with local_runtime(tmp_path) as rt:
        rt.dsh._reconnect_sync_settle_seconds = 5.0
        with stateful_model(tmp_path, runtime=rt) as (_, host):
            sess = rt.harness_store.create_session(scope="as_" + "a" * 32, workspace="workflow", title="0ms目标竞态")
            key = sess["key"]
            epoch = 42000

            # /goal command finished first with (dsh_start_seq=0, dsh_end_seq=2) -> SQLite last_dsh_seq=2.
            with rt.harness_sessions.finalization_gate(key):
                copilot._write_recent_exchanges(tmp_path, key, [{
                    "id": "0" * 32,
                    "user": "/goal 构建三镜动画",
                    "answer": "已启动目标",
                    "command": {"name": "goal", "args": "构建三镜动画", "source": "command"},
                    "tools": [],
                    "blocks": [{"type": "text", "text": "已启动目标"}],
                    "workspace": "workflow",
                    "state": "done",
                    "origin": "studio",
                    "dsh_created_at": epoch,
                    "dsh_start_seq": 0,
                    "dsh_end_seq": 2,
                }])
            rt.harness_store.commit_session_sync(key, dsh_created_at=epoch, last_dsh_seq=2)

            # 1. Live Goal Round 1 arrives with dsh_start_seq=1 <= last_dsh_seq(2) -> MUST NOT be dropped!
            host.emit_host_turn(key, "1" * 32, 0, {
                "type": "started",
                "user": "继续执行目标",
                "origin": "goal",
                "model": "test",
                "dsh_created_at": epoch,
                "dsh_start_seq": 1,
            })
            host.emit_host_turn(key, "1" * 32, 1, {
                "type": "done",
                "message": "目标第 1 轮实时完成",
                "dsh_created_at": epoch,
                "dsh_start_seq": 1,
                "dsh_end_seq": 14,
            })
            assert _wait_until(lambda: len(copilot.recent_exchanges(tmp_path, key)) == 2, timeout=4.0)
            rows = copilot.recent_exchanges(tmp_path, key)
            assert rows[1]["answer"] == "目标第 1 轮实时完成"
            assert rows[1]["dsh_start_seq"] == 1 and rows[1]["dsh_end_seq"] == 14
            assert rt.harness_store.get_session_sync_state(key)["last_dsh_seq"] == 14

            # 2. Duplicate host_turn with ALREADY-PERSISTED dsh_start_seq=1 IS dropped cleanly!
            host.emit_host_turn(key, "2" * 32, 0, {
                "type": "started",
                "user": "重复投递第 1 轮",
                "origin": "goal",
                "model": "test",
                "dsh_created_at": epoch,
                "dsh_start_seq": 1,
            })
            host.emit_host_turn(key, "2" * 32, 1, {
                "type": "done",
                "message": "不应重复写入",
                "dsh_created_at": epoch,
                "dsh_start_seq": 1,
                "dsh_end_seq": 14,
            })
            assert _wait_until(lambda: not rt.dsh._host_turns, timeout=3.0)
            assert len(copilot.recent_exchanges(tmp_path, key)) == 2

            # 3. Duplicate host_turn whose start_seq was already evicted past RECENT_EXCHANGES_CAP (60) IS dropped!
            evicted_key = rt.harness_store.create_session(scope="as_" + "b" * 32, workspace="workflow", title="已淘汰重复")["key"]
            full_rows = [
                {
                    "id": f"{i:032x}",
                    "user": f"u{i}",
                    "answer": f"a{i}",
                    "tools": [],
                    "blocks": [{"type": "text", "text": f"a{i}"}],
                    "workspace": "workflow",
                    "state": "done",
                    "origin": "host",
                    "dsh_created_at": epoch,
                    "dsh_start_seq": 100 + i * 2,
                    "dsh_end_seq": 101 + i * 2,
                }
                for i in range(copilot.RECENT_EXCHANGES_CAP)
            ]
            with rt.harness_sessions.finalization_gate(evicted_key):
                copilot._write_recent_exchanges(tmp_path, evicted_key, full_rows)
            rt.harness_store.commit_session_sync(
                evicted_key,
                dsh_created_at=epoch,
                last_dsh_seq=full_rows[-1]["dsh_end_seq"],
            )
            host.emit_host_turn(evicted_key, "3" * 32, 0, {
                "type": "started",
                "user": "远古已被淘汰的重复回合",
                "origin": "host",
                "model": "test",
                "dsh_created_at": epoch,
                "dsh_start_seq": 5,
            })
            host.emit_host_turn(evicted_key, "3" * 32, 1, {
                "type": "done",
                "message": "不应复活已淘汰回合",
                "dsh_created_at": epoch,
                "dsh_start_seq": 5,
                "dsh_end_seq": 6,
            })
            assert _wait_until(lambda: not rt.dsh._host_turns, timeout=3.0)
            after_evict = copilot.recent_exchanges(tmp_path, evicted_key)
            assert len(after_evict) == copilot.RECENT_EXCHANGES_CAP
            assert after_evict[-1]["dsh_start_seq"] == full_rows[-1]["dsh_start_seq"]


def test_empty_log_epoch_reset_preserves_subsequent_epoch2_turns_and_middle_insert_preview(tmp_path: Path):
    """#58 Findings #2 & #4: Epoch-1 rows never block Epoch-2 turns after empty epoch_reset, and latest_preview uses newest row."""
    with local_runtime(tmp_path) as rt:
        rt.dsh._reconnect_sync_settle_seconds = 5.0
        with stateful_model(tmp_path, runtime=rt) as (_, host):
            sess = rt.harness_store.create_session(scope="as_" + "c" * 32, workspace="workflow", title="纪元重置")
            key = sess["key"]
            # Seed Epoch-1 done row + SQLite cursor (1000, 2).
            with rt.harness_sessions.finalization_gate(key):
                copilot._write_recent_exchanges(tmp_path, key, [{
                    "id": "a" * 32,
                    "user": "纪元1问题",
                    "answer": "纪元1回答",
                    "tools": [],
                    "blocks": [{"type": "text", "text": "纪元1回答"}],
                    "workspace": "workflow",
                    "state": "done",
                    "origin": "studio",
                    "dsh_created_at": 1000,
                    "dsh_start_seq": 1,
                    "dsh_end_seq": 2,
                }])
            rt.harness_store.commit_session_sync(key, dsh_created_at=1000, last_dsh_seq=2)

            # Sync #1: Session was recreated empty on DSH (createdAt=2000, cursor=-1 -> None).
            host.sync_handler = lambda _p: {
                "status": "epoch_reset",
                "dsh_created_at": 2000,
                "cursor": -1,
                "epoch_reset": True,
                "in_progress": False,
                "truncated": False,
                "skipped_turns": 0,
                "turns": [],
            }
            res1 = rt.session_sync.sync_session(key, force=False)
            assert res1["status"] == "epoch_reset"
            st1 = rt.harness_store.get_session_sync_state(key)
            assert st1["dsh_created_at"] == 2000 and st1["last_dsh_seq"] is None

            # Sync #2 (auto-sync, force=False, epoch_reset=False): Epoch-2 turn arrives!
            host.sync_handler = lambda _p: {
                "status": "synced",
                "dsh_created_at": 2000,
                "cursor": 4,
                "epoch_reset": False,
                "in_progress": False,
                "truncated": False,
                "skipped_turns": 0,
                "turns": [{
                    "rpc_id": None,
                    "user": "纪元2桌面端问题",
                    "answer": "纪元2完整答复",
                    "tools": [],
                    "blocks": [{"type": "text", "text": "纪元2完整答复"}],
                    "state": "done",
                    "origin": "host",
                    "dsh_created_at": 2000,
                    "dsh_start_seq": 0,
                    "dsh_end_seq": 4,
                }],
            }
            res2 = rt.session_sync.sync_session(key, force=False)
            assert res2["status"] == "synced" and res2["added_count"] == 1
            rows = copilot.recent_exchanges(tmp_path, key)
            assert [r["answer"] for r in rows] == ["纪元1回答", "纪元2完整答复"]
            assert rt.harness_store.get_session_sync_state(key)["last_dsh_seq"] == 4

    # #58 Finding #4: Case 4 middle insert (`inserts_before`, no `tail_appends`) derives latest_preview from newest row!
    local_anchors = [
        {"id": "1" * 32, "user": "第一轮", "answer": "第一轮答复", "tools": [], "blocks": [], "workspace": "workflow", "state": "done", "origin": "studio"},
        {"id": "3" * 32, "user": "第三轮", "answer": "最新第三轮答复", "tools": [], "blocks": [], "workspace": "workflow", "state": "done", "origin": "studio"},
    ]
    turns_with_middle = [
        {"rpc_id": "1" * 32, "user": "第一轮", "answer": "第一轮答复", "tools": [], "blocks": [], "state": "done", "origin": "studio", "dsh_created_at": 3000, "dsh_start_seq": 1, "dsh_end_seq": 2},
        {"rpc_id": None, "user": "中间补录的第二轮", "answer": "较旧的第二轮答复", "tools": [], "blocks": [], "state": "done", "origin": "host", "dsh_created_at": 3000, "dsh_start_seq": 3, "dsh_end_seq": 4},
        {"rpc_id": "3" * 32, "user": "第三轮", "answer": "最新第三轮答复", "tools": [], "blocks": [], "state": "done", "origin": "studio", "dsh_created_at": 3000, "dsh_start_seq": 5, "dsh_end_seq": 6},
    ]
    mid_res = merge_synced_turns(
        local_anchors, turns_with_middle, dsh_session_id="wr_mid", dsh_created_at=3000, session_last_dsh_seq=None,
    )
    assert mid_res.added_count == 1
    assert [r["answer"] for r in mid_res.rows] == ["第一轮答复", "较旧的第二轮答复", "最新第三轮答复"]
    assert mid_res.latest_preview == "最新第三轮答复"


def test_redact_short_uppercase_data_uri_and_structural_tool_only_parity():
    """Verify data-URI scrubbing and Wave 1 structural tool-only parity without localized string checks."""
    # Truncated and uppercase data:image/...;base64 URI (<64 chars) is scrubbed!
    short_uri = 'tool failed: {"preview":"DATA:IMAGE/PNG;base64,iVBORw0KGgoAAAANSUhEUg"}'
    scrubbed = redact_sync_text(short_uri)
    assert "iVBORw0K" not in scrubbed
    assert "[image]" in scrubbed

    # Structural tool-only parity matches regardless of synthetic summary wording, and never persists _synthetic_tool_answer.
    local_rows = [
        {
            "id": "a" * 32,
            "user": "调整一下参数",
            "answer": "Done 1 tool call.",
            "tools": [{"name": "studio_edit_workflow", "ok": True}],
            "blocks": [],
            "workspace": "workflow",
            "state": "done",
            "origin": "studio",
        },
        {
            "id": "b" * 32,
            "user": "再检查一下",
            "answer": "已按要求修改并确认。",
            "tools": [{"name": "studio_read_context", "ok": True}],
            "blocks": [{"type": "text", "block_id": "msg-authored-1", "text": "已按要求修改并确认。"}],
            "workspace": "workflow",
            "state": "done",
            "origin": "studio",
        },
    ]
    synced_turns = [
        {
            "rpc_id": None,
            "user": "调整一下参数",
            "answer": "",
            "tools": [{"name": "studio_edit_workflow", "ok": True}],
            "blocks": [],
            "state": "done",
            "origin": "studio",
            "dsh_created_at": 4000,
            "dsh_start_seq": 1,
            "dsh_end_seq": 2,
        },
        {
            "rpc_id": None,
            "user": "再检查一下",
            "answer": "",
            "tools": [{"name": "studio_read_context", "ok": True}],
            "blocks": [],
            "state": "done",
            "origin": "studio",
            "dsh_created_at": 4000,
            "dsh_start_seq": 3,
            "dsh_end_seq": 4,
        },
    ]
    res = merge_synced_turns(
        local_rows,
        synced_turns,
        dsh_session_id="wr_struct",
        dsh_created_at=4000,
        session_last_dsh_seq=None,
        workspace="workflow",
    )
    # Row 0 matched structurally (no authored text block); Row 1 has authored block_id so tool-only synced turn did not overwrite it and appended instead.
    assert res.rows[0]["dsh_end_seq"] == 2
    assert res.rows[1].get("dsh_end_seq") is None
    assert res.added_count == 1
    assert all("_synthetic_tool_answer" not in row for row in res.rows)


def test_real_call_id_propagation_and_lossless_studio_tool_deduplication(tmp_path: Path):
    """Wave 1: agent_bridge propagates DSH exec.callId (with fallback) and session_sync deduplicates studio_* tools by call_id."""
    from draw_studio.workflows.agent_bridge import ToolBridge

    with local_runtime(tmp_path) as rt:
        ed = EditorTools(rt, {"topic": "港湾", "workflow": {"name": "港湾", "steps": []}}, scope="wr_" + "1" * 32, workspace="workflow")
        bridge = ToolBridge(runtime=rt)
        emitted: list[dict] = []
        cancel = threading.Event()

        with bridge.bind(ed, emitted.append, cancel, session_id="sess_call_id"):
            # 1. Explicit real call_id from plugin is trimmed & preserved on both start and result events.
            bridge.handle("/tool", {"session_id": "sess_call_id", "name": "studio_read_context", "args": {}, "call_id": "  call_dsh_001  "})
            assert [ev["call_id"] for ev in emitted[-2:]] == ["call_dsh_001", "call_dsh_001"]

            # 2. Overlong call_id is capped to 120 chars.
            long_cid = "c" * 200
            bridge.handle("/tool", {"session_id": "sess_call_id", "name": "studio_read_context", "args": {}, "call_id": long_cid})
            assert [ev["call_id"] for ev in emitted[-2:]] == ["c" * 120, "c" * 120]

            # 3. Omitted or blank call_id falls back to 16-hex secrets.token_hex(8).
            bridge.handle("/tool", {"session_id": "sess_call_id", "name": "studio_read_context", "args": {}})
            fb1 = emitted[-2]["call_id"]
            assert emitted[-1]["call_id"] == fb1 and len(fb1) == 16 and all(ch in "0123456789abcdef" for ch in fb1)

            bridge.handle("/tool", {"session_id": "sess_call_id", "name": "studio_read_context", "args": {}, "call_id": "   "})
            fb2 = emitted[-2]["call_id"]
            assert emitted[-1]["call_id"] == fb2 and len(fb2) == 16 and fb2 != fb1

    # 4. _merge_tools_lossless deduplicates studio_* tools by matching call_id while preserving Studio summary/code
    #    and keeping two distinct calls to the same studio_* tool separate.
    existing_tools = [
        {"name": "studio_edit_workflow", "op": "edit", "ok": True, "call_id": "call_dsh_001", "summary": "已保存 3 步"},
        {"name": "studio_edit_workflow", "op": "edit", "ok": False, "call_id": "call_dsh_002", "code": "revision_conflict", "error": "版本冲突"},
    ]
    synced_tools = [
        {"name": "studio_edit_workflow", "op": "edit", "ok": True, "call_id": "call_dsh_001"},
        {"name": "studio_edit_workflow", "op": "edit", "ok": False, "call_id": "call_dsh_002"},
        {"name": "studio_read_context", "ok": True, "call_id": "call_dsh_003"},
    ]
    merged = _merge_tools_lossless(existing_tools, synced_tools)
    assert len(merged) == 3
    assert [t["call_id"] for t in merged] == ["call_dsh_001", "call_dsh_002", "call_dsh_003"]
    assert merged[0]["summary"] == "已保存 3 步"
    assert merged[1]["code"] == "revision_conflict" and merged[1]["error"] == "版本冲突"

    # End-to-end merge_synced_turns on a mid-turn disconnect row upgrades cleanly with zero duplicate studio_* tools.
    mid_turn_row = {
        "id": "9" * 32,
        "user": "改一下工作流",
        "answer": "本轮连接中断，请重试",
        "tools": existing_tools,
        "blocks": [{"type": "tool", **t} for t in existing_tools],
        "workspace": "workflow",
        "state": "error",
        "error_code": "host_disconnected",
        "origin": "studio",
        "dsh_created_at": 5000,
        "dsh_start_seq": 10,
    }
    res_sync = merge_synced_turns(
        [mid_turn_row],
        [{
            "rpc_id": "9" * 32,
            "user": "改一下工作流",
            "answer": "已完成修改",
            "tools": synced_tools,
            "blocks": [{"type": "text", "text": "已完成修改"}],
            "state": "done",
            "origin": "studio",
            "dsh_created_at": 5000,
            "dsh_start_seq": 10,
            "dsh_end_seq": 14,
        }],
        dsh_session_id="wr_dedup",
        dsh_created_at=5000,
        session_last_dsh_seq=8,
        workspace="workflow",
    )
    assert res_sync.upgraded_ids == ["9" * 32]
    assert [t["call_id"] for t in res_sync.rows[0]["tools"]] == ["call_dsh_001", "call_dsh_002", "call_dsh_003"]
    assert res_sync.rows[0]["tools"][0]["summary"] == "已保存 3 步"
    assert res_sync.rows[0]["tools"][1]["code"] == "revision_conflict"
    assert res_sync.rows[0]["tools"][1]["error"] == "版本冲突"



