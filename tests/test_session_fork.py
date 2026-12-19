"""Tests for PR 2 Global First-Class Immutable Sessions, SessionTarget lifecycle,
PATCH /target fail-closed offline rebind, draft->run promotion (zero fork),
DELETE /runs/{id} run_deletion_guard & detach-on-delete, and advisory v1.6.0 compat."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

from draw_studio.application import create_app
from draw_studio.workflows import copilot
from draw_studio.workflows.harness_errors import HarnessError
from draw_studio.workflows.harness_paths import private_dir, profile_home
from draw_studio.workflows.harness_store import HarnessStore
from tests.harness_fixture import local_runtime, patch_env, stateful_model
from tests.http_fixture import serving


def _wf(name: str = "模板工作流") -> dict:
    return {"name": name, "steps": [{"id": "s1", "type": "llm_script"}]}


def _clean_target(target: dict | None) -> dict | None:
    if not isinstance(target, dict):
        return target
    return {k: v for k, v in target.items() if v is not None}


def _png_bytes(size: tuple[int, int] = (8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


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
    timeout: float = 8.0,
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


class GlobalSessionDecouplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _app_env(self):
        secret = self.root / "secret.env"
        secret.write_text("password=fixture\ntoken=fixture-token\n", encoding="utf-8")
        return patch_env({"QP_SECRET": str(secret), "QP_DSH_ENABLED": "0"})

    def test_startup_drops_legacy_active_index_and_global_sessions_never_mutate_active(self):
        folder = private_dir(profile_home(self.root))
        db_path = folder / "state.sqlite3"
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
            CREATE UNIQUE INDEX idx_agent_sessions_scope_active
                ON agent_sessions (scope) WHERE active = 1;
            """
        )
        conn.execute(
            """INSERT INTO agent_sessions
               VALUES ('wr_legacy1', 'wr_legacy1', 'legacy', 'workflow', 'wr_legacy1', 1, 'hi', 1, 0, NULL,
                       '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"""
        )
        conn.commit()
        conn.close()

        store = HarnessStore(self.root)
        try:
            with store.transaction() as db:
                indexes = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='agent_sessions'"
                    ).fetchall()
                }
                cols = {row[1] for row in db.execute("PRAGMA table_info(agent_sessions)").fetchall()}
            self.assertNotIn("idx_agent_sessions_scope_active", indexes)
            self.assertNotIn("agent_sessions_scope", indexes)
            self.assertIn("active", cols)  # preserved non-destructively on disk
            # Legacy row keeps its untouched active column value; new sessions never flip active.
            self.assertTrue(store.get_session("wr_legacy1")["active"])
            s1 = store.create_session(target_kind="image", title="img")
            s2 = store.create_session(target_kind="video", title="vid")
            self.assertTrue(s1["key"].startswith("as_") and s2["key"].startswith("as_"))
            self.assertEqual(store.resolve_dsh_session_id(s1["key"]), s1["key"])
            self.assertFalse(s1["active"])
            self.assertFalse(s2["active"])
            self.assertTrue(store.get_session("wr_legacy1")["active"])
        finally:
            store.close()

    def test_turn1_auto_pin_never_drift_when_pinned_and_no_fork_on_second_run(self):
        headers = {"Authorization": "Bearer fixture-token"}
        with self._app_env():
            app = create_app(root=self.root)
            with serving(app) as base:
                rt = app.state.runtime
                run_a = rt.workflows.create_run({"topic": "运行A主题", "workflow": _wf("工作流A")})
                run_b = rt.workflows.create_run({"topic": "运行B主题", "workflow": _wf("工作流B")})
                rid_a, rid_b = run_a["id"], run_b["id"]

                # Legacy endpoints are permanently removed (404).
                self.assertEqual(
                    requests.post(f"{base}/api/workflows/agent/sessions/as_{'1'*32}/activate", headers=headers, json={}, timeout=5).status_code,
                    404,
                )
                self.assertEqual(
                    requests.post(
                        f"{base}/api/workflows/agent/conversations/as_{'1'*32}/composer",
                        headers=headers,
                        json={"client": "1" * 32, "workspace": "image", "revision": "2" * 32},
                        timeout=5,
                    ).status_code,
                    404,
                )

                # Create an unpinned global session (target=none).
                created = requests.post(
                    f"{base}/api/workflows/agent/sessions",
                    headers=headers,
                    json={"title": "全局新对话"},
                    timeout=5,
                )
                self.assertEqual(created.status_code, 200, created.text)
                sess = created.json()
                skey = sess["key"]
                self.assertTrue(skey.startswith("as_"))
                self.assertEqual(_clean_target(sess["target"]), {"kind": "none"})

                with stateful_model(self.root, runtime=rt, url=base) as (_, host):
                    # 1. Turn 1 Send with concrete target=workflow_run(A) atomically auto-pins & emits SSE session_updated!
                    since1 = rt.events.seq
                    t1_resp = requests.post(
                        f"{base}/api/workflows/agent/turn",
                        headers=headers,
                        json={
                            "message": 'USE_CREATIVE_TOOL ["studio_read_context",{}]',
                            "conversation_key": skey,
                            "target": {"kind": "workflow_run", "run_id": rid_a},
                        },
                        timeout=8,
                    )
                    self.assertEqual(t1_resp.status_code, 202, t1_resp.text)
                    t1_id = t1_resp.json()["turn_id"]
                    frames1 = _collect_sse_frames(
                        base,
                        headers,
                        since=since1,
                        topics="exchange",
                        stop_when=lambda fs: any(
                            (f.get("data") or {}).get("turn_id") == t1_id
                            and (f.get("data") or {}).get("phase") == "done"
                            for f in fs
                        ),
                    )
                    pin_events = [
                        f["data"]["session"]
                        for f in frames1
                        if (f.get("data") or {}).get("phase") == "session_updated"
                        and (f.get("data") or {}).get("session_key") == skey
                    ]
                    self.assertTrue(any(_clean_target(s["target"]) == {"kind": "workflow_run", "run_id": rid_a} for s in pin_events))
                    self.assertEqual(
                        rt.harness_store.get_session(skey)["target"],
                        {"kind": "workflow_run", "run_id": rid_a},
                    )
                    done1 = next(
                        f["data"]["result"]
                        for f in frames1
                        if (f.get("data") or {}).get("turn_id") == t1_id and (f.get("data") or {}).get("phase") == "done"
                    )
                    ctx1 = json.loads(done1["message"])
                    self.assertEqual(ctx1["run_id"], rid_a)
                    self.assertEqual(ctx1["target"], {"kind": "workflow_run", "run_id": rid_a})

                    # 2. Turn 2 sent while browser is on a DIFFERENT page (image OR run_b) MUST execute against pinned run_a!
                    for foreign_payload in (
                        {"workspace": "image", "target": {"kind": "image"}},
                        {"target": {"kind": "workflow_run", "run_id": rid_b}},
                    ):
                        since2 = rt.events.seq
                        t2_resp = requests.post(
                            f"{base}/api/workflows/agent/turn",
                            headers=headers,
                            json={
                                "message": 'USE_CREATIVE_TOOL ["studio_read_workflow",{}]',
                                "conversation_key": skey,
                                **foreign_payload,
                            },
                            timeout=8,
                        )
                        self.assertEqual(t2_resp.status_code, 202, t2_resp.text)
                        t2_id = t2_resp.json()["turn_id"]
                        frames2 = _collect_sse_frames(
                            base,
                            headers,
                            since=since2,
                            topics="exchange",
                            stop_when=lambda fs: any(
                                (f.get("data") or {}).get("turn_id") == t2_id
                                and (f.get("data") or {}).get("phase") == "done"
                                for f in fs
                            ),
                        )
                        done2 = next(
                            f["data"]["result"]
                            for f in frames2
                            if (f.get("data") or {}).get("turn_id") == t2_id and (f.get("data") or {}).get("phase") == "done"
                        )
                        wf_read = json.loads(done2["message"])
                        self.assertEqual(wf_read["topic"], "运行A主题")
                        self.assertEqual(
                            rt.harness_store.get_session(skey)["target"],
                            {"kind": "workflow_run", "run_id": rid_a},
                        )

                    # 3. studio_create_draft from an already-pinned run_a NEVER forks a DSH session!
                    fork_calls: list[str] = []
                    since3 = rt.events.seq
                    new_req = "c" * 32
                    with patch.object(rt.dsh, "fork_session", side_effect=lambda sid, **kw: fork_calls.append(sid) or "never"), \
                         patch.object(rt.dsh, "fork_session_info", side_effect=lambda sid, **kw: fork_calls.append(sid) or {"session_id": "never"}):
                        t3_resp = requests.post(
                            f"{base}/api/workflows/agent/turn",
                            headers=headers,
                            json={
                                "message": "USE_CREATIVE_TOOL " + json.dumps([
                                    "studio_create_draft",
                                    {"request_id": new_req, "topic": "第二版", "definition": _wf("工作流C")},
                                ]),
                                "conversation_key": skey,
                                "target": {"kind": "workflow_run", "run_id": rid_a},
                            },
                            timeout=8,
                        )
                        self.assertEqual(t3_resp.status_code, 202, t3_resp.text)
                        t3_id = t3_resp.json()["turn_id"]
                        frames3 = _collect_sse_frames(
                            base,
                            headers,
                            since=since3,
                            topics="exchange",
                            stop_when=lambda fs: any(
                                (f.get("data") or {}).get("turn_id") == t3_id
                                and (f.get("data") or {}).get("phase") == "done"
                                for f in fs
                            ),
                        )
                    self.assertEqual(fork_calls, [])
                    done3 = next(
                        f["data"]["result"]
                        for f in frames3
                        if (f.get("data") or {}).get("turn_id") == t3_id and (f.get("data") or {}).get("phase") == "done"
                    )
                    self.assertEqual(done3["created_run_id"], f"wr_{new_req}")
                    self.assertEqual(done3["open_run_id"], f"wr_{new_req}")
                    self.assertEqual(rt.harness_store.get_session(skey)["target"], {"kind": "workflow_run", "run_id": rid_a})
                    self.assertEqual(
                        rt.harness_store.list_sessions(target_kind="workflow_run", target_id=f"wr_{new_req}"),
                        [],
                    )

    def test_patch_target_validation_busy_fail_closed_offline_and_online_stop_sync_rebind(self):
        headers = {"Authorization": "Bearer fixture-token"}
        with self._app_env():
            app = create_app(root=self.root)
            with serving(app) as base:
                rt = app.state.runtime
                run_a = rt.workflows.create_run({"topic": "目标A", "workflow": _wf("工作流A")})
                rid_a = run_a["id"]
                draft_id = f"wr_{'d' * 32}"

                # Create an empty global session pinned to image.
                empty_sess = requests.post(
                    f"{base}/api/workflows/agent/sessions",
                    headers=headers,
                    json={"target": {"kind": "image"}, "title": "空会话"},
                    timeout=5,
                ).json()
                ekey = empty_sess["key"]

                # 1. Validation checks (extra="forbid", invalid target combos -> 400, missing run -> 404).
                for bad_body, expected_status, expected_code in (
                    ({"kind": "image", "run_id": rid_a}, 400, "invalid_argument"),
                    ({"kind": "none", "draft_id": draft_id}, 400, "invalid_argument"),
                    ({"kind": "workflow_draft"}, 400, "invalid_argument"),
                    ({"kind": "workflow_run"}, 400, "invalid_argument"),
                    ({"kind": "image", "extra_field": True}, 400, "invalid_argument"),
                    ({"kind": "workflow_run", "run_id": "wr_missing999"}, 404, "not_found"),
                ):
                    r = requests.patch(
                        f"{base}/api/workflows/agent/sessions/{ekey}/target",
                        headers=headers,
                        json=bad_body,
                        timeout=5,
                    )
                    self.assertEqual(r.status_code, expected_status, (bad_body, r.status_code, r.text))
                    self.assertEqual(r.json()["code"], expected_code)

                # Background session target cannot be mutated.
                bg = rt.harness_store.create_session(scope=rid_a, workspace="workflow", run_id=rid_a, background=True)
                r_bg = requests.patch(
                    f"{base}/api/workflows/agent/sessions/{bg['key']}/target",
                    headers=headers,
                    json={"kind": "image"},
                    timeout=5,
                )
                self.assertEqual(r_bg.status_code, 400)
                self.assertEqual(r_bg.json()["code"], "invalid_argument")

                # 2. Empty session allows OFFLINE rebind cleanly even when host is disconnected!
                self.assertFalse(rt.dsh.connected)
                since_empty = rt.events.seq
                r_empty = requests.patch(
                    f"{base}/api/workflows/agent/sessions/{ekey}/target",
                    headers=headers,
                    json={"kind": "workflow_run", "run_id": rid_a},
                    timeout=5,
                )
                self.assertEqual(r_empty.status_code, 200, r_empty.text)
                self.assertEqual(_clean_target(r_empty.json()["target"]), {"kind": "workflow_run", "run_id": rid_a})
                self.assertEqual(r_empty.json()["run_id"], rid_a)
                self.assertEqual(r_empty.json()["workflow_name"], "工作流A")
                empty_frames = _collect_sse_frames(
                    base,
                    headers,
                    since=since_empty,
                    topics="exchange",
                    stop_when=lambda fs: any(
                        (f.get("data") or {}).get("phase") == "session_updated"
                        and (f.get("data") or {}).get("session_key") == ekey
                        for f in fs
                    ),
                )
                self.assertTrue(any((f.get("data") or {}).get("phase") == "session_updated" for f in empty_frames))

                # 3. Active TurnLease rejects PATCH /target with 409 session_busy.
                lease = rt.harness_sessions.register_turn(ekey, "1" * 32, threading.Event(), target_run_id=rid_a)
                try:
                    r_busy = requests.patch(
                        f"{base}/api/workflows/agent/sessions/{ekey}/target",
                        headers=headers,
                        json={"kind": "video"},
                        timeout=5,
                    )
                    self.assertEqual(r_busy.status_code, 409)
                    self.assertEqual(r_busy.json()["code"], "session_busy")
                finally:
                    rt.harness_sessions.clear_turn(lease)

                # 4. Red-team Invariant #5: Non-empty pinned session fails closed with 503 host_disconnected when offline!
                copilot._remember(self.root, ekey, {"id": "1" * 32, "user": "首轮", "answer": "回答", "state": "done", "tools": []})
                rt.harness_store.touch_session(ekey, increment_count=True, preview="回答")
                r_off = requests.patch(
                    f"{base}/api/workflows/agent/sessions/{ekey}/target",
                    headers=headers,
                    json={"kind": "video"},
                    timeout=5,
                )
                self.assertEqual(r_off.status_code, 503, r_off.text)
                self.assertEqual(r_off.json()["code"], "host_disconnected")
                self.assertEqual(rt.harness_store.get_session(ekey)["target"], {"kind": "workflow_run", "run_id": rid_a})

                # No-op rebind to same target succeeds cleanly even offline.
                r_noop = requests.patch(
                    f"{base}/api/workflows/agent/sessions/{ekey}/target",
                    headers=headers,
                    json={"kind": "workflow_run", "run_id": rid_a},
                    timeout=5,
                )
                self.assertEqual(r_noop.status_code, 200)

                # 5. Online rebind on non-empty pinned session: disarms armed /goal via stop_if_active + runs bounded
                #    pre-rebind session_sync (capturing offline turn under old target) + updates SQLite + emits SSE!
                with stateful_model(self.root, runtime=rt, url=base) as (_, host):
                    host.armed_goals.add(ekey)
                    host.session_created_at[ekey] = 1700000000
                    host.session_turns[ekey] = [
                        {
                            "dsh_start_seq": 1,
                            "dsh_end_seq": 2,
                            "user": "离线完成的一轮",
                            "answer": "已按旧工作流执行完",
                            "origin": "goal",
                            "blocks": [{"type": "text", "text": "已按旧工作流执行完"}],
                        }
                    ]
                    since_rebind = rt.events.seq
                    r_on = requests.patch(
                        f"{base}/api/workflows/agent/sessions/{ekey}/target",
                        headers=headers,
                        json={"kind": "video"},
                        timeout=8,
                    )
                    self.assertEqual(r_on.status_code, 200, r_on.text)
                    rebound = r_on.json()
                    self.assertEqual(_clean_target(rebound["target"]), {"kind": "video"})
                    self.assertEqual(rebound["workspace"], "video")
                    self.assertIsNone(rebound["run_id"])
                    # Remote /goal was disarmed!
                    self.assertIn(ekey, host.paused_goals)
                    self.assertNotIn(ekey, host.armed_goals)
                    # Pre-rebind session_sync captured the missed turn under the OLD workflow_run target!
                    exchanges = copilot.recent_exchanges(self.root, ekey)
                    synced_turn = next(r for r in exchanges if r.get("user") == "离线完成的一轮")
                    self.assertEqual(synced_turn["target"], {"kind": "workflow_run", "run_id": rid_a})
                    self.assertEqual(len(host.sync_requests), 1)
                    rebind_frames = _collect_sse_frames(
                        base,
                        headers,
                        since=since_rebind,
                        topics="exchange",
                        stop_when=lambda fs: any(
                            (f.get("data") or {}).get("phase") == "session_updated"
                            and (f.get("data") or {}).get("session_key") == ekey
                            and _clean_target(((f.get("data") or {}).get("session") or {}).get("target")) == {"kind": "video"}
                            for f in fs
                        ),
                    )
                    self.assertTrue(rebind_frames)

                    # Live host turn on DSH also blocks PATCH /target with 409 session_busy.
                    with patch.object(rt.dsh, "has_active_turn_for_session", return_value=True):
                        r_host_busy = requests.patch(
                            f"{base}/api/workflows/agent/sessions/{ekey}/target",
                            headers=headers,
                            json={"kind": "image"},
                            timeout=5,
                        )
                        self.assertEqual(r_host_busy.status_code, 409)
                        self.assertEqual(r_host_busy.json()["code"], "session_busy")

                # 6. Advisory v1.5.0 plugin (without session_sync capability) connects cleanly AND allows online PATCH /target!
                with stateful_model(
                    self.root,
                    runtime=rt,
                    url=base,
                    plugin_version="1.5.0",
                    capabilities={"dynamic_system_prompt": True, "host_turn_stream": True, "session_sync": False},
                ) as (_, host15):
                    st = requests.get(f"{base}/api/workflows/agent/dsh", headers=headers, timeout=5).json()
                    self.assertTrue(st["connected"] and st["ready"] and st["plugin_outdated"])
                    self.assertEqual(st["min_plugin_version"], "1.6.0")
                    sync_res = requests.post(f"{base}/api/workflows/agent/sessions/{ekey}/sync", headers=headers, timeout=5).json()
                    self.assertEqual(sync_res["status"], "unsupported")
                    host15.armed_goals.add(ekey)
                    r_rebind15 = requests.patch(
                        f"{base}/api/workflows/agent/sessions/{ekey}/target",
                        headers=headers,
                        json={"kind": "image"},
                        timeout=5,
                    )
                    self.assertEqual(r_rebind15.status_code, 200, r_rebind15.text)
                    self.assertEqual(_clean_target(r_rebind15.json()["target"]), {"kind": "image"})
                    self.assertIn(ekey, host15.paused_goals)

    def test_create_run_promotes_draft_session_and_delete_run_detaches_with_guard(self):
        headers = {"Authorization": "Bearer fixture-token"}
        with self._app_env():
            app = create_app(root=self.root)
            with serving(app) as base:
                rt = app.state.runtime
                draft_hex = uuid.uuid4().hex
                draft_id = f"wr_{draft_hex}"
                # Create two sessions targeting the same unsaved draft.
                s1 = requests.post(
                    f"{base}/api/workflows/agent/sessions",
                    headers=headers,
                    json={"target": {"kind": "workflow_draft", "draft_id": draft_id}, "title": "草稿会话1"},
                    timeout=5,
                ).json()
                s2 = requests.post(
                    f"{base}/api/workflows/agent/sessions",
                    headers=headers,
                    json={"target": {"kind": "workflow_draft", "draft_id": draft_id}, "title": "草稿会话2"},
                    timeout=5,
                ).json()
                k1, k2 = s1["key"], s2["key"]

                # Simulate an active TurnLease on s1 during create_run -> its target_run_id must promote atomically!
                lease = rt.harness_sessions.register_turn(k1, "1" * 32, threading.Event(), has_worker=True)
                try:
                    since_prom = rt.events.seq
                    created_run = requests.post(
                        f"{base}/api/workflows/runs",
                        headers=headers,
                        json={"request_id": draft_hex, "topic": "已存草稿", "workflow": _wf("草稿升运行")},
                        timeout=5,
                    )
                    self.assertEqual(created_run.status_code, 201, created_run.text)
                    rid = created_run.json()["run"]["id"]
                    self.assertEqual(rid, draft_id)
                    self.assertEqual(lease.target_run_id, rid)
                    self.assertEqual(rt.harness_store.get_session(k1)["target"], {"kind": "workflow_run", "run_id": rid})
                    self.assertEqual(rt.harness_store.get_session(k2)["target"], {"kind": "workflow_run", "run_id": rid})

                    prom_frames = _collect_sse_frames(
                        base,
                        headers,
                        since=since_prom,
                        topics="exchange",
                        stop_when=lambda fs: {
                            (f.get("data") or {}).get("session_key")
                            for f in fs
                            if (f.get("data") or {}).get("phase") == "session_updated"
                        } >= {k1, k2},
                    )
                    self.assertTrue(prom_frames)

                    # While s1's promoted TurnLease targets rid, DELETE /runs/{rid} MUST fail with 409 session_busy!
                    r_del_busy = requests.delete(f"{base}/api/workflows/runs/{rid}", headers=headers, timeout=5)
                    self.assertEqual(r_del_busy.status_code, 409)
                    self.assertEqual(r_del_busy.json()["code"], "session_busy")
                    self.assertIsNotNone(rt.workflows.get_run(rid))
                finally:
                    rt.harness_sessions.clear_turn(lease)

                # Persist chat history + chat image on k1, a background step session, and a pending run proposal.
                raw_img = _png_bytes()
                with stateful_model(self.root, runtime=rt, url=base):
                    since_img = rt.events.seq
                    img_turn = requests.post(
                        f"{base}/api/workflows/agent/turn",
                        headers=headers,
                        json={
                            "message": "保存一张附图",
                            "conversation_key": k1,
                            "target": {"kind": "workflow_run", "run_id": rid},
                            "images": [{"name": "ref.png", "data_url": "data:image/png;base64," + base64.b64encode(raw_img).decode()}],
                        },
                        timeout=8,
                    )
                    self.assertEqual(img_turn.status_code, 202, img_turn.text)
                    img_tid = img_turn.json()["turn_id"]
                    _collect_sse_frames(
                        base,
                        headers,
                        since=since_img,
                        topics="exchange",
                        stop_when=lambda fs: any(
                            (f.get("data") or {}).get("turn_id") == img_tid
                            and (f.get("data") or {}).get("phase") == "done"
                            for f in fs
                        ),
                    )
                    self.assertTrue(_wait_until(lambda: not rt.harness_sessions.is_turn_active(k1)))
                img_id = copilot.recent_exchanges(self.root, k1)[-1]["attachments"][0]["id"]

                bg = rt.harness_store.create_session(scope=rid, workspace="workflow", run_id=rid, title="后台步", background=True)
                copilot._remember(self.root, bg["key"], {"id": "bg1", "user": "step", "answer": "ok", "state": "done", "tools": [], "background": True})
                prop_id = "pr_" + "a" * 24
                rt.harness_store.save_proposal({
                    "proposal_id": prop_id,
                    "scope_key": k1,
                    "kind": "shots",
                    "run_id": rid,
                    "step_id": "s1",
                    "status": "pending",
                    "target": {"run_id": rid, "step_id": "s1"},
                    "readset": [],
                    "references_used": [],
                    "model": "test",
                    "before": [],
                    "after": [],
                    "writeset": [],
                    "undo_id": None,
                    "created_at": int(time.time()),
                    "expires_at": int(time.time()) + 3600,
                })

                # DELETE /runs/{rid} deletes ONLY background=1 session, expires proposal, detaches k1/k2 to none,
                # preserves k1's chat history & images, and emits SSE session_updated!
                forgotten_dsh: list[str] = []
                since_del = rt.events.seq
                with patch.object(rt.dsh, "forget", side_effect=forgotten_dsh.append):
                    r_del = requests.delete(f"{base}/api/workflows/runs/{rid}", headers=headers, timeout=5)
                self.assertEqual(r_del.status_code, 200, r_del.text)
                self.assertEqual(forgotten_dsh, [bg["key"]])
                self.assertIsNone(rt.harness_store.get_session(bg["key"]))
                self.assertEqual(copilot.recent_exchanges(self.root, bg["key"]), [])
                self.assertTrue(rt.harness_store.is_pending_dsh_forget(bg["key"]))
                self.assertEqual(rt.harness_store.get_proposal(prop_id)["status"], "expired")

                for key in (k1, k2):
                    row = rt.harness_store.get_session(key)
                    self.assertIsNotNone(row)
                    self.assertEqual(row["target"], {"kind": "none"})
                    self.assertIsNone(row["run_id"])
                    self.assertFalse(rt.harness_store.is_pending_dsh_forget(key))

                # Chat history & image on detached session k1 remain intact!
                tl = requests.get(f"{base}/api/workflows/agent/conversations/{k1}/timeline", headers=headers, timeout=5).json()
                self.assertEqual(len(tl["exchanges"]), 1)
                img_resp = requests.get(f"{base}/api/workflows/agent/conversations/{k1}/images/{img_id}", headers=headers, timeout=5)
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.content, raw_img)

                del_frames = _collect_sse_frames(
                    base,
                    headers,
                    since=since_del,
                    topics="exchange,proposal",
                    stop_when=lambda fs: (
                        {
                            (f.get("data") or {}).get("session_key")
                            for f in fs
                            if f.get("topic") == "exchange" and (f.get("data") or {}).get("phase") == "session_updated"
                        } >= {k1, k2}
                        and any(
                            f.get("topic") == "proposal"
                            and (f.get("data") or {}).get("proposal_id") == prop_id
                            and (f.get("data") or {}).get("status") == "expired"
                            for f in fs
                        )
                    ),
                )
                self.assertTrue(del_frames)

    def test_create_run_with_explicit_draft_id_promotes_matching_sessions(self):
        headers = {"Authorization": "Bearer fixture-token"}
        with self._app_env():
            app = create_app(root=self.root)
            with serving(app) as base:
                rt = app.state.runtime
                draft_id = f"wr_{'e' * 32}"
                sess = requests.post(
                    f"{base}/api/workflows/agent/sessions",
                    headers=headers,
                    json={"target": {"kind": "workflow_draft", "draft_id": draft_id}, "title": "显式draft_id"},
                    timeout=5,
                ).json()
                r = requests.post(
                    f"{base}/api/workflows/runs",
                    headers=headers,
                    json={"draft_id": draft_id, "topic": "显式升级", "workflow": _wf("显式")},
                    timeout=5,
                )
                self.assertEqual(r.status_code, 201, r.text)
                new_rid = r.json()["run"]["id"]
                self.assertNotEqual(new_rid, draft_id)
                updated = rt.harness_store.get_session(sess["key"])
                self.assertEqual(updated["target"], {"kind": "workflow_run", "run_id": new_rid})
                self.assertEqual(updated["run_id"], new_rid)

    def test_dsh_bridge_fork_session_handles_success_rejection_and_event_loop_guard(self):
        with local_runtime(self.root) as rt:
            bridge = rt.dsh
            self.assertIsNone(bridge.fork_session("wr_disconnected"))

            with patch.object(type(bridge), "connected", new_callable=unittest.mock.PropertyMock, return_value=True):
                with patch.object(
                    bridge,
                    "_call_ws",
                    return_value={"ok": True, "data": {"session_id": "session-abc-123"}},
                ):
                    self.assertEqual(bridge.fork_session("wr_src"), "session-abc-123")

                with patch.object(
                    bridge,
                    "_call_ws",
                    side_effect=HarnessError("model_error", details={"reason": "unsupported"}),
                ):
                    self.assertIsNone(bridge.fork_session("wr_src"))

                async def call_on_loop():
                    bridge.fork_session("wr_src")

                with self.assertRaises(RuntimeError):
                    asyncio.run(call_on_loop())


if __name__ == "__main__":
    unittest.main()
