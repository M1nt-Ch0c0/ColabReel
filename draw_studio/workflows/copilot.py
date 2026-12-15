"""Drive workflow & composer assistant turns via the persistent dsh-web daemon."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import shutil
import threading
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from . import harness_paths
from .agent_tools import EditorTools, editor_revision
from .chat_images import prune_images, save_images
from .composer_sessions import stage_composer
from .harness_errors import HarnessError, host_disconnected_error
from .harness_telemetry import TurnTelemetry

DRAFT_KEY = re.compile(r"wr_[a-f0-9]{32}")
COMPOSER_KEY = re.compile(r"cr_[a-f0-9]{32}")
AGENT_SESSION_KEY = re.compile(r"as_[a-f0-9]{32}")
DRAFT_TTL_SECONDS = 7 * 86400
log = logging.getLogger(__name__)


def recent_exchanges(root, key):
    path = harness_paths.profile_home(root) / "conversations" / key / "recent.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a list of exchanges")
        return [{**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]}
                for row in rows[-24:] if isinstance(row, dict) and row.get("state") in {"done", "error", "stopped"}
                and all(isinstance(row.get(key), str) for key in ("id", "user", "answer"))
                and isinstance(row.get("tools"), list)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("Could not read workflow conversation history")
        return []


def _remember(root, key, exchange):
    directory = harness_paths.private_dir(harness_paths.profile_home(root) / "conversations") / key
    harness_paths.private_dir(directory)
    rows = [*recent_exchanges(root, key)[-23:], exchange]
    harness_paths.write_private(
        directory / "recent.json",
        json.dumps(rows, ensure_ascii=False),
    )
    prune_images(root, key, rows)


def _history(rows):
    return [msg for row in rows if row["state"] == "done" and not row.get("background")
            for msg in ({"role": "user", "text": row["user"][:3000]},
                        {"role": "assistant", "text": row["answer"][:3000]}) if msg["text"].strip()][-12:]


def _direct_history(rows):
    # Native DSH already owns past native turns. Only forward subsequent Studio-provider exchanges.
    rows = [row for row in rows if not row.get("background")]
    start = len(rows)
    while start and (rows[start - 1].get("direct") or rows[start - 1]["state"] != "done"):
        start -= 1
    return _history(rows[start:])


def _has_interactive_exchanges(root, key: str) -> bool:
    return any(not row.get("background") and "instructions" not in row for row in recent_exchanges(root, key))


@cache
def _workbench_skill(workflow: bool) -> str:
    folder = Path(__file__).with_name("skills") / "colabreel-workbench"
    skill = (folder / "SKILL.md").read_text(encoding="utf-8")
    section = (folder / ("workflow.md" if workflow else "composer.md")).read_text(encoding="utf-8")
    return f'<skill_content name="colabreel-workbench">\n{skill}\n{section}</skill_content>'


def _context_note(editor) -> str:
    parts = [f"工作区={editor.workspace}"]
    if editor.run_id:
        parts.append(f"运行={editor.run_id}")
    if editor.selected:
        parts.append(f"选中节点={editor.selected}")
    if editor.selected_shot:
        parts.append(f"选中镜头={editor.selected_shot}")
    # The plugin prepends this to the new DSH message, including on session reuse.
    return "，".join(parts) + "\n\n" + _workbench_skill(editor.workspace == "workflow")


class HarnessSessions:
    """Track active assistant turns and persisted conversation summaries."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active_turns: dict[str, tuple[str, threading.Event]] = {}
        self.prompt_exchanges: dict[str, dict] = {}
        self.shot_rewrites: Counter[str] = Counter()

    def register_turn(self, key: str, turn_id: str | None, cancel: threading.Event, exchange=None):
        with self.lock:
            if key in self.active_turns:
                raise HarnessError("busy")
            self.active_turns[key] = (turn_id or "", cancel)
            if exchange is not None:
                self.prompt_exchanges[key] = exchange

    @contextmanager
    def track_shot_rewrite(self, key: str):
        with self.lock:
            self.shot_rewrites[key] += 1
        try:
            yield
        finally:
            with self.lock:
                self.shot_rewrites[key] -= 1
                if not self.shot_rewrites[key]:
                    del self.shot_rewrites[key]

    def timeline_activity(self, key: str):
        with self.lock:
            return self.prompt_exchanges.get(key), key in self.active_turns or key in self.shot_rewrites

    def publish_exchange(self, key, exchange):
        with self.lock:
            self.prompt_exchanges[key] = exchange

    def clear_turn(self, key: str):
        with self.lock:
            self.active_turns.pop(key, None)
            self.prompt_exchanges.pop(key, None)

    def interrupt(self, key: str, turn_id: str) -> bool:
        with self.lock:
            entry = self.active_turns.get(key)
            if not entry or entry[0] != turn_id:
                return False
            entry[1].set()
        return True

    def is_turn_active(self, key: str) -> bool:
        with self.lock:
            return key in self.active_turns or key in self.shot_rewrites

    def active_keys(self) -> set[str]:
        with self.lock:
            return self.active_turns.keys() | self.shot_rewrites.keys()

    @contextmanager
    def deletion_guard(self, keys: Iterable[str]):
        """Serialize deletion against active turns; extended by W2-C with deletion reservations."""
        key_set = {k for k in keys if k}
        with self.lock:
            if any(k in self.active_turns or k in self.shot_rewrites for k in key_set):
                raise HarnessError("session_busy")
        yield

    def forget(self, root, key, *, expired=None, saved=None, on_forget=None):
        folder = harness_paths.profile_home(root) / "conversations" / key
        with self.lock:
            active = self.active_turns.get(key)
            if expired is not None and active:
                return
            if active:
                active[1].set()
        if expired is not None:
            try:
                last_active = max([folder.stat().st_mtime, *(p.stat().st_mtime for p in folder.iterdir())])
            except FileNotFoundError:
                return
            if last_active >= expired or saved(key):
                return
        if on_forget is not None:
            on_forget(key)
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)

    def prune_drafts(self, root, saved, *, ttl=DRAFT_TTL_SECONDS, on_forget=None):
        folder = harness_paths.profile_home(root) / "conversations"
        if not folder.is_dir():
            return
        cutoff = time.time() - ttl
        for pattern, regex in (("wr_*", DRAFT_KEY), ("cr_*", COMPOSER_KEY)):
            for draft in folder.glob(pattern):
                if regex.fullmatch(draft.name) and draft.is_dir():
                    self.forget(root, draft.name, expired=cutoff, saved=saved, on_forget=on_forget)

    def shutdown(self):
        with self.lock:
            for _tid, cancel in self.active_turns.values():
                cancel.set()


def _resolve_model_for_turn(runtime) -> tuple[str | None, str | None, str, tuple[str, ...]]:
    """Prefer connected host DSH active model; fall back to legacy Studio provider if configured."""
    dsh = getattr(runtime, "dsh", None)
    if dsh is None or not dsh.connected:
        raise host_disconnected_error()
    st = dsh.status(wait=False)
    dm = st.get("default_model") or {}
    if st.get("routable") and dm.get("provider") and dm.get("model"):
        return None, None, str(dm["model"]), ()
    llm = getattr(runtime.studio, "llm", None)
    if llm is not None:
        try:
            provider, model = llm.resolve()
            return f"studio-{provider.id}", model, model, (provider.key,)
        except ValueError:
            pass
    raise HarnessError("model_unconfigured")


def run_prompt_turn(runtime, conversation, guide, user, images, model, *, timeout, direct=None, native_provider=None):
    """Submit a writing request to the selected conversation and keep its answer for the caller."""
    store = runtime.harness_store
    if conversation.key:
        key = conversation.key
    else:
        key = store.prompt_session(conversation.scope, conversation.workspace, conversation.run_id)
        if conversation.parallel_step and (
            _has_interactive_exchanges(runtime.root, key)
            or runtime.harness_sessions.is_turn_active(key)
        ):
            key = store.background_session(
                conversation.scope, conversation.workspace, conversation.run_id, conversation.title
            )
    turn_id = secrets.token_hex(16)
    cancel = threading.Event() if conversation.cancel is None else conversation.cancel
    text = f"{conversation.title}\n\n{user}"
    row = {"id": turn_id, "user": text, "instructions": guide, "images": [label for label, _ in images],
           "answer": "", "tools": [], "state": "working"}
    if conversation.parallel_step:
        row["background"] = True
        if conversation.step_id:
            row["step_id"] = conversation.step_id
    if conversation.proposal_id:
        row["proposal_ids"] = [conversation.proposal_id]
    if direct:
        row["direct"] = True
    try:
        runtime.harness_sessions.register_turn(key, turn_id, cancel, row)
    except HarnessError as exc:
        if exc.code != "busy" or not conversation.parallel_step:
            raise
        # A native chat accepts one turn at a time. Keep simultaneous node turns in
        # separate chats under the same run without changing the selected chat.
        key = store.create_session(scope=conversation.scope, workspace=conversation.workspace,
                                   run_id=conversation.run_id, title=conversation.title,
                                   activate=False, background=True)["key"]
        runtime.harness_sessions.register_turn(key, turn_id, cancel, row)
    conversation.key = key
    try:
        rows = [] if conversation.parallel_step else recent_exchanges(runtime.root, key)
        prior = _history(rows)
        if cancel.is_set():
            raise HarnessError("turn_stopped", status=409)
        if direct:
            answer = direct(prior)
        else:
            snapshot = {"topic": "", "workflow": {"name": conversation.title, "steps": []}}
            editor = EditorTools(runtime, snapshot, selected=conversation.step_id, run_id=conversation.run_id,
                                 scope=key, workspace=conversation.workspace)
            editor.writing_only = True
            def on_event(event):
                nonlocal model
                if event["type"] == "session" and event.get("model"):
                    model = event["model"]
            answer = runtime.dsh.run_turn(editor, key, turn_id, text + "\n\n写作要求\n" + guide,
                                          prior, on_event, cancel, images=images, timeout_seconds=timeout,
                                          context_note="当前是提示词写作回合。使用随消息提供的素材和要求直接回复成稿。",
                                          local_history=_direct_history(rows), provider=native_provider,
                                          model=model if native_provider else None)
        if cancel.is_set():
            raise HarnessError("turn_stopped", status=409)
        if not isinstance(answer, str) or not answer.strip():
            raise HarnessError(
                "model_error",
                message="模型没有返回有效内容（可能不支持图片附件）" if images else "助手没有返回提示词",
            )
        finished = {**row, "answer": answer, "state": "done"}
        return answer, model
    except Exception as exc:
        stopped = cancel.is_set() or isinstance(exc, HarnessError) and exc.code == "turn_stopped"
        finished = {**row, "state": "stopped" if stopped else "error", "answer": str(exc)}
        if isinstance(exc, HarnessError):
            finished["error_code"] = exc.code
        if isinstance(exc, HarnessError) and exc.code == "turn_stopped":
            raise HarnessError("turn_stopped", status=409) from exc
        raise
    finally:
        try:
            _remember(runtime.root, key, finished)
            preview = (
                f"步骤「{conversation.title or conversation.step_id}」已完成"
                if conversation.parallel_step and finished["state"] == "done"
                else finished["answer"]
            )
            store.touch_session(
                key,
                scope=conversation.scope,
                workspace=conversation.workspace,
                run_id=conversation.run_id,
                title=conversation.title,
                preview=preview,
                increment_count=True,
                activate=False,
                background=bool(conversation.parallel_step and key != conversation.scope),
            )
        finally:
            runtime.harness_sessions.clear_turn(key)


async def turn_events(
    editor,
    prompt,
    base_revision,
    conversation_key=None,
    turn_id=None,
    history=(),
    *,
    session_scope=None,
    command=None,
    images=(),
):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    cancel, disconnected = threading.Event(), threading.Event()
    composer_lock = threading.Lock()
    composer_ready = False
    composer_staged = False

    def stage_composer_if_needed(*, from_worker=False):
        nonlocal composer_ready, composer_staged
        store = getattr(editor.runtime, "harness_store", None)
        if not (conversation_key and editor.composer_patch and store is not None):
            return None
        with composer_lock:
            if from_worker:
                composer_ready = True
                if composer_staged or not (getattr(editor, "composer_client", "") or disconnected.is_set()):
                    return None
            else:
                if composer_staged or not composer_ready:
                    return None
            composer_staged = True
        try:
            return stage_composer(store, conversation_key, editor.composer_patch)
        except Exception as exc:
            editor.runtime.log(f"后台同步创作台修改失败 ({type(exc).__name__})")
            return None

    def emit(event):
        if not disconnected.is_set():
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                disconnected.set()
                if not conversation_key:
                    cancel.set()

    def worker():
        tools_used = []
        live_tools = []
        live_questions = []
        runtime = editor.runtime
        exchange_id = turn_id or secrets.token_hex(16)
        session_key = conversation_key or ("once-" + secrets.token_hex(16))
        metrics = None
        editor.cancel = cancel
        registered = False
        row = {"id": exchange_id, "user": prompt, "answer": "", "tools": tools_used, "state": "working"}

        def record_operations():
            touched = editor.operation_ids.copy()
            row["operation_ids"] = list(dict.fromkeys(touched))
            # Preserve the last touch separately for older timeline readers.
            row["operation_id"] = touched[-1] if touched else None

        def publish_snapshot():
            if not conversation_key:
                return
            record_operations()
            snapshot = {
                **row,
                "tools": [dict(tool) for tool in live_tools],
                "operation_ids": list(row.get("operation_ids", ())),
                "proposal_ids": list(dict.fromkeys(editor.proposal_ids))[-2:],
                "questions": [dict(batch) for batch in live_questions],
            }
            if getattr(editor, "created_run_id", None):
                snapshot["created_run_id"] = editor.created_run_id
            runtime.harness_sessions.publish_exchange(session_key, snapshot)

        try:
            dsh_provider, dsh_model, display_model, secrets_tuple = _resolve_model_for_turn(runtime)
            editor.model = display_model
            metrics = TurnTelemetry(runtime, exchange_id, editor.scope, display_model, secrets=secrets_tuple)

            if editor.run_id:
                if not runtime.workflows.get_run(editor.run_id):
                    raise HarnessError("not_found")
            elif conversation_key and editor.workspace == "workflow" and runtime.workflows.get_run(conversation_key):
                raise HarnessError("draft_already_saved", details={"run_id": conversation_key})

            runtime.harness_sessions.register_turn(session_key, exchange_id, cancel)
            registered = True
            if conversation_key:
                if images:
                    save_images(runtime.root, conversation_key, images)
                    row["attachments"] = [ref.model_dump() for ref, _ in images]
                publish_snapshot()
            emit({"type": "started", "model": display_model})

            def publish(event):
                event_type = event["type"]
                if event_type == "text_delta":
                    row["answer"] += event["text"]
                if event_type == "session" and event.get("model"):
                    editor.model = event["model"]
                if event_type in ("tool", "_usage"):
                    metrics.observe(event)
                    if event_type == "_usage":
                        return
                    entry = {k: event[k] for k in ("name", "op", "ok", "call_id", "code") if k in event}
                    call_id = entry.get("call_id")
                    index = next((i for i, item in enumerate(live_tools) if call_id and item.get("call_id") == call_id), -1)
                    if index < 0:
                        live_tools.append(entry)
                    else:
                        live_tools[index] = entry
                    if event["ok"] is not None:
                        tools_used.append({k: event[k] for k in ("name", "op", "ok") if k in event})
                if event_type == "question":
                    req_id = event.get("request_id")
                    batch = {k: event[k] for k in ("request_id", "questions") if k in event}
                    live_questions[:] = [q for q in live_questions if q.get("request_id") != req_id] + [batch]
                if event_type == "question_resolved":
                    req_id = event.get("request_id")
                    live_questions[:] = [
                        {**q, "outcome": event.get("outcome"), "answers": event.get("answers")}
                        if q.get("request_id") == req_id else q
                        for q in live_questions
                    ]
                operations_changed = bool(event.get("operations"))
                if operations_changed:
                    record_operations()
                if conversation_key and (
                    event_type in ("text_delta", "tool", "question", "question_resolved") or operations_changed
                ):
                    publish_snapshot()
                emit({key: value for key, value in event.items() if key != "_proposal_id"})

            rows = recent_exchanges(runtime.root, conversation_key) if conversation_key else []
            prior = list(history) or _history(rows)

            answer = runtime.dsh.run_turn(
                editor,
                session_key,
                exchange_id,
                prompt,
                prior,
                publish,
                cancel,
                context_note=_context_note(editor),
                interactive_questions=bool(conversation_key),
                local_history=_direct_history(rows),
                command=command,
                provider=dsh_provider,
                model=dsh_model,
                images=[(ref.name, raw) for ref, raw in images],
            )
            if cancel.is_set():
                raise HarnessError("turn_stopped")
            # Older hosts can acknowledge a blocked turn with an empty success.
            if not answer.strip():
                if not tools_used:
                    raise HarnessError("model_error")
                # A model can exhaust its output after seeing the writing materials.
                if not editor.proposal_ids and any(t["ok"] and t["name"] == "studio_rewrite_prompt" for t in tools_used):
                    answer = "已读取改写素材，候选稿还没生成。请发一条消息继续改写。"
            proposal_ids = list(dict.fromkeys(editor.proposal_ids))[-2:]
            store = getattr(runtime, "harness_store", None)
            proposals = [store.public_proposal(p) for pid in proposal_ids if store and (p := store.get_proposal(pid))]
            record_operations()
            operations = [runtime.operations.get(oid) for oid in row["operation_ids"]]
            created_run_id = getattr(editor, "created_run_id", None)
            open_run_id = created_run_id if created_run_id and created_run_id != editor.run_id else None
            # Persist workflow edits and stage composer patches before publishing completion so
            # returning clients or other devices never lose edits regardless of disconnect timing.
            saved_run = None
            if conversation_key and editor.run_id and editor.editor != editor.original:
                config_update = {"topic": editor.editor["topic"], "workflow": editor.editor["workflow"]}
                if (rev := editor.revision or base_revision) is not None:
                    config_update["if_revision"] = rev
                try:
                    saved_run = runtime.workflows.update_run_config(editor.run_id, config_update)
                except HarnessError as exc:
                    if exc.code != "revision_conflict":
                        runtime.log(f"保存工作流修改跳过 ({exc.code})")
                except Exception as exc:
                    runtime.log(f"保存工作流修改跳过 ({type(exc).__name__})")
            composer_patch_revision = stage_composer_if_needed(from_worker=True)
            result = {
                "type": "done",
                "message": answer,
                "proposals": proposals,
                "operations": operations,
                "composer_patch": editor.composer_patch,
                **({"composer_patch_revision": composer_patch_revision} if composer_patch_revision else {}),
                "mask_editor": editor.mask_editor,
                "run_updated": editor.run_updates,
                "refresh_run": editor.refresh_run or saved_run is not None,
                "refresh_library": editor.refresh_library or saved_run is not None,
                "created_run_id": created_run_id,
                "open_run_id": open_run_id,
                "editor": None if saved_run is not None else (editor.editor if editor.editor != editor.original else None),
                "run_request": editor.final_run_request(),
                "base_revision": editor_revision(saved_run) if saved_run is not None else (editor.revision or base_revision),
            }
        except HarnessError as exc:
            result = exc.event()
        except TimeoutError:
            result = HarnessError("turn_stopped" if cancel.is_set() else "turn_timeout").event()
        except Exception as exc:
            runtime.log(f"助手未完成 ({type(exc).__name__})")
            result = HarnessError("internal_error").event()
        finally:
            if registered:
                if conversation_key:
                    if result["type"] == "done":
                        row.update(state="done", answer=result["message"])
                        if not editor.run_id and editor.workspace == "workflow" and result.get("editor") is not None:
                            row["editor"] = result["editor"]
                        if result.get("run_request") is not None:
                            row["run_request"] = result["run_request"]
                    else:
                        row.update(state="stopped" if result["code"] == "turn_stopped" else "error", error_code=result["code"])
                    record_operations()
                    row["proposal_ids"] = list(dict.fromkeys(editor.proposal_ids))[-2:]
                    if live_questions:
                        row["questions"] = [
                            dict(batch) if batch.get("outcome") else {**batch, "outcome": "cancelled"}
                            for batch in live_questions
                        ]
                    if getattr(editor, "created_run_id", None):
                        row["created_run_id"] = editor.created_run_id
                    try:
                        _remember(runtime.root, conversation_key, row)
                        if row.get("attachments"):
                            result["attachments"] = row["attachments"]
                        store = getattr(runtime, "harness_store", None)
                        if store is not None:
                            touched = store.touch_session(
                                conversation_key, scope=session_scope or editor.run_id or conversation_key,
                                workspace=editor.workspace, run_id=editor.run_id, title=prompt.strip()[:48],
                                preview=row["answer"], increment_count=True, activate=True,
                            )
                            emit({"type": "session", "key": conversation_key, "title": touched["title"]})
                    except Exception as exc:
                        runtime.log(f"助手对话记录保存失败 ({type(exc).__name__})")
                runtime.harness_sessions.clear_turn(session_key)
                if not conversation_key and getattr(runtime, "dsh", None) is not None:
                    runtime.dsh.forget(session_key)

        if result.get("type") == "error":
            if editor.run_updates:
                result["run_updated"] = editor.run_updates
            if editor.refresh_run:
                result["refresh_run"] = True
            if editor.refresh_library:
                result["refresh_library"] = True
            if getattr(editor, "created_run_id", None):
                result["created_run_id"] = editor.created_run_id
                if editor.created_run_id != editor.run_id:
                    result["open_run_id"] = editor.created_run_id
        if metrics is not None:
            metrics.finish(result.get("code"))
        emit(result)

    threading.Thread(target=worker, name="studio-dsh", daemon=True).start()
    done_sent = False
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=5)
            except TimeoutError:
                yield {"type": "heartbeat"}
                continue
            yield event
            if event["type"] in ("error", "done"):
                done_sent = event["type"] == "done"
                break
    finally:
        disconnected.set()
        if not done_sent:
            stage_composer_if_needed(from_worker=False)
        if not conversation_key:
            cancel.set()
