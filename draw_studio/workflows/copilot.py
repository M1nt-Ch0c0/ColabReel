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
from pathlib import Path

from . import agent_plugins
from .dsh_daemon import SYSTEM
from .harness_errors import HarnessError
from .harness_telemetry import TurnTelemetry

DRAFT_KEY = re.compile(r"wr_[a-f0-9]{32}")
COMPOSER_KEY = re.compile(r"cr_[a-f0-9]{32}")
AGENT_SESSION_KEY = re.compile(r"as_[a-f0-9]{32}")
DRAFT_TTL_SECONDS = 7 * 86400
log = logging.getLogger(__name__)


def recent_exchanges(root, key):
    path = agent_plugins.profile_home(root) / "conversations" / key / "recent.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a list of exchanges")
        return [{**row, "tools": [tool for tool in row["tools"] if isinstance(tool, dict)]}
                for row in rows[-24:] if isinstance(row, dict) and row.get("state") == "done"
                and all(isinstance(row.get(key), str) for key in ("id", "user", "answer"))
                and isinstance(row.get("tools"), list)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("Could not read workflow conversation history")
        return []


def _remember(root, key, exchange):
    directory = agent_plugins.private_dir(agent_plugins.profile_home(root) / "conversations") / key
    agent_plugins.private_dir(directory)
    rows = recent_exchanges(root, key)
    agent_plugins.write_private(
        directory / "recent.json",
        json.dumps([*rows[-23:], exchange], ensure_ascii=False),
    )


def _context_note(editor) -> str:
    parts = [f"工作区={editor.workspace}"]
    if editor.run_id:
        parts.append(f"运行={editor.run_id}")
    if editor.selected:
        parts.append(f"选中节点={editor.selected}")
    if editor.selected_shot:
        parts.append(f"选中镜头={editor.selected_shot}")
    return "，".join(parts)


class HarnessSessions:
    """Track active assistant turns and persisted conversation summaries."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active_turns: dict[str, tuple[str, threading.Event]] = {}

    def register_turn(self, key: str, turn_id: str | None, cancel: threading.Event):
        with self.lock:
            if key in self.active_turns:
                raise HarnessError("busy")
            self.active_turns[key] = (turn_id or "", cancel)

    def clear_turn(self, key: str):
        with self.lock:
            self.active_turns.pop(key, None)

    def interrupt(self, key: str, turn_id: str) -> bool:
        with self.lock:
            entry = self.active_turns.get(key)
            if not entry or entry[0] != turn_id:
                return False
            entry[1].set()
        return True

    def is_turn_active(self, key: str) -> bool:
        with self.lock:
            return key in self.active_turns

    def active_keys(self) -> set[str]:
        with self.lock:
            return set(self.active_turns)

    def forget(self, root, key, *, expired=None, saved=None, on_forget=None):
        folder = agent_plugins.profile_home(root) / "conversations" / key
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
        folder = agent_plugins.profile_home(root) / "conversations"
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
        raise HarnessError("host_disconnected")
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
):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    cancel, disconnected = threading.Event(), threading.Event()

    def emit(event):
        if not disconnected.is_set():
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                cancel.set()

    def worker():
        tools_used = []
        runtime = editor.runtime
        exchange_id = turn_id or secrets.token_hex(16)
        session_key = conversation_key or ("once-" + secrets.token_hex(16))
        metrics = None
        editor.cancel = cancel
        registered = False
        try:
            dsh_provider, dsh_model, display_model, secrets_tuple = _resolve_model_for_turn(runtime)
            metrics = TurnTelemetry(runtime, exchange_id, editor.scope, display_model, secrets=secrets_tuple)
            emit({"type": "started", "model": display_model})

            if conversation_key:
                saved = runtime.workflows.get_run(conversation_key)
                if not saved and editor.run_id:
                    raise HarnessError("not_found")
                if saved and not editor.run_id and editor.workspace == "workflow":
                    raise HarnessError("draft_already_saved", details={"run_id": conversation_key})

            runtime.harness_sessions.register_turn(session_key, turn_id, cancel)
            registered = True

            def publish(event):
                if event["type"] in ("tool", "_usage"):
                    metrics.observe(event)
                    if event["type"] == "_usage":
                        return
                    if event["ok"] is not None:
                        tools_used.append({k: event[k] for k in ("name", "op", "ok") if k in event})
                emit({key: value for key, value in event.items() if key != "_proposal_id"})

            prior = list(history)
            if not prior and conversation_key:
                prior = [
                    msg for row in recent_exchanges(runtime.root, conversation_key)[-6:]
                    for msg in (
                        ({"role": "user", "text": row["user"][:3000]} if row["user"].strip() else None),
                        ({"role": "assistant", "text": row["answer"][:3000]} if row["answer"].strip() else None),
                    )
                    if msg
                ][-12:]

            answer = runtime.dsh.run_turn(
                editor,
                session_key,
                exchange_id,
                prompt,
                prior,
                publish,
                cancel,
                context_note=_context_note(editor),
                command=command,
                provider=dsh_provider,
                model=dsh_model,
            )
            if cancel.is_set():
                raise HarnessError("turn_stopped")
            if conversation_key:
                try:
                    _remember(runtime.root, conversation_key, {
                        "id": exchange_id,
                        "user": prompt,
                        "answer": answer,
                        "tools": tools_used,
                        "state": "done",
                        "operation_id": editor.operation_ids[-1] if editor.operation_ids else None,
                        "proposal_ids": list(dict.fromkeys(editor.proposal_ids))[-2:],
                    })
                except (ValueError, OSError) as exc:
                    runtime.log(f"助手对话记录保存失败 ({type(exc).__name__})")
                store = getattr(runtime, "harness_store", None)
                if store is not None:
                    touched = store.touch_session(
                        conversation_key,
                        scope=session_scope or editor.run_id or conversation_key,
                        workspace=editor.workspace,
                        run_id=editor.run_id,
                        title=prompt.strip()[:48],
                        preview=answer,
                        increment_count=True,
                        activate=True,
                    )
                    emit({"type": "session", "key": conversation_key, "title": touched["title"]})
            proposal_ids = list(dict.fromkeys(editor.proposal_ids))[-2:]
            store = getattr(runtime, "harness_store", None)
            proposals = [store.public_proposal(p) for pid in proposal_ids if store and (p := store.get_proposal(pid))]
            operations = [runtime.operations.get(oid) for oid in dict.fromkeys(editor.operation_ids)]
            result = {
                "type": "done",
                "message": answer,
                "proposals": proposals,
                "operations": operations,
                "composer_patch": editor.composer_patch,
                "mask_editor": editor.mask_editor,
                "run_updated": editor.run_updates,
                "refresh_run": editor.refresh_run,
                "refresh_library": editor.refresh_library,
                "editor": editor.editor if editor.editor != editor.original else None,
                "run_request": editor.final_run_request(),
                "base_revision": editor.revision or base_revision,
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
        if metrics is not None:
            metrics.finish(result.get("code"))
        emit(result)

    threading.Thread(target=worker, name="studio-dsh", daemon=True).start()
    finished = False
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=5)
            except TimeoutError:
                yield {"type": "heartbeat"}
                continue
            yield event
            if event["type"] in ("error", "done"):
                finished = True
                break
    finally:
        disconnected.set()
        cancel.set()
        if not finished and conversation_key and getattr(editor.runtime, "dsh", None) is not None:
            editor.runtime.dsh.stop_turn(conversation_key)
