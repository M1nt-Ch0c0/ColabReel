"""Create the services and own one execution lifecycle per data volume."""
from __future__ import annotations

import asyncio
import inspect
import os
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from .colab.client import ColabBackend
from .events import EventBus
from .gallery import Store
from .generation.studio import Studio
from .logs import LogBuffer
from .workflows.agent_tools import editor_revision
from .workflows.copilot import HarnessSessions, run_prompt_turn
from .workflows.dsh_daemon import DshBridge
from .workflows.engine import WorkflowEngine
from .workflows.harness_errors import HarnessError
from .workflows.harness_paths import prune_profiles
from .workflows.harness_store import HarnessStore
from .workflows.operation_service import Operations
from .workflows.session_sync import SessionSyncCoordinator


class ShutdownDrainError(RuntimeError):
    """Raised when background writers remain alive past shutdown drain deadlines."""


_RETAINED_VOLUME_LOCKS_GUARD = threading.Lock()
_RETAINED_VOLUME_LOCKS: list[sqlite3.Connection] = []


def _parse_idle_seconds(raw: str | None, default: int = 600) -> int:
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        return default


@dataclass
class Runtime:
    root: Path
    secret: dict[str, str] = field(repr=False)
    log: LogBuffer
    colab: ColabBackend
    store: Store
    studio: Studio
    workflows: WorkflowEngine
    harness_sessions: HarnessSessions = field(default_factory=HarnessSessions, repr=False)
    events: EventBus = field(default_factory=EventBus, repr=False)
    dsh: DshBridge = field(init=False, repr=False)
    harness_store: HarnessStore = field(init=False, repr=False)
    operations: Operations = field(init=False, repr=False)
    session_sync: SessionSyncCoordinator = field(init=False, repr=False)

    def __post_init__(self):
        self.harness_store = HarnessStore(self.root)
        self.harness_store.backfill_legacy_sessions_from_disk(self.root, workflows=self.workflows)
        self.workflows.harness_store = self.harness_store
        self.operations = Operations(self.harness_store, self.studio)
        self.operations.events = self.events
        self.studio.on_job_finished = self.operations.record_terminal
        if callable(getattr(self.operations, "is_job_active", None)):
            self.studio.is_operation_job_active = self.operations.is_job_active
        self.dsh = DshBridge(self)
        self.session_sync = SessionSyncCoordinator(self)
        self.studio.dsh = self.dsh
        self.studio.prompt_turn = partial(run_prompt_turn, self)
        self.store.on_change = self._on_gallery_change
        self.studio.on_state_changed = self.publish_studio
        self.workflows.on_run_change = self._on_run_change
        if hasattr(self.colab, "on_status_changed"):
            self.colab.on_status_changed = self.publish_studio

    def _on_gallery_change(self, payload: dict) -> None:
        self.events.publish("round", payload, key=payload.get("round_id"))
        if payload.get("action") == "upsert":
            round_item = payload.get("round")
            job_id = round_item.get("job_id") if isinstance(round_item, dict) else None
            if job_id and hasattr(self.operations, "reconcile_job_id"):
                try:
                    self.operations.reconcile_job_id(str(job_id))
                except Exception:
                    pass
        self.publish_studio()

    def _on_run_change(self, run_id: str, payload: dict) -> None:
        if payload.get("deleted"):
            self.events.publish("run", payload, key=run_id)
        else:
            out = {**payload, "editor_revision": editor_revision(payload)}
            self.events.publish("run", out, key=run_id)
        self.publish_studio()

    def _colab_status_for_sse(self) -> dict:
        if not hasattr(self.colab, "cached_status_report") or "status_report" in getattr(self.colab, "__dict__", {}):
            try:
                return self.colab.status_report(blocking=False)
            except TypeError:
                return self.colab.status_report()
        return self.colab.cached_status_report()

    def publish_studio(self) -> None:
        """Publish an unlocked studio status snapshot onto the SSE EventBus."""
        try:
            snap = self.studio.snapshot()
            snap["server_time"] = int(time.time())
            snap["gallery_rev"] = self.store.rev
            snap["latest"] = self.store.latest()
            snap["references"] = self.studio.refs_report()
            snap["recent_models"] = self.studio.recent_models()
            snap["recent_loras"] = self.studio.recent_loras()
            snap["comfy_presets"] = self.studio.comfy_presets()
            snap["studio_presets"] = self.studio.studio_presets()
            snap["proxy"] = self.studio.proxies.state()
            snap["colab"] = self._colab_status_for_sse()
            snap["workflow_active"] = self.workflows.active_summary()
            snap["log_seq"] = self.log.since(0)[1]
            self.events.publish("studio", snap, key="studio")
        except Exception:
            pass

    @classmethod
    def open(cls, root: Path) -> Runtime:
        secret_path = Path(os.environ.get("QP_SECRET", root / "secret.env"))
        if not secret_path.is_file():
            raise RuntimeError(
                f"找不到认证配置文件 {secret_path}，请创建 secret.env（包含 password=... 和 token=...）或通过 QP_SECRET 指定路径"
            )
        try:
            raw_secret = secret_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"无法读取认证配置文件 {secret_path}：{exc}") from exc
        secret = {}
        for line in raw_secret.splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                secret[key.strip()] = value.strip()
        if not secret.get("password") or not secret.get("token"):
            raise ValueError("secret.env 需要 password 和 token")
        log = LogBuffer()
        colab = ColabBackend(root, log)
        store = Store(root / "out", log)
        studio = Studio(root, secret, colab, store, log, _parse_idle_seconds(os.environ.get("QP_IDLE_SECONDS")))
        colab.set_busy_probe(lambda ep: bool(studio.job_stage_on(ep)))
        return cls(root, secret, log, colab, store, studio, WorkflowEngine(root, studio, store, log))

    def agent_settings(self) -> dict:
        defaults = {"auto_confirm": False, "auto_confirm_held_only": True}
        stored = (
            self.harness_store.get_setting("assistant_capabilities", {})
            if getattr(self, "harness_store", None)
            else {}
        )
        if not isinstance(stored, dict):
            stored = {}
        return {
            "auto_confirm": bool(stored.get("auto_confirm", defaults["auto_confirm"])),
            "auto_confirm_held_only": bool(stored.get("auto_confirm_held_only", defaults["auto_confirm_held_only"])),
        }

    def update_agent_settings(self, patch: dict) -> dict:
        current = self.agent_settings()
        if "auto_confirm" in patch and patch["auto_confirm"] is not None:
            current["auto_confirm"] = bool(patch["auto_confirm"])
        if "auto_confirm_held_only" in patch and patch["auto_confirm_held_only"] is not None:
            current["auto_confirm_held_only"] = bool(patch["auto_confirm_held_only"])
        if getattr(self, "harness_store", None):
            self.harness_store.set_setting("assistant_capabilities", current)
        return current

    def recover(self) -> None:
        self.studio.recover()

    def shutdown(self, *, drain_timeout: float = 8.0, external_writers_alive: tuple[str, ...] = ()) -> None:
        # Strict teardown order:
        # 0. Close SSE EventBus & stop admission and broadcast cancel to active runs/turns/jobs immediately.
        # 1. Shut down harness sessions -> drain DSH -> finish draining unblocked session workers
        # -> stop Studio (incl. Colab background refresh) -> clear callbacks & drain operation executors
        # -> drain/detach WorkflowEngine -> verify all writers exited before closing SQLite.
        self.events.close()
        drain_timeout = max(0.0, float(drain_timeout))
        deadline = time.monotonic() + drain_timeout
        studio_work = getattr(self.studio, "_work", None)
        if studio_work is not None:
            with studio_work:
                self.studio._closing = True
                self.studio._grab_canceled = True
                for job in self.studio._running.values():
                    if not job.get("committing"):
                        job["cancel_requested"] = True
                self.studio._wake_runner_locked()
        colab_begin_close = getattr(self.colab, "begin_close", None)
        if callable(colab_begin_close):
            colab_begin_close()
        wf_lock = getattr(self.workflows, "_lock", None)
        wf_cancel = getattr(self.workflows, "_cancel_event", None)
        if wf_lock is not None:
            with wf_lock:
                self.workflows._closing = True
                if wf_cancel is not None:
                    wf_cancel.set()
        else:
            if hasattr(self.workflows, "_closing"):
                self.workflows._closing = True
            if wf_cancel is not None:
                wf_cancel.set()
        hs_lock = getattr(self.harness_sessions, "lock", None)
        hs_turns = getattr(self.harness_sessions, "active_turns", None)
        if hs_lock is not None:
            with hs_lock:
                if hasattr(self.harness_sessions, "_closing"):
                    self.harness_sessions._closing = True
                if isinstance(hs_turns, dict):
                    for lease in hs_turns.values():
                        cancel = getattr(lease, "cancel", None)
                        if cancel is not None:
                            cancel.set()

        def _drain_session_workers(timeout: float) -> bool:
            lock = getattr(self.harness_sessions, "lock", None)
            turns = getattr(self.harness_sessions, "active_turns", None)
            if lock is None or not isinstance(turns, dict):
                return True
            with lock:
                leases = [lease for lease in turns.values() if getattr(lease, "has_worker", False)]
            deadline = time.monotonic() + max(0.0, float(timeout))
            drained = True
            for lease in leases:
                done_event = getattr(lease, "done_event", None)
                if done_event is None:
                    continue
                if done_event.is_set():
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not done_event.wait(timeout=remaining):
                    drained = False
            with lock:
                for lease in turns.values():
                    if getattr(lease, "has_worker", False):
                        done_event = getattr(lease, "done_event", None)
                        if done_event is None or not done_event.is_set():
                            drained = False
            return drained

        def _drain_workflow_thread(timeout: float) -> bool:
            if wf_lock is not None:
                with wf_lock:
                    thread = getattr(self.workflows, "_active_thread", None)
            else:
                thread = getattr(self.workflows, "_active_thread", None)
            is_alive = getattr(thread, "is_alive", None)
            join = getattr(thread, "join", None)
            if (
                thread is not None
                and callable(is_alive)
                and callable(join)
                and is_alive()
                and thread is not threading.current_thread()
            ):
                join(timeout=max(0.0, float(timeout)))
                return not is_alive()
            return True

        sessions_drained = True
        sync_drained = True
        studio_drained = True
        ops_drained = True
        workflow_drained = True
        studio_err: BaseException | None = None
        hs_timeout = min(15.0, drain_timeout)

        def _remaining(cap: float | None = None) -> float:
            rem = max(0.0, deadline - time.monotonic())
            return min(rem, cap) if cap is not None else rem

        session_sync = getattr(self, "session_sync", None)
        if session_sync is not None and callable(getattr(session_sync, "begin_close", None)):
            session_sync.begin_close()

        try:
            hs_shutdown = self.harness_sessions.shutdown
            try:
                params = inspect.signature(hs_shutdown).parameters
            except (TypeError, ValueError):
                params = {}
            if "wait_timeout" in params:
                hs_res = hs_shutdown(wait_timeout=_remaining(hs_timeout))
            else:
                hs_res = hs_shutdown()
            if hs_res is False:
                sessions_drained = False
        finally:
            try:
                self.dsh.shutdown()
            finally:
                try:
                    if session_sync is not None and callable(getattr(session_sync, "shutdown", None)):
                        if session_sync.shutdown(wait_timeout=_remaining(hs_timeout)) is False:
                            sync_drained = False
                    sessions_drained = _drain_session_workers(_remaining(hs_timeout)) and sessions_drained
                finally:
                    try:
                        studio_shutdown = self.studio.shutdown
                        try:
                            studio_params = inspect.signature(studio_shutdown).parameters
                        except (TypeError, ValueError):
                            studio_params = {}
                        if "drain_timeout" in studio_params:
                            studio_res = studio_shutdown(drain_timeout=_remaining())
                        else:
                            studio_res = studio_shutdown()
                        if studio_res is False:
                            studio_drained = False
                    except BaseException as exc:
                        studio_err = exc
                    try:
                        with self.studio._lock:
                            self.studio.on_job_finished = None
                            if hasattr(self.studio, "is_operation_job_active"):
                                self.studio.is_operation_job_active = None
                        ops = getattr(self, "operations", None)
                        if ops is not None and hasattr(ops, "shutdown"):
                            ops.shutdown()
                        retry_exec = getattr(ops, "_retry_executor", None) if ops is not None else None
                        if retry_exec is not None and hasattr(retry_exec, "shutdown"):
                            try:
                                retry_exec.shutdown(wait=False, cancel_futures=True)
                            except TypeError:
                                retry_exec.shutdown(wait=False)
                            me = threading.current_thread()
                            for thread in list(getattr(retry_exec, "_threads", ())):
                                if isinstance(thread, threading.Thread) and thread is not me and thread.is_alive():
                                    thread.join(timeout=_remaining())
                                    if thread.is_alive():
                                        ops_drained = False
                    finally:
                        workflow_drained = _drain_workflow_thread(_remaining())
                        still_alive: list[str] = []
                        if not sessions_drained:
                            still_alive.append("harness_sessions")
                        if not sync_drained:
                            still_alive.append("session_sync")
                        if not studio_drained:
                            still_alive.append("studio")
                        if not ops_drained:
                            still_alive.append("operations")
                        if not workflow_drained:
                            still_alive.append("workflow_engine")
                        if studio_err is not None:
                            still_alive.append(f"studio({type(studio_err).__name__})")
                        for writer in external_writers_alive:
                            if writer and writer not in still_alive:
                                still_alive.append(writer)
                        if not still_alive:
                            detached = self.workflows.detach_harness()
                            if detached is False:
                                still_alive.append("workflow_engine")
                        if still_alive:
                            self.log(f"关闭超时，仍有后台写入未退出：{', '.join(still_alive)}")
                            raise ShutdownDrainError(
                                f"关闭超时，仍有后台写入线程未退出：{', '.join(still_alive)}"
                            ) from studio_err
                        store = getattr(self, "harness_store", None)
                        if store is not None:
                            try:
                                store.close()
                            except sqlite3.Error:
                                pass


@asynccontextmanager
async def open_runtime(data: Path, services: Runtime | None = None) -> AsyncIterator[Runtime]:
    data.mkdir(parents=True, exist_ok=True)
    # Recovery and queue ownership must happen once per data volume, including during a rollout.
    owner = sqlite3.connect(data / ".studio.lock", timeout=0)
    release_lock = True
    try:
        try:
            owner.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            raise RuntimeError("数据卷已有 ColabReel 执行进程，请使用一个 worker") from exc
        s = services or Runtime.open(data)
        try:
            await asyncio.to_thread(s.recover)
        except BaseException:
            try:
                await asyncio.to_thread(s.shutdown)
            except ShutdownDrainError:
                release_lock = False
            raise
        stop = threading.Event()

        def _is_saved_run(key: str) -> bool:
            return (s.workflows.runs_dir / key / "run.json").is_file()

        def housekeeping():
            try:
                prune_profiles(s.root)
            except (OSError, HarnessError) as exc:
                s.log(f"助手配置目录未能清理 ({type(exc).__name__})")
            while not stop.is_set():
                s.store.auto_purge()
                try:
                    get_protected = getattr(s.harness_store, "protected_session_keys", None)
                    if callable(get_protected):
                        protected_keys = get_protected()
                        if protected_keys is None:
                            raise OSError("protected session keys unavailable")
                        s.harness_sessions.prune_drafts(
                            s.root,
                            _is_saved_run,
                            on_forget=s.dsh.forget,
                            protected_keys=protected_keys,
                        )
                except (sqlite3.Error, OSError) as exc:
                    s.log(f"助手草稿对话未能清理 ({type(exc).__name__})")
                try:
                    s.harness_store.prune_expired(
                        active_keys=s.harness_sessions.active_keys(),
                        is_saved_run=_is_saved_run,
                        prune_history=False,
                    )
                except (sqlite3.Error, OSError) as exc:
                    s.log(f"助手存储未能清理 ({type(exc).__name__})")
                stop.wait(3600)

        cleaner = threading.Thread(target=housekeeping, daemon=True)
        cleaner.start()
        try:
            yield s
        finally:
            stop.set()
            s.events.close()
            await asyncio.to_thread(cleaner.join, 30.0)
            cleaner_alive = cleaner.is_alive()
            try:
                if cleaner_alive:
                    try:
                        shutdown_params = inspect.signature(s.shutdown).parameters
                    except (TypeError, ValueError):
                        shutdown_params = {}
                    if "external_writers_alive" in shutdown_params:
                        await asyncio.to_thread(s.shutdown, external_writers_alive=("housekeeping",))
                    else:
                        release_lock = False
                        raise ShutdownDrainError("关闭超时，后台清理线程仍未退出")
                else:
                    await asyncio.to_thread(s.shutdown)
            except ShutdownDrainError:
                release_lock = False
                raise
    finally:
        if release_lock:
            owner.close()
        else:
            # Keep the exclusive lock connection open so another worker cannot claim
            # the volume while live writers remain in this process.
            with _RETAINED_VOLUME_LOCKS_GUARD:
                _RETAINED_VOLUME_LOCKS.append(owner)
