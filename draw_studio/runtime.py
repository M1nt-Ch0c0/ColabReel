"""Create the services and own one execution lifecycle per data volume."""
from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from .colab.client import ColabBackend
from .gallery import Store
from .generation.studio import Studio
from .logs import LogBuffer
from .workflows.copilot import HarnessSessions, run_prompt_turn
from .workflows.dsh_daemon import DshWebDaemon
from .workflows.engine import WorkflowEngine
from .workflows.harness_errors import HarnessError
from .workflows.harness_paths import prune_profiles
from .workflows.harness_store import HarnessStore
from .workflows.operation_service import Operations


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
    dsh: DshWebDaemon = field(init=False, repr=False)
    harness_store: HarnessStore = field(init=False, repr=False)
    operations: Operations = field(init=False, repr=False)

    def __post_init__(self):
        self.harness_store = HarnessStore(self.root)
        self.workflows.harness_store = self.harness_store
        self.operations = Operations(self.harness_store, self.studio)
        self.studio.on_job_finished = self.operations.record_terminal
        self.dsh = DshWebDaemon(self)
        self.studio.dsh = self.dsh
        self.studio.prompt_turn = partial(run_prompt_turn, self)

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
        self.dsh.start_async()

    def shutdown(self) -> None:
        # Strict teardown order: stop admission & join turns -> drain DSH -> stop Studio
        # -> clear callbacks & stop operation executors -> detach/join WorkflowEngine -> close HarnessStore.
        try:
            self.harness_sessions.shutdown()
        finally:
            try:
                self.dsh.shutdown()
            finally:
                try:
                    self.studio.shutdown()
                finally:
                    try:
                        with self.studio._lock:
                            self.studio.on_job_finished = None
                        ops = getattr(self, "operations", None)
                        if ops is not None and hasattr(ops, "shutdown"):
                            ops.shutdown()
                    finally:
                        try:
                            self.workflows.detach_harness()
                        finally:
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
    with closing(sqlite3.connect(data / ".studio.lock", timeout=0)) as owner:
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
            await asyncio.to_thread(s.shutdown)
            raise
        stop = threading.Event()

        def housekeeping():
            try:
                prune_profiles(s.root)
            except (OSError, HarnessError) as exc:
                s.log(f"助手插件目录未能清理 ({type(exc).__name__})")
            while not stop.is_set():
                s.store.auto_purge()
                try:
                    s.harness_sessions.prune_drafts(
                        s.root,
                        lambda key: (s.workflows.runs_dir / key / "run.json").is_file(),
                        on_forget=s.dsh.forget,
                    )
                except OSError as exc:
                    s.log(f"助手草稿对话未能清理 ({type(exc).__name__})")
                try:
                    s.harness_store.prune_telemetry()
                    s.harness_store.prune_expired()
                except (sqlite3.Error, OSError) as exc:
                    s.log(f"助手存储未能清理 ({type(exc).__name__})")
                stop.wait(3600)

        cleaner = threading.Thread(target=housekeeping, daemon=True)
        cleaner.start()
        try:
            yield s
        finally:
            stop.set()
            await asyncio.to_thread(cleaner.join)
            await asyncio.to_thread(s.shutdown)
