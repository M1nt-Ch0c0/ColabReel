"""Generation queue, reference slots, and Colab runtime coordination (thin Studio facade)."""
from __future__ import annotations

import collections
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..colab import WORKER_SCRIPT
from ..colab.client import ColabBackend
from ..gallery import Store
from ..logs import LogBuffer
from ..proxy import ProxyProfiles
from ..workflows.prompt_rules import PromptConversation, load_h3_guide
from . import allocation, job_execution, preferences, prompt_service, queue_state, references, worker_bundle
from .allocation import SESSION_NAME
from .job_execution import h3_progress as _h3_progress
from .job_identity import JobAttempt
from .gpu_leases import GpuLeases
from .parameters import normalize_idle_minutes
from .prompt_service import minor_sexual_request as _minor_sexual_request
from .queue_state import can_retry as _can_retry, held_only as _held_only, opt_str_id as _opt_str_id

if TYPE_CHECKING:
    from colab_cli.state import SessionState


class Studio:
    """Thin facade owning queue state, locks, references, and Colab execution collaborators."""

    def __init__(
        self,
        root: Path,
        secret: dict,
        colab: ColabBackend,
        store: Store,
        log: LogBuffer,
        idle_seconds: int,
    ) -> None:
        self.root = root
        self.secret = secret
        self.colab = colab
        self.store = store
        self.log = log
        self.worker_path = WORKER_SCRIPT
        self.refs_path = root / "refs.json"
        self.refs_dir = root / "refs"
        self.queue_state_path = store.out / "queue.json"
        self.queue_refs_dir = store.out / "queue_refs"
        self._lock = threading.RLock()
        self._work = threading.Condition(self._lock)
        self._schedule_revision = 0
        self._release_lock = threading.Lock()
        self.gpu_leases = GpuLeases()
        self._releasing: set[str] = set()
        self._releasing_all = False
        self._release_threads: set[threading.Thread] = set()
        self._grab_threads: set[threading.Thread] = set()
        self._job_threads: set[threading.Thread] = set()
        self._callback_threads: set[threading.Thread] = set()
        self._retry_inflight: dict[str, threading.Event] = {}
        self._queue_state_corrupt = False
        self._queue_quarantine_path: Path | None = None
        self._recovered = False
        self._recovery_incomplete = False
        self._state_committed = False
        self._closing = False
        self.phase = "idle"  # idle | starting | ready | generating | stopping | error
        self.error = ""
        self._error_id: str | None = None
        self.active_gpu = ""
        self.idle_seconds = idle_seconds
        self.idle_deadline = 0.0
        self._idle_timer: threading.Timer | None = None
        self._queue: collections.deque[dict] = collections.deque()
        self._running: dict[str, dict] = {}
        self._history: collections.deque[dict] = collections.deque(maxlen=100)
        self._invalidated_job_ids: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._runner: threading.Thread | None = None
        self._grab_canceled = False
        self._grabbing = False
        self._grab_progress: dict | None = None
        self._grab_plan: dict | None = None
        self._job_seq = 0
        self.on_job_finished: Callable[[dict], None] | None = None
        self.is_operation_job_active: Callable[[str, str], bool] | None = None
        self.on_state_changed: Callable[[], None] | None = None
        self._recent_models: list[str] = []
        self._recent_loras: list[dict] = []
        self._comfy_presets: list[dict] = []
        self._studio_presets: list[dict] = []
        self._remote_ref_cache: dict[tuple[str, str], set[str]] = {}
        self.dsh = None
        self.prompt_turn = None
        self.proxies = ProxyProfiles(root, secret, self.queue_state_path, on_change=self._proxy_changed, log=log)
        if hasattr(self.colab, "set_transport"):
            self.colab.set_transport(self.proxies)
        elif hasattr(self.colab, "transport"):
            self.colab.transport = self.proxies

    def notify_state_changed(self) -> None:
        cb = self.on_state_changed
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def _proxy_changed(self) -> None:
        if hasattr(self.colab, "clear_gpu_health"):
            self.colab.clear_gpu_health()
        else:
            self.colab.invalidate_status()
        self.notify_state_changed()

    # ── preferences, LoRAs & presets ──────────────────────────────────

    def check_loras(self, payload: dict) -> list[dict]:
        return preferences.check_loras(self, payload)

    @staticmethod
    def _lora_key(payload: dict) -> str:
        return preferences.lora_key(payload)

    def prefetch_lora_checks(self, payloads) -> dict:
        return preferences.prefetch_lora_checks(self, payloads)

    def resolve_loras(self, payload: dict, prefetched=None) -> list[dict]:
        return preferences.resolve_loras(self, payload, prefetched)

    def _remember_loras_locked(self, rows: list[dict]) -> None:
        preferences.remember_loras_locked(self, rows)

    def recent_loras(self) -> list[dict]:
        with self._lock:
            return list(self._recent_loras)

    def save_recent_lora(self, raw) -> list[dict]:
        rows = preferences.save_recent_lora(self, raw)
        self.notify_state_changed()
        return rows

    def recent_models(self) -> list[str]:
        with self._lock:
            return list(self._recent_models)

    def add_recent_model(self, raw_model: str) -> list[str]:
        rows = preferences.add_recent_model(self, raw_model)
        self.notify_state_changed()
        return rows

    def remove_recent_model(self, raw_model: str) -> list[str]:
        rows = preferences.remove_recent_model(self, raw_model)
        self.notify_state_changed()
        return rows

    def comfy_presets(self) -> list[dict]:
        with self._lock:
            return [dict(p) for p in self._comfy_presets]

    def save_comfy_preset(self, body: dict) -> tuple[dict, list[dict]]:
        res = preferences.save_comfy_preset(self, body)
        self.notify_state_changed()
        return res

    def delete_comfy_preset(self, preset_id: str) -> tuple[bool, list[dict]]:
        res = preferences.delete_comfy_preset(self, preset_id)
        if res[0]:
            self.notify_state_changed()
        return res

    def studio_presets(self) -> list[dict]:
        with self._lock:
            return [dict(p) for p in self._studio_presets]

    def save_studio_preset(self, body: dict) -> tuple[dict, list[dict]]:
        res = preferences.save_studio_preset(self, body)
        self.notify_state_changed()
        return res

    def delete_studio_preset(self, preset_id: str) -> tuple[bool, list[dict]]:
        res = preferences.delete_studio_preset(self, preset_id)
        if res[0]:
            self.notify_state_changed()
        return res

    def list_hf_safetensors(self, repo_id: str, revision: str = "main") -> list[str]:
        return preferences.list_hf_safetensors(self, repo_id, revision)

    # ── references ────────────────────────────────────────────────────

    def ref_file(self, slot: str) -> Path:
        return references.ref_file(self, slot)

    def _ref_item_path(self, ref_id: str) -> Path:
        return references.ref_item_path(self, ref_id)

    def ref_item_file(self, ref_id: str) -> Path | None:
        return references.ref_item_file(self, ref_id)

    def _refs_meta(self) -> dict:
        return references.refs_meta(self)

    def _save_refs_meta_locked(self, meta: dict) -> None:
        references.save_refs_meta_locked(self, meta)

    def _ref_items_locked(self) -> list[dict]:
        return references.ref_items_locked(self)

    def ref_blobs(self) -> list[bytes]:
        return references.ref_blobs(self)

    def ref_count(self) -> int:
        return references.ref_count(self)

    def refs_report(self) -> dict:
        return references.refs_report(self)

    def video_ref_file(self, ref_id: str) -> Path | None:
        return references.video_ref_file(self, ref_id)

    def set_video_ref(self, data: bytes | Path, source: str) -> None:
        references.set_video_ref(self, data, source)
        self.notify_state_changed()

    def clear_video_ref(self, ref_id: str) -> None:
        references.clear_video_ref(self, ref_id)
        self.notify_state_changed()

    def add_ref(self, data: bytes, source: str) -> dict:
        item = references.add_ref(self, data, source)
        self.notify_state_changed()
        return item

    def replace_ref(self, ref_id: str, data: bytes, source: str) -> dict:
        item = references.replace_ref(self, ref_id, data, source)
        self.notify_state_changed()
        return item

    def remove_ref(self, ref_id: str) -> bool:
        removed = references.remove_ref(self, ref_id)
        if removed:
            self.notify_state_changed()
        return removed

    def set_ref(self, slot: str, data: bytes, source: str) -> str:
        item_id = references.set_ref(self, slot, data, source)
        self.notify_state_changed()
        return item_id

    def clear_ref(self, slot: str) -> None:
        references.clear_ref(self, slot)
        self.notify_state_changed()

    def prepend_ref(self, data: bytes, source: str) -> dict:
        item = references.prepend_ref(self, data, source)
        self.notify_state_changed()
        return item

    def use_round(self, rid: str, slot: str = "first", append: bool = False, prepend: bool = False) -> None:
        references.use_round(self, rid, slot=slot, append=append, prepend=prepend)
        self.notify_state_changed()

    # ── prompt & LLM service ──────────────────────────────────────────

    @staticmethod
    def _rewrite_refused(text: str) -> bool:
        return prompt_service.rewrite_refused(text)

    @staticmethod
    def _load_h3_guide(kind: str) -> str:
        return load_h3_guide(kind)

    @staticmethod
    def _encode_vision_image(raw: bytes, max_side: int = 1024) -> str:
        return prompt_service.encode_vision_image(raw, max_side=max_side)

    @staticmethod
    def _clean_prompt_output(raw: str) -> str:
        return prompt_service.clean_prompt_output(raw)

    @staticmethod
    def validate_rewrite_request(text: str) -> None:
        prompt_service.validate_rewrite_request(text)

    def clean_rewrite(self, raw: str) -> str:
        return prompt_service.clean_rewrite(raw)

    def _collect_prompt_images(
        self,
        mode: str,
        workflow: str,
        editing: bool,
        chain: bool,
        has_last_image: bool,
        has_image: bool = True,
    ) -> list[tuple[str, bytes]]:
        return prompt_service.collect_prompt_images(self, mode, workflow, editing, chain, has_last_image, has_image)

    def _resolve_llm_target(self):
        return prompt_service.resolve_llm_target(self)

    def call_llm(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.4,
        max_tokens: int = 8192,
        timeout: int = 180,
        conversation: PromptConversation | None = None,
        images: list[tuple[str, bytes]] = (),
    ) -> tuple[str, str]:
        return prompt_service.call_llm(
            self,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            conversation=conversation,
            images=images,
        )

    def write_prompt_rich(
        self,
        text: str,
        mode: str = "image",
        editing: bool = False,
        ref_count: int = 0,
        workflow: str = "t2va",
        num_frames: int = 124,
        chain: bool = False,
        has_last_image: bool = False,
        override_images: list[tuple[str, bytes]] | None = None,
        *,
        video_task: str | None = None,
        has_image: bool = True,
        conversation: PromptConversation | None = None,
    ) -> dict[str, Any]:
        return prompt_service.write_prompt_rich(
            self,
            text,
            mode=mode,
            editing=editing,
            ref_count=ref_count,
            workflow=workflow,
            num_frames=num_frames,
            chain=chain,
            has_last_image=has_last_image,
            override_images=override_images,
            video_task=video_task,
            has_image=has_image,
            conversation=conversation,
        )

    def write_prompt(
        self,
        text: str,
        mode: str = "image",
        editing: bool = False,
        ref_count: int = 0,
        workflow: str = "t2va",
        num_frames: int = 124,
        chain: bool = False,
        has_last_image: bool = False,
    ) -> str:
        return self.write_prompt_rich(
            text,
            mode=mode,
            editing=editing,
            ref_count=ref_count,
            workflow=workflow,
            num_frames=num_frames,
            chain=chain,
            has_last_image=has_last_image,
        )["prompt"]

    # ── worker bundle & telemetry ─────────────────────────────────────

    def _worker_modules(self, mode: str | None = None, engine: str = "diffusers", *, model: str | None = None) -> list[Path]:
        return worker_bundle.worker_modules(self.worker_path, mode, engine, model=model)

    def _worker_rev(self) -> str:
        return worker_bundle.worker_rev(self.worker_path, worker_bundle.all_worker_modules(self.worker_path))

    def memory_attempts(self, job_id: str):
        return job_execution.memory_attempts(self, job_id)

    def _record_memory(self, job: dict, event: dict) -> None:
        job_execution.record_memory(self, job, event)

    # ── lifecycle, phase & idle timer ─────────────────────────────────

    def set_phase(self, phase: str, error: str = "") -> None:
        with self._lock:
            self.phase = phase
            self.error = error
            if not (self._grabbing and phase == "error"):
                self._grab_progress = None
            if phase == "error":
                self._error_id = uuid.uuid4().hex

    def cancel_idle(self) -> None:
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.idle_deadline = 0.0

    def reset_gpu_ownership(self) -> None:
        with self._work:
            self.gpu_leases.reset()
            self.cancel_idle()
            self._wake_runner_locked()

    def arm_idle(self) -> None:
        with self._lock:
            self.cancel_idle()
            if self._closing or self.idle_seconds <= 0 or not self.gpu_leases.managed():
                return
            sec = max(120, self.idle_seconds)

            def fire() -> None:
                allocation.release_idle(self, timer)

            timer = threading.Timer(sec, fire)
            timer.daemon = True
            timer.start()
            self._idle_timer = timer
            self.idle_deadline = time.time() + sec

    def set_idle_minutes(self, minutes: int) -> int:
        minutes = normalize_idle_minutes(minutes)
        with self._lock:
            self.idle_seconds = minutes * 60
            rearm = self._idle_timer is not None or (
                bool(self.active_gpu)
                and not self._running
                and not self._queue
                and self.phase not in {"stopping", "generating", "starting"}
            )
            self._save_state_locked()
        if minutes <= 0:
            self.cancel_idle()
            self.log("已设为永不超期，会一直持有 Colab 运行时，直到手动释放")
        else:
            if rearm:
                self.arm_idle()
            self.log(f"空闲自动释放时间已设为 {minutes} 分钟")
        return minutes

    def resume_queue(self) -> bool:
        with self._lock:
            if not self._queue or not self.colab.has_credentials():
                return False
            return self._start_runner_locked()

    def _wake_runner_locked(self) -> None:
        self._schedule_revision += 1
        self._work.notify_all()

    def _start_runner_locked(self) -> bool:
        self._wake_runner_locked()
        if self._closing:
            return False
        if self._runner is not None and self._runner.is_alive():
            return False
        runner = threading.Thread(target=self._run_loop, name="colab-queue", daemon=True)
        self._runner = runner
        try:
            runner.start()
        except Exception:
            if self._runner is runner:
                self._runner = None
            raise
        return True

    def detach_operations(self) -> None:
        with self._lock:
            self.on_job_finished = None
            self.is_operation_job_active = None

    def begin_close(self) -> None:
        with self._work:
            if self._closing:
                return
            self._closing = True
            self._grab_canceled = True
            for job in self._running.values():
                if not job.get("committing"):
                    job["cancel_requested"] = True
            self.cancel_idle()
            self._wake_runner_locked()
        begin_close = getattr(self.colab, "begin_close", None)
        if callable(begin_close):
            begin_close()

    def shutdown(self, *, drain_timeout: float = 8.0) -> bool:
        """Flush state and join runner, job, grab, release, callback, and Colab refresh threads."""
        deadline = time.monotonic() + max(0.0, float(drain_timeout))
        self.begin_close()
        with self._work:
            runner = self._runner
            interrupt = any(not job.get("committing") for job in self._running.values())
            if self._recovered or (self._state_committed and not self._recovery_incomplete):
                self._save_state_locked()
        me = threading.current_thread()
        drained = True
        if interrupt:
            rem_interrupt = min(2.0, max(0.0, deadline - time.monotonic()))
            if rem_interrupt > 0:
                interrupt_thread = threading.Thread(
                    target=self.colab.interrupt_active,
                    name="colab-shutdown-interrupt",
                    daemon=True,
                )
                interrupt_thread.start()
                interrupt_thread.join(timeout=rem_interrupt)
                if interrupt_thread.is_alive():
                    drained = False
            else:
                drained = False
        if isinstance(runner, threading.Thread) and runner is not me and runner.is_alive():
            remaining = max(0.0, deadline - time.monotonic())
            runner.join(timeout=remaining)
            if runner.is_alive():
                drained = False
        # Join tracked background threads outside locks with bounded deadline so none outlive shutdown silently.
        while True:
            with self._work:
                threads = [
                    t
                    for t in (
                        self._runner,
                        *self._job_threads,
                        *self._grab_threads,
                        *self._release_threads,
                        *self._callback_threads,
                    )
                    if isinstance(t, threading.Thread) and t is not me and t.is_alive()
                ]
                if not threads:
                    if self._grabbing or self._releasing_all or self._releasing:
                        remaining = max(0.0, deadline - time.monotonic())
                        ok = self._work.wait_for(
                            lambda: not (self._grabbing or self._releasing_all or self._releasing),
                            timeout=remaining,
                        )
                        if not ok:
                            drained = False
                    break
            if time.monotonic() >= deadline:
                drained = False
                break
            for t in threads:
                remaining = max(0.0, deadline - time.monotonic())
                t.join(timeout=remaining)
                if t.is_alive():
                    drained = False
            if not drained and time.monotonic() >= deadline:
                break
        with self._work:
            if (
                any(
                    isinstance(t, threading.Thread) and t is not me and t.is_alive()
                    for t in (
                        self._runner,
                        *self._job_threads,
                        *self._grab_threads,
                        *self._release_threads,
                        *self._callback_threads,
                    )
                )
                or self._grabbing
                or self._releasing_all
                or self._releasing
            ):
                drained = False
        try:
            colab_close = getattr(self.colab, "close", None)
            if callable(colab_close):
                remaining = max(0.0, deadline - time.monotonic())
                if colab_close(timeout=remaining) is False:
                    drained = False
        finally:
            self.proxies.close()
        return drained

    # ── queue & persistence delegation ────────────────────────────────

    def _ref_snapshot_path(self, job_id: str, slot: str) -> Path:
        return queue_state.ref_snapshot_path(self, job_id, slot)

    def _write_job_refs(self, job: dict, video_path: Path | None = None) -> None:
        queue_state.write_job_refs(self, job, video_path)

    def _cleanup_job_refs(self, job_id: str) -> None:
        queue_state.cleanup_job_refs(self, job_id)

    def _serialize_job(self, job: dict) -> dict:
        return queue_state.serialize_job(job)

    def _remember_job(self, job: dict) -> None:
        queue_state.remember_job(self, job)

    def _save_state_locked(self, *, strict: bool = False) -> bool:
        return queue_state.save_state_locked(self, strict=strict)

    def recover(self) -> dict:
        return queue_state.recover(self)

    @staticmethod
    def _job_public(job: dict | None) -> dict | None:
        return queue_state.job_public(job)

    def enqueue(self, payload: dict, *, grab: dict | None = None, wait_for_gpu: bool = False) -> list[dict]:
        jobs = queue_state.enqueue(self, payload, grab=grab, wait_for_gpu=wait_for_gpu)
        self.notify_state_changed()
        return jobs

    def enqueue_with_refs(
        self,
        payload: dict,
        ref_blobs: list[bytes] | None = None,
        last_ref: bytes | None = None,
        *,
        reservation: JobAttempt | None = None,
    ) -> list[dict]:
        jobs = queue_state.enqueue_with_refs(
            self, payload, ref_blobs=ref_blobs, last_ref=last_ref, reservation=reservation,
        )
        self.notify_state_changed()
        return jobs

    def _enqueue_internal(
        self,
        payload: dict,
        *,
        ref_blobs: list[bytes],
        last_ref: bytes | None,
        video_snapshot: Path | None = None,
        retrying: dict | None = None,
        frozen_jobs: list[tuple[str, dict]] | None = None,
        reservation: JobAttempt | None = None,
        lora_checks=None,
        grab: dict | None = None,
        wait_for_gpu: bool = False,
        before_commit: Callable[[], bool] | None = None,
    ) -> list[dict]:
        return queue_state.enqueue_internal(
            self,
            payload,
            ref_blobs=ref_blobs,
            last_ref=last_ref,
            video_snapshot=video_snapshot,
            retrying=retrying,
            frozen_jobs=frozen_jobs,
            reservation=reservation,
            lora_checks=lora_checks,
            grab=grab,
            wait_for_gpu=wait_for_gpu,
            before_commit=before_commit,
        )

    def enqueue_frozen(
        self,
        jobs: list[tuple[str, dict]],
        refs: list[bytes],
        last: bytes | None,
        video: Path | None,
        *,
        lora_checks=None,
        grab: dict | None = None,
        wait_for_gpu: bool = False,
        before_commit: Callable[[], bool] | None = None,
    ) -> list[dict]:
        result = self._enqueue_internal(
            jobs[0][1],
            ref_blobs=refs,
            last_ref=last,
            video_snapshot=video,
            frozen_jobs=jobs,
            lora_checks=lora_checks,
            grab=grab,
            wait_for_gpu=wait_for_gpu,
            before_commit=before_commit,
        )
        if result:
            self.notify_state_changed()
        return result

    def confirm_publication(self, job_id: str, round_id: str) -> bool:
        return queue_state.confirm_publication(self, job_id, round_id)

    def retry_job(self, job_id: str) -> str:
        new_id = queue_state.retry_job(self, job_id)
        self.notify_state_changed()
        return new_id

    def delete_failed_job(self, job_id: str) -> bool:
        removed = queue_state.delete_failed_job(self, job_id)
        if removed:
            self.notify_state_changed()
        return removed

    def find_job(self, job_id: str) -> dict | None:
        return queue_state.find_job(self, job_id)

    def wait_for_job(
        self,
        job_id: str,
        cancel_check: Callable[[], bool] | None = None,
        timeout: float = 7200.0,
    ) -> dict:
        return queue_state.wait_for_job(self, job_id, cancel_check=cancel_check, timeout=timeout)

    def remove_queued(self, job_id: str) -> bool:
        removed = queue_state.remove_queued(self, job_id)
        if removed:
            self.notify_state_changed()
        return removed

    def reconcile_operation_queue(self, is_active: Callable[[str, str], bool] | None = None) -> list[str]:
        return queue_state.reconcile_operation_queue(self, is_active=is_active)

    def cancel_job(self, job_id: str) -> bool:
        canceled = queue_state.cancel_job(self, job_id)
        if canceled:
            self.notify_state_changed()
        return canceled

    def clear_queue(self) -> int:
        removed = queue_state.clear_queue(self)
        if removed:
            self.notify_state_changed()
        return removed

    def cancel_current(self, clear_queue: bool = False) -> None:
        queue_state.cancel_current(self, clear_queue_flag=clear_queue)
        self.notify_state_changed()

    def cancel_grab(self) -> None:
        queue_state.cancel_grab(self)
        self.notify_state_changed()

    def invalidate_job_ids(self, job_ids: Iterable[str]) -> None:
        """Record canceled/superseded job IDs in memory so in-flight enqueues abort without locked callbacks."""
        cleaned = [str(jid) for jid in job_ids if jid]
        if not cleaned:
            return
        with self._work:
            for jid in cleaned:
                self._invalidated_job_ids[jid] = None
                self._invalidated_job_ids.move_to_end(jid)
            while len(self._invalidated_job_ids) > 2048:
                self._invalidated_job_ids.popitem(last=False)
            invalid_set = set(cleaned)
            marked = False
            for job in self._queue:
                if str(job.get("id") or "") in invalid_set and not job.get("cancel_pending"):
                    job["cancel_pending"] = True
                    marked = True
            if marked:
                self._wake_runner_locked()

    # ── allocation, grab, release & execution ─────────────────────────

    def _acquire_session(
        self,
        candidates: list[str],
        poll_rounds: int,
        poll_all_proxies: bool,
        cancel_check=None,
        *,
        prefer_held: bool = False,
        allocate_new: bool = False,
    ):
        return allocation.acquire_session(
            self,
            candidates,
            poll_rounds,
            poll_all_proxies,
            cancel_check=cancel_check,
            prefer_held=prefer_held,
            allocate_new=allocate_new,
        )

    def _record_grab_attempt(self, gpu: str, round_number: int, route: str) -> None:
        allocation.record_grab_attempt(self, gpu, round_number, route)

    def grab_card(self, gpu_pool: list[str], poll_rounds: int, poll_all_proxies: bool) -> None:
        allocation.grab_card(self, gpu_pool, poll_rounds, poll_all_proxies)
        self.notify_state_changed()

    def _start_grab_locked(
        self,
        gpu_pool: list[str],
        poll_rounds: int,
        poll_all_proxies: bool,
        *,
        allocate_new: bool = False,
    ) -> None:
        allocation.start_grab_locked(
            self,
            gpu_pool,
            poll_rounds,
            poll_all_proxies,
            allocate_new=allocate_new,
        )

    def release_endpoint(self, endpoint: str) -> bool:
        released = allocation.release_endpoint(self, endpoint)
        self.notify_state_changed()
        return released

    def start_release_all(self) -> bool:
        started = allocation.start_release_all(self)
        if started:
            self.notify_state_changed()
        return started

    def release_all(self) -> None:
        allocation.release_all(self)
        self.notify_state_changed()

    def _run_loop(self) -> None:
        job_execution.run_loop(self)

    def _start_job_locked(self, job: dict, session: SessionState | None = None, error: str = "") -> None:
        job_execution.start_job_locked(self, job, session=session, error=error)

    def _job_worker(self, job: dict, session: SessionState | None, error: str) -> None:
        job_execution.job_worker(self, job, session, error)

    def _run_job(self, job: dict, session: SessionState | None = None, routing_error: str = "") -> None:
        job_execution.run_job(self, job, session=session, routing_error=routing_error)

    # ── snapshots ─────────────────────────────────────────────────────

    def job_stage_on(self, endpoint: str) -> str | None:
        return queue_state.job_stage_on(self, endpoint)

    def snapshot(self) -> dict:
        return queue_state.snapshot(self)

    def list_history(self, *, limit: int = 10, offset: int = 0, status: str | None = None) -> tuple[list[dict], int]:
        return queue_state.list_history(self, limit=limit, offset=offset, status=status)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._running or self._queue)


__all__ = [
    "SESSION_NAME",
    "Studio",
    "_can_retry",
    "_h3_progress",
    "_held_only",
    "_minor_sexual_request",
    "_opt_str_id",
]
