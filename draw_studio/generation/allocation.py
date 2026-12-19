"""Colab compute allocation, multi-proxy route polling, grabbing, and endpoint release."""
from __future__ import annotations

import threading
import time
from typing import Callable

from ..colab.model_registry import resolve_model_spec
from ..errors import StateConflict
from . import queue_state
from .gpu_leases import Acquisition

SESSION_NAME = "colab-studio"


def acquire_session(
    studio,
    candidates: list[str],
    poll_rounds: int,
    poll_all_proxies: bool,
    cancel_check: Callable[[], bool] | None = None,
    *,
    prefer_held: bool = False,
    allocate_new: bool = False,
) -> Acquisition:
    """The backend positively identifies a newly created assignment."""
    created = False

    def allocated() -> None:
        nonlocal created
        created = True

    with studio._work:
        epoch = studio.gpu_leases.epoch
        on_attempt = studio._record_grab_attempt if studio._grabbing else None
    with studio.proxies.allocation_routes(all_routes=poll_all_proxies) as routes:
        session = studio.colab.ensure_session(
            gpu=candidates[0],
            high_mem=True,
            session_name=SESSION_NAME,
            cancel_check=cancel_check or (lambda: studio._grab_canceled),
            fallback_gpus=candidates[1:] or None,
            proxy_routes=list(routes),
            on_route_selected=studio.proxies.commit_allocation_route,
            poll_rounds=poll_rounds,
            on_attempt=on_attempt,
            on_allocated=allocated,
            prefer_held=prefer_held,
            allocate_new=allocate_new,
        )
    return Acquisition(session, created, epoch)


def record_grab_attempt(studio, gpu: str, round_number: int, route: str) -> None:
    rounds = 0
    with studio._lock:
        if studio.phase == "starting" and studio._grab_progress is not None:
            studio._grab_progress.update(gpu=gpu, round=round_number, route=route)
            rounds = int(studio._grab_progress.get("rounds") or 0)
    if rounds and hasattr(studio.colab, "set_grab_state"):
        studio.colab.set_grab_state(grabbing=True, gpu=gpu, round=round_number, rounds=rounds, route=route)
    if rounds and hasattr(studio, "notify_state_changed"):
        studio.notify_state_changed()


def grab_card(studio, gpu_pool: list[str], poll_rounds: int, poll_all_proxies: bool) -> None:
    """Assign a runtime from Settings, including for tasks already waiting on a GPU."""
    with studio._work:
        if (
            studio._grabbing
            or studio._running
            or studio._releasing
            or studio._releasing_all
            or studio._closing
            or any(not j["payload"].get("wait_for_gpu") for j in studio._queue)
            or studio.phase in {"starting", "generating", "stopping"}
        ):
            raise StateConflict("当前有任务或正在申请算力，请稍后再抢卡")
        prev_plan = studio._grab_plan
        studio._grab_plan = None
        try:
            start_grab_locked(studio, gpu_pool, poll_rounds, poll_all_proxies, allocate_new=True)
        except Exception:
            studio._grab_plan = prev_plan
            studio._wake_runner_locked()
            raise
        if prev_plan is not None:
            studio._save_state_locked()


def start_grab_locked(
    studio,
    gpu_pool: list[str],
    poll_rounds: int,
    poll_all_proxies: bool,
    *,
    allocate_new: bool = False,
) -> None:
    prev_phase = studio.phase
    prev_error = studio.error
    prev_error_id = studio._error_id
    prev_grab_canceled = studio._grab_canceled
    had_idle_timer = studio._idle_timer is not None
    studio._grabbing = True
    studio._grab_canceled = False
    studio._grab_progress = {"gpu": gpu_pool[0], "round": 0, "rounds": poll_rounds, "route": ""}
    if hasattr(studio.colab, "set_grab_state"):
        studio.colab.set_grab_state(grabbing=True, gpu=gpu_pool[0], round=0, rounds=poll_rounds, route="")
    studio.phase = "starting"
    studio.error = ""
    studio.cancel_idle()
    studio._wake_runner_locked()
    prefer_held = studio._grab_plan is not None
    thread = threading.Thread(
        target=_run_grab_thread,
        args=(studio, list(gpu_pool), int(poll_rounds), bool(poll_all_proxies), prefer_held, bool(allocate_new)),
        daemon=True,
        name="colab-grab",
    )
    studio._grab_threads.add(thread)
    try:
        thread.start()
    except Exception:
        studio._grab_threads.discard(thread)
        studio._grabbing = False
        studio._grab_canceled = prev_grab_canceled
        studio._grab_progress = None
        studio.phase = prev_phase
        studio.error = prev_error
        studio._error_id = prev_error_id
        if hasattr(studio.colab, "set_grab_state"):
            studio.colab.set_grab_state(grabbing=False)
        if had_idle_timer and studio.active_gpu and studio.idle_seconds > 0 and not studio._closing:
            try:
                studio.arm_idle()
            except Exception:
                studio.cancel_idle()
        studio._wake_runner_locked()
        raise


def _run_grab_thread(
    studio,
    pool: list[str],
    rounds: int,
    all_proxies: bool,
    prefer_held: bool,
    allocate_new: bool = False,
) -> None:
    try:
        grab_worker(studio, pool, rounds, all_proxies, prefer_held, allocate_new=allocate_new)
    finally:
        with studio._work:
            studio._grab_threads.discard(threading.current_thread())
            studio._work.notify_all()


def rearm_idle_if_holding(studio) -> None:
    """Put the previous hold policy back after a grab that did not take a new card."""
    with studio._lock:
        hold = (
            bool(studio.gpu_leases.managed())
            and not studio._grab_canceled
            and studio.phase not in {"stopping", "idle"}
            and not studio._running
            and not studio._queue
        )
        minutes = studio.idle_seconds // 60
    if not hold:
        return
    if minutes <= 0:
        studio.cancel_idle()
        return
    studio.arm_idle()
    studio.log(f"抢卡未成功，原运行时仍按空闲 {minutes} 分钟后释放")


def release_late_session(studio, acquired: Acquisition) -> None:
    if not acquired.created:
        return
    session = acquired.session
    try:
        with studio._release_lock:
            with studio._work:
                if acquired.epoch != studio.gpu_leases.epoch:
                    return
            studio.colab.discard_acquired_session(session)
        studio.log(f"已释放晚到的算力 {session.endpoint}")
    except Exception as exc:
        studio.log(f"释放晚到的算力 {session.endpoint} 失败：{exc}")
        studio.set_phase("error", str(exc))


def grab_worker(
    studio,
    pool: list[str],
    rounds: int,
    all_proxies: bool,
    prefer_held: bool,
    *,
    allocate_new: bool = False,
) -> None:
    try:
        studio.log(f"开始抢卡：{'/'.join(pool)}，{rounds} 轮" + ("，全部代理" if all_proxies else ""))
        acquired = studio._acquire_session(pool, rounds, all_proxies, prefer_held=prefer_held, allocate_new=allocate_new)
        session = acquired.session
        with studio._work:
            aborted = (studio._grab_canceled or studio.phase in {"stopping", "idle"}
                       or acquired.epoch != studio.gpu_leases.epoch)
            if not aborted:
                studio.gpu_leases.record(acquired)
                studio.active_gpu = f"{session.accelerator} ({session.machine_shape})"
                studio.set_phase("ready")
                studio.colab.invalidate_status()
                if studio._grab_plan is not None:
                    studio._grab_plan = None
                    studio._save_state_locked()
                waiting = next((j for j in studio._queue if j["payload"].get("wait_for_gpu")), None)
                if waiting:
                    studio.log(f"已持有 {session.accelerator}，开始执行等待任务 {waiting['id']}")
                    studio._start_job_locked(waiting, session)
                elif not studio.gpu_leases.get(session.endpoint):
                    studio.arm_idle()
                    studio.log(f"使用已有 {session.accelerator}，此实例需手动释放")
                elif studio.idle_seconds <= 0:
                    studio.log(f"已持有 {session.accelerator}，设置为永不超期，不会自动释放。")
                else:
                    studio.arm_idle()
                    studio.log(f"已持有 {session.accelerator}，空闲 {studio.idle_seconds // 60} 分钟后自动释放。")
        if aborted:
            release_late_session(studio, acquired)
    except Exception as exc:
        with studio._work:
            aborted = studio.phase in {"stopping", "idle"} or studio._grab_canceled
            if aborted:
                studio.log("抢卡已取消：" + str(exc))
            else:
                studio.log("抢卡失败：" + str(exc))
                studio.set_phase("error", str(exc)[:400])
                rearm_idle_if_holding(studio)
    finally:
        with studio._work:
            if (
                studio._grab_canceled
                and studio.phase == "starting"
                and studio._grab_progress is not None
                and not studio._closing
            ):
                studio.set_phase("ready" if studio.active_gpu else "idle")
                if studio.active_gpu and not studio._queue:
                    studio.arm_idle()
            if not studio._closing and studio._grab_plan is not None:
                studio._grab_plan = None
                studio._save_state_locked()
            studio._grabbing = False
            if hasattr(studio.colab, "set_grab_state"):
                studio.colab.set_grab_state(grabbing=False)
            studio._wake_runner_locked()
        if hasattr(studio, "notify_state_changed"):
            studio.notify_state_changed()


def legacy_job_session(studio, p: dict, cancel_check: Callable[[], bool]):
    candidates = list(p.get("gpu_pool") or [p["gpu"]])
    if p.get("auto_fallback") and len(candidates) == 1:
        spec = resolve_model_spec(p.get("model"), mode="image")
        high_vram = p["mode"] == "video" or (spec is not None and spec.id == "flux2-dev")
        order = ["H100", "G4", "A100", "L4", "T4"] if high_vram else ["A100", "H100", "G4", "L4", "T4"]
        try:
            rep = studio.colab.status_report(blocking=False)
        except TypeError:
            rep = studio.colab.status_report()
        elig = [str(x).upper() for x in (rep.get("eligible_gpus") or [])]
        for g in order:
            if (not elig or g in elig) and g not in candidates:
                candidates.append(g)

    poll_rounds = int(p.get("poll_rounds") or 1)
    return studio._acquire_session(candidates, poll_rounds, bool(p.get("poll_all_proxies")), cancel_check)


def _release_endpoint(studio, endpoint: str) -> bool:
    """Called with the release lock and an endpoint reservation, never the queue lock."""
    released, remaining = studio.colab.release_endpoint(endpoint)
    with studio._work:
        studio.gpu_leases.forget(endpoint)
        for key in [k for k in studio._remote_ref_cache if k[0] == endpoint]:
            studio._remote_ref_cache.pop(key, None)
        studio.active_gpu = ", ".join(remaining)
        if not studio._running and not studio._releasing_all:
            studio.set_phase("ready" if remaining else "idle")
            if not remaining or not studio.gpu_leases.managed():
                studio.cancel_idle()
    studio.log(f"已释放算力 {endpoint}" if released else f"算力 {endpoint} 已不在持有列表")
    return released


def release_endpoint(studio, endpoint: str) -> bool:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("请指定要释放的算力端点")
    with studio._release_lock:
        with studio._work:
            if studio._grabbing or studio._releasing_all or studio._closing:
                raise StateConflict("正在申请或释放算力，请稍后重试")
            for job in studio._running.values():
                if not job.get("runtime_endpoint") or job["runtime_endpoint"] == endpoint:
                    raise StateConflict(f"任务 {job['id']} 正在使用或连接算力，请等任务结束后释放")
            for job in studio._queue:
                if job["payload"].get("runtime_endpoint") == endpoint:
                    raise StateConflict(f"排队任务 {job['id']} 已指定此卡，请等任务结束或移出队列后释放")
            studio._releasing.add(endpoint)
            studio._wake_runner_locked()
        try:
            return _release_endpoint(studio, endpoint)
        finally:
            with studio._work:
                studio._releasing.discard(endpoint)
                if (
                    studio.active_gpu
                    and not studio._running
                    and not studio._queue
                    and not studio._closing
                    and not studio._releasing_all
                    and studio.idle_deadline <= time.time()
                ):
                    studio.arm_idle()
                studio._wake_runner_locked()


def _rollback_release_all_locked(studio, prev_state: dict) -> None:
    studio._releasing_all = False
    studio._grab_canceled = prev_state["grab_canceled"]
    for jid, (had_cancel, prev_cancel, had_rel, prev_rel) in prev_state["running_flags"].items():
        job = studio._running.get(jid)
        if job is None:
            continue
        if had_cancel:
            job["cancel_requested"] = prev_cancel
        else:
            job.pop("cancel_requested", None)
        if had_rel:
            job["release_all"] = prev_rel
        else:
            job.pop("release_all", None)
    studio.phase = prev_state["phase"]
    studio.error = prev_state["error"]
    studio._error_id = prev_state["error_id"]
    if prev_state["had_idle_timer"] and studio.active_gpu and studio.idle_seconds > 0 and not studio._closing:
        try:
            studio.arm_idle()
        except Exception:
            studio.cancel_idle()
    studio._wake_runner_locked()


def _finalize_cleared_queue_unlocked(
    studio,
    n_cleared: int,
    to_clean: list[str],
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]],
) -> None:
    if to_clean:
        queue_state.cleanup_job_refs_best_effort(studio, to_clean)
    if n_cleared:
        studio.log(f"已清空队列（{n_cleared} 个任务）")
    if pending_callbacks:
        queue_state.dispatch_job_finished(studio, pending_callbacks)


def _begin_release_all_locked(studio) -> tuple[bool, int, list[str], list[tuple[Callable[[dict], None] | None, dict]], dict]:
    if studio._releasing_all or studio._closing:
        return False, 0, [], [], {}
    prev_state = {
        "grab_canceled": studio._grab_canceled,
        "phase": studio.phase,
        "error": studio.error,
        "error_id": studio._error_id,
        "had_idle_timer": studio._idle_timer is not None,
        "running_flags": {
            jid: (
                "cancel_requested" in job,
                job.get("cancel_requested"),
                "release_all" in job,
                job.get("release_all"),
            )
            for jid, job in studio._running.items()
        },
    }
    studio._releasing_all = True
    try:
        studio._grab_canceled = True
        for job in studio._running.values():
            if not job.get("committing"):
                job["cancel_requested"] = True
            job["release_all"] = True
        n_cleared, to_clean, pending_callbacks = queue_state.clear_queue_locked(studio)
        studio.cancel_idle()
        studio.set_phase("stopping")
        studio._wake_runner_locked()
    except Exception:
        _rollback_release_all_locked(studio, prev_state)
        raise
    return True, n_cleared, to_clean, pending_callbacks, prev_state


def finish_release_all(studio) -> None:
    try:
        studio.colab.interrupt_active()
        with studio._release_lock:
            released = studio.colab.release_all()
        with studio._lock:
            studio._remote_ref_cache.clear()
            for receipt in studio.gpu_leases.managed():
                studio.gpu_leases.forget(receipt.endpoint)
            studio.active_gpu = ""
            studio.set_phase("idle")
        if released:
            studio.log("已释放 Colab 运行时：" + "、".join(released) + "。算力已停止计费。")
        else:
            studio.log("当前没有运行中的 Colab 实例。")
    except Exception as exc:
        studio.log(f"释放算力失败：{exc}")
        studio.set_phase("error", str(exc))
    finally:
        with studio._work:
            studio._releasing_all = False
            studio._wake_runner_locked()
        if hasattr(studio, "notify_state_changed"):
            studio.notify_state_changed()


def start_release_all(studio) -> bool:
    n_cleared = 0
    to_clean: list[str] = []
    pending_callbacks: list[tuple[Callable[[dict], None] | None, dict]] = []
    try:
        with studio._work:
            started, n_cleared, to_clean, pending_callbacks, prev_state = _begin_release_all_locked(studio)
            if not started:
                return False
            thread = threading.Thread(
                target=_run_release_all_thread,
                args=(studio,),
                daemon=True,
                name="colab-release-all",
            )
            studio._release_threads.add(thread)
            try:
                thread.start()
            except Exception:
                studio._release_threads.discard(thread)
                _rollback_release_all_locked(studio, prev_state)
                raise
        return True
    finally:
        _finalize_cleared_queue_unlocked(studio, n_cleared, to_clean, pending_callbacks)


def _run_release_all_thread(studio) -> None:
    try:
        finish_release_all(studio)
    finally:
        with studio._work:
            studio._release_threads.discard(threading.current_thread())
            studio._work.notify_all()


def release_idle(studio, timer: threading.Timer) -> None:
    """Release only confirmed allocations, with no queue clearing or account-wide interruption."""
    with studio._release_lock:
        with studio._work:
            if (timer is not studio._idle_timer or studio._closing or studio._releasing_all or studio._releasing
                    or studio._running or studio._queue or studio._grabbing):
                return
            studio.cancel_idle()
            owned = studio.gpu_leases.managed()
            if not owned:
                return
            studio._releasing.update(item.endpoint for item in owned)
            studio._wake_runner_locked()
        try:
            for receipt in owned:
                endpoint = receipt.endpoint
                with studio._work:
                    if (studio.gpu_leases.get(endpoint) != receipt or studio._closing or studio._queue
                            or studio._running or studio._grabbing or studio._releasing_all):
                        break
                try:
                    _release_endpoint(studio, endpoint)
                except Exception as exc:
                    studio.log(f"空闲释放 {endpoint} 失败：{exc}")
        finally:
            with studio._work:
                studio._releasing.difference_update(item.endpoint for item in owned)
                if not (studio._queue or studio._running or studio._grabbing or studio._releasing_all):
                    studio.arm_idle()
                studio._wake_runner_locked()
    studio.notify_state_changed()


def release_all(studio) -> None:
    with studio._work:
        started, n_cleared, to_clean, pending_callbacks, _ = _begin_release_all_locked(studio)
        if not started:
            return
    try:
        _finalize_cleared_queue_unlocked(studio, n_cleared, to_clean, pending_callbacks)
    finally:
        finish_release_all(studio)
