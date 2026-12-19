"""A visible Colab assignment permits use, never implicit account-wide release."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from draw_studio.errors import StateConflict
from draw_studio.generation import allocation
from draw_studio.generation.parameters import normalize_job
from tests.harness_fixture import local_runtime


def card(endpoint):
    return SimpleNamespace(endpoint=endpoint, accelerator="A100", machine_shape="HIGH_RAM")


def grab(rt, endpoint, *, created):
    def answer(**options):
        if created:
            options["on_allocated"]()
        return card(endpoint)

    with patch.object(rt.colab, "has_credentials", return_value=True), \
         patch.object(rt.colab, "ensure_session", side_effect=answer):
        rt.studio.grab_card(["A100"], 1, False)
        with rt.studio._work:
            assert rt.studio._work.wait_for(lambda: not rt.studio._grabbing, timeout=4)
            assert rt.studio.phase == "ready", rt.studio.error


def test_borrowed_assignment_does_not_create_idle_release_authority(tmp_path):
    with local_runtime(tmp_path) as rt:
        grab(rt, "desktop", created=False)
        assert rt.studio.active_gpu
        assert rt.studio._idle_timer is None
        assert rt.studio.snapshot()["managed_endpoints"] == []


def test_idle_release_is_per_managed_allocation_even_if_borrowed_assignments_are_visible(tmp_path):
    with local_runtime(tmp_path) as rt:
        grab(rt, "mine", created=True)
        grab(rt, "desktop", created=False)
        timer = rt.studio._idle_timer
        assert timer is not None
        with patch.object(rt.colab, "release_endpoint", return_value=(True, ["A100"])) as release, \
             patch.object(rt.colab, "release_all", return_value=[]) as account, \
             patch.object(rt.colab, "interrupt_active") as interrupt:
            timer.function()
            timer.function()
            assert release.call_args_list == [(("mine",), {})]
            account.assert_not_called()
            interrupt.assert_not_called()
            assert rt.studio.snapshot()["managed_endpoints"] == []
            rt.studio.release_all()
            account.assert_called_once()


def test_running_and_pinned_jobs_exclude_release_and_stale_timers(tmp_path):
    with local_runtime(tmp_path) as rt, patch.object(rt.studio, "_start_runner_locked"):
        grab(rt, "mine", created=True)
        stale_timer = rt.studio._idle_timer
        rt.studio.arm_idle()
        active_timer = rt.studio._idle_timer
        with patch.object(rt.colab, "release_endpoint", return_value=(True, [])) as release:
            stale_timer.function()
            release.assert_not_called()
            job, = rt.studio.enqueue_with_refs(dict(normalize_job({"prompt": "test"}), runtime_endpoint="mine"))
            active_timer.function()
            with pytest.raises(StateConflict):
                rt.studio.release_endpoint("mine")
            release.assert_not_called()
            assert rt.studio.find_job(job["id"])["status"] == "queued"


@pytest.mark.parametrize("created", [False, True])
def test_late_acquisition_is_discarded_only_if_it_was_new(tmp_path, created):
    with local_runtime(tmp_path) as rt:
        def delayed(**options):
            if created:
                options["on_allocated"]()
            with rt.studio._work:
                rt.studio._grab_canceled = True
            return card("late")

        rt.studio.set_phase("starting")
        with patch.object(rt.colab, "ensure_session", side_effect=delayed), \
             patch.object(rt.colab, "discard_acquired_session") as drop:
            allocation.grab_worker(rt.studio, ["A100"], 1, False, False)
        assert drop.call_count == int(created)


def test_restart_and_account_change_cannot_reclaim_release_authority_from_history(tmp_path):
    with local_runtime(tmp_path) as rt:
        grab(rt, "mine", created=True)
        receipt = rt.studio.gpu_leases.get("mine")
        assert receipt and rt.studio.gpu_leases.binding(card("mine"))["allocation_id"] == receipt.allocation_id
        old = rt.studio._idle_timer
        rt.studio.reset_gpu_ownership()
        assert rt.studio.gpu_leases.binding(card("mine"))["runtime_ownership"] == "borrowed"
        grab(rt, "new", created=True)
        with patch.object(rt.colab, "release_endpoint") as release:
            old.function()
            release.assert_not_called()
        assert rt.studio.snapshot()["managed_endpoints"] == ["new"]
        rt.studio.set_idle_minutes(3)
    with local_runtime(tmp_path) as fresh:
        fresh.recover()
        assert fresh.studio.gpu_leases.binding(card("new"))["runtime_ownership"] == "borrowed"
        fresh.studio.arm_idle()
        assert not fresh.studio.snapshot()["managed_endpoints"]
        assert fresh.studio._idle_timer is None


def test_idle_release_failure_rearms_only_the_unreleased_allocations(tmp_path):
    with local_runtime(tmp_path) as rt:
        grab(rt, "mine", created=True)
        grab(rt, "later", created=True)
        old = rt.studio._idle_timer
        with patch.object(rt.colab, "release_endpoint", side_effect=[(True, ["A100"]), OSError("offline")]):
            old.function()
        assert rt.studio.snapshot()["managed_endpoints"] == ["later"]
        assert rt.studio._idle_timer not in (None, old)
