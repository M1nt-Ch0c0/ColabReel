"""Process shutdown, transport and admission obey explicit service contracts."""
from pathlib import Path
from unittest.mock import patch

import pytest

from draw_studio.runtime import Runtime, ShutdownDrainError


def runtime(tmp_path: Path):
    (tmp_path / "secret.env").write_text("password=test\ntoken=test\n", encoding="utf-8")
    return Runtime.open(tmp_path)


def test_one_owner_closes_the_shared_database_once(tmp_path):
    rt = runtime(tmp_path)
    with patch.object(rt.harness_store, "close", wraps=rt.harness_store.close) as close:
        rt.shutdown()
        assert close.call_count == 1


def test_a_drain_exception_cannot_close_the_database_but_other_writers_are_stopped(tmp_path):
    rt = runtime(tmp_path)
    try:
        with patch.object(rt.harness_sessions, "shutdown", side_effect=OSError("worker state unknown")), \
             patch.object(rt.studio, "shutdown", wraps=rt.studio.shutdown) as stop:
            with pytest.raises(ShutdownDrainError, match="harness_sessions"):
                rt.shutdown(drain_timeout=.3)
            assert stop.call_count == 1
            assert rt.harness_store.db.execute("SELECT 1").fetchone()[0] == 1
    finally:
        rt.shutdown()


def test_observing_the_public_colab_api_does_not_change_sse_cache_behavior(tmp_path):
    rt = runtime(tmp_path)
    try:
        with patch.object(rt.colab, "status_report", return_value={"unexpected": True}) as live, \
             patch.object(rt.colab, "cached_status_report", return_value={"cached": True}) as cache:
            assert rt._colab_status_for_sse() == {"cached": True}
            live.assert_not_called()
            cache.assert_called_once()
    finally:
        rt.shutdown()


def test_internal_typeerror_is_not_a_request_to_requery_without_cancellation(tmp_path):
    from draw_studio.generation.job_execution import _query_held_gpu_sessions

    rt = runtime(tmp_path)
    calls = []

    def failing_query(*, cancel_check=None):
        calls.append(cancel_check)
        raise TypeError("internal failure")

    try:
        with patch.object(rt.colab, "held_gpu_sessions", new=failing_query):
            with pytest.raises(TypeError, match="internal failure"):
                _query_held_gpu_sessions(rt.studio)
        assert len(calls) == 1 and callable(calls[0])
    finally:
        rt.shutdown()


@pytest.mark.parametrize("owner", ["operations", "session_sync"])
def test_background_writers_hold_database_open_until_their_work_has_finished(tmp_path, owner):
    from threading import Event

    rt = runtime(tmp_path)
    entered, release, done = Event(), Event(), Event()

    def write():
        entered.set()
        if release.wait(5):
            rt.harness_store.set_setting("late", {"writer": owner})
            done.set()

    pool = rt.operations._retry_executor if owner == "operations" else rt.session_sync._executor
    try:
        pool.submit(write)
        assert entered.wait(2)
        with pytest.raises(ShutdownDrainError, match=owner):
            rt.shutdown(drain_timeout=.05)
        release.set()
        assert done.wait(2)
        assert rt.harness_store.get_setting("late", {}) == {"writer": owner}
    finally:
        release.set()
        rt.shutdown()
