"""Crash recovery, quarantine, and atomic queue and gallery mutations."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
import time
from pathlib import Path

import pytest

from draw_studio.gallery import Store
from draw_studio.generation import queue_state, references
from draw_studio.generation.parameters import normalize_job
from draw_studio.generation.studio import Studio
from draw_studio.logs import LogBuffer
from draw_studio.runtime import (
    Runtime,
    open_runtime,
)
from tests.storage_fixture import _make_png, _StubColab


def test_gallery_save_failure_cleans_provisional_files_without_metadata_less_round(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    src = tmp_path / "sample.png"
    src.write_bytes(_make_png((64, 64), (50, 120, 210)))
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"\xff\xd8" + b"0" * 128 + b"\xff\xd9")

    monkeypatch.setattr(store, "_write_meta", lambda path, data: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")))
    with pytest.raises(OSError):
        store.save(src, "image", {"prompt": "will fail meta", "job_id": "j0001"}, thumb)

    assert store.list()["rounds"] == []
    leftover = [p.name for p in store.rounds.iterdir() if p.name != ".seq"]
    assert leftover == [], f"Provisional or metadata-less round files leaked: {leftover}"
    assert not (store.out / "latest.png").exists()


def test_corrupt_queue_json_quarantined_and_preserved_across_shutdown(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    corrupt_text = "{corrupt queue json!!!"
    studio.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio.queue_state_path.write_text(corrupt_text, encoding="utf-8")

    rec = studio.recover()
    assert rec == {"queued": 0, "interrupted": None}
    assert studio._queue_state_corrupt is True
    quarantined = list(store.out.glob("queue.json.corrupt.*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == corrupt_text

    # Automatic save during shutdown must NOT clobber the corrupt queue.json with an empty queue!
    studio.shutdown()
    assert studio.queue_state_path.read_text(encoding="utf-8") == corrupt_text


# ── Wash-2 W2F-2 Regressions (P0/P1/P2) ────────────────────────────────


def test_w2a_p0_01_corrupt_queue_quarantine_structural_validation_and_ref_preservation(tmp_path, monkeypatch):
    # 1. Backup creation OSError -> _queue_state_corrupt stays True, strict save refuses overwrite.
    root1 = tmp_path / "case1"
    log = LogBuffer()
    store1 = Store(root1 / "out", log)
    studio1 = Studio(root1, {}, _StubColab(), store1, log, 600)
    corrupt_raw = "{broken json!!!"
    studio1.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio1.queue_state_path.write_text(corrupt_raw, encoding="utf-8")

    monkeypatch.setattr(queue_state.shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
    assert studio1.recover() == {"queued": 0, "interrupted": None}
    assert studio1._queue_state_corrupt is True
    assert studio1._queue_quarantine_path is None
    with studio1._lock:
        with pytest.raises(OSError):
            studio1._save_state_locked(strict=True)
    assert studio1._queue_state_corrupt is True
    assert studio1.queue_state_path.read_text(encoding="utf-8") == corrupt_raw
    studio1.shutdown()
    assert studio1.queue_state_path.read_text(encoding="utf-8") == corrupt_raw
    monkeypatch.undo()

    # 2. Structurally invalid JSON payloads are quarantined cleanly without crashing or mutating state.
    for idx, bad_payload in enumerate([
        {"history": 1},
        {"queue": "not-a-list"},
        {"running": 42},
        {"queue": [{"id": "j0001", "payload": {"prompt": "x"}, "ref_blob_count": "bad"}]},
        {"queue": [{"id": "j0002", "payload": {"prompt": "x"}, "ref_blob_count": -1}]},
    ]):
        croot = tmp_path / f"struct_{idx}"
        st_c = Studio(croot, {}, _StubColab(), Store(croot / "out", log), log, 600)
        st_c.idle_seconds = 900
        st_c.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
        st_c.queue_state_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert st_c.recover() == {"queued": 0, "interrupted": None}
        assert st_c._queue_state_corrupt is True
        assert st_c.idle_seconds == 900
        assert len(list((croot / "out").glob("queue.json.corrupt.*"))) == 1
        st_c.shutdown()

    # 3. After successful quarantine + replacement strict save + restart, old queue's ref binaries are NOT GC'd.
    root3 = tmp_path / "case3"
    store3 = Store(root3 / "out", log)
    studio3 = Studio(root3, {}, _StubColab(), store3, log, 600)
    studio3.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    old_ref = studio3.queue_refs_dir / "j0001old_first.bin"
    old_ref.write_bytes(b"precious-old-ref")
    studio3.queue_state_path.write_text("{corrupt-with-refs", encoding="utf-8")
    assert studio3.recover() == {"queued": 0, "interrupted": None}
    assert len(list(store3.out.glob("queue.json.corrupt.*"))) == 1

    # Strict replacement save (e.g. user submits a new job) succeeds after quarantine exists.
    monkeypatch.setattr(studio3, "_start_runner_locked", lambda: False)
    studio3.enqueue(normalize_job({"prompt": "replacement job"}))
    assert studio3._queue_state_corrupt is False
    studio3.shutdown()

    # Next restart MUST NOT prune old_ref while a quarantined corrupt queue file exists!
    studio3_restarted = Studio(root3, {}, _StubColab(), Store(root3 / "out", log), log, 600)
    monkeypatch.setattr(studio3_restarted, "_start_runner_locked", lambda: False)
    rec3 = studio3_restarted.recover()
    assert rec3["queued"] == 1
    assert old_ref.is_file() and old_ref.read_bytes() == b"precious-old-ref"
    studio3_restarted.shutdown()


def test_w2a_p0_03_trash_delete_metadata_first_and_conservative_auto_purge(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    vid = tmp_path / "old.mp4"
    vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 2048)
    rid = store.save(vid, "video", {"prompt": "old 9-day clip"})

    # Make the media file 9 days old (> 7 day TRASH_DAYS retention).
    nine_days_ago = time.time() - 9 * 86400
    media_file = store.rounds / f"{rid}.mp4"
    os.utime(media_file, (nine_days_ago, nine_days_ago))

    # 1. Inject failure moving media after trash/{rid}.json was written -> rolls back cleanly, round stays intact.
    orig_replace = os.replace

    def fail_media_move(src, dst):
        if Path(src).name == f"{rid}.mp4" and Path(dst).parent == store.trash:
            raise OSError(errno.EIO, "simulated rename failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_media_move)
    with pytest.raises(OSError):
        store.delete([rid])
    monkeypatch.undo()
    assert media_file.is_file()
    assert not (store.trash / f"{rid}.mp4").exists()
    assert not (store.trash / f"{rid}.json").exists()

    # 2. Normal soft delete writes trash/{rid}.json with deleted_at BEFORE moving media.
    replace_order: list[str] = []

    def track_replace(src, dst):
        if Path(dst).parent == store.trash:
            replace_order.append(Path(dst).name)
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", track_replace)
    res = store.delete([rid])
    monkeypatch.undo()
    assert res["deleted"] == [rid]
    assert replace_order[0] == f"{rid}.json"
    assert replace_order[-1] == f"{rid}.mp4"
    assert not (store.rounds / f"{rid}.json").exists()

    # 3. Simulate interrupted legacy trash move: 9-day-old media in trash/ with NO trash/{rid}.json!
    rid2 = store.save(vid, "video", {"prompt": "interrupted trash move"})
    m2 = store.rounds / f"{rid2}.mp4"
    os.utime(m2, (nine_days_ago, nine_days_ago))
    orig_replace(m2, store.trash / f"{rid2}.mp4")
    # rounds/{rid2}.json still exists (missing deleted_at), trash/{rid2}.json does NOT exist.
    assert not (store.trash / f"{rid2}.json").exists()
    store.auto_purge()
    assert (store.trash / f"{rid2}.mp4").is_file(), "auto_purge must NOT delete newly trashed older work!"
    assert (store.trash / f"{rid2}.json").is_file()
    assert not (store.rounds / f"{rid2}.json").exists()

    # 4. Even with ZERO metadata files anywhere, missing deleted_at falls back conservatively to now (never media mtime).
    bare_mp4 = store.trash / "099.mp4"
    bare_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"1" * 2048)
    os.utime(bare_mp4, (nine_days_ago, nine_days_ago))
    store.auto_purge()
    assert bare_mp4.is_file()
    items = {it["id"]: it for it in store.trash_list()["items"]}
    assert items["099"]["deleted_at"] > time.time() - 60


def test_w2a_p0_04_reference_enospc_preserves_committed_first_last_and_replace(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    img_a = _make_png((64, 64), (200, 20, 20))
    img_b = _make_png((64, 64), (20, 200, 20))
    img_last = _make_png((64, 64), (20, 20, 200))
    img_new = _make_png((64, 64), (240, 240, 10))

    studio.set_ref("first", img_a, "orig-a")
    item_b = studio.add_ref(img_b, "orig-b")
    studio.set_ref("last", img_last, "orig-last")

    def fail_enospc(st, meta):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(references, "save_refs_meta_locked", fail_enospc)

    # 1. set_ref("last") ENOSPC must preserve previously committed last_frame.bin & metadata!
    with pytest.raises(OSError):
        studio.set_ref("last", img_new, "failed-last")
    assert references.read_last_ref_bytes(studio) == img_last
    assert (tmp_path / "last_frame.bin").read_bytes() == img_last
    assert studio.refs_report()["last"]["source"] == "orig-last"

    # 2. set_ref("first") ENOSPC must preserve previously committed first ref & reference.bin!
    with pytest.raises(OSError):
        studio.set_ref("first", img_new, "failed-first")
    assert studio.ref_blobs() == [img_a, img_b]
    assert (tmp_path / "reference.bin").read_bytes() == img_a
    assert studio.refs_report()["first"]["source"] == "orig-a"

    # 3. replace_ref ENOSPC must preserve item_b bytes & metadata!
    with pytest.raises(OSError):
        studio.replace_ref(item_b["id"], img_new, "failed-replace")
    assert studio.ref_blobs() == [img_a, img_b]

    # 4. clear_ref ENOSPC must NOT delete committed files!
    with pytest.raises(OSError):
        studio.clear_ref("last")
    with pytest.raises(OSError):
        studio.clear_ref("first")
    assert references.read_last_ref_bytes(studio) == img_last
    assert studio.ref_blobs() == [img_a, img_b]

    # 5. Once space returns, replace_ref preserves logical id and updates bytes + legacy alias.
    monkeypatch.undo()
    replaced = studio.replace_ref(item_b["id"], img_new, "ok-replace")
    assert replaced["id"] == item_b["id"]
    assert studio.ref_blobs() == [img_a, img_new]
    studio.set_ref("last", img_new, "ok-last")
    assert references.read_last_ref_bytes(studio) == img_new
    assert (tmp_path / "last_frame.bin").read_bytes() == img_new
    studio.shutdown()


def test_w2a_p0_08_legacy_queue_error_redacted_on_recovery_public_and_reserialize(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    raw_err = (
        "HTTP 500 X-Colab-Runtime-Proxy-Token: LEGACY_HDR_SECRET "
        "url=https://ep.invalid/api?colab-runtime-proxy-token=LEGACY_URL_SECRET "
        "hf_" + "Q" * 24
    )
    legacy_q = {
        "version": 1,
        "history": [{
            "id": "j0001legacy",
            "payload": normalize_job({"prompt": "old err"}),
            "status": "error",
            "created_at": int(time.time()) - 100,
            "finished_at": int(time.time()) - 90,
            "error": raw_err,
        }],
        "queue": [],
    }
    studio.queue_state_path.parent.mkdir(parents=True, exist_ok=True)
    studio.queue_state_path.write_text(json.dumps(legacy_q), encoding="utf-8")

    studio.recover()
    pub = studio.find_job("j0001legacy")
    assert pub is not None
    for secret in ("LEGACY_HDR_SECRET", "LEGACY_URL_SECRET", "hf_" + "Q" * 24):
        assert secret not in pub["error"]
    persisted = studio.queue_state_path.read_text(encoding="utf-8")
    for secret in ("LEGACY_HDR_SECRET", "LEGACY_URL_SECRET", "hf_" + "Q" * 24):
        assert secret not in persisted
    # Direct job_public() also redacts any unredacted in-memory error.
    direct = queue_state.job_public({"id": "j2", "status": "error", "payload": normalize_job({"prompt": "p"}), "created_at": 1, "error": raw_err})
    assert direct is not None and "LEGACY_HDR_SECRET" not in direct["error"]
    studio.shutdown()


def test_w2a_p1_02_strict_enqueue_rollback_restores_all_memory_before_cleanup(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    studio.set_ref("first", _make_png(), "upload")

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    cleanup_attempts: list[str] = []

    def failing_cleanup(st, jid):
        cleanup_attempts.append(jid)
        raise PermissionError("unlink failed")

    monkeypatch.setattr(queue_state, "cleanup_job_refs", failing_cleanup)
    with pytest.raises(OSError) as exc_info:
        studio.enqueue(normalize_job({"prompt": "three jobs", "count": 3, "has_image": True}))
    assert exc_info.value.errno == errno.ENOSPC
    assert len(studio._queue) == 0, "All 3 rolled-back jobs must be removed from _queue!"
    assert studio._job_seq == 0
    assert len(cleanup_attempts) == 3
    studio.shutdown()


def test_w2a_p1_03_queue_remove_and_clear_use_strict_persistence_with_rollback(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    j1 = studio.enqueue(normalize_job({"prompt": "job one"}))[0]["id"]
    j2 = studio.enqueue(normalize_job({"prompt": "job two"}))[0]["id"]

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    with pytest.raises(OSError) as exc_rm:
        studio.remove_queued(j1)
    assert exc_rm.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]
    assert len(studio._history) == 0

    with pytest.raises(OSError) as exc_cancel:
        studio.cancel_job(j1)
    assert exc_cancel.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]

    with pytest.raises(OSError) as exc_clear:
        studio.clear_queue()
    assert exc_clear.value.errno == errno.ENOSPC
    assert [j["id"] for j in studio._queue] == [j1, j2]
    assert len(studio._history) == 0

    # Once disk space returns, cancel commits strictly and restart does NOT resurrect canceled job.
    monkeypatch.undo()
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)
    assert studio.remove_queued(j1) is True
    assert studio.clear_queue() == 1
    studio.shutdown()

    restarted = Studio(tmp_path, {}, _StubColab(), Store(tmp_path / "out", log), log, 600)
    monkeypatch.setattr(restarted, "_start_runner_locked", lambda: False)
    rec = restarted.recover()
    assert rec["queued"] == 0
    assert restarted.find_job(j1)["status"] == "canceled"
    assert restarted.find_job(j2)["status"] == "canceled"
    restarted.shutdown()


def test_w2a_p1_06_recovery_preserves_done_running_entries_and_reconciles_gallery_job_id(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    png_src = tmp_path / "img.png"
    png_src.write_bytes(_make_png((64, 64), (10, 120, 220)))
    r1 = store.save(png_src, "image", {"prompt": "already done", "job_id": "j0001done"})
    r2 = store.save(png_src, "image", {"prompt": "saved before crash", "job_id": "j0002saved"})

    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)
    qdata = {
        "version": 2,
        "running": [
            {
                "id": "j0001done",
                "payload": normalize_job({"prompt": "already done"}),
                "status": "done",
                "round_id": r1,
                "created_at": int(time.time()) - 20,
            },
            {
                "id": "j0002saved",
                "payload": normalize_job({"prompt": "saved before crash"}),
                "status": "running",
                "round_id": None,
                "created_at": int(time.time()) - 10,
            },
        ],
        "queue": [],
        "history": [],
    }
    studio.queue_state_path.write_text(json.dumps(qdata), encoding="utf-8")

    rec = studio.recover()
    assert rec["interrupted"] is None
    j1 = studio.find_job("j0001done")
    j2 = studio.find_job("j0002saved")
    assert j1 is not None and j1["status"] == "done" and j1["round_id"] == r1 and j1["retryable"] is False
    assert j2 is not None and j2["status"] == "done" and j2["round_id"] == r2 and j2["retryable"] is False
    assert not j1.get("interrupted_restart")
    assert not j2.get("interrupted_restart")
    studio.shutdown()


def test_w2a_p1_07_cancel_during_store_save_returns_false_after_commit_point(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)

    cancel_results: list[bool] = []
    orig_save = store.save

    def cancel_inside_save(*args, **kwargs):
        jid = kwargs.get("meta", args[2])["job_id"]
        cancel_results.append(studio.cancel_job(jid))
        return orig_save(*args, **kwargs)

    store.save = cancel_inside_save  # type: ignore[method-assign]
    jid = studio.enqueue(normalize_job({"prompt": "commit point"}))[0]["id"]
    done = studio.wait_for_job(jid, timeout=5.0)
    assert cancel_results == [False], "cancel_job during Store.save() must return False once committing!"
    assert done["status"] == "done" and done["round_id"] == "001"
    raw_job = next(j for j in studio._history if j["id"] == jid)
    assert not raw_job.get("cancel_requested")
    assert colab.interrupted == 0
    studio.shutdown()


# ── Wash-3 W3F-1 Regressions (3A-P0-01..02, 3A-P1-03..04, 3A-P1-06..08) ────


def test_3a_p0_01_invalid_utf8_gallery_meta_and_failed_recovery_preserve_queue_and_refs(tmp_path, monkeypatch):
    # 1. Invalid UTF-8 gallery JSON must NOT crash Store._read_meta() or open_runtime() recovery,
    #    and unreadable gallery metadata conservatively blocks orphan ref cleanup.
    vol = tmp_path / "utf8_vol"
    vol.mkdir()
    secret = vol / "secret.env"
    secret.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret))
    monkeypatch.setenv("QP_DSH_ENABLED", "0")

    out = vol / "out"
    rounds = out / "rounds"
    qrefs = out / "queue_refs"
    rounds.mkdir(parents=True)
    qrefs.mkdir(parents=True)
    (rounds / "001.png").write_bytes(_make_png((32, 32), (10, 20, 30)))
    (rounds / "001.json").write_bytes(b"\xff\xfe\xfd invalid utf8")

    now = int(time.time())
    persisted_queue = {
        "version": 2,
        "idle_minutes": 10,
        "job_seq": 2,
        "running": [{
            "id": "j0001run",
            "payload": normalize_job({"prompt": "running job", "has_image": True}),
            "status": "running",
            "created_at": now - 30,
            "has_first_blob": True,
            "ref_blob_count": 1,
        }],
        "queue": [{
            "id": "j0002wait",
            "payload": normalize_job({"prompt": "queued job", "has_image": True}),
            "status": "queued",
            "created_at": now - 10,
            "has_first_blob": True,
            "ref_blob_count": 1,
        }],
        "history": [],
    }
    (out / "queue.json").write_text(json.dumps(persisted_queue), encoding="utf-8")
    ref1 = qrefs / "j0001run_first.bin"
    ref2 = qrefs / "j0002wait_first.bin"
    ref_orphan = qrefs / "j9999other_first.bin"
    ref1.write_bytes(_make_png((32, 32), (200, 10, 10)))
    ref2.write_bytes(_make_png((32, 32), (10, 200, 10)))
    ref_orphan.write_bytes(b"keep-while-gallery-incomplete")

    st = Store(out, LogBuffer())
    assert st._read_meta(rounds / "001.json") == {}
    mapping, incomplete = st.job_round_map_checked()
    assert mapping == {} and incomplete is True

    rt = Runtime.open(vol)
    monkeypatch.setattr(rt.colab, "has_credentials", lambda: False)

    async def boot_with_bad_utf8():
        async with open_runtime(vol, services=rt):
            assert rt.studio._recovered is True
            assert len(rt.studio._queue) == 1
            assert rt.studio._queue[0]["id"] == "j0002wait"
            assert rt.studio.find_job("j0001run")["interrupted_restart"] is True

    asyncio.run(boot_with_bad_utf8())
    assert ref1.is_file() and ref2.is_file()
    # Unreadable gallery sidecar conservatively suppresses orphan ref GC.
    assert ref_orphan.is_file()

    # 2. If recovery raises BEFORE completing, open_runtime() shutdown MUST NOT overwrite queue.json!
    vol2 = tmp_path / "failed_recover_vol"
    vol2.mkdir()
    secret2 = vol2 / "secret.env"
    secret2.write_text("password=p\ntoken=t\n", encoding="utf-8")
    monkeypatch.setenv("QP_SECRET", str(secret2))
    out2 = vol2 / "out"
    qrefs2 = out2 / "queue_refs"
    qrefs2.mkdir(parents=True)
    raw_q_before = json.dumps(persisted_queue)
    (out2 / "queue.json").write_text(raw_q_before, encoding="utf-8")
    (qrefs2 / "j0001run_first.bin").write_bytes(_make_png((32, 32), (200, 10, 10)))
    (qrefs2 / "j0002wait_first.bin").write_bytes(_make_png((32, 32), (10, 200, 10)))

    rt_fail = Runtime.open(vol2)
    monkeypatch.setattr(
        rt_fail.store,
        "job_round_map_checked",
        lambda: (_ for _ in ()).throw(RuntimeError("injected recovery failure")),
    )

    async def boot_fail():
        async with open_runtime(vol2, services=rt_fail):
            pass

    with pytest.raises(RuntimeError, match="injected recovery failure"):
        asyncio.run(boot_fail())

    assert rt_fail.studio._recovered is False
    # Valid queue.json and both ref binaries MUST remain intact on disk!
    assert (out2 / "queue.json").read_text(encoding="utf-8") == raw_q_before
    assert (qrefs2 / "j0001run_first.bin").is_file()
    assert (qrefs2 / "j0002wait_first.bin").is_file()

    # Subsequent clean boot restores both jobs and both ref binaries intact!
    rt_ok = Runtime.open(vol2)
    monkeypatch.setattr(rt_ok.colab, "has_credentials", lambda: False)

    async def boot_ok():
        async with open_runtime(vol2, services=rt_ok):
            assert rt_ok.studio._recovered is True
            assert [j["id"] for j in rt_ok.studio._queue] == ["j0002wait"]
            assert rt_ok.studio.find_job("j0001run")["interrupted_restart"] is True

    asyncio.run(boot_ok())
    assert (qrefs2 / "j0001run_first.bin").is_file()
    assert (qrefs2 / "j0002wait_first.bin").is_file()


def test_3a_p0_02_queue_validation_quarantines_null_oversized_and_missing_history_fields(tmp_path, monkeypatch):
    log = LogBuffer()
    now = int(time.time())

    # 1. Explicit null for list sections (queue: null / history: null / running: null) quarantines cleanly
    #    and preserves existing reference snapshots without deleting them.
    for field_name in ("queue", "history", "running"):
        root = tmp_path / f"null_{field_name}"
        store = Store(root / "out", log)
        studio = Studio(root, {}, _StubColab(), store, log, 600)
        studio.queue_refs_dir.mkdir(parents=True, exist_ok=True)
        snap = studio.queue_refs_dir / "j0001keep_first.bin"
        snap.write_bytes(b"precious-ref")
        payload = {"version": 2, "queue": [], "history": [], "running": []}
        payload[field_name] = None
        studio.queue_state_path.write_text(json.dumps(payload), encoding="utf-8")

        assert studio.recover() == {"queued": 0, "interrupted": None}
        assert studio._queue_state_corrupt is True
        assert studio._recovered is False
        assert len(list(store.out.glob("queue.json.corrupt.*"))) == 1
        assert snap.is_file() and snap.read_bytes() == b"precious-ref"
        studio.shutdown()
        assert snap.is_file()

    # 2. Oversized queue (13 > QUEUE_MAX=12) quarantines without truncating or deleting job 13's ref across restarts.
    root_over = tmp_path / "oversized_queue"
    store_over = Store(root_over / "out", log)
    studio_over = Studio(root_over, {}, _StubColab(), store_over, log, 600)
    studio_over.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    thirteen = []
    for i in range(1, 14):
        jid = f"j{i:04d}oversized"
        thirteen.append({
            "id": jid,
            "payload": normalize_job({"prompt": f"job {i}", "has_image": True}),
            "status": "queued",
            "created_at": now - (20 - i),
            "has_first_blob": True,
            "ref_blob_count": 1,
        })
        (studio_over.queue_refs_dir / f"{jid}_first.bin").write_bytes(f"ref-{i}".encode())
    raw_over = json.dumps({"version": 2, "queue": thirteen, "history": [], "running": []})
    studio_over.queue_state_path.write_text(raw_over, encoding="utf-8")

    assert studio_over.recover() == {"queued": 0, "interrupted": None}
    assert studio_over._queue_state_corrupt is True
    assert studio_over.queue_state_path.read_text(encoding="utf-8") == raw_over
    assert (studio_over.queue_refs_dir / "j0013oversized_first.bin").is_file()
    studio_over.shutdown()
    assert studio_over.queue_state_path.read_text(encoding="utf-8") == raw_over

    # Second boot also refuses to truncate or delete job 13's ref!
    studio_over2 = Studio(root_over, {}, _StubColab(), Store(root_over / "out", log), log, 600)
    assert studio_over2.recover() == {"queued": 0, "interrupted": None}
    assert studio_over2._queue_state_corrupt is True
    assert (studio_over2.queue_refs_dir / "j0013oversized_first.bin").is_file()
    studio_over2.shutdown()

    # 3. History entries missing required status or created_at are quarantined cleanly
    #    so subsequent strict enqueue NEVER raises KeyError('status') or KeyError('created_at').
    for label, bad_row in (
        ("missing_status", {"id": "j0001hist", "payload": normalize_job({"prompt": "p"}), "created_at": now}),
        ("missing_created_at", {"id": "j0002hist", "payload": normalize_job({"prompt": "p"}), "status": "done"}),
    ):
        root_h = tmp_path / label
        store_h = Store(root_h / "out", log)
        studio_h = Studio(root_h, {}, _StubColab(), store_h, log, 600)
        studio_h.queue_state_path.write_text(
            json.dumps({"version": 2, "queue": [], "running": [], "history": [bad_row]}),
            encoding="utf-8",
        )
        assert studio_h.recover() == {"queued": 0, "interrupted": None}
        assert studio_h._queue_state_corrupt is True
        assert len(list(store_h.out.glob("queue.json.corrupt.*"))) == 1
        monkeypatch.setattr(studio_h, "_start_runner_locked", lambda: False)
        created = studio_h.enqueue(normalize_job({"prompt": "fresh strict enqueue"}))
        assert len(created) == 1
        studio_h.shutdown()


def test_3a_p1_03_strict_start_transition_and_queued_gallery_reconciliation(tmp_path, monkeypatch):
    log = LogBuffer()

    # 1. start_job_locked persists queued->running with strict=True BEFORE spawning worker thread;
    #    ENOSPC rolls back cleanly to _queue without executing on Colab!
    root1 = tmp_path / "strict_start"
    store1 = Store(root1 / "out", log)
    colab1 = _StubColab()
    studio1 = Studio(root1, {}, colab1, store1, log, 600)
    monkeypatch.setattr(studio1, "_start_runner_locked", lambda: False)
    jid = studio1.enqueue(normalize_job({"prompt": "strict start"}))[0]["id"]
    job_obj = studio1._queue[0]

    monkeypatch.setattr(
        queue_state,
        "atomic_write_json",
        lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
    )
    with studio1._work:
        with pytest.raises(OSError) as exc_info:
            studio1._start_job_locked(job_obj)
    assert exc_info.value.errno == errno.ENOSPC
    assert len(studio1._running) == 0
    assert len(studio1._job_threads) == 0
    assert [j["id"] for j in studio1._queue] == [jid]
    assert studio1._queue[0]["status"] == "queued"
    assert colab1.ensure_calls == 0
    monkeypatch.undo()
    studio1.shutdown()

    # 2. If queue.json still has a stale queued entry whose gallery round already committed,
    #    recovery reconciles it into history as done and NEVER executes it a second time!
    root2 = tmp_path / "stale_queue_committed"
    store2 = Store(root2 / "out", log)
    png_src = tmp_path / "done.png"
    png_src.write_bytes(_make_png((64, 64), (20, 140, 220)))
    committed_rid = store2.save(png_src, "image", {"prompt": "already saved", "job_id": "j0001dup"})

    colab2 = _StubColab()
    studio2 = Studio(root2, {}, colab2, store2, log, 600)
    studio2.queue_refs_dir.mkdir(parents=True, exist_ok=True)
    dup_ref = studio2.queue_refs_dir / "j0001dup_first.bin"
    dup_ref.write_bytes(_make_png((32, 32), (10, 10, 10)))
    studio2.queue_state_path.write_text(
        json.dumps({
            "version": 2,
            "running": [],
            "queue": [{
                "id": "j0001dup",
                "payload": normalize_job({"prompt": "already saved", "has_image": True}),
                "status": "queued",
                "created_at": int(time.time()) - 20,
                "has_first_blob": True,
                "ref_blob_count": 1,
            }],
            "history": [],
        }),
        encoding="utf-8",
    )

    rec = studio2.recover()
    assert rec == {"queued": 0, "interrupted": None}
    assert len(studio2._queue) == 0
    assert colab2.ensure_calls == 0
    found = studio2.find_job("j0001dup")
    assert found is not None and found["status"] == "done" and found["round_id"] == committed_rid
    assert store2.list()["total"] == 1
    assert not dup_ref.exists()
    studio2.shutdown()


def test_3a_p1_04_before_commit_hook_and_operation_queue_reconciliation(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    colab = _StubColab()
    studio = Studio(tmp_path, {}, colab, store, log, 600)
    monkeypatch.setattr(studio, "_start_runner_locked", lambda: False)

    ref_img = _make_png((48, 48), (120, 40, 200))
    payload = normalize_job({"prompt": "op frozen job", "has_image": True})
    payload["operation_id"] = "op_test_1"

    # 1. before_commit runs STRICTLY OUTSIDE studio._lock (zero blocking callbacks under state locks)
    #    and returning False aborts cleanly without mutating _queue, writing queue.json, or leaving staged ref files behind!
    saw_lock_held = []

    def reject_commit() -> bool:
        # Verify studio._lock is NOT held (another thread can acquire non-blocking immediately).
        probed = threading.Event()

        def probe():
            got = studio._lock.acquire(blocking=False)
            if got:
                studio._lock.release()
            probed.set()
            saw_lock_held.append(not got)

        t = threading.Thread(target=probe, daemon=True)
        t.start()
        assert probed.wait(2.0)
        t.join(timeout=2.0)
        return False

    aborted = studio.enqueue_frozen([("j0001superseded", payload)], [ref_img], None, None, before_commit=reject_commit)
    assert aborted == []
    assert saw_lock_held == [False]
    assert len(studio._queue) == 0
    assert not studio.queue_state_path.exists()
    assert not list(studio.queue_refs_dir.glob("*")) if studio.queue_refs_dir.exists() else True

    # 1b. Nonblocking in-memory invalidation between unlocked before_commit() and studio._lock commit aborts cleanly!
    def invalidate_just_before_commit() -> bool:
        studio.invalidate_job_ids(["j0001raced"])
        return True

    aborted_raced = studio.enqueue_frozen(
        [("j0001raced", payload)], [ref_img], None, None, before_commit=invalidate_just_before_commit
    )
    assert aborted_raced == []
    assert len(studio._queue) == 0
    assert not studio.queue_state_path.exists()
    assert not list(studio.queue_refs_dir.glob("*")) if studio.queue_refs_dir.exists() else True

    # 2. before_commit returning True commits cleanly.
    committed = studio.enqueue_frozen([("j0002active", payload)], [ref_img], None, None, before_commit=lambda: True)
    assert [j["id"] for j in committed] == ["j0002active"]
    assert [j["id"] for j in studio._queue] == ["j0002active"]
    assert studio._ref_snapshot_path("j0002active", "first").is_file()

    # 3. Explicit reconcile_operation_queue() cancels superseded operation-owned queued jobs strictly.
    studio.enqueue_frozen([("j0003stale", payload)], [ref_img], None, None)
    canceled = studio.reconcile_operation_queue(lambda op_id, jid: jid == "j0002active")
    assert canceled == ["j0003stale"]
    assert [j["id"] for j in studio._queue] == ["j0002active"]
    assert studio.find_job("j0003stale")["status"] == "canceled"
    assert not studio._ref_snapshot_path("j0003stale", "first").exists()
    studio.shutdown()

    # 4. On recovery, is_operation_job_active filters out superseded operation-owned queued jobs!
    studio_rec = Studio(tmp_path, {}, _StubColab(), Store(tmp_path / "out", log), log, 600)
    studio_rec.is_operation_job_active = lambda op_id, jid: False
    rec = studio_rec.recover()
    assert rec["queued"] == 0
    assert studio_rec.find_job("j0002active")["status"] == "canceled"
    assert not studio_rec._ref_snapshot_path("j0002active", "first").exists()
    studio_rec.shutdown()

    # 5. Before dispatch in run_loop, is_operation_job_active returning False cancels job instead of running Colab!
    root_disp = tmp_path / "dispatch_reconcile"
    colab_disp = _StubColab()
    studio_disp = Studio(root_disp, {}, colab_disp, Store(root_disp / "out", log), log, 600)
    studio_disp.is_operation_job_active = lambda op_id, jid: False
    created_disp = studio_disp.enqueue_frozen([("j0004cancelbefore", payload)], [ref_img], None, None)
    res_disp = studio_disp.wait_for_job(created_disp[0]["id"], timeout=5.0)
    assert res_disp["status"] == "canceled"
    assert colab_disp.ensure_calls == 0
    studio_disp.shutdown()


def test_3a_p1_06_trash_reconciliation_and_mutations_refuse_unreadable_metadata(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    src = tmp_path / "img.png"
    src.write_bytes(_make_png((64, 64), (50, 90, 180)))
    rid1 = store.save(src, "image", {"prompt": "keep my metadata", "seed": 4242, "job_id": "j-keep-1", "starred": True})
    rid2 = store.save(src, "image", {"prompt": "live round meta", "seed": 7777, "job_id": "j-live-2"})

    store.delete([rid1])
    trash_meta = store.trash / f"{rid1}.json"
    orig_trash_text = trash_meta.read_text(encoding="utf-8")
    rounds_meta = store.rounds / f"{rid2}.json"
    orig_rounds_text = rounds_meta.read_text(encoding="utf-8")

    # Case 1: Make trash sidecar unreadable via chmod 0o000 (when non-root) AND via simulated PermissionError.
    if os.geteuid() != 0:
        os.chmod(trash_meta, 0o000)
        os.chmod(rounds_meta, 0o000)
        try:
            # Constructing Store runs _reconcile_trash_locked() — MUST NOT overwrite unreadable trash sidecar!
            reopened = Store(tmp_path / "out", log)
            # Refuses destructive restore / soft-delete / set_star on unreadable sidecars!
            with pytest.raises(PermissionError):
                reopened.restore([rid1])
            with pytest.raises(PermissionError):
                reopened.delete([rid2])
            with pytest.raises(PermissionError):
                reopened.set_star(rid2, True)
            assert (reopened.trash / f"{rid1}.png").is_file()
            assert (reopened.rounds / f"{rid2}.png").is_file()
        finally:
            os.chmod(trash_meta, 0o644)
            os.chmod(rounds_meta, 0o644)
        assert trash_meta.read_text(encoding="utf-8") == orig_trash_text
        assert rounds_meta.read_text(encoding="utf-8") == orig_rounds_text
        parsed = json.loads(trash_meta.read_text(encoding="utf-8"))
        assert parsed["prompt"] == "keep my metadata" and parsed["seed"] == 4242 and parsed["starred"] is True

    # Case 2: Invalid UTF-8 / corrupt JSON in trash sidecar is also preserved untouched by reconciliation & restore.
    bad_bytes = b"\xff\xfe{corrupt"
    trash_meta.write_bytes(bad_bytes)
    reopened2 = Store(tmp_path / "out", log)
    assert trash_meta.read_bytes() == bad_bytes
    with pytest.raises(ValueError):
        reopened2.restore([rid1])
    assert (reopened2.trash / f"{rid1}.png").is_file()
    assert trash_meta.read_bytes() == bad_bytes

    # Case 3: Genuinely missing trash sidecar (FileNotFoundError) is still stamped conservatively.
    trash_meta.unlink()
    Store(tmp_path / "out", log)
    stamped = json.loads(trash_meta.read_text(encoding="utf-8"))
    assert stamped["deleted_at"] > time.time() - 60


def test_3a_p1_07_references_strict_reader_preserves_other_slots_on_unreadable_refs_json(tmp_path):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    img1 = _make_png((64, 64), (200, 10, 10))
    img2 = _make_png((64, 64), (10, 200, 10))
    img_last = _make_png((64, 64), (10, 10, 200))

    studio.set_ref("first", img1, "img-1")
    item2 = studio.add_ref(img2, "img-2")
    orig_refs_text = studio.refs_path.read_text(encoding="utf-8")

    # 1. Unreadable refs.json (chmod 0o000 on non-root) blocks mutations and preserves all committed slots.
    if os.geteuid() != 0:
        os.chmod(studio.refs_path, 0o000)
        try:
            with pytest.raises(PermissionError):
                studio.set_ref("last", img_last, "should-fail-last")
            with pytest.raises(PermissionError):
                studio.add_ref(img_last, "should-fail-add")
            with pytest.raises(PermissionError):
                studio.replace_ref(item2["id"], img_last, "should-fail-replace")
            with pytest.raises(PermissionError):
                studio.remove_ref(item2["id"])
            with pytest.raises(PermissionError):
                studio.clear_ref("first")
            with pytest.raises(PermissionError):
                studio.prepend_ref(img_last, "should-fail-prepend")
        finally:
            os.chmod(studio.refs_path, 0o644)
        assert studio.refs_path.read_text(encoding="utf-8") == orig_refs_text
        assert studio.ref_blobs() == [img1, img2]
        assert not (tmp_path / "last_frame.bin").exists()

    # 2. Invalid UTF-8 / corrupt JSON in refs.json also refuses mutations while read-only refs_report() stays safe.
    corrupt_bytes = b"\xff\xfe{not-valid-json"
    studio.refs_path.write_bytes(corrupt_bytes)
    assert isinstance(studio.refs_report(), dict)
    with pytest.raises(ValueError):
        studio.set_ref("last", img_last, "corrupt-last")
    assert studio.refs_path.read_bytes() == corrupt_bytes
    assert not (tmp_path / "last_frame.bin").exists()
    studio.shutdown()


def test_3a_p1_08_references_clear_leaves_zero_lnk_hardlinks_or_private_image_bytes(tmp_path, monkeypatch):
    log = LogBuffer()
    store = Store(tmp_path / "out", log)
    studio = Studio(tmp_path, {}, _StubColab(), store, log, 600)

    imgs = [
        _make_png((64, 64), (30 * i + 10, 20 * i + 20, 250 - 30 * i))
        for i in range(6)
    ]
    for idx, raw in enumerate(imgs):
        studio.add_ref(raw, f"private-{idx}")

    # Zero hidden .lnk files leaked during 6 consecutive add_ref calls!
    assert list(studio.root.glob("*.lnk")) == []
    assert list(studio.refs_dir.glob("*.lnk")) == []

    # Plant pre-existing abandoned .lnk files (simulating volume upgraded from prior release).
    abandoned_root = studio.root / ".reference.bin.deadbeef1234.lnk"
    abandoned_ref = studio.refs_dir / ".r1234567890ab.bin.abcdef123456.lnk"
    abandoned_last = studio.root / ".last_frame.bin.1234567890ab.lnk"
    abandoned_root.write_bytes(imgs[0])
    abandoned_ref.write_bytes(imgs[1])
    abandoned_last.write_bytes(imgs[2])

    # Clear all first-frame references: API reports 0 refs and ZERO .lnk / image files remain!
    studio.clear_ref("first")
    rep = studio.refs_report()
    assert rep["items"] == [] and rep["first"]["set"] is False
    assert list(studio.root.glob(".reference.bin.*.lnk")) == []
    assert list(studio.refs_dir.glob("*.lnk")) == []
    assert list(studio.refs_dir.glob("*.bin")) == []
    assert not (studio.root / "reference.bin").exists()

    # Clear last slot cleans abandoned .last_frame.bin.*.lnk too.
    studio.clear_ref("last")
    assert list(studio.root.glob(".last_frame.bin.*.lnk")) == []

    # Direct _atomic_link_or_copy test: even if os.replace behaves like POSIX same-inode no-op
    # (succeeds without unlinking tmp_link), finally: MUST remove tmp_link!
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"secret-image-data")
    dst.write_bytes(b"different-inode")
    monkeypatch.setattr(references.os, "replace", lambda a, b: None)
    references._atomic_link_or_copy(src, dst)
    assert list(tmp_path.glob("*.lnk")) == []
    studio.shutdown()
