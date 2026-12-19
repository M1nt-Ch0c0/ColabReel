"""The browser draft and outstanding assistant edits for a Studio conversation."""
from __future__ import annotations

import json
import uuid
from time import time

from .creative_service import merge_spec
from .harness_errors import HarnessError
from .harness_store import dump


CLIENT_LEASE_SECONDS = 15
STAGE_COMPOSER_KEYS: frozenset[str] = frozenset({"composer:image", "composer:video"})


def composer_stage_key(workspace: str) -> str:
    """Return the singleton composer storage key for an image or video workspace."""
    if workspace not in ("image", "video"):
        raise ValueError(f"Unsupported composer workspace: {workspace!r}")
    return f"composer:{workspace}"


def read_composer(store, key):
    with store.lock:
        row = store.db.execute("SELECT context FROM agent_composers WHERE key = ?", (key,)).fetchone()
    return json.loads(row["context"]) if row else None


def read_latest_stage_composer(store) -> tuple[str, dict] | None:
    """Return ``(workspace, context)`` for the most recently synced stage composer, if any."""
    with store.lock:
        rows = store.db.execute(
            "SELECT key, last_seen, context FROM agent_composers WHERE key IN ('composer:image', 'composer:video') "
            "ORDER BY last_seen DESC",
        ).fetchall()
    for row in rows:
        try:
            ctx = json.loads(row["context"])
        except ValueError:
            continue
        if isinstance(ctx, dict):
            ws = row["key"].removeprefix("composer:")
            if ws in ("image", "video"):
                return ws, ctx
    return None


def sync_composer(store, key, client, revision, workspace, snapshot=None, *, bind=False, claim=False):
    """Acknowledge by revision. Keep a delivered patch until its revision comes back.

    - Empty ``client`` may initialize an unowned composer, but never steals an active client lease.
    - ``bind=True`` validates and synchronizes turn start without marking patches delivered or
      overwriting ownership when an unapplied patch blocks the turn.
    - Conflict checks precede delivery marking so diverged snapshots never mark patches delivered.
    """
    now = int(time())
    incoming_client = client or ""
    with store.transaction() as db:
        row = db.execute("SELECT * FROM agent_composers WHERE key = ?", (key,)).fetchone()
        if row is None:
            if snapshot is None:
                return {"needs_snapshot": True}
            db.execute(
                "INSERT INTO agent_composers (key, client, last_seen, context, pending) VALUES (?, ?, ?, ?, '[]')",
                (key, incoming_client, now, dump(snapshot)),
            )
            return {}

        context = json.loads(row["context"])
        pending = json.loads(row["pending"])
        existing_client = row["client"] or ""

        # Lease enforcement for browser sync calls (bind=False).
        lease_change_client: str | None = None
        touch_seen = False
        if not bind:
            if existing_client and existing_client != incoming_client:
                lease_left = row["last_seen"] + CLIENT_LEASE_SECONDS - now
                if not incoming_client or not claim or lease_left > 0:
                    return {"retry_after_ms": 1000 * max(1, min(CLIENT_LEASE_SECONDS, lease_left))}
                if snapshot is None:
                    return {"needs_snapshot": True}
                lease_change_client = incoming_client
            elif not existing_client and incoming_client:
                lease_change_client = incoming_client
            elif claim and now - row["last_seen"] >= CLIENT_LEASE_SECONDS // 3:
                touch_seen = True
        else:
            # bind=True: empty client never replaces an active lease.
            if incoming_client and existing_client != incoming_client:
                lease_change_client = incoming_client
            elif incoming_client and existing_client == incoming_client and now - row["last_seen"] >= CLIENT_LEASE_SECONDS // 3:
                touch_seen = True

        def _commit_lease() -> None:
            if lease_change_client is not None:
                db.execute(
                    "UPDATE agent_composers SET client = ?, last_seen = ? WHERE key = ?",
                    (lease_change_client, now, key),
                )
            elif touch_seen:
                db.execute("UPDATE agent_composers SET last_seen = ? WHERE key = ?", (now, key))

        if workspace == context.get("mode"):
            if pending and revision == pending[0]["revision"]:
                pending.pop(0)
                db.execute("UPDATE agent_composers SET pending = ? WHERE key = ?", (dump(pending), key))
            if pending and revision == pending[0]["base_revision"]:
                if bind:
                    # Validation only: do not steal lease or mark delivered before actual browser delivery.
                    return {"patch": {k: v for k, v in pending[0].items() if k != "delivered"}}
                _commit_lease()
                if not pending[0].get("delivered"):
                    pending[0]["delivered"] = True
                    db.execute("UPDATE agent_composers SET pending = ? WHERE key = ?", (dump(pending), key))
                return {"patch": {k: v for k, v in pending[0].items() if k != "delivered"}}
            if revision == context.get("revision") and (snapshot is None or snapshot == context):
                _commit_lease()
                return {}

        # A manual edit or a workspace switch wins over unacknowledged changes based on an older draft.
        has_unacked = bool(pending)
        if snapshot is None:
            return {"needs_snapshot": True}
        _commit_lease()
        db.execute("UPDATE agent_composers SET context = ?, pending = '[]' WHERE key = ?", (dump(snapshot), key))
        return {"conflict": True} if has_unacked else {}


def stage_composer(store, key, patch):
    with store.transaction() as db:
        row = db.execute("SELECT context, pending FROM agent_composers WHERE key = ?", (key,)).fetchone()
        context = json.loads(row["context"]) if row else {}
        if context.get("mode") != patch["workspace"] or context.get("revision") != patch["base_revision"]:
            raise HarnessError("revision_conflict", details={"reason": "创作台已更新，请重新读取 studio_read_context"})
        revision = uuid.uuid4().hex
        pending = json.loads(row["pending"])
        changes = patch["changes"]
        # At most one patch is in flight and one accumulates subsequent tool calls.
        if pending and not pending[-1].get("delivered"):
            prev_engine = pending[-1]["changes"].get("engine") or context.get("engine")
            merged_pending = merge_spec(pending[-1]["changes"], changes)
            if changes.get("engine") == "diffusers":
                merged_pending.pop("comfy", None)
            elif changes.get("engine") == "comfyui" and prev_engine != "comfyui" and "comfy" in changes:
                merged_pending["comfy"] = changes["comfy"]
            pending[-1].update(revision=revision, changes=merged_pending)
        else:
            pending.append({**patch, "revision": revision})
        prev_ctx_engine = context.get("engine")
        context = merge_spec(context, changes, {"revision": revision})
        if changes.get("engine") == "diffusers":
            context.pop("comfy", None)
        elif changes.get("engine") == "comfyui" and prev_ctx_engine != "comfyui" and "comfy" in changes:
            context["comfy"] = changes["comfy"]
        if "mask_id" in changes and changes["mask_id"] is None:
            context.pop("has_local_mask", None)
        db.execute(
            "UPDATE agent_composers SET context = ?, pending = ? WHERE key = ?",
            (dump(context), dump(pending), key),
        )
        return revision
