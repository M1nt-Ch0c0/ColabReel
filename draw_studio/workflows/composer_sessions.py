"""The browser draft and outstanding DSH edits for a Studio conversation."""
from __future__ import annotations

import json
import uuid
from time import time

from .creative_service import merge_spec
from .harness_errors import HarnessError
from .harness_store import dump


CLIENT_LEASE_SECONDS = 15


def read_composer(store, key):
    with store.lock:
        row = store.db.execute("SELECT context FROM agent_composers WHERE key = ?", (key,)).fetchone()
    return json.loads(row["context"]) if row else None


def sync_composer(store, key, client, revision, workspace, snapshot=None, *, bind=False, claim=False):
    """Acknowledge by revision. Keep a delivered patch until its revision comes back."""
    now = int(time())
    with store.transaction() as db:
        row = db.execute("SELECT * FROM agent_composers WHERE key = ?", (key,)).fetchone()
        if row is None:
            if snapshot is None:
                return {"needs_snapshot": True}
            db.execute("INSERT INTO agent_composers (key, client, last_seen, context, pending) VALUES (?, ?, ?, ?, '[]')",
                       (key, client, now, dump(snapshot)))
            return {}

        context = json.loads(row["context"])
        pending = json.loads(row["pending"])
        if row["client"] != client:
            # Only the current saved draft may claim an abandoned tab's conversation.
            lease_left = row["last_seen"] + CLIENT_LEASE_SECONDS - now
            if row["client"] and not bind and (not claim or lease_left > 0):
                return {"retry_after_ms": 1000 * max(1, min(CLIENT_LEASE_SECONDS, lease_left))}
            if snapshot is None:
                return {"needs_snapshot": True}
            db.execute("UPDATE agent_composers SET client = ?, last_seen = ? WHERE key = ?", (client, now, key))
        elif (bind or claim) and now - row["last_seen"] >= CLIENT_LEASE_SECONDS // 3:
            db.execute("UPDATE agent_composers SET last_seen = ? WHERE key = ?", (now, key))

        if workspace == context["mode"]:
            if pending and revision == pending[0]["revision"]:
                pending.pop(0)
                db.execute("UPDATE agent_composers SET pending = ? WHERE key = ?", (dump(pending), key))
            if pending and revision == pending[0]["base_revision"]:
                if not pending[0].get("delivered"):
                    pending[0]["delivered"] = True
                    db.execute("UPDATE agent_composers SET pending = ? WHERE key = ?", (dump(pending), key))
                return {"patch": {k: v for k, v in pending[0].items() if k != "delivered"}}
            if revision == context["revision"] and (snapshot is None or snapshot == context):
                return {}

        # A manual edit or a workspace switch wins over changes based on the old draft.
        if snapshot is None:
            return {"needs_snapshot": True}
        db.execute("UPDATE agent_composers SET context = ?, pending = '[]' WHERE key = ?", (dump(snapshot), key))
        return {"conflict": True} if pending else {}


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
            pending[-1].update(revision=revision, changes=merge_spec(pending[-1]["changes"], changes))
        else:
            pending.append({**patch, "revision": revision})
        context = merge_spec(context, changes, {"revision": revision})
        db.execute("UPDATE agent_composers SET context = ?, pending = ? WHERE key = ?",
                   (dump(context), dump(pending), key))
        return revision
