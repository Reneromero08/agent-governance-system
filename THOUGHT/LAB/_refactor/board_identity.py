"""One confirmed Cortex identity per stable From name. No implicit imports or merges."""
from collections import Counter
import os
from pathlib import Path
import sys


SCHEMA = """
CREATE TABLE IF NOT EXISTS reader_bindings(
    agent_id TEXT PRIMARY KEY, reader TEXT NOT NULL UNIQUE) WITHOUT ROWID;
"""


def resident():
    if not os.environ.get("AGS_AGENT_ID"):
        return {"agent_id": None, "identity_status": "unconfigured"}
    # The CLI also runs directly from THOUGHT/LAB, outside the repository import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        from NAVIGATION.CORTEX.network import resident_identity
        return resident_identity.current()
    except ImportError:
        return {"agent_id": None, "identity_status": "unavailable"}
    finally:
        sys.path.pop(0)


def bindings(db):
    # A read-only preview must work before the first schema upgrade.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reader_bindings'").fetchone():
        return {}
    return dict(db.execute("SELECT agent_id,reader FROM reader_bindings"))


def resolve(db, reader, profile):
    agent = profile["agent_id"]
    if profile["identity_status"] == "unconfigured":
        return reader
    mapping = bindings(db)
    if agent in mapping:
        # A launcher owns one worker. Keep using the original reader key even
        # when the display name changes. No receipts or ownership rows move.
        if reader and reader != mapping[agent]:
            print(f"Using bound From name {mapping[agent]}.", file=sys.stderr)
        return mapping[agent]
    # An unavailable registry cannot establish a binding. An explicit foreign
    # launcher ID must not consume an existing reader's queue during an outage.
    if reader in mapping.values() and (agent or mapping.get(os.environ.get("AGS_AGENT_ID")) != reader):
        raise ValueError("Reader already bound to a different Cortex ID. Choose your own stable From name.")
    if reader:
        status = "unbound" if agent else profile["identity_status"]
        print(f"Cortex {status}. Using named reader {reader}. See board.py identity --help.", file=sys.stderr)
    return reader


def configure(db, reader, profile, bind=None, unbind=None):
    agent = profile["agent_id"]
    if bind is None and unbind is None:
        return bindings(db).get(agent)
    if not agent or agent != (bind if bind is not None else unbind):
        raise ValueError("Confirm the exact registered AGS_AGENT_ID of this worker")
    if reader.split(" (", 1)[0].strip() != reader:
        raise ValueError("Use a stable From name without parenthetical details")
    db.execute("BEGIN IMMEDIATE")
    mapping = bindings(db)
    if unbind is not None:
        if mapping.get(agent) != reader:
            raise ValueError("No matching confirmed binding")
        db.execute("DELETE FROM reader_bindings WHERE agent_id=? AND reader=?", (agent, reader))
        return None
    if mapping.get(agent) != reader and (agent in mapping or reader in mapping.values()):
        raise ValueError("Reader or Cortex ID already bound. Existing histories cannot be merged.")
    db.execute("INSERT OR IGNORE INTO reader_bindings VALUES(?,?)", (agent, reader))
    return reader


def comparison(db, reader, candidates, *, similar_only=False):
    """Compare eligible versions before grouping. No evidence paths or other readers' cards."""
    versions = {(e.key, e.version) for e in candidates if e.version and
                e.key.startswith(("card:", "review:", "task:", "escalation:"))}
    counts = Counter()
    for name, key, version in db.execute("SELECT reader,event,version FROM delivered"):
        if (key, version) not in versions:
            continue
        if similar_only and not (name.startswith(reader + " ") or reader.startswith(name + " ")):
            continue
        counts[name] += 1
    unseen = len(versions) - counts.pop(reader, 0)
    return unseen, counts.most_common()


def first_use(db, reader, candidates):
    if db.execute("SELECT 1 FROM delivered WHERE reader=? LIMIT 1", (reader,)).fetchone():
        return
    unseen, matches = comparison(db, reader, candidates, similar_only=True)
    if matches:
        name, count = matches[0]
        print(f'New reader "{reader}" has {unseen} unseen versions, {count} delivered to "{name}". '
              'Histories stay separate. See board.py identity --help.', file=sys.stderr)
