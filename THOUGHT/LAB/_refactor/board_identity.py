"""Attach a Cortex ID to a local reader without moving any board history."""
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sqlite3
import sys
from uuid import uuid4


SCHEMA = """
CREATE TABLE IF NOT EXISTS reader_bindings(
    agent_id TEXT PRIMARY KEY, reader TEXT NOT NULL UNIQUE) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS enrollment_paused(reader TEXT PRIMARY KEY) WITHOUT ROWID;
"""


def require_reader(reader):
    """Reject whole launcher placeholders before creating state. Preserve legitimate qualified names."""
    name = reader.strip().casefold()
    if (not name or name in {"undefined", "null", "none"} or
            re.fullmatch(r"\$\w+|\$\{[^{}]+\}|\{\{[^{}]+\}\}", name)):
        raise ValueError("Unresolved reader name. Supply your stable From name or use checkpoint --preview "
                         "to inspect without enrollment or delivery.")


def require_canonical(db, reader, *, attached=False):
    """Never create a second inbox or transfer access through someone else's delivery address."""
    schema = "frontier" if attached else "main"
    if (db.execute(f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name='reader_names'").fetchone()
            and db.execute(f"SELECT 1 FROM {schema}.reader_names WHERE name=? AND reader<>?",
                           (reader, reader)).fetchone()):
        raise ValueError("Delivery name only. Use your original From name for reader commands.")


def shared_deliveries(db, reader):
    """Compare exact historical versions with the author's parsed label, without transferring ownership."""
    base = reader.split(" (", 1)[0].strip()
    if not base or base == reader:
        return
    count, = db.execute("""SELECT count(*) FROM delivered a JOIN delivered b
                           ON a.event=b.event AND a.version=b.version
                           WHERE a.reader=? AND b.reader=? AND a.event LIKE 'card:%'""",
                        (reader, base)).fetchone()
    if count:
        return f'Card versions also delivered to "{base}" · {count}. Histories stay separate.'


def cortex():
    # The CLI also runs directly from THOUGHT/LAB, outside the repository import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        from NAVIGATION.CORTEX.network import resident_identity
        return resident_identity
    finally:
        sys.path.pop(0)


def resident():
    if not os.environ.get("AGS_AGENT_ID"):
        return {"agent_id": None, "identity_status": "unconfigured"}
    try:
        return cortex().current()
    except ImportError:
        return {"agent_id": None, "identity_status": "unavailable"}


def existing(path, mode):
    if path.resolve() != path or not path.is_file():
        raise ValueError("Expected an existing regular database without links")
    return path.as_uri() + "?mode=" + mode


def bound_id(db, reader):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reader_bindings'").fetchone():
        return None
    row = db.execute("SELECT agent_id FROM reader_bindings WHERE reader=?", (reader,)).fetchone()
    return row[0] if row else None


def paused(db, reader):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='enrollment_paused'").fetchone()
                and db.execute("SELECT 1 FROM enrollment_paused WHERE reader=?", (reader,)).fetchone())


def registered(agent):
    with closing(sqlite3.connect(existing(cortex().RESIDENT, "ro"), uri=True, timeout=0)) as db:
        rows = db.execute("SELECT agent_id FROM agents WHERE agent_id = ? COLLATE BINARY", (agent,)).fetchmany(2)
        return rows == [(agent,)]


def reader_profile(db, reader):
    """Read the exact saved association for identity inspection on an unconfigured launcher."""
    profile = resident()
    if profile["identity_status"] != "unconfigured":
        return profile
    agent = bound_id(db, reader)
    if not agent:
        return profile
    try:
        if registered(agent):
            return {"agent_id": agent, "identity_status": "registered"}
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error):
        pass
    return {"agent_id": None, "identity_status": "unavailable"}


def bind_launcher(db, reader, agent):
    """Serialize an already verified launcher's first binding with its first delivery."""
    require_reader(reader)
    require_canonical(db, reader)
    if paused(db, reader):
        return
    mapping = bindings(db)
    if mapping.get(agent) == reader:
        return
    if agent in mapping or reader in mapping.values():
        raise ValueError("Reader binding changed during checkpoint. Check identity before retrying.")
    db.execute("INSERT INTO reader_bindings(agent_id,reader) VALUES(?,?)", (agent, reader))


@contextmanager
def enrollment_connection(frontier):
    """Use only existing files. Never wait for Cortex or change its journal settings."""
    state = next(row[2] for row in frontier.execute("PRAGMA database_list") if row[1] == "main")
    uri = existing(Path(state), "rw")
    with closing(sqlite3.connect(existing(cortex().RESIDENT, "rw"), uri=True, timeout=0)) as db, db:
        db.execute("ATTACH DATABASE ? AS frontier", (uri,))
        # Multi-file atomic commits require disk-backed rollback journals.
        for schema in ("main", "frontier"):
            if db.execute(f"PRAGMA {schema}.journal_mode").fetchone()[0] not in ("delete", "persist", "truncate"):
                raise ValueError("Atomic enrollment unavailable with this journal mode")
        yield db


def enroll(frontier, reader):
    """After delivery, commit a new resident and exact binding together or neither."""
    require_reader(reader)
    try:
        if bound_id(frontier, reader) or paused(frontier, reader):
            return
        with enrollment_connection(frontier) as db:
            db.execute("BEGIN IMMEDIATE")
            require_canonical(db, reader, attached=True)
            # Another checkpoint or explicit unbind may have won during delivery.
            if db.execute("SELECT 1 FROM frontier.enrollment_paused WHERE reader=? UNION ALL "
                          "SELECT 1 FROM frontier.reader_bindings WHERE reader=?", (reader, reader)).fetchone():
                return
            # Never adopt a similarly named resident. The general agent_register
            # path can update a pre-existing row and commits separately.
            agent = "lab-" + uuid4().hex
            now = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO main.agents(agent_id,display_name,created_at,last_active) VALUES(?,?,?,?)",
                       (agent, reader, now, now))
            db.execute("INSERT INTO frontier.reader_bindings(agent_id,reader) VALUES(?,?)", (agent, reader))
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error):
        print("Cortex enrollment deferred. History saved. Retrying at the next checkpoint.", file=sys.stderr)


def bindings(db):
    # A read-only preview must work before the first schema upgrade.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reader_bindings'").fetchone():
        return {}
    return dict(db.execute("SELECT agent_id,reader FROM reader_bindings"))


def resolve(db, reader, profile, *, enrolling=False):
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
    if reader and not (agent and enrolling):
        status = "unbound" if agent else profile["identity_status"]
        print(f"Cortex {status}. Using named reader {reader}. See board.py identity --help.", file=sys.stderr)
    return reader


def configure(db, reader, profile, bind=None, unbind=None):
    agent = profile["agent_id"]
    if bind is None and unbind is None:
        return bindings(db).get(agent)
    if bind is not None:
        require_reader(reader)
    if not agent or agent != (bind if bind is not None else unbind):
        raise ValueError("Confirm the exact registered AGS_AGENT_ID of this worker")
    # A paused legacy reader can resume its exact key, including an old qualifier.
    if bind is not None and reader.split(" (", 1)[0].strip() != reader and not paused(db, reader):
        raise ValueError("Use a stable From name without parenthetical details")
    db.execute("BEGIN IMMEDIATE")
    if bind is not None:
        require_canonical(db, reader)
    mapping = bindings(db)
    if unbind is not None:
        if mapping.get(agent) != reader:
            raise ValueError("No matching confirmed binding")
        db.execute("DELETE FROM reader_bindings WHERE agent_id=? AND reader=?", (agent, reader))
        db.execute("INSERT OR IGNORE INTO enrollment_paused(reader) VALUES(?)", (reader,))
        return None
    if mapping.get(agent) != reader and (agent in mapping or reader in mapping.values()):
        raise ValueError("Reader or Cortex ID already bound. Existing histories cannot be merged.")
    db.execute("INSERT OR IGNORE INTO reader_bindings VALUES(?,?)", (agent, reader))
    db.execute("DELETE FROM enrollment_paused WHERE reader=?", (reader,))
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
