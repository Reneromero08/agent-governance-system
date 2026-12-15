"""Small read-only projection of Cortex resident identity for launchers and the Lab."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3


RESIDENT = Path(__file__).resolve().parents[1] / "cassettes" / "resident.db"


def current():
    """Only an explicit, exact launcher ID is eligible. Never infer an ID from a label.

    MemoryCassette initialization can create storage and session_resume can write
    activity or return memories. Neither belongs on the checkpoint read path.
    """
    agent = os.environ.get("AGS_AGENT_ID", "")
    unknown = {"agent_id": None, "display_name": None}
    if not agent:
        return dict(unknown, identity_status="unconfigured")
    if not agent.isprintable() or agent.strip() != agent:
        return dict(unknown, identity_status="invalid")
    try:
        if RESIDENT.resolve() != RESIDENT or not RESIDENT.is_file():
            return dict(unknown, identity_status="unavailable")
        with closing(sqlite3.connect(RESIDENT.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            rows = db.execute("SELECT agent_id, display_name FROM agents "
                              "WHERE agent_id = ? COLLATE BINARY", (agent,)).fetchmany(2)
    except (OSError, RuntimeError, sqlite3.Error):
        return dict(unknown, identity_status="unavailable")
    if len(rows) != 1:
        return dict(unknown, identity_status="unknown" if not rows else "ambiguous")
    label = rows[0][1]
    return {"agent_id": agent, "display_name": label if isinstance(label, str) and label.isprintable() else None,
            "identity_status": "registered"}
