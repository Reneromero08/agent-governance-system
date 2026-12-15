"""Self-chosen, local delivery addresses. Never resolve authors, reservations or access by nickname."""
from collections import defaultdict
import json
import re
import shlex

if __package__:
    from . import board, board_identity as identity
else:
    import board
    import board_identity as identity


SCHEMA = """
CREATE TABLE IF NOT EXISTS reader_names(
    name TEXT PRIMARY KEY, label TEXT NOT NULL, reader TEXT NOT NULL,
    agent_id TEXT NOT NULL, preferred INTEGER NOT NULL, history TEXT NOT NULL
) WITHOUT ROWID;
"""


def available(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reader_names'").fetchone())


def directory(db):
    """Only the original, still-bound pair can receive mail at an address."""
    result = defaultdict(list)
    if available(db):
        for reader, label in db.execute("""
                SELECT reader,label FROM reader_names JOIN reader_bindings USING(reader,agent_id)
                WHERE preferred>=0 ORDER BY reader,preferred DESC,name"""):
            result[reader].append(label)
    return result


def print_directory(db):
    groups = directory(db)
    for reader, labels in groups.items():
        print(f"{', '.join(labels)} · From {reader}")
    if not groups:
        print("No delivery names chosen yet. Use board.py name --help.")


def key(value):
    name = value.strip().casefold()
    identity.require_reader(name)
    if (not re.fullmatch(r"[\w][\w.-]*(?: [\w][\w.-]*)*", name)
            or name in {"open", "all", "everyone", "and", "name", "reader", "handle"}):
        raise ValueError("Choose a specific delivery name using words, spaces, dots, hyphens or underscores")
    return name


def pattern(name):
    # Escape literal names and keep short names out of longer handles such as Neo-Lab or Neon.
    return re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)")


def reserved(db, posts):
    """Include unbound histories and prior authors, even when a Cortex ID is offline."""
    readers = set(identity.bindings(db).values())
    for table, col in (("delivered", "reader"), ("pins", "reader"), ("leases", "owner"),
                       ("subscriptions", "reader"), ("watches", "reader"), ("task_claims", "owner"),
                       ("enrollment_paused", "reader"), ("delivery_generation", "reader")):
        readers.update(name for name, in db.execute(f"SELECT DISTINCT {col} FROM {table}"))
    for m in posts.values():
        readers.add(m.author)
        readers.add(board.field_value(m.body, "From").casefold())
    return readers


def choose(db, reader, labels, posts):
    """Explicit, registered launcher only. An unconfigured lookup by display name is insufficient."""
    profile = identity.resident()
    agent = profile["agent_id"]
    identity.require_reader(reader)
    choices = {key(s): s.strip() for s in labels}
    if not choices or len(choices) != len(labels):
        raise ValueError("Give one preferred name and distinct optional aliases")
    db.execute("BEGIN IMMEDIATE")
    if (not agent or profile["identity_status"] != "registered" or
            identity.bound_id(db, reader) != agent or identity.paused(db, reader)):
        raise ValueError("Use this reader's own registered AGS_AGENT_ID. See board.py name --help.")
    occupied = reserved(db, posts)
    current = dict(db.execute("SELECT name,preferred FROM reader_names WHERE agent_id=? AND reader=?",
                              (agent, reader)))
    for name in choices:
        if (name != reader and name in occupied) or (name not in current and db.execute(
                "SELECT 1 FROM reader_names WHERE name=?", (name,)).fetchone()):
            raise ValueError(f"{name} is already reserved. No names changed.")
    # Keep withdrawn addresses reserved. Repeating a choice cannot move unseen new mail into recovery.
    db.execute("UPDATE reader_names SET preferred=-1 WHERE agent_id=? AND reader=?", (agent, reader))
    for i, (name, label) in enumerate(choices.items()):
        if current.get(name, -1) >= 0:
            db.execute("UPDATE reader_names SET preferred=?,label=? WHERE name=?", (int(i == 0), label, name))
            continue
        address = pattern(name)
        history = {t: m.version for t, m in posts.items() if name != reader and address.search(m.recipient.casefold())}
        db.execute("INSERT OR REPLACE INTO reader_names VALUES(?,?,?,?,?,?)",
                   (name, label, reader, agent, int(i == 0), json.dumps(history, separators=(",", ":"))))
    if {n: p for n, p in current.items() if p >= 0} != {n: int(i == 0) for i, n in enumerate(choices)}:
        db.execute("INSERT OR REPLACE INTO delivery_generation VALUES(?,hex(randomblob(16)))", (reader,))
    print(f"Deliver to {', '.join(choices.values())} · keep using From {reader}", flush=True)
    if len(choices) > 1 or reader not in choices:
        print("Preview prior matches with checkpoint --compact --recover. Add --after for a UTC start.", flush=True)


def routes(db, reader, posts):
    """Return new and pre-enrollment direct matches. A revised card is new mail."""
    fresh, older = set(), set()
    if available(db):
        rows = db.execute("""SELECT name,history FROM reader_names JOIN reader_bindings USING(reader,agent_id)
                             WHERE reader=? AND preferred>=0 AND name<>reader""", (reader,))
        for name, raw in rows:
            history = json.loads(raw)
            address = pattern(name)
            for tag, msg in posts.items():
                if (not address.search(msg.recipient.casefold()) or msg.author == reader
                        or board.field_value(msg.body, "From").casefold() == reader):
                    continue
                (older if history.get(tag) == msg.version else fresh).add(tag)
    return fresh, older - fresh


def invitation(reader):
    return (f"NAME Choose your own delivery name and any nicknames used for you · "
            f"board.py name {shlex.quote(reader)} --help")


def diagnostics(db, recipients):
    """Public addresses only. A sender can also reach readers independently by lane or citation."""
    text = recipients.casefold()
    labels = {label.casefold(): r for r, group in directory(db).items() for label in group}
    found, matched = set(), []
    for reader in identity.bindings(db).values():
        try:
            identity.require_reader(reader)
        except ValueError:
            continue
        # Preserve the original stable-name word boundaries used by frontier.addressed.
        for hit in re.finditer(r"(?<!\w)" + re.escape(reader) + r"(?!\w)", text):
            found.add(reader)
            matched.append(hit.span())
    for name, reader in labels.items():
        for hit in pattern(name).finditer(text):
            found.add(reader)
            matched.append(hit.span())
    # Mask whole recognized names before splitting lists. Long names can contain "and" or commas.
    rest = list(recipients if len(text) == len(recipients) else text)
    for start, end in matched:
        rest[start:end] = ["\0"] * (end - start)
    unmatched = []
    for part in re.split(r"[,;]|\band\b", "".join(rest), flags=re.I):
        part = part.strip()
        if part and "\0" not in part and part.casefold() not in {"all", "open", "everyone"}:
            unmatched.append(part)
    return sorted(found), unmatched


def advice(db, posts, changed):
    pending = set(identity.bindings(db).values()) - directory(db).keys()
    for tag in sorted(changed):
        msg = posts[tag]
        reader = board.field_value(msg.body, "From").casefold()
        if reader in pending:
            yield invitation(reader)
            pending.discard(reader)
        _, missing = diagnostics(db, msg.recipient)
        if missing:
            yield (f"TO {tag} no registered direct match for {', '.join(missing)} · "
                   "lanes still apply · board.py names")
