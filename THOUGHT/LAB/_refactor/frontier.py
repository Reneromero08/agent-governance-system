"""Local coordination at Lab checkpoints. No worker, network or card execution."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

if __package__:
    from . import board
else:
    import board


LAB = board.BOARD.parent
STATE = board.RECEIPTS.with_name("frontier.sqlite3")
COMMANDS = {"checkpoint", "claim", "renew", "release", "leases", "subscribe",
            "unsubscribe", "pin", "unpin", "status"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS delivered(
    reader TEXT, event TEXT, version TEXT, PRIMARY KEY(reader,event)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS leases(
    id INTEGER PRIMARY KEY, owner TEXT, path TEXT, expires INTEGER);
CREATE TABLE IF NOT EXISTS subscriptions(
    reader TEXT, path TEXT, PRIMARY KEY(reader,path)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pins(
    reader TEXT, tag TEXT, path TEXT, body TEXT, digest TEXT,
    PRIMARY KEY(reader,tag,path)) WITHOUT ROWID;
"""


def database(preview=False):
    if STATE.parent.is_symlink() or STATE.is_symlink():
        raise ValueError("Unexpected symlink in Frontier state")
    if preview and STATE.exists():
        return sqlite3.connect(STATE.as_uri() + "?mode=ro", uri=True)
    if not preview:
        STATE.parent.mkdir(mode=0o700, exist_ok=True)
    db = sqlite3.connect(":memory:" if preview else STATE)
    db.executescript(SCHEMA)
    return db


def inventory():
    data = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=LAB)
    return set(data.decode().split("\0")) - {""}


def relative(name):
    path = Path(name)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or any(part.startswith(".") for part in path.parts)
            or not name.isprintable() or (LAB / path).resolve() != LAB / path):
        raise ValueError("Expected a regular Lab-relative path without links or hidden components")
    return path.as_posix()


def digest(name):
    path = LAB / relative(name)
    if not path.is_file():
        raise ValueError("Not a regular Lab file")
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def overlap(a, b):
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def manage(db, args, now):
    """Serialize lease changes only for the duration of the compare and write."""
    action = args.action
    if action == "leases":
        return [f"#{i} {owner} {path} ({end-now}s)" for i, owner, path, end in
                db.execute("SELECT * FROM leases WHERE expires>? ORDER BY path", (now,))] or ["No active leases."]
    reader = args.reader
    if action in ("claim", "renew", "release"):
        # A new ID on reacquisition prevents stale releases after expiry.
        if action == "claim":
            path = relative(args.path)
            if not (LAB / path).exists():
                raise ValueError("Choose an existing experiment folder or file")
        db.execute("BEGIN IMMEDIATE")
        if action == "claim":
            for i, owner, other, end in db.execute("SELECT * FROM leases WHERE expires>?", (now,)):
                if overlap(path, other):
                    raise ValueError(f"Conflict with #{i} {owner} on {other} ({end-now}s left)")
            cursor = db.execute("INSERT INTO leases(owner,path,expires) VALUES(?,?,?)",
                                (reader, path, now + 60 * args.minutes))
            return [f"Lease #{cursor.lastrowid} {reader} {path} for {args.minutes}m"]
        expires = now if action == "release" else now + 60 * args.minutes
        changed = db.execute("UPDATE leases SET expires=? WHERE id=? AND owner=? AND expires>?",
                             (expires, args.id, reader, now))
        if not changed.rowcount:
            raise ValueError("Lease expired, unknown, or held by another reader")
        return [f"Released #{args.id}" if action == "release" else f"Renewed #{args.id} for {args.minutes}m"]
    if action == "status":
        rows = [f"Graph {p}" for p, in db.execute("SELECT path FROM subscriptions WHERE reader=?", (reader,))]
        rows += [f"Pin {tag} {path} {sha[:12]}" for tag, path, sha in
                 db.execute("SELECT tag,path,digest FROM pins WHERE reader=?", (reader,))]
        rows += [e.line for e in pin_events(db, reader, messages(), inventory()) if e.line]
        return rows or ["No saved subscriptions or pins."]
    if action in ("unsubscribe", "unpin"):
        path = Path(args.path).as_posix()
        if action == "unsubscribe":
            cursor = db.execute("DELETE FROM subscriptions WHERE reader=? AND path=?", (reader, path))
        else:
            cursor = db.execute("DELETE FROM pins WHERE reader=? AND tag=? AND path=?", (reader, args.tag, path))
        if not cursor.rowcount:
            raise ValueError("No matching subscription or pin")
        return [f"Stopped tracking {path}"]
    path = relative(args.path)
    tracked = inventory()
    if action == "subscribe":
        if not (LAB / path).is_dir() or not any(p.startswith(path + "/") for p in tracked):
            raise ValueError("Subscribe to a tracked Lab folder")
        db.execute("INSERT OR IGNORE INTO subscriptions VALUES(?,?)", (reader, path))
        return [f"Subscribed {reader} to {path} and direct graph links"]
    if path not in tracked:
        raise ValueError("Pin a tracked Lab evidence file")
    posts = messages()
    if args.tag not in posts:
        raise ValueError("Unknown card ID")
    sha = digest(path)
    if args.sha256 and args.sha256.lower() != sha:
        raise ValueError("Evidence hash mismatch. Pin unchanged.")
    db.execute("INSERT OR REPLACE INTO pins VALUES(?,?,?,?,?)",
               (reader, args.tag, path, posts[args.tag].version, sha))
    db.execute("DELETE FROM delivered WHERE reader=? AND event=?", (reader, f"pin:{args.tag}:{path}"))
    return [f"Pinned {args.tag} {path} {sha}"]


def messages():
    text = board.read(strict=True)
    errors = [*board.problems(text), *board.check_threads(text)]
    if errors:
        raise ValueError("\n".join(errors))
    return {tag: board.Message(tag, title, lanes, body)
            for tag, title, lanes, body in board.posts(text) if tag}


def folders(tracked, names):
    """Resolve only unambiguous lane names. Explicit subscriptions use exact paths."""
    result = {}
    for path in tracked:
        parts = path.split("/")[:-1]
        for i, part in enumerate(parts):
            if part in names:
                prefix = "/".join(parts[:i + 1])
                if result.setdefault(part, prefix) != prefix:
                    result[part] = None
    return {k: v for k, v in result.items() if v}


LINKS = {"imports", "reuse", "reproduces", "depends_on", "research_transfer", "transfer_input",
         "evidence_for", "proof_source", "replay_pin", "frozen_input", "holo_input", "verifies"}


def links(db, sources, destinations, tracked):
    """One hop only. Check checkout, tracked paths and both live endpoint hashes."""
    if db.execute("SELECT value FROM meta WHERE key='root'").fetchone() != (str(LAB.parents[1]),):
        raise ValueError("Graph belongs to a different checkout")
    prefix = "THOUGHT/LAB/"
    matches, verified = {}, {}

    def current(name, sha):
        if name not in verified:
            try:
                verified[name] = name in tracked and digest(name) == sha
            except (ValueError, OSError):
                verified[name] = False
        return verified[name]

    for source in sorted(sources):
        for left, right in (("src", "dst"), ("dst", "src")):
            # '/' and '0' are adjacent in SQLite binary order. Bracket a
            # directory prefix without treating its underscores as wildcards.
            sql = f"""SELECT a.path,b.path,a.sha,b.sha,e.kind FROM edges e
                JOIN files a ON a.path=e.{left} JOIN files b ON b.path=e.{right}
                WHERE a.tracked=1 AND b.tracked=1 AND e.{left}>=? AND e.{left}<?
                AND e.{right} GLOB 'THOUGHT/LAB/*' ORDER BY a.path,b.path,e.kind"""
            for a, b, sha, other, kind in db.execute(sql, (prefix + source + "/", prefix + source + "0")):
                if kind not in LINKS:
                    continue
                a, b = a[len(prefix):], b[len(prefix):]
                if b.startswith(source + "/") or any(p.startswith("_refactor/handoffs/") for p in (a, b)):
                    continue
                for lane, folder in destinations.items():
                    if lane in matches or overlap(source, folder) or not b.startswith(folder + "/"):
                        continue
                    if current(a, sha) and current(b, other):
                        matches[lane] = (kind, a, b)
    return matches


def graph_links(sources, destinations, tracked):
    if not sources or not destinations:
        return {}
    if __package__:
        from . import live_graph, repo_graph
    else:
        import live_graph, repo_graph
    with closing(repo_graph.readonly(live_graph.DB)) as db:
        db.execute("BEGIN")
        return links(db, sources, destinations, tracked)


@dataclass(frozen=True)
class Event:
    priority: int
    key: str
    version: str
    line: str
    why: str = ""


def pin_events(db, reader, posts, tracked):
    for tag, path, body, expected in db.execute(
            "SELECT tag,path,body,digest FROM pins WHERE reader=?", (reader,)):
        msg = posts.get(tag)
        try:
            actual = digest(path) if path in tracked else "untracked"
        except (OSError, ValueError):
            actual = "unavailable"
        version = msg.version if msg else "missing"
        reason = []
        if actual != expected:
            reason.append("file" if len(actual) == 64 else actual)
        if version != body:
            reason.append("card" if msg else "missing card")
        key = f"pin:{tag}:{path}"
        if reason:
            yield Event(0, key, f"{expected}:{actual}:{body}:{version}",
                        f"RECHECK {tag} {'+'.join(reason)} {path}")
        else:
            # Restored evidence can drift to exactly the same bad bytes later.
            yield Event(0, key, "", "")


def sender(msg):
    return board.field_value(msg.body, "From").split(" (", 1)[0].strip().casefold()


def addressed(name, msg):
    return name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", msg.recipient.casefold())


def age(msg, now):
    stamp = msg.tag.split("-")[-1]
    try:
        if len(stamp) == 14 and stamp[:8] == msg.title[:10].replace("-", ""):
            start = datetime.strptime(stamp, "%Y%m%d%H%M%S")
        else:
            start = datetime.strptime(msg.title[:10], "%Y-%m-%d")
    except ValueError:
        return 0
    return now - start.replace(tzinfo=timezone.utc).timestamp()


def outstanding(posts):
    """A third party's reply cannot settle a request to someone else."""
    replies = {}
    for msg in posts.values():
        replies.setdefault(msg.parent, []).append(msg)
    for msg in posts.values():
        if msg.state not in ("Request", "Blocked", "Accepted"):
            continue
        author = sender(msg)
        def relevant(reply):
            if sender(reply) == author:
                return reply.state == "Superseded" or msg.state != "Request"
            return addressed(sender(reply), msg)
        answered = any(r.state in board.DISPOSITIONS and relevant(r) for r in replies.get(msg.tag, ()))
        if not answered:
            yield msg.tag


def escalations(posts, now):
    for tag in outstanding(posts):
        msg = posts[tag]
        if age(msg, now) >= (48 if msg.state == "Accepted" else 24) * 3600:
            yield tag


def origin(msg):
    # The first route identifies the source. Other tags include broad audiences.
    route = re.search(r"`([\w-]+)`", board.field_value(msg.body, "For"))
    return route[1] if route else None


def events(db, reader, lanes, now):
    posts = messages()
    tracked = inventory()
    routes = set(lanes)
    saved = {path for path, in db.execute("SELECT path FROM subscriptions WHERE reader=?", (reader,))}
    sources = saved | set(folders(tracked, lanes[:1]).values())
    for path in saved:
        routes.add(Path(path).name)
    for i, owner, path, end in db.execute("SELECT * FROM leases WHERE expires>?", (now,)):
        if reader != owner and (any(overlap(path, src) for src in sources) or
                                (not sources and routes.intersection(Path(path).parts))):
            yield Event(1, f"lease:{i}", str(end), f"LEASE #{i} {owner} {path}")
    yield from pin_events(db, reader, posts, tracked)
    pins = {tag for tag, in db.execute("SELECT tag FROM pins WHERE reader=?", (reader,))}
    destinations = folders(tracked, {origin(m) for m in posts.values()} - routes)
    # Avoid routing every project-wide announcement through a single import.
    destinations = {k: v for k, v in destinations.items() if "/" in v}
    try:
        linked = graph_links({s for s in sources if "/" in s}, destinations, tracked)
    except (OSError, ValueError, sqlite3.Error, ImportError):
        linked = {}
        yield Event(2, "graph", "offline", "Graph unavailable. Direct alerts still active.")
    else:
        yield Event(2, "graph", "", "")
    pending = set(outstanding(posts))
    stale = set(escalations(posts, now))
    roots = {board.root_id(posts, msg.tag) for msg in posts.values() if routes & msg.lanes}
    grouped = set()
    for msg in posts.values():
        parent = posts.get(msg.parent)
        root = board.root_id(posts, msg.tag)
        mine = sender(msg) == reader
        direct = addressed(reader, msg) or (parent and sender(parent) == reader)
        local = routes & msg.lanes
        peer = origin(msg)
        why = ""
        if msg.parent in pins and msg.state == "Superseded":
            priority, label = 0, "RECHECK"
        elif msg.tag in stale and (mine or direct or local):
            priority, label = 1, "UNANSWERED" if msg.state == "Request" else "STALLED"
        elif mine:
            continue
        elif (local or direct) and msg.tag in pending and msg.state in {"Request", "Blocked"}:
            priority, label = 2, msg.state.upper()
        elif msg.state in {"Request", "Blocked", "Accepted"} and msg.tag not in pending:
            continue
        elif direct or msg.parent in pins:
            priority, label = 3, "REPLY" if parent else "DIRECT"
        elif local:
            priority, label = 4, msg.state.upper() or "LANE"
        elif root in roots and msg.parent:
            priority, label = 4, "THREAD"
        elif peer in linked and msg.state in {"Replayed", "Done", "Lead", "Superseded"}:
            kind, src, dst = linked[peer]
            priority, label = 4, "GRAPH"
            why = f"{kind} via {src} and {dst}"
        else:
            continue
        if priority >= 4 and root in grouped:
            continue
        grouped.add(root)
        title = msg.title.split(" | ", 1)[1][len(msg.tag):].lstrip(" ·-")
        prefix = "escalation" if msg.tag in stale else "card"
        line = f"{label} {msg.tag} {title}"
        yield Event(priority, f"{prefix}:{msg.tag}", msg.version, line, why)


def deliver(db, reader, candidates, preview, explain):
    """Serialize only local delivery. Never turn a notice into an acknowledgment."""
    if explain:
        for item in candidates:
            if item.key == f"card:{explain}" and item.why:
                print(item.why)
                return
        raise ValueError("No current graph alert for this card and scope")
    if not preview:
        db.execute("BEGIN IMMEDIATE")
    known = dict(db.execute("SELECT event,version FROM delivered WHERE reader=?", (reader,)))
    if not preview:
        db.executemany("DELETE FROM delivered WHERE reader=? AND event=?",
                       [(reader, e.key) for e in candidates if not e.version and e.key in known])
    queue = sorted((e for e in candidates if e.version and known.get(e.key) != e.version),
                   key=lambda e: e.priority)
    page = []
    for item in queue:
        if item.why and any(row.why for row in page):
            continue
        page.append(item)
        if len(page) == 3:
            break
    for event in page:
        print(board.compact(event.line, 76))
    if len(queue) > len(page):
        print(f"+{len(queue) - len(page)} pending")
    if not page:
        print("No updates.")
    sys.stdout.flush()
    if not preview:
        db.executemany("INSERT OR REPLACE INTO delivered VALUES(?,?,?)",
                       [(reader, e.key, e.version) for e in page])


def main(argv):
    cli = argparse.ArgumentParser(prog="board.py", description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in sorted(COMMANDS):
        cmd = sub.add_parser(action)
        if action != "leases":
            cmd.add_argument("reader", help="Stable From name, quoted if needed")
        if action == "checkpoint":
            cmd.add_argument("--lane", action="append", default=[], help="Specific folder first, optional parent next")
            cmd.add_argument("--preview", action="store_true", help="Do not record delivery")
            cmd.add_argument("--explain", metavar="ID", help="Show the graph edge behind a card")
        if action in ("claim", "renew"):
            cmd.add_argument("--minutes", type=int, default=30)
        if action in ("release", "renew"):
            cmd.add_argument("id", type=int)
        if action in ("pin", "unpin"):
            cmd.add_argument("tag")
        if action in ("claim", "subscribe", "unsubscribe", "pin", "unpin"):
            cmd.add_argument("path", help="Lab-relative path")
        if action == "pin":
            cmd.add_argument("--sha256", help="Require this exact initial hash")
    args = cli.parse_args(argv)
    if hasattr(args, "reader"):
        args.reader = args.reader.strip().casefold()
        if not args.reader.isprintable() or not 1 <= len(args.reader) <= 80:
            cli.error("Use a stable, printable reader name (1-80 characters)")
    if not 1 <= getattr(args, "minutes", 1) <= 1440:
        cli.error("Lease duration must be 1 to 1440 minutes")
    preview = args.action in ("status", "leases") or (args.action == "checkpoint" and
                                                    (args.preview or args.explain))
    try:
        with closing(database(preview)) as db, db:
            now = int(time.time())
            if args.action == "checkpoint":
                items = list(events(db, args.reader, args.lane, now))
                deliver(db, args.reader, items, preview, args.explain)
            else:
                for line in manage(db, args, now):
                    print(line)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
