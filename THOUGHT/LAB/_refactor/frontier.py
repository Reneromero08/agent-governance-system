"""Local coordination at Lab checkpoints. No worker, network or card execution."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

if __package__:
    from . import board, board_research as research, board_ops as ops, board_verify, board_identity as identity
    from . import board_checkpoint, board_names
    from .board_trails import Trails, cited_sources
    from .lab_routes import folders
else:
    import board
    import board_research as research
    import board_ops as ops
    import board_verify
    import board_identity as identity
    import board_checkpoint
    import board_names
    from board_trails import Trails, cited_sources
    from lab_routes import folders


LAB = board.BOARD.parent
STATE = board.RECEIPTS.with_name("frontier.sqlite3")
COMMANDS = {"identity", "name", "names", "route", "checkpoint", "claim", "renew", "release", "leases",
            "subscribe", "recall", "watch", "unwatch",
            "take", "extend", "drop", "decisions", "audit", "verify", "artifact", "preflight",
            "cite", "impact", "related", "trail", "close", "discover", "require", "tasks", "reviews", "metrics",
            "unsubscribe", "pin", "unpin", "status"}
SCHEMA = ops.SCHEMA + identity.SCHEMA + board_checkpoint.SCHEMA + board_names.SCHEMA + """
CREATE TABLE IF NOT EXISTS checkpoint_totals(
    id INTEGER PRIMARY KEY CHECK(id=1), runs INTEGER, empty INTEGER, alerts INTEGER, output_bytes INTEGER);
CREATE TABLE IF NOT EXISTS delivered(
    reader TEXT, event TEXT, version TEXT, PRIMARY KEY(reader,event)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS leases(
    id INTEGER PRIMARY KEY, owner TEXT, path TEXT, expires INTEGER);
CREATE TABLE IF NOT EXISTS subscriptions(
    reader TEXT, path TEXT, PRIMARY KEY(reader,path)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS watches(
    reader TEXT, topic TEXT, PRIMARY KEY(reader,topic)) WITHOUT ROWID;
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


def words(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def topic_words(text):
    result = words(text)
    if not result:
        raise ValueError("A topic needs at least one word or number")
    return result


def watches(db, reader):
    # A read-only preview may precede the first migration of an old checkout.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='watches'").fetchone():
        return []
    return [topic for topic, in db.execute("SELECT topic FROM watches WHERE reader=? ORDER BY topic", (reader,))]


def research_words(msg):
    # Do not turn a recipient or a routing tag into a research match.
    return words(msg.headline + " " + " ".join(
        line for line in msg.body.splitlines()[1:]
        if not line.startswith(("**From**", "**To**", "**For**", "**State**", "**Reply to**", "**Depends on**", "**Requires**"))))


def evidence_links(posts):
    return {tag: board.dependencies(tag, msg.body) for tag, msg in posts.items()}


def corrections(posts, links=None, drift=None, staged=False):
    """Propagate the underlying reason once, even across a diamond of consumers."""
    return review_snapshot(posts, links, drift, staged)[0]


def review_snapshot(posts, links=None, drift=None, staged=False):
    """Keep each card's own changed files separate from reasons inherited through its sources."""
    if links is None:
        links = evidence_links(posts)
    replaced = {}
    for msg in posts.values():
        if msg.parent and msg.state == "Superseded":
            replaced.setdefault(msg.parent, []).append(msg.tag)
    artifacts = board_verify.drift(posts, staged)
    result = {}
    for tag in board.dependency_order(links):
        reasons = set()
        if tag in artifacts:
            reasons.add("artifact drift " + ", ".join(artifacts[tag]))
        if tag in replaced:
            reasons.add("Superseded reply: " + ", ".join(sorted(replaced[tag])))
        for source, expected in links.get(tag, {}).items():
            if drift and source in drift:
                reasons.add(f"local pin {source}")
            if source not in posts:
                reasons.add(f"missing {source}")
            elif posts[source].version != expected and not board.historical_citation(
                    posts[tag], posts[source], expected, staged=staged):
                body = posts[source].body
                if expected in {hashlib.sha256((body + end).encode()).hexdigest() for end in ("\n", "\r\n")}:
                    reasons.add(f"{source} hash includes trailing newline · review and run board.py cite {source}")
                else:
                    reasons.add(f"changed {source}@{posts[source].version[:12]}")
            reasons.update(result.get(source, ()))
        if reasons:
            result[tag] = sorted(reasons)
    # Do not let a negative reproduction report invalidate itself. Propagate
    # the dispute through consumers while retaining direct review receipts.
    disputes = {}
    for tag, other in ops.disagreements(posts, result).items():
        disputes[tag] = {"opposing outcome " + name for name in other}
    for tag, reports in research.reviews(posts, result).items():
        for report in reports:
            if report.verification == "Contradicted":
                disputes.setdefault(tag, set()).add(f"disputed by {report.tag}")
    if disputes:
        for tag in board.dependency_order(links):
            for source in links.get(tag, {}):
                if source in disputes and not (posts[tag].verification and posts[tag].parent == source):
                    disputes.setdefault(tag, set()).update(disputes[source])
        for tag, issues in disputes.items():
            result[tag] = sorted(issues.union(result.get(tag, ())))
    return result, artifacts


def usage(*, hints=0, trails=0, cli_acks=0, mcp_acks=0):
    """Optional local totals. Never wait on a writer or create a reader database for a hint."""
    if os.environ.get("LAB_BOARD_USAGE") != "1":
        return
    try:
        uri = identity.existing(STATE, "rw")
        with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS usage_totals(
                id INTEGER PRIMARY KEY CHECK(id=1), hints INTEGER, trails INTEGER,
                cli_acks INTEGER, mcp_acks INTEGER)""")
            db.execute("""INSERT INTO usage_totals VALUES(1,?,?,?,?)
                          ON CONFLICT(id) DO UPDATE SET hints=hints+excluded.hints,
                          trails=trails+excluded.trails, cli_acks=cli_acks+excluded.cli_acks,
                          mcp_acks=mcp_acks+excluded.mcp_acks""", (hints, trails, cli_acks, mcp_acks))
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        pass


def trail_hints(posts, changes, seeds, *, with_related=False, citing=False, count=True):
    if not seeds:
        return
    shown = set(seeds)
    if with_related:
        for child, source, _ in research.connections(posts):
            if child in seeds or source in seeds:
                shown.update((child, source))
    trails = Trails(posts, changes, evidence_links(posts))
    hints = list(trails.hints(seeds, shown, citing=citing))
    for line in hints:
        print(line, file=sys.stderr if citing else sys.stdout)
    if count and hints:
        usage(hints=len(hints))


def cite(posts, tags):
    changes = corrections(posts)
    for tag in tags:
        if tag not in posts:
            raise ValueError(f"Unknown card {tag}")
        if tag in changes or posts[tag].state == "Superseded":
            reason = " / ".join(changes.get(tag, ["Superseded"]))
            raise ValueError(f"Review {tag} before citing it ({reason}) · board.py impact {tag}")
    try:
        for tag in sorted(set(tags) & ops.local_only(posts)):
            board.warning(f"LOCAL {tag} differs from HEAD. Check publication before sharing · board.py audit --local {tag}")
    except (OSError, ValueError, subprocess.CalledProcessError):
        board.warning("Could not compare citations with HEAD. Check publication before sharing.")
    for msg in posts.values():
        if msg.outcome not in ("Mixed", "Refuted") or msg.tag in changes:
            continue
        for source, version in board.dependencies(msg.tag, msg.body).items():
            if source in tags and posts[source].version == version and msg.author != posts[source].author:
                print(f"Peer check {msg.tag} ({msg.outcome}) · board.py related {source}", file=sys.stderr)
    trail_hints(posts, changes, set(tags), citing=True)
    print("**Depends on**", *(f"{tag}@{posts[tag].version}" for tag in dict.fromkeys(tags)))


def related(posts, tags, changes):
    if not tags:
        return
    for tag in tags:
        if tag not in posts:
            raise ValueError(f"Unknown card {tag}")
    rows = research.related(posts, set(tags), changes, ops.local_only(posts))
    print("\n".join(rows) or "No linked checks or mentions.")


def closure(posts, reader, accepted, done):
    """Generate a linked acknowledgment only. Never edit either card or close by inference."""
    changes = corrections(posts)
    task = posts.get(accepted)
    if (not task or task.author != reader or accepted not in outstanding(posts, changes=changes)
            or done not in {m.tag for m in ops.siblings(posts, task, changes)}):
        raise ValueError("Expected your open Accepted card and a current, evidence-backed Done sibling")
    print(f"**From** {reader}\n**State** Done\n**Reply to** {accepted}")
    cite(posts, [accepted, done])
    print(f"**Evidence:** {done} · " + (board.field_value(posts[done].body, "Evidence:") or
                                      board.field_value(posts[done].body, "Evidence")))


def trail_pointer(posts, seeds, links, changes):
    """Two consecutive current pins suffice, even when there's also a shortcut."""
    trails = Trails(posts, changes, links)
    for seed in seeds:
        if any(trails.children.get(child) for child in trails.children.get(seed, ())):
            board.warning(f"Current pinned paths · board.py trail {seed}")
            usage(hints=1)
            return


def thread_pointer(posts, root):
    """Suggest one path contained in the reply tree, including one starting at a nested reply."""
    members = {t for t in posts if board.root_id(posts, t) == root}
    if len(members) < 3:
        return
    links = evidence_links(posts)
    branch = {t: {p: v for p, v in links[t].items() if p in members} for t in members}
    trail_pointer(posts, [root, *sorted(members - {root})], branch, corrections(posts, links))


def impact_rows(posts, tag, links, changes, artifacts, *, local=None):
    """Only dependencies extend the graph. Matching replies annotate their own parent."""
    affected = {tag: []}
    for child in board.dependency_order(links):
        if sources := affected.keys() & links.get(child, {}).keys():
            affected[child] = sorted(sources)

    follow_ups = {}
    targets = affected.keys() & artifacts.keys()
    if targets:
        for reply in posts.values():
            if (reply.parent not in targets or reply.state not in {"Replayed", "Done"}
                    or reply.tag in changes or reply.tag in board_verify.CONTROLS):
                continue
            # The same snapshot checked every pin for drift. Require the reply itself
            # to name each changed path, independent of any checkout-local attachments.
            pins = board_verify.artifacts(reply.body, staged=True)
            paths = artifacts[reply.parent]
            if not set(paths) <= pins.keys():
                continue
            if local is None:
                try:
                    local = ops.local_only(posts)
                except (OSError, ValueError, subprocess.CalledProcessError):
                    board.warning("Could not compare replies with HEAD. Omitting follow-up hints.")
                    break
            row = {"id": reply.tag, "status": "artifacts-match", "changed_files": len(paths)}
            if reply.tag in local:
                row["local"] = True
            follow_ups.setdefault(reply.parent, []).append(row)
    for child, via in affected.items():
        yield child, via, follow_ups.get(child, [])


def impact(posts, tag):
    links = evidence_links(posts)
    changes, artifacts = review_snapshot(posts, links)
    if tag not in posts and not any(tag in sources for sources in links.values()):
        raise ValueError(f"Unknown card {tag}")
    rows = list(impact_rows(posts, tag, links, changes, artifacts))
    for child, via, follow_ups in rows:
        if child == tag:
            print(board.compact(summary(posts[tag], changes)) if tag in posts else f"MISSING {tag}")
            for source, version in links.get(tag, {}).items():
                print(f"  USES {source}@{version[:12]}")
        else:
            print(f"  VIA {', '.join(via)} -> {board.compact(summary(posts[child], changes))}")
        for reply in follow_ups:
            label = "LOCAL " if reply.get("local") else ""
            n = reply["changed_files"]
            print(f"  FOLLOW-UP {label}· file hashes match ({n}/{n} changed) · board.py --one {reply['id']}")
    print(f"{len(rows) - 1} downstream")
    trail_pointer(posts, [tag], links, changes)


def summary(msg, changes):
    if msg.tag in changes:
        return f"RECHECK {msg.tag} ({' / '.join(changes[msg.tag])}) {msg.headline}"
    badge = f" [{msg.verification}]" if msg.verification else ""
    if msg.outcome:
        return (f"{msg.outcome.upper()} {msg.tag}{badge} {msg.headline} {board.field_value(msg.body, 'Finding')} "
                f"[{board.field_value(msg.body, 'Conditions')}]")
    return f"{msg.state or 'Archive'} {msg.tag}{badge} {msg.headline}"


def discover_live(posts, args):
    posts, rows = research.live_rankings(posts, args.queries, args.lane, messages,
                                         semantic=not getattr(args, "lexical", False), show_all=args.all)
    changes = corrections(posts)
    shown = research.show_rankings(posts, rows, changes, summary)
    return posts, changes, shown


def recall(posts, args):
    terms = topic_words(args.topic) if args.topic is not None else set()
    changes = corrections(posts)
    hits = []
    for msg in posts.values():
        if not (terms or args.lane or msg.outcome):
            continue
        if args.lane and not msg.lanes.intersection(args.lane):
            continue
        if args.outcome and msg.outcome != args.outcome:
            continue
        if terms and not terms <= research_words(msg):
            continue
        # Prefer explicit results, then title matches. Preserve board order on ties.
        rank = (bool(msg.outcome), len(terms & words(msg.headline)))
        hits.append((rank, msg))
    for _, msg in sorted(hits, key=lambda pair: pair[0], reverse=True):
        print(board.compact(summary(msg, changes)))
    if not hits:
        print("No matching cards. Try fewer terms or a broader lane.")
    else:
        tags = [msg.tag for _, msg in hits]
        with_related = getattr(args, "related", False)
        if with_related:
            related(posts, tags, changes)
        trail_hints(posts, changes, set(tags), with_related=with_related)


def manage(db, args, now):
    """Serialize lease changes only for the duration of the compare and write."""
    action = args.action
    if action == "leases":
        return [f"#{i} {owner} {path} ({end-now}s)" for i, owner, path, end in
                db.execute("SELECT * FROM leases WHERE expires>? ORDER BY path", (now,))] or ["No active leases."]
    reader = args.reader
    if action in ("watch", "unwatch"):
        topic = " ".join(sorted(topic_words(args.topic)))
        if action == "watch":
            db.execute("INSERT OR IGNORE INTO watches VALUES(?,?)", (reader, topic))
            return [f"Watching all terms: {topic}"]
        if not db.execute("DELETE FROM watches WHERE reader=? AND topic=?", (reader, topic)).rowcount:
            raise ValueError("No matching watch")
        return [f"Stopped watching: {topic}"]
    if action in ("claim", "renew", "release"):
        # A new ID on reacquisition prevents stale releases after expiry.
        if action == "claim":
            path = relative(args.path)
            if not (LAB / path).exists():
                raise ValueError("Choose an existing experiment folder or file")
        db.execute("BEGIN IMMEDIATE")
        identity.require_canonical(db, reader)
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
        rows += [f"Watch {topic}" for topic in watches(db, reader)]
        rows += [f"Pin {tag} {path} {sha[:12]}" for tag, path, sha in
                 db.execute("SELECT tag,path,digest FROM pins WHERE reader=?", (reader,))]
        rows += [e.line for e in pin_events(db, reader, messages(), inventory()) if e.line]
        return rows or ["No saved subscriptions, watches or pins."]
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


def messages(*, warn=board.warning):
    text = board.read(warn=warn)
    errors = [*board.problems(text), *board.check_threads(text)]
    if errors:
        raise ValueError("\n".join(errors))
    return {tag: board.Message(tag, title, lanes, body)
            for tag, title, lanes, body in board.posts(text) if tag}


LINKS = {"imports", "loads", "invokes", "reuse", "reproduces", "depends_on", "research_transfer", "transfer_input",
         "evidence_for", "proof_source", "replay_pin", "frozen_input", "holo_input", "verifies"}


def checkout_validator(tracked):
    """Hash each tracked Lab file at most once within a single graph read."""
    verified = {}

    def current(name, sha):
        if name not in verified:
            try:
                verified[name] = digest(name) if name in tracked else None
            except (ValueError, OSError):
                verified[name] = None
        return verified[name] is not None and verified[name] == sha

    return current


def links(db, sources, destinations, tracked, current=None):
    """One hop only. Check checkout, tracked paths and both live endpoint hashes."""
    if db.execute("SELECT value FROM meta WHERE key='root'").fetchone() != (str(LAB.parents[1]),):
        raise ValueError("Graph belongs to a different checkout")
    prefix = "THOUGHT/LAB/"
    if not destinations:
        return {}
    matches = {}
    current = current or checkout_validator(tracked)

    for source in sorted(sources):
        for left, right in (("src", "dst"), ("dst", "src")):
            # '/' and '0' are adjacent in SQLite binary order. Bracket a
            # directory prefix without treating its underscores as wildcards.
            sql = f"""SELECT a.path,b.path,a.sha,b.sha,e.kind FROM edges e
                JOIN files a ON a.path=e.{left} JOIN files b ON b.path=e.{right}
                WHERE a.tracked=1 AND b.tracked=1 AND e.basis!='ambiguous' AND e.{left}>=? AND e.{left}<?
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


def graph_links(sources, destinations, tracked, notices=None):
    if not sources:
        return {}
    if __package__:
        from . import live_graph, repo_graph, research as findings
    else:
        import live_graph, repo_graph, research as findings
    with closing(repo_graph.readonly(live_graph.DB)) as db:
        db.execute("BEGIN")
        current = checkout_validator(tracked)
        linked = links(db, sources, destinations, tracked, current)
        if notices is not None:
            def checked(index, path, sha):
                return current(findings.relative(path), sha)

            notices.extend(findings.connections_for_lanes(db, checked, sources))
        return linked


@dataclass(frozen=True)
class Event:
    priority: int
    key: str
    version: str
    line: str
    why: str = ""
    thread: str = ""
    pin: str = ""
    brief: str = ""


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
                        f"RECHECK {tag} {'+'.join(reason)} {path}", pin=tag)
        else:
            # Restored evidence can drift to exactly the same bad bytes later.
            yield Event(0, key, "", "")


def sender(msg):
    return msg.author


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


def outstanding(posts, waiting=None, changes=None):
    """A third party's reply cannot settle a request to someone else."""
    replies = {}
    for msg in posts.values():
        replies.setdefault(msg.parent, []).append(msg)
    for msg in posts.values():
        if msg.state not in ("Request", "Blocked", "Accepted"):
            continue
        answered = any(ops.disposition(msg, reply, addressed, changes or {}, waiting or {})
                       for reply in replies.get(msg.tag, ()))
        if not answered:
            yield msg.tag


def escalations(posts, now, pending=None):
    for tag in outstanding(posts) if pending is None else pending:
        msg = posts[tag]
        if age(msg, now) >= (48 if msg.state == "Accepted" else 24) * 3600:
            yield tag


def origin(msg):
    # The first route identifies the source. Other tags include broad audiences.
    route = board.ROUTE.search(board.field_value(msg.body, "For"))
    return route[1] if route else None


def completion_events(db, reader, posts, pending, changes):
    """Offer the accepting author one review per set of current evidence, never infer closure."""
    previous = {key for key, in db.execute(
        "SELECT event FROM delivered WHERE reader=? AND event LIKE 'completion:%'", (reader,))}
    for tag in sorted(pending):
        task = posts[tag]
        if task.author != reader or task.state != "Accepted":
            continue
        matches = sorted(ops.siblings(posts, task, changes), key=lambda m: m.tag)
        if not matches:
            continue
        key = f"completion:{tag}"
        previous.discard(key)
        version = hashlib.sha256("".join(m.version for m in [task, *matches]).encode()).hexdigest()
        ids = ", ".join(m.tag for m in matches)
        yield Event(2, key, version, f"CHECK {tag} possible completion {ids} · board.py decisions {tag}")
    for key in sorted(previous):
        yield Event(2, key, "", "")


def events(db, reader, lanes, now, *, posts=None, recovery=None):
    if posts is None:
        posts = messages()
    if recovery is None:
        direct_names, earlier = board_names.routes(db, reader, posts)
        groups = board_names.directory(db)
        if reader not in groups and identity.bound_id(db, reader) and (groups or any(
                board.field_value(m.body, "From").casefold() == reader and
                (board.CARDS / (m.tag + ".md")).is_file() for m in posts.values())):
            yield Event(2, "name:choose", "1", board_names.invitation(reader))
        if earlier:
            known = dict(db.execute("SELECT event,version FROM delivered WHERE reader=?", (reader,)))
            unseen = sum(known.get("card:" + tag) != posts[tag].version for tag in earlier)
            if unseen:
                yield Event(3, "name:history", json.dumps(groups[reader]),
                            f"RECOVER {unseen} earlier matches · add --recover --compact to your checkpoint")
    else:
        direct_names = recovery
    comparison = identity.shared_deliveries(db, reader)
    if comparison and any(board.field_value(m.body, "From").casefold() == reader for m in posts.values()):
        yield Event(3, "reader:qualifier", "1", f"FROM {comparison} See board.py identity --help")
    tracked = inventory()
    routes = set(lanes)
    saved = {path for path, in db.execute("SELECT path FROM subscriptions WHERE reader=?", (reader,))}
    primary = set(folders(tracked, lanes[:1]).values())
    sources = saved | primary
    routes.update(sources)
    for path in saved:
        routes.add(Path(path).name)
    for i, owner, path, end in db.execute("SELECT * FROM leases WHERE expires>?", (now,)):
        if reader != owner and (any(overlap(path, src) for src in sources) or
                                (not sources and routes.intersection(Path(path).parts))):
            yield Event(1, f"lease:{i}", str(end), f"LEASE #{i} {owner} {path}")
    evidence = list(pin_events(db, reader, posts, tracked))
    yield from evidence
    pins = {tag for tag, in db.execute("SELECT tag FROM pins WHERE reader=?", (reader,))}
    destinations = folders(tracked, {origin(m) for m in posts.values()} - routes)
    # Avoid routing every project-wide announcement through a single import.
    destinations = {k: v for k, v in destinations.items() if "/" in v}
    try:
        notices = []
        linked = graph_links({s for s in sources if "/" in s}, destinations, tracked, notices)
    except (OSError, ValueError, sqlite3.Error, ImportError):
        linked = {}
        yield Event(2, "graph", "offline", "Graph unavailable. Direct alerts still active.")
    else:
        yield Event(2, "graph", "", "")
        # A receipt proves a reference only. One low-priority hint per reader and record.
        seen = set()
        for key, src, dst, kind, sha in notices:
            if (key, src) in seen:
                continue
            seen.add((key, src))
            yield Event(5, f"bridge:{key}:{src}", sha,
                        f"GRAPH {kind} · ags-graph brief {key} · {src} -> {Path(dst).name}",
                        thread="graph-receipt")
    roots = {board.root_id(posts, msg.tag) for msg in posts.values() if routes & msg.lanes}
    topics = [topic_words(topic) for topic in watches(db, reader)]
    dependencies = evidence_links(posts)
    changes = corrections(posts, dependencies, drift={item.pin for item in evidence if item.pin})
    followed = {m.tag for m in posts.values() if m.state != "Superseded" and
                (m.tag in pins or sender(m) == reader)}
    # Preserve the route for a review of a previously delivered citation, even
    # if this checkpoint is in a different lane. Never replay a stale result.
    received = dict(db.execute("SELECT event,version FROM delivered WHERE reader=? AND event LIKE 'card:%'",
                               (reader,))) if followed and changes else {}
    waiting = research.gates(posts, changes, addressed)
    pending = set(outstanding(posts, waiting, changes))
    yield from completion_events(db, reader, posts, pending, changes)
    stale = set(escalations(posts, now, pending))
    reservations = ops.claims(db, posts)
    if linked:
        for path in sorted(primary - saved):
            yield Event(4, f"suggest:{path}", "1", f"TIP subscribe \"{reader}\" {path} for cross-lane evidence")
    owned = {m.tag for m in posts.values() if sender(m) == reader and
             (board.CARDS / (m.tag + ".md")).is_file()}
    if owned:
        local_cards = sorted(owned & ops.local_only(posts))
        key = "uncommitted"
        if local_cards:
            version = "".join(posts[tag].version for tag in local_cards)
            yield Event(3, key, version, f"LOCAL {len(local_cards)} of your cards differ from HEAD · board.py audit")
        else:
            yield Event(3, key, "", "")
    # Keep review receipts separate so restoration doesn't replay a whole
    # finding, and later recurrence of the same problem still alerts its author.
    for key, in db.execute("SELECT event FROM delivered WHERE reader=? AND event LIKE 'review:%'", (reader,)):
        if key.partition(":")[2] not in changes:
            yield Event(0, key, "", "")
    for msg in posts.values():
        parent = posts.get(msg.conversation_parent(posts))
        root = board.root_id(posts, msg.tag)
        mine = sender(msg) == reader
        # A chosen name routes mail only. Ownership and task eligibility use the stable author.
        direct = msg.tag in direct_names or addressed(reader, msg) or (parent and sender(parent) == reader)
        local = routes & msg.lanes
        peer = origin(msg)
        terms = research_words(msg) if topics else set()
        watched = any(topic <= terms for topic in topics)
        uses = cited_sources(msg, reader, followed, dependencies[msg.tag])
        why = ""
        if msg.tag in changes and (mine or msg.tag in pins or local or direct or watched
                                   or (uses and received.get("card:" + msg.tag) == msg.version)):
            priority, label = 0, "RECHECK"
        elif (msg.tag in pending and msg.tag in reservations and not waiting.get(msg.tag)
              and (mine or direct or local or watched or reservations[msg.tag][1] == reader)):
            number, owner, end = reservations[msg.tag]
            state = f"HELD #{number} {owner}" if end > now else f"AVAILABLE after #{number}"
            yield Event(2, f"task:{msg.tag}", msg.version + state, f"{state} {msg.tag} {msg.headline}",
                        brief=f"{state} {msg.tag}")
            continue
        elif msg.tag in waiting and msg.tag in pending and (local or direct or mine or watched):
            unmet = waiting[msg.tag]
            status = "WAIT " + " ".join(unmet) if unmet else "READY"
            yield Event(2, f"task:{msg.tag}", msg.version + status,
                        f"{status} {msg.tag} {msg.headline}", brief=f"{status} {msg.tag}")
            continue
        elif waiting.get(msg.tag):
            continue
        elif msg.parent in pins and msg.state == "Superseded":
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
        elif watched:
            priority, label = 3, "WATCH"
        elif local:
            priority, label = 4, msg.state.upper() or "LANE"
        elif root in roots and msg.parent:
            priority, label = 4, "THREAD"
        elif peer in linked and msg.state in {"Replayed", "Done", "Lead", "Superseded"}:
            kind, src, dst = linked[peer]
            priority, label = 4, "GRAPH"
            why = f"{kind} via {src} and {dst}"
        elif uses and msg.tag not in changes:
            priority, label = 3, "CITATION"
        else:
            continue
        prefix = "escalation" if msg.tag in stale else "card"
        version = msg.version
        if msg.tag in changes:
            prefix = "task" if msg.tag in waiting else "review"
            version += ":" + ",".join(changes[msg.tag])
            priority, line = 0, summary(msg, changes)
        elif msg.outcome or msg.verification:
            priority = min(priority, 3)
            line = (label + " " if label != "REPLAYED" else "") + summary(msg, changes)
        else:
            line = f"{label} {msg.tag} {msg.headline}"
        if msg.tag in changes or label == "RECHECK":
            brief = f"RECHECK {msg.tag} · board.py impact {msg.tag}"
        else:
            status = msg.outcome or (msg.state if msg.state.upper() != label else "")
            brief = " ".join(filter(None, (label, status, msg.verification, msg.tag)))
        if uses and msg.tag not in changes:
            citations = " · cites " + ", ".join(uses)
            line += citations
            brief += citations
        yield Event(priority, f"{prefix}:{msg.tag}", version, line, why, root if priority >= 4 else "",
                    brief=brief)


def recovery_items(db, args, now):
    """Select only the original named versions, respecting current reviews and prerequisites."""
    posts = messages()
    _, earlier = board_names.routes(db, args.reader, posts)
    if args.after:
        earlier = {tag for tag in earlier if re.fullmatch(r"\d{14}", tag.split("-")[-1])
                   and tag.split("-")[-1] > args.after}
    items = events(db, args.reader, args.lane, now, posts=posts, recovery=earlier)
    return [e for e in items if e.version and e.key.partition(":")[0] in {"card", "review", "task", "escalation"}
            and e.key.partition(":")[2] in earlier]


def delivery_page(db, reader, candidates, show_all):
    """Select the same unseen versions and restored warnings for CLI and MCP."""
    known = dict(db.execute("SELECT event,version FROM delivered WHERE reader=?", (reader,)))
    cleared = sorted((e.key, known[e.key]) for e in candidates if not e.version and e.key in known)
    queue = sorted((e for e in candidates if e.version and known.get(e.key) != e.version),
                   key=lambda e: e.priority)
    # Group only unseen routine messages. A delivered headline must never
    # suppress its siblings, and a deferred card never earns a receipt.
    page, threads = [], set()
    for item in queue:
        if not show_all and item.thread and item.thread in threads:
            continue
        page.append(item)
        threads.add(item.thread)
    return page, len(queue) - len(page), cleared


def record_delivery(db, reader, page, cleared, size):
    """Caller holds the delivery lock and has confirmed output of this exact page."""
    identity.require_canonical(db, reader)
    if page or cleared:
        db.execute("INSERT OR REPLACE INTO delivery_generation VALUES(?,hex(randomblob(16)))", (reader,))
    db.executemany("DELETE FROM delivered WHERE reader=? AND event=? AND version=?",
                   [(reader, key, version) for key, version in cleared])
    db.execute("""INSERT INTO checkpoint_totals VALUES(1,1,?,?,?)
                  ON CONFLICT(id) DO UPDATE SET runs=runs+1, empty=empty+excluded.empty,
                  alerts=alerts+excluded.alerts, output_bytes=output_bytes+excluded.output_bytes""",
               (int(not page), len(page), size))
    db.executemany("INSERT OR REPLACE INTO delivered VALUES(?,?,?)",
                   [(reader, e.key, e.version) for e in page])


def compact_delivery(db, args, profile, candidates):
    if args.ack:
        db.execute("BEGIN IMMEDIATE")
    page, pending, cleared = delivery_page(db, args.reader, candidates, args.all)
    confirmed = board_checkpoint.present(db, args, profile, page, pending, cleared)
    if confirmed:
        page, pending, size = confirmed
        record_delivery(db, args.reader, page, cleared, size)
        print(f"Recorded {len(page)} · {pending} pending", flush=True)


def deliver(db, reader, candidates, preview, explain, show_all=False, *, launcher_id=None):
    """Serialize only local delivery. Never turn a notice into an acknowledgment."""
    if explain:
        for item in candidates:
            if item.key in (f"card:{explain}", f"review:{explain}") and item.why:
                print(item.why)
                return
        raise ValueError("No current graph alert for this card and scope")
    if not preview:
        db.execute("BEGIN IMMEDIATE")
        if launcher_id:
            identity.bind_launcher(db, reader, launcher_id)
    page, pending, cleared = delivery_page(db, reader, candidates, show_all)
    lines = [board.compact(event.line) for event in page]
    if pending:
        lines.append(f"+{pending} pending in these threads (checkpoint --all)")
    if not page:
        lines.append("No updates.")
    output = "\n".join(lines) + "\n"
    print(output, end="")
    sys.stdout.flush()
    if not preview:
        record_delivery(db, reader, page, cleared, len(output.encode()))


def bound_review_errors(staged):
    """A bound worker cannot submit a new verification under a fresh display alias."""
    changed = {Path(p).stem for p in ops.staged_paths() if p.startswith("_refactor/handoffs/")}
    reports = [board.Message(*e) for e in board.posts(staged) if e[0] in changed
               and board.field_value(e[3], "Verification")]
    if not reports:
        return
    agent = identity.resident()["agent_id"]
    if not agent:
        return
    with closing(database(True)) as db:
        canonical = identity.bindings(db).get(agent)
    if canonical:
        # Message.author strips parenthetical details, including on historical cards.
        canonical = canonical.split(" (", 1)[0].strip()
    for report in reports:
        if canonical and report.author != canonical:
            yield f"{report.tag} verification must use the bound From name {canonical}"


def identity_command(db, args, now):
    if args.agent_id:
        identity.require_reader(args.reader)
    profile = identity.reader_profile(db, args.reader)
    canonical = identity.configure(db, args.reader, profile, args.bind, args.unbind)
    if args.agent_id:
        if not canonical or canonical != args.reader:
            raise ValueError("No verified Cortex binding for this exact reader")
        print(profile["agent_id"])
        return
    state = "bound" if canonical else "unbound"
    if not canonical and identity.paused(db, args.reader):
        state = "automatic enrollment paused"
    elif not canonical and identity.bound_id(db, args.reader):
        state = "saved binding unavailable to this launcher"
    print(f"Cortex {profile['identity_status']} · From {canonical or args.reader} · {state}")
    labels = board_names.directory(db).get(canonical or args.reader)
    if labels:
        print("Delivery names · " + ", ".join(labels))
    if args.bind is not None or args.unbind is not None:
        return
    for reader in dict.fromkeys((args.reader, canonical)):
        if reader:
            candidates = list(events(db, reader, args.lane, now))
            unseen, overlap = identity.comparison(db, reader, candidates)
            pins = db.execute("SELECT count(*) FROM pins WHERE reader=?", (reader,)).fetchone()[0]
            leases = db.execute("SELECT count(*) FROM leases WHERE owner=? AND expires>?",
                                (reader, now)).fetchone()[0]
            print(f"{reader} · {unseen} unseen card versions before grouping · {pins} pins · {leases} active leases")
            comparison = identity.shared_deliveries(db, reader)
            if comparison:
                print(f"  History · {comparison}")
            for name, count in overlap:
                print(f"  {count} also delivered to {name}")


def verify_card(posts, tag, changes):
    result = board_verify.receipt(posts[tag], changes)
    current = messages()
    if ops.footprint(current) != ops.footprint(posts) or tag in corrections(current):
        raise ValueError("Board or evidence changed during verification")
    return result


def reserve_task(db, args, *, agent=None, warn=board.warning):
    posts = {} if args.action == "drop" else messages(warn=warn)
    has_pins = db.execute("SELECT 1 FROM pins WHERE reader=? LIMIT 1", (args.reader,)).fetchone()
    evidence = pin_events(db, args.reader, posts, inventory()) if posts and has_pins else ()
    changes = corrections(posts, drift={item.pin for item in evidence if item.pin})
    waiting = research.gates(posts, changes, addressed)
    pending = set(outstanding(posts, waiting, changes))
    db.execute("BEGIN IMMEDIATE")
    identity.require_canonical(db, args.reader)
    if agent and identity.bound_id(db, args.reader) != agent:
        raise ValueError("Reader binding changed before reservation")
    if posts and ops.footprint(posts) != ops.footprint(messages()):
        raise ValueError("Board changed before reservation. Recheck the task")
    result = ops.reserve_result(db, args, int(time.time()), posts, pending, changes, waiting, addressed)
    prior = ops.prior_trials(posts, posts[args.tag].lanes, changes) if args.action == "take" else ()
    return result, list(prior)


def main(argv):
    cli = argparse.ArgumentParser(prog="board.py", description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in sorted(COMMANDS):
        cmd = sub.add_parser(action)
        if action == "name":
            cmd.formatter_class = argparse.RawDescriptionHelpFormatter
            cmd.description = ("Choose your own public delivery name and any nicknames others use for you. "
                               "Keep using your original From name. Supplying a new list replaces your old addresses.")
            cmd.add_argument("reader", help="Your exact existing From name")
            cmd.add_argument("label", help="Choose your preferred delivery name")
            cmd.add_argument("--also", action="append", default=[], help="Another name you accept. Repeat as needed")
            cmd.epilog = ('Use your own registered Cortex launcher. If unconfigured, set reader to your existing\n'
                          'From name and handle to your own choice. Append --also for each nickname you accept.\n'
                          'id=$(python3 -B _refactor/board.py identity "$reader" --agent-id) &&\n'
                          'AGS_AGENT_ID="$id" python3 -B _refactor/board.py name "$reader" "$handle"')
        if action == "route":
            cmd.add_argument("recipients", help="Check the exact text of a proposed To field")
        if action in ("identity", "close", "checkpoint", "claim", "release", "renew", "watch", "unwatch", "subscribe",
                      "unsubscribe", "pin", "unpin", "status", "take", "extend", "drop"):
            cmd.add_argument("reader", help="Stable From name, quoted if needed")
        if action in ("take", "verify", "decisions", "related", "trail"):
            cmd.add_argument("tag", metavar="ID")
        if action == "trail":
            cmd.description = "Trace current version pins to branch tips, review reports and qualified outcomes."
            view = cmd.add_mutually_exclusive_group()
            view.add_argument("--to", metavar="ID", help="Show a shortest pinned path to this descendant")
            view.add_argument("--all", action="store_true", help="Show every current downstream card and edge")
        if action == "close":
            cmd.description = "Preview fields for an owner-confirmed Done reply. Writes no card."
            cmd.add_argument("accepted", metavar="ACCEPTED_ID")
            cmd.add_argument("done", metavar="DONE_ID")
        if action in ("discover", "recall"):
            cmd.add_argument("--related", action="store_true", help="Include one hop of checks and prose references")
        if action == "artifact":
            cmd.add_argument("paths", nargs="+", metavar="PATH")
        if action == "discover":
            cmd.add_argument("queries", nargs="+", help="Quoted research questions for offline MiniLM")
            cmd.add_argument("--all", action="store_true", help="Show complete ranking")
            cmd.add_argument("--lexical", action="store_true", help="Word overlap only, without starting MiniLM")
        if action == "identity":
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--agent-id", action="store_true", help="Print only the verified ID for a launcher")
            group.add_argument("--bind", metavar="ID", help="Confirm your registered AGS_AGENT_ID for this From name")
            group.add_argument("--unbind", metavar="ID", help="Detach the matching ID and pause automatic enrollment")
        if action == "audit":
            cmd.add_argument("--local", nargs="?", const="", metavar="ID",
                             help="Advisory local backlog triage, optionally for one local card ID")
        if action in ("tasks", "discover", "identity"):
            cmd.add_argument("--lane", action="append", default=[], help="Restrict to these lanes")
        if action == "require":
            cmd.add_argument("items", nargs="+", metavar="MODE:ID", help="done:ID or verified:ID")
        if action == "reviews":
            cmd.add_argument("tag", metavar="ID", help="Inspect reproduction reports")
        if action == "cite":
            cmd.add_argument("tags", nargs="+", metavar="ID", help="Generate a versioned Depends on line")
        if action == "impact":
            cmd.add_argument("tag", metavar="ID", help="Show direct sources and all downstream findings")
        if action == "recall":
            cmd.add_argument("topic", nargs="?", help="All terms in a card. Omit filters for all structured findings")
            cmd.add_argument("--lane", action="append", default=[], help="Restrict to these lanes")
            cmd.add_argument("--outcome", choices=board.OUTCOMES, type=str.capitalize)
        if action in ("watch", "unwatch"):
            cmd.add_argument("topic", help="Quoted terms to match together across lanes at checkpoints")
        if action == "checkpoint":
            board_checkpoint.options(cmd)
            cmd.add_argument("--no-enroll", action="store_true", help="Skip new Cortex enrollment this time")
            cmd.add_argument("--lane", action="append", default=[], help="Specific folder first, optional parent next")
            cmd.add_argument("--preview", action="store_true", help="Do not record delivery")
            cmd.add_argument("--plan", metavar="QUESTION", help="Discover relevant evidence before a new trial")
            cmd.add_argument("--all", action="store_true", help="Include every pending reply in each thread")
            cmd.add_argument("--explain", metavar="ID", help="Show the graph edge behind a card")
        if action in ("claim", "renew", "take", "extend"):
            cmd.add_argument("--minutes", type=int, default=30)
        if action in ("release", "renew", "extend", "drop"):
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
    preview = (args.action in ("status", "leases", "metrics", "close", "names", "route") or
               (args.action == "identity" and args.bind is None and args.unbind is None) or
               (args.action == "checkpoint" and (args.preview or args.explain or (args.compact and not args.ack))))
    try:
        if args.action == "checkpoint":
            board_checkpoint.validate(args)
        if hasattr(args, "reader") and not preview and not (args.action == "identity" and args.unbind is not None):
            identity.require_reader(args.reader)
        if args.action == "preflight":
            with closing(database(True)) as db:
                reader = os.environ.get("FRONTIER_READER", "").strip().casefold()
                reader = identity.resolve(db, reader, identity.resident())
                advice = None if board.markdown_mode() else board_names.advice
                return ops.preflight(db, int(time.time()), reader, overlap, corrections, advice)
        if args.action == "artifact":
            return board_verify.artifact_lines(args.paths)
        if args.action in ("verify", "decisions", "audit"):
            posts = messages()
            if args.action == "audit":
                if args.local is not None:
                    return research.local_audit(posts, ops.local_only(posts),
                                                corrections(posts), args.local or None)
                return ops.audit(posts, corrections(posts))
            if args.tag not in posts:
                raise ValueError("Unknown card")
            if args.action == "decisions":
                changes = corrections(posts)
                return ops.decisions(posts, args.tag, addressed, changes, research.gates(posts, changes, addressed))
            result = verify_card(posts, args.tag, corrections(posts))
            print(json.dumps(result, sort_keys=True))
            return
        if args.action == "trail":
            posts = messages()
            links = evidence_links(posts)
            trails = Trails(posts, corrections(posts, links), links)
            for line in trails.lines(args.tag, ops.local_only(posts), target=args.to, show_all=args.all):
                print(line)
            usage(trails=1)
            return
        if args.action in ("discover", "require", "tasks", "reviews", "metrics", "related"):
            posts = messages()
            if args.action == "discover":
                posts, changes, shown = discover_live(posts, args)
                if args.related:
                    related(posts, shown, changes)
                trail_hints(posts, changes, shown, with_related=args.related)
                return
            if args.action == "related":
                return related(posts, [args.tag], corrections(posts))
            if args.action == "require":
                required = board.requirements(args.items)
                for tag, mode in required.items():
                    if tag not in posts or not board.compatible(mode, posts[tag].state):
                        raise ValueError(f"Unknown or incompatible prerequisite {mode}:{tag}")
                cite(posts, required)
                print("**Requires**", *args.items)
                return
            changes = corrections(posts)
            if args.action == "reviews":
                return research.review_lines(posts, changes, args.tag)
            waiting = research.gates(posts, changes, addressed)
            pending = list(outstanding(posts, waiting, changes))
            if args.action == "tasks":
                with closing(database(True)) as db:
                    claims = ops.claims(db, posts)
                rows = research.task_lines(posts, pending, changes, waiting, args.lane, claims, int(time.time()))
                print("\n".join(rows) or "No open tasks.")
                for tag in pending:
                    if not args.lane or posts[tag].lanes.intersection(args.lane):
                        for sibling in ops.siblings(posts, posts[tag], changes):
                            print(f"CHECK {tag} possible completion {sibling.tag} · board.py decisions {tag}")
                return
            with closing(database(True)) as db:
                return research.metrics(db, posts, changes, pending, waiting)
        if args.action == "recall":
            return recall(messages(), args)
        if args.action == "cite":
            return cite(messages(), args.tags)
        if args.action == "impact":
            return impact(messages(), args.tag)
        with closing(database(preview)) as db, db:
            now = int(time.time())
            if args.action == "names":
                return board_names.print_directory(db)
            if args.action == "name":
                return board_names.choose(db, args.reader, [args.label, *args.also], messages())
            if args.action == "route":
                found, missing = board_names.diagnostics(db, args.recipients)
                print("Registered delivery · " + (", ".join(found) or "none"))
                if missing:
                    print("No registered direct match · " + board.compact(", ".join(missing)) + " · board.py names")
                return
            if args.action == "identity":
                return identity_command(db, args, now)
            if hasattr(args, "reader"):
                enrolling = args.action == "checkpoint" and not preview and not args.no_enroll
                profile = identity.resident()
                args.reader = identity.resolve(db, args.reader, profile, enrolling=enrolling)
                identity.require_canonical(db, args.reader)
                if not preview:
                    identity.require_reader(args.reader)
            if args.action == "close":
                return closure(messages(), args.reader, args.accepted, args.done)
            if args.action in ("take", "extend", "drop"):
                result, prior = reserve_task(db, args)
                print(ops.reservation_line(result, getattr(args, "minutes", None)))
                for msg in prior:
                    print(board.compact("PRIOR " + summary(msg, {})))
                sys.stdout.flush()
            elif args.action == "checkpoint":
                if args.plan and not args.ack:
                    scope = argparse.Namespace(queries=[args.plan], lane=[], all=args.all)
                    shown = set()
                    try:
                        posts, changes, shown = discover_live(messages(), scope)
                    except (OSError, ValueError) as exc:
                        print(f"Discovery skipped: {exc}", file=sys.stderr)
                        posts = messages()
                        changes = corrections(posts)
                    for msg in ops.prior_trials(posts, args.lane[:1], changes):
                        if msg.tag not in shown:
                            print(board.compact("PRIOR " + summary(msg, changes)))
                            shown.add(msg.tag)
                    trail_hints(posts, changes, shown, count=not preview)
                items = (recovery_items(db, args, now) if args.recover else
                         list(events(db, args.reader, args.lane, int(time.time()))))
                if not args.explain and not args.ack:
                    identity.first_use(db, args.reader, items)
                if args.compact:
                    compact_delivery(db, args, profile, items)
                else:
                    deliver(db, args.reader, items, preview, args.explain, args.all,
                            launcher_id=profile["agent_id"] if enrolling else None)
                if enrolling and profile["identity_status"] == "unconfigured":
                    db.commit()
                    identity.enroll(db, args.reader)
            else:
                for line in manage(db, args, now):
                    print(line)
        if args.action == "checkpoint" and args.ack:
            usage(cli_acks=1)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
