"""Local task coordination and read-only handoff checks. No commands from cards."""
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import subprocess

if __package__:
    from . import board
else:
    import board

LAB = board.BOARD.parent
SCHEMA = """
CREATE TABLE IF NOT EXISTS task_claims(
    id INTEGER PRIMARY KEY, tag TEXT NOT NULL, version TEXT NOT NULL,
    owner TEXT NOT NULL, expires INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS task_lookup ON task_claims(tag,id);
"""


def claims(db, posts):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_claims'").fetchone():
        return {}
    return {tag: (number, name, end) for number, tag, version, name, end in
            db.execute("SELECT * FROM task_claims WHERE id IN (SELECT MAX(id) FROM task_claims GROUP BY tag)")
            if tag in posts and posts[tag].version == version}


def reserve_result(db, args, now, posts, pending, changes, waiting, addressed):
    """Caller holds BEGIN IMMEDIATE through the eligibility check and insertion."""
    if args.action != "take":
        row = db.execute("SELECT tag,version FROM task_claims WHERE id=? AND owner=? AND expires>?",
                         (args.id, args.reader, now)).fetchone()
        if not row:
            raise ValueError("Unknown, expired or foreign task claim")
        tag, version = row
        if args.action == "drop":
            db.execute("UPDATE task_claims SET expires=? WHERE id=?", (now, args.id))
            return dict(id=tag, claim=args.id, status="RELEASED")
        if tag not in posts or posts[tag].version != version:
            raise ValueError("Task changed. Review before claiming again")
    else:
        tag = args.tag
    if tag not in pending or tag in changes or waiting.get(tag):
        raise ValueError("Task unavailable, waiting or under review")
    msg = posts[tag]
    if msg.state == "Request":
        if msg.recipient.casefold() != "open" and not addressed(args.reader, msg):
            raise ValueError("Request addressed to another reader")
    elif msg.state != "Accepted" or msg.author != args.reader:
        raise ValueError("Only the accepting reader can reserve accepted work")
    end = now + args.minutes * 60
    current = claims(db, posts).get(tag)
    if args.action == "take":
        if current and current[2] > now:
            raise ValueError(f"Task #{current[0]} held by {current[1]}")
        number = db.execute("INSERT INTO task_claims(tag,version,owner,expires) VALUES(?,?,?,?)",
                            (tag, msg.version, args.reader, end)).lastrowid
    else:
        if not current or current[0] != args.id:
            raise ValueError("Claim replaced")
        number = args.id
        db.execute("UPDATE task_claims SET expires=? WHERE id=?", (end, number))
    return dict(id=tag, claim=number, status="HELD", owner=args.reader, expires=end)


def reservation_line(result, minutes):
    if result["status"] == "RELEASED":
        return f"Released task #{result['claim']} {result['id']}"
    return f"Task #{result['claim']} {result['id']} held by {result['owner']} for {minutes}m"


def reserve(db, args, now, posts, pending, changes, waiting, addressed):
    result = reserve_result(db, args, now, posts, pending, changes, waiting, addressed)
    return reservation_line(result, getattr(args, "minutes", None))


def prior_trials(posts, lanes, changes):
    for msg in posts.values():
        if msg.tag not in changes and msg.outcome in ("Refuted", "Mixed") and msg.lanes.intersection(lanes):
            yield msg


def disposition(msg, child, addressed, changes, waiting):
    if child.state not in board.DISPOSITIONS or child.parent != msg.tag:
        return False
    if waiting.get(msg.tag) and child.state not in ("Superseded", "Declined"):
        return False
    if child.state == "Done" and msg.state in ("Request", "Blocked", "Accepted"):
        return (msg.tag not in changes and board.completed(child, changes)
                and board.can_complete(msg, child.author, addressed))
    if child.author == msg.author:
        return child.state == "Superseded" or msg.state != "Request"
    return msg.recipient.casefold() == "open" or addressed(child.author, msg)


def siblings(posts, task, changes):
    """These are suggestions. A sibling is never proof of completion by itself."""
    if task.state != "Accepted" or not task.parent or task.tag in changes:
        return
    for other in posts.values():
        if (other.parent == task.parent and other.author == task.author
                and board.completed(other, changes)):
            yield other


def decisions(posts, tag, addressed, changes=None, waiting=None):
    if tag not in posts:
        raise ValueError("Unknown card")
    msg = posts[tag]
    print(board.compact(f"{tag} {msg.state} {msg.author} -> {msg.recipient}"))
    found = False
    for child in posts.values():
        if disposition(msg, child, addressed, changes or {}, waiting or {}):
            found = True
            print(board.compact(f"{child.state} {child.tag} by {child.author} · {child.headline}"))
    if not found:
        print("No matching disposition. Silence grants no consent.")
        for other in siblings(posts, msg, changes or {}):
            print(board.compact(f"Possible completion {other.tag} · {other.headline} · board.py close --help"))


def disagreements(posts, changes):
    """Compare like-for-like questions only. Opposing outcomes require review."""
    groups = defaultdict(list)
    for msg in posts.values():
        if msg.tag in changes or msg.outcome not in ("Supported", "Refuted"):
            continue
        question = board.field_value(msg.body, "Question") or msg.headline
        key = tuple(" ".join(v.casefold().split()) for v in
                    (question, board.field_value(msg.body, "Conditions")))
        groups[key].append(msg)
    return {m.tag: sorted(other.tag for other in group if other.outcome != m.outcome)
            for group in groups.values() if len({m.outcome for m in group}) > 1 for m in group}


def footprint(posts):
    return hashlib.sha256("".join(sorted(m.version for m in posts.values())).encode()).hexdigest()


def local_only(posts):
    committed = board.previous("HEAD")
    return {tag for tag, m in posts.items() if m.body not in committed}


def guidance(posts, subset, changes, local=()):
    for tag in sorted(subset):
        msg = posts[tag]
        if tag in changes:
            yield f"RECHECK {tag} {' / '.join(changes[tag])}"
        for other in sorted(board.mentions(msg)):
            if other not in posts or other in local:
                yield (f"MENTION {tag} references {other} outside the Git board. "
                       "Link a committed experiment or ask the author before sharing.")
        if msg.outcome or msg.state in ("Done", "Replayed"):
            if not (board.field_value(msg.body, "Evidence:") or board.field_value(msg.body, "Evidence")):
                yield f"EVIDENCE {tag} add a replay and its limits"
            if msg.parent and not board.dependencies(tag, msg.body):
                if board.markdown_mode():
                    yield f"CITATION {tag} if relying on the parent pin {msg.parent} using its published version"
                else:
                    yield f"CITATION {tag} if relying on the parent use cite {msg.parent}"


def staged_paths():
    raw = subprocess.check_output(["git", "diff", "--cached", "--no-renames", "--name-only",
                                   "--relative", "-z", "--", "."], cwd=LAB)
    return {os.fsdecode(x) for x in raw.split(b"\0") if x}


def overlaps(db, now, paths, reader, overlap):
    for i, owner, path in db.execute("SELECT id,owner,path FROM leases WHERE expires>?", (now,)):
        if owner != reader:
            for changed in sorted(paths):
                if overlap(changed, path):
                    yield f"LEASE #{i} {owner} on {path} overlaps {changed}"


def preflight(db, now, reader, overlap, corrections, route_advice=None):
    paths = staged_paths()
    warnings = list(overlaps(db, now, paths, reader, overlap))
    if any(p.startswith("_refactor/handoffs/") or p == board.BOARD.name for p in paths):
        posts = {tag: board.Message(tag, title, lanes, body)
                 for tag, title, lanes, body in board.posts(board.staged_board()) if tag}
        changed = {Path(name).stem for name in paths if name.startswith("_refactor/handoffs/")}
        warnings.extend(guidance(posts, changed & posts.keys(), corrections(posts, staged=True)))
        if route_advice:
            warnings.extend(route_advice(db, posts, changed & posts.keys()))
    for line in warnings:
        print(board.compact("Board advisory | " + line))


def audit(posts, changes):
    local = local_only(posts)
    print(f"{len(local)} of {len(posts)} cards absent or changed relative to HEAD")
    for owner, tags in sorted(by_author(posts, local).items()):
        print(board.compact(f"LOCAL {owner or 'archive'} · {', '.join(sorted(tags))}"))
    for line in guidance(posts, posts, changes, local):
        print(board.compact(line))


def by_author(posts, tags):
    groups = defaultdict(list)
    for tag in tags:
        groups[posts[tag].author].append(tag)
    return groups
