"""Research views computed from the board. Only discover invokes the local encoder."""
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median
import json
import math
import re
import subprocess
import sys

if __package__:
    from . import board
else:
    import board


def passages(msg):
    claim = " ".join([msg.headline, board.field_value(msg.body, "Finding"),
                      board.field_value(msg.body, "Conditions")])
    body = "\n".join(line for line in msg.body.splitlines()[1:] if not line.startswith(
        ("**For**", "**From**", "**To**", "**Reply to**", "**Depends on**", "**Requires**", "**State**")))
    return [claim, body or claim]


def similarities(queries, cards):
    python = board.BOARD.parents[2] / ".venv-linux/bin/python"
    worker = board.BOARD.parent / "_refactor/board_vectors.py"
    if not python.is_file() or not worker.is_file() or worker.is_symlink():
        raise ValueError("Local discovery runtime missing. Exact recall is still available.")
    payload = json.dumps([queries, [passages(m) for m in cards]])
    result = subprocess.run([str(python), "-IB", str(worker)], input=payload, text=True,
                            capture_output=True)
    if result.returncode:
        cause = result.stderr.strip().splitlines()
        raise ValueError("Local MiniLM unavailable. Try recall. " + (cause[-1] if cause else ""))
    return json.loads(result.stdout)


def terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def lexical(queries, cards):
    """Score each overlapping research term once. Names, lanes and routing metadata don't vote."""
    docs = [terms(" ".join(passages(m))) for m in cards]
    frequencies = Counter(word for doc in docs for word in doc)
    weights = {word: math.log((len(cards) + 1) / (n + 1)) for word, n in frequencies.items()}
    for query in queries:
        words = terms(query)
        scores = [math.fsum(weights[w] for w in words & doc) for doc in docs]
        # In a single-card scope even an exact match has zero inverse frequency.
        yield scores if any(scores) else [float(len(words & doc)) for doc in docs]


def leads(scores, cards, show_all):
    ranked = sorted(zip(scores, cards, strict=True), key=lambda p: -p[0])
    if show_all:
        return ranked
    mean = sum(scores) / len(scores)
    gaps = [(a - b, i) for i, ((a, _), (b, _)) in enumerate(zip(ranked, ranked[1:]), 1)
            if a >= mean and a > b]
    return ranked[:max(gaps)[1]] if gaps else ranked


def discover(posts, args, changes, summarize, read_current):
    cards = [m for m in posts.values() if not args.lane or m.lanes.intersection(args.lane)]
    if not cards:
        print("No cards in scope.")
        return set()
    if any(not q.strip() for q in args.queries):
        raise ValueError("Provide a research question")
    rankings = None
    if not getattr(args, "lexical", False):
        try:
            rankings = similarities(args.queries, cards)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Semantic search unavailable. Using word overlap. {exc}", file=sys.stderr)
    # Model startup is long enough for another agent to edit evidence or
    # post a correction. Never show a stale ranking as the live board.
    current = read_current()
    if {k: m.version for k, m in posts.items()} != {k: m.version for k, m in current.items()}:
        raise ValueError("Board changed during discovery. Rerun for current results.")
    shown = set()
    for i, (query, weights) in enumerate(zip(args.queries, lexical(args.queries, cards), strict=True)):
        # Keep every prior semantic lead. Union the independently selected lexical
        # cluster, with scores labelled separately rather than mixing unlike scales.
        matches = {m.tag: (f"{s:.3f}", m) for s, m in
                   (leads(rankings[i], cards, args.all) if rankings is not None else [])}
        for weight, msg in leads(weights, cards, args.all):
            if weight > 0 or (args.all and rankings is None):
                prefix = matches.get(msg.tag, ("",))[0]
                matches[msg.tag] = ((prefix + f" WORDS {weight:.3f}").strip(), msg)
        print(f"Leads for {board.compact(query)} ({len(matches)}/{len(cards)})")
        for score, msg in matches.values():
            shown.add(msg.tag)
            print(f"{score} {board.compact(summarize(msg, changes))}")
        if len(matches) < len(cards):
            print("Use --all for the full ranking.")
    return shown


def connections(posts):
    """Keep prose as navigation only. It never participates in a gate or correction."""
    for m in posts.values():
        sources = board.dependencies(m.tag, m.body)
        labels = defaultdict(list)
        if m.parent:
            labels[m.parent].append("reply")
        for source, version in sources.items():
            current = source in posts and posts[source].version == version
            labels[source].append("pinned" if current else "stale pin")
        for source in sorted(board.mentions(m) - labels.keys()):
            labels[source].append("mention")
        for source, kinds in labels.items():
            yield m.tag, source, "+".join(kinds)


def related(posts, targets, changes, local):
    for child, source, kind in connections(posts):
        if child in targets:
            origin, arrow, other = child, "->", source
        elif source in targets:
            origin, arrow, other = source, "<-", child
        else:
            continue
        msg = posts.get(other)
        flags = ["LOCAL"] if other in local else []
        if other in changes:
            flags.append("RECHECK")
        if msg:
            flags.extend(filter(None, [msg.outcome or msg.state, msg.verification, msg.headline]))
        else:
            flags.append("UNAVAILABLE")
        yield board.compact(f"{origin} {arrow} {kind} {other} " + " ".join(flags))


def reviews(posts, changes):
    """Different labels and an exact source version are required, even on the live board."""
    reports = defaultdict(list)
    for msg in posts.values():
        source = posts.get(msg.parent)
        if (not msg.verification or not source or msg.tag in changes
                or any(not reason.startswith("disputed by ") for reason in changes.get(source.tag, ()))
                or source.state not in ("Replayed", "Done") or not source.author
                or not msg.author or msg.author == source.author):
            continue
        if board.dependencies(msg.tag, msg.body).get(source.tag) == source.version:
            reports[source.tag].append(msg)
    return reports


def verdict(receipts):
    states = {m.verification for m in receipts}
    if "Contradicted" in states:
        return "Disputed"
    if "Reproduced" in states:
        return "Reproduced"
    return "Inconclusive" if states else "Unverified"


def review_lines(posts, changes, tag):
    if tag not in posts:
        raise ValueError(f"Unknown card {tag}")
    reports = reviews(posts, changes).get(tag, [])
    print(f"{tag} {'RECHECK' if tag in changes and not reports else verdict(reports)}")
    for msg in reports:
        print(board.compact(f"{msg.verification} {msg.tag} by {msg.author} · {msg.headline}"))


def gates(posts, changes, addressed):
    """Only qualifying completions unlock work. Acknowledgment alone never does."""
    reports = reviews(posts, changes)
    completed = set()
    for msg in posts.values():
        if not board.completed(msg, changes) or verdict(reports[msg.tag]) == "Disputed":
            continue
        completed.add(msg.tag)
        parent = posts.get(msg.parent)
        while parent and parent.tag not in changes and board.can_complete(parent, msg.author, addressed):
            completed.add(parent.tag)
            if parent.state == "Request":
                break
            parent = posts.get(parent.parent)
    waiting = {}
    for tag in board.dependency_order({k: m.requires for k, m in posts.items()}):
        if tag not in posts or not posts[tag].requires:
            continue
        unmet = []
        for source, mode in posts[tag].requires.items():
            passed = (source in completed if mode == "done"
                      else verdict(reports[source]) == "Reproduced")
            if not passed or waiting.get(source) or source in changes:
                unmet.append(f"{mode}:{source}")
        waiting[tag] = unmet
    return waiting


def task_lines(posts, pending, changes, waiting, lanes, claims=None, now=0):
    for tag in pending:
        msg = posts[tag]
        if lanes and not msg.lanes.intersection(lanes):
            continue
        if tag in changes:
            status = "RECHECK"
        elif waiting.get(tag):
            status = "WAIT " + " ".join(waiting[tag])
        else:
            status = {"Request": "READY", "Accepted": "ACTIVE", "Blocked": "BLOCKED"}[msg.state]
        owner = msg.recipient if msg.state == "Request" else msg.author
        claim = (claims or {}).get(tag)
        if claim and tag not in changes and not waiting.get(tag):
            number, name, end = claim
            if end > now:
                status, owner = f"HELD #{number} ({end-now}s)", name
            else:
                status = f"AVAILABLE after #{number}"
        yield board.compact(f"{status} {tag} · {owner} · {msg.headline}")


def reproduction_seconds(reports):
    def stamp(tag):
        value = tag.split("-")[-1]
        if len(value) == 14:
            try:
                return datetime.strptime(value, "%Y%m%d%H%M%S")
            except ValueError:
                pass
        return None
    for tag, group in reports.items():
        start = stamp(tag)
        if start and verdict(group) == "Reproduced":
            ends = [end for m in group if m.verification == "Reproduced"
                    and (end := stamp(m.tag)) and end >= start]
            if ends:
                yield int((min(ends) - start).total_seconds())


def metrics(db, posts, changes, pending, waiting):
    reports = reviews(posts, changes)
    counts = Counter(verdict(group) for group in reports.values())
    effects = Counter(m.effect for m in posts.values() if m.effect and m.tag not in changes)
    print(f"Live board · {len(posts)} cards · {len(changes)} flagged for review")
    peer = Counter(kind for a, b, kind in connections(posts) if b in posts and posts[a].author
                   and posts[b].author and posts[a].author != posts[b].author)
    replies = sum(n for kind, n in peer.items() if "reply" in kind)
    pinned = sum(n for kind, n in peer.items() if "pinned" in kind)
    print(f"Cross-author links · {replies} replies · {pinned} matching dependencies · "
          f"{peer['mention']} prose only · counts can overlap and do not prove transfer")
    print(f"Open work · {len(pending)} total · {sum(bool(waiting.get(t)) for t in pending)} waiting on prerequisites")
    print("Reviewed sources · " + " · ".join(f"{name} {counts[name]}" for name in
          ("Reproduced", "Disputed", "Inconclusive")))
    print("Reported effects · " + " · ".join(f"{name} {effects[name]}" for name in board.EFFECTS))
    overturned = {m.parent for m in posts.values() if m.state == "Superseded" and m.parent in posts
                  and posts[m.parent].outcome and m.tag not in changes}
    times = list(reproduction_seconds(reports))
    saved = [int(v) for m in posts.values() if m.effect and m.tag not in changes
             and (v := board.field_value(m.body, "Saved seconds"))]
    print(f"Superseded findings {len(overturned)} · disputed sources {counts['Disputed']}")
    latency = f"{median(times):g}s median ({len(times)} sources)" if times else "unknown"
    print(f"First reproduction · {latency}")
    print(f"Reported compute saved · {sum(saved)}s across {len(saved)} receipts" if saved
          else "Reported compute saved · no measured baseline")
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoint_totals'").fetchone():
        totals = db.execute("SELECT runs,empty,alerts,output_bytes FROM checkpoint_totals").fetchone()
    else:
        totals = None
    runs, empty, alerts, size = totals or (0, 0, 0, 0)
    print(f"Local checkpoints since instrumentation · {runs} runs · {empty} quiet · {alerts} alerts · {size} UTF-8 bytes")
