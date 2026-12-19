"""Research views computed from the board. Only discover invokes the local encoder."""
from collections import Counter, defaultdict, deque
from datetime import datetime
from itertools import chain
from statistics import median
import json
import math
import re
import subprocess

if __package__:
    from . import board, board_verify
else:
    import board
    import board_verify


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


class BoardChanged(ValueError):
    """Callers must replace both the ranking and any evidence derived from the earlier posts."""

    def __init__(self, current):
        super().__init__("Board changed during discovery. Using word overlap on the updated board.")
        self.current = current


def rankings(posts, queries, lanes, read_current, *, semantic=True, show_all=False, warn=board.warning):
    """Yield independent score components. Selection never mixes their scales."""
    cards = [m for m in posts.values() if not lanes or m.lanes.intersection(lanes)]
    if not cards:
        return
    if any(not q.strip() for q in queries):
        raise ValueError("Provide a research question")
    vectors = None
    if semantic:
        try:
            vectors = similarities(queries, cards)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            warn(f"Semantic search unavailable. Using word overlap. {exc}")
    # Model startup is long enough for another agent to edit evidence or
    # post a correction. Never show a stale ranking as the live board.
    if semantic:
        current = read_current()
        if {k: m.version for k, m in posts.items()} != {k: m.version for k, m in current.items()}:
            raise BoardChanged(current)
    for i, (query, weights) in enumerate(zip(queries, lexical(queries, cards), strict=True)):
        # Keep every prior semantic lead. Union the independently selected lexical
        # cluster, with scores labelled separately rather than mixing unlike scales.
        matches = {m.tag: {"cosine": s} for s, m in
                   (leads(vectors[i], cards, show_all) if vectors is not None else [])}
        for weight, msg in leads(weights, cards, show_all):
            if weight > 0 or (show_all and vectors is None):
                matches.setdefault(msg.tag, {})["words"] = weight
        yield query, len(cards), matches


def live_rankings(posts, queries, lanes, read_current, *, semantic, show_all, warn=board.warning):
    """Return the exact snapshot behind the rows, before resolving links or checking file pins."""
    rows = rankings(posts, queries, lanes, read_current, semantic=semantic, show_all=show_all, warn=warn)
    try:
        # The model and freshness check run once, before the first query yields anything.
        first = next(rows, None)
    except BoardChanged as exc:
        warn(str(exc))
        return exc.current, rankings(exc.current, queries, lanes, read_current, semantic=False, show_all=show_all)
    return posts, chain([first], rows) if first else iter(())


def discover(posts, args, changes, summarize, read_current):
    """Strict snapshot interface for callers supplying their own precomputed corrections."""
    rows = rankings(posts, args.queries, args.lane, read_current, semantic=not getattr(args, "lexical", False),
                    show_all=getattr(args, "all", False))
    return show_rankings(posts, rows, changes, summarize)


def show_rankings(posts, rows, changes, summarize):
    shown = set()
    scope = 0
    for query, scope, matches in rows:
        print(f"Leads for {board.compact(query)} ({len(matches)}/{scope})")
        for tag, scores in matches.items():
            msg = posts[tag]
            score = " ".join(f"{'WORDS ' if key == 'words' else ''}{value:.3f}" for key, value in scores.items())
            shown.add(msg.tag)
            print(f"{score} {board.compact(summarize(msg, changes))}")
        if len(matches) < scope:
            print("Use --all for the full ranking.")
    if not scope:
        print("No cards in scope.")
    return shown


def connections(posts):
    """Keep prose as navigation only. It never participates in a gate or correction."""
    for m in posts.values():
        sources = board.dependencies(m.tag, m.body)
        labels = defaultdict(list)
        if parent := m.conversation_parent(posts):
            labels[parent].append("reply" if m.parent else "local reply")
        for source, version in sources.items():
            current = source in posts and posts[source].version == version
            if current:
                labels[source].append("pinned")
            elif board.historical_citation(m, posts.get(source), version):
                labels[source].append("historical pin")
            else:
                labels[source].append("stale pin")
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


def local_explicit_links(posts, local):
    """Explicit edges between local cards only. Mentions are never links."""
    edges = {}
    for tag in local:
        msg = posts[tag]
        links = []
        if msg.parent and msg.parent in local:
            links.append(("reply", msg.parent, False))
        for source, version in board.dependencies(tag, msg.body).items():
            if source in local:
                stale = source not in posts or posts[source].version != version
                links.append(("depends", source, stale))
        for source, mode in msg.requires.items():
            if source in local:
                links.append((f"requires:{mode}", source, False))
        edges[tag] = sorted(links, key=lambda item: (
            0 if item[0] == "reply" else 1 if item[0] == "depends" else 2,
            item[1], item[0]))
    return edges


AUTHOR_WIDTH = 24
ALERT_WIDTH = 80
SUMMARY_WIDTH = 180


def local_author(msg):
    return board.compact(msg.author or "archive", AUTHOR_WIDTH)


def local_alert(tag, changes):
    if tag not in changes:
        return "no alerts"
    return board.compact("RECHECK (" + " / ".join(changes[tag]) + ")", ALERT_WIDTH)


def local_evidence_flags(msg, tag, changes):
    pins = len(board_verify.artifacts(msg.body))
    evidence = board.field_value(msg.body, "Evidence:") or board.field_value(msg.body, "Evidence")
    flags = [f"pins:{pins}", "Evidence field present" if evidence else "Evidence field absent"]
    flags.append(local_alert(tag, changes))
    return flags


def local_audit(posts, local, changes, tag=None):
    """Compact local backlog triage. Advisory only, never sharing approval."""
    edges = local_explicit_links(posts, local)
    if tag is not None:
        if tag not in posts:
            raise ValueError(f"Unknown card {tag}")
        if tag not in local:
            raise ValueError(f"Card {tag} is not local relative to HEAD")
        print(board.compact("Advisory only. Sharing requires approval."))
        queue, enqueued = deque([tag]), {tag}
        while queue:
            current = queue.popleft()
            msg = posts[current]
            links = edges.get(current, [])
            rendered = ", ".join(
                f"{kind}:{target}" + ("(stale)" if stale else "")
                for kind, target, stale in links) or "none"
            flags = " · ".join(local_evidence_flags(msg, current, changes))
            print(board.compact(f"{current} · author {local_author(msg)} · "
                                f"links:{' ' + rendered if links else 'none'} · {flags}"))
            for target in sorted({item[1] for item in links}):
                if target not in enqueued:
                    enqueued.add(target)
                    queue.append(target)
        return
    pinned = sum(bool(board_verify.artifacts(posts[tag].body)) for tag in local)
    children = sum(bool(edges[tag]) for tag in local)
    pairs = len({(tag, item[1]) for tag in local for item in edges[tag]})
    rechecks = sum(tag in changes for tag in local)
    print(board.compact("Advisory only. Sharing requires approval."))
    print(board.compact(
        f"Local cards {len(local)} · local cards with local upstream links {children} · "
        f"distinct local card pairs {pairs} · artifact-pinned {pinned} · "
        f"no artifact pins {len(local) - pinned} · "
        f"RECHECK {rechecks} local / {len(changes)} board", SUMMARY_WIDTH))
    downstream = defaultdict(set)
    for child, items in edges.items():
        for _, target, _ in items:
            downstream[target].add(child)

    def reach(start):
        seen, pending = set(), list(downstream.get(start, ()))
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            pending.extend(downstream.get(node, ()))
        seen.discard(start)
        return len(seen)

    reaches = {tag: reach(tag) for tag in local if not edges.get(tag)}
    starts = sorted(reaches, key=lambda item: (-reaches[item], item))
    if not starts:
        print("No local starting cards.")
        return
    for tag in starts[:3]:
        print(board.compact(f"START {tag} · author {local_author(posts[tag])} · "
                            f"reach {reaches[tag]} · {local_alert(tag, changes)}", SUMMARY_WIDTH))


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


def task_rows(posts, pending, changes, waiting, lanes, claims=None, now=0):
    for tag in pending:
        msg = posts[tag]
        if lanes and not msg.lanes.intersection(lanes):
            continue
        if tag in changes:
            status = "RECHECK"
        elif waiting.get(tag):
            status = "WAIT"
        else:
            status = {"Request": "READY", "Accepted": "ACTIVE", "Blocked": "BLOCKED"}[msg.state]
        owner = msg.recipient if msg.state == "Request" else msg.author
        claim = (claims or {}).get(tag)
        row = dict(id=tag, title=msg.headline, status=status, owner=owner)
        if status == "WAIT":
            row["waiting"] = waiting[tag]
        if claim and tag not in changes and not waiting.get(tag):
            number, name, end = claim
            row["claim"] = number
            if end > now:
                row.update(status="HELD", owner=name, expires=end)
            else:
                row["status"] = "AVAILABLE"
        yield row


def task_lines(posts, pending, changes, waiting, lanes, claims=None, now=0):
    for row in task_rows(posts, pending, changes, waiting, lanes, claims, now):
        status = row["status"]
        if status == "WAIT":
            status += " " + " ".join(row["waiting"])
        if status == "HELD":
            status += f" #{row['claim']} ({row['expires']-now}s)"
        if status == "AVAILABLE":
            status += f" after #{row['claim']}"
        yield board.compact(f"{status} {row['id']} · {row['owner']} · {row['title']}")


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
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='usage_totals'").fetchone():
        usage = db.execute("SELECT hints,trails,cli_acks,mcp_acks FROM usage_totals").fetchone()
        if usage:
            hints, trails, cli, mcp = usage
            print(f"Opt-in totals · trail hints {hints} · trail views {trails} · "
                  f"compact CLI acknowledgments {cli} · MCP acknowledgments {mcp}")
