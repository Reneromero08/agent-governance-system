"""Structured views of the live board for local callers. Never parse CLI output."""
from contextlib import closing, contextmanager
import json
import time
from types import SimpleNamespace

if __package__:
    from . import board, board_identity as identity, board_ops as ops, board_research as research
    from . import board_checkpoint, board_verify, frontier
else:
    import board
    import board_checkpoint
    import board_identity as identity
    import board_ops as ops
    import board_research as research
    import board_verify
    import frontier


def _require_active():
    if board.markdown_mode():
        raise ValueError(board.PAUSED)


def _scope(lanes):
    if isinstance(lanes, str) or any(not board_verify.valid_path(lane) for lane in lanes):
        raise ValueError("Use Lab folder names or Lab-relative folders")
    return list(dict.fromkeys(lanes))


def _result(data, warnings):
    if warnings:
        data["warnings"] = list(dict.fromkeys(warnings))
    return data


def _brief(msg, changes, local):
    row = {"id": msg.tag, "title": msg.headline, "state": msg.state or "Archive"}
    if msg.outcome:
        row["outcome"] = msg.outcome
    if msg.verification:
        row["verification"] = msg.verification
    if msg.tag in changes:
        row["recheck"] = changes[msg.tag]
    if msg.tag in local:
        row["local"] = True
    return row


def _links(data, posts, targets, changes, local):
    """One hop, both directions. A prose mention never counts as a pin."""
    neighbors = {}
    links = []
    for child, source, kind in research.connections(posts):
        if child not in targets and source not in targets:
            continue
        links.append({"from": child, "to": source, "kind": kind})
        for tag in (child, source):
            if tag not in targets and tag not in neighbors:
                neighbors[tag] = (_brief(posts[tag], changes, local) if tag in posts
                                  else {"id": tag, "unavailable": True})
    data.update(links=links, related=list(neighbors.values()))


def discover(query, lanes=(), *, semantic=False, related=False, all=False):
    """Keep the compact lexical path offline. Semantic ranking is explicit."""
    _require_active()
    if not research.terms(query):
        raise ValueError("Provide a research question with at least one word or number")
    warnings = []
    posts = frontier.messages(warn=warnings.append)
    posts, rows = research.live_rankings(posts, [query], _scope(lanes),
                                         lambda: frontier.messages(warn=warnings.append),
                                         semantic=semantic, show_all=all, warn=warnings.append)
    _, total, scores = next(rows, (query, 0, {}))
    data = {"scope": total, "matches": []}
    if scores:
        changes = frontier.corrections(posts)
        local = ops.local_only(posts)
        for tag, values in scores.items():
            row = _brief(posts[tag], changes, local)
            row.update({key: round(score, 3) for key, score in values.items()})
            data["matches"].append(row)
        if related:
            _links(data, posts, scores, changes, local)
    return _result(data, warnings)


def evidence(id, *, expand=()):
    """Inspect a card by ID. Only registered controls and blob checks can be verified."""
    _require_active()
    if not set(expand) <= {"card", "related", "impact", "verify"}:
        raise ValueError("Unknown evidence expansion")
    warnings = []
    posts = frontier.messages(warn=warnings.append)
    if id not in posts:
        raise ValueError("Unknown or currently unreadable card")
    links = frontier.evidence_links(posts) if "impact" in expand else None
    changes, artifacts = frontier.review_snapshot(posts, links)
    local = ops.local_only(posts)
    msg = posts[id]
    data = _brief(msg, changes, local)
    reports = research.reviews(posts, changes).get(id, [])
    data.update(author=msg.author, version=msg.version, review=research.verdict(reports))
    if reports:
        data["reviews"] = [r.tag for r in reports]
    if msg.parent:
        data["reply_to"] = msg.parent
    if "card" in expand:
        data["card"] = msg.body
    if "related" in expand:
        _links(data, posts, {id}, changes, local)
    if links is not None:
        data["dependencies"] = links[id]
        data["downstream"] = []
        for child, via, follow_ups in frontier.impact_rows(posts, id, links, changes, artifacts, local=local):
            row = data
            if child != id:
                row = dict(_brief(posts[child], changes, local), via=via)
                data["downstream"].append(row)
            if follow_ups:
                row["follow_ups"] = follow_ups
    if "verify" in expand:
        data["receipt"] = frontier.verify_card(posts, id, changes)
    return _result(data, warnings)


@contextmanager
def _reader(write):
    """Resolve only the dedicated launcher's enrolled ID. Accept no caller-supplied reader."""
    agent = identity.resident()["agent_id"]
    if not agent:
        raise ValueError("Use a dedicated MCP launcher with a registered AGS_AGENT_ID")
    with closing(frontier.database(True)) as db:
        reader = identity.bindings(db).get(agent)
        if not reader:
            raise ValueError("Run the usual named CLI checkpoint with this Cortex ID before using personal tools")
        if not write:
            yield db, reader, agent
            return
        identity.require_reader(reader)
    with closing(frontier.database(False)) as db, db:
        yield db, reader, agent


def checkpoint(lanes, *, all=False, ack=None):
    """Preview first. An acknowledgment commits only versions the client has already received."""
    _require_active()
    lanes = _scope(lanes)
    if not lanes:
        raise ValueError("Give the specific lane first")
    warnings = []
    with _reader(ack is not None) as (db, reader, agent):
        posts = frontier.messages(warn=warnings.append)
        items = list(frontier.events(db, reader, lanes, int(time.time()), posts=posts))
        if ack is not None:
            db.execute("BEGIN IMMEDIATE")
            if identity.bound_id(db, reader) != agent:
                raise ValueError("Reader binding changed before acknowledgment")
        page, pending, cleared = frontier.delivery_page(db, reader, items, all)
        alerts = [{"key": e.key, "text": board.compact(e.line)} for e in page]
        data = _result({"reader": reader, "alerts": alerts, "pending": pending}, warnings)
        if page or cleared:
            scope = ["mcp-v1", agent, lanes, all]
            data["receipt"] = board_checkpoint.receipt(db, reader, scope, page, cleared, [alerts, pending])
        if ack is None:
            return data
        if ack != data.get("receipt"):
            raise ValueError("Page changed or already recorded. Preview again. No receipts advanced.")
        size = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
        frontier.record_delivery(db, reader, page, cleared, size)
    frontier.usage(mcp_acks=1)
    return _result({"recorded": len(page), "pending": pending}, warnings)


def tasks(action="list", *, lanes=(), id=None, claim=None, minutes=None):
    """Public open work and owner-bound, expiring reservations. Never publish or close cards."""
    _require_active()
    warnings = []
    if action == "list":
        if id is not None or claim is not None or minutes is not None:
            raise ValueError("Use only lanes when listing tasks")
        posts = frontier.messages(warn=warnings.append)
        changes = frontier.corrections(posts)
        waiting = research.gates(posts, changes, frontier.addressed)
        pending = frontier.outstanding(posts, waiting, changes)
        with closing(frontier.database(True)) as db:
            claims = ops.claims(db, posts)
        rows = list(research.task_rows(posts, pending, changes, waiting, _scope(lanes), claims, int(time.time())))
        for row in rows:
            msg = posts[row["id"]]
            if msg.tag in changes:
                row["recheck"] = changes[msg.tag]
            if candidates := [m.tag for m in ops.siblings(posts, msg, changes)]:
                row["possible_completions"] = candidates
        return _result({"tasks": rows}, warnings)
    if action not in ("take", "extend", "drop") or lanes:
        raise ValueError("A reservation needs take, extend or drop without lane filters")
    if action == "take":
        if not id or claim is not None:
            raise ValueError("Take requires a card ID instead of a claim number")
    elif id is not None or type(claim) is not int or claim < 1 or (action == "drop" and minutes is not None):
        raise ValueError("Extend and drop require a claim number. Only extend takes minutes.")
    if minutes is not None and (type(minutes) is not int or not 1 <= minutes <= 1440):
        raise ValueError("Lease duration must be 1 to 1440 minutes")
    with _reader(True) as (db, reader, agent):
        args = SimpleNamespace(action=action, reader=reader, tag=id, id=claim, minutes=minutes or 30)
        result, prior = frontier.reserve_task(db, args, agent=agent, warn=warnings.append)
        if prior:
            result["prior"] = [_brief(m, {}, ()) for m in prior]
        return _result(result, warnings)
