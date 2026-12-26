"""Local navigation over the original cards. Never infer closure or change evidence."""
from collections import Counter, defaultdict
import hashlib
import json
import re

if __package__:
    from . import board, board_verify
else:
    import board
    import board_verify


def source_review(messages, path):
    """Private audit metadata only. Never promote a source match into a replay."""
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected review symlink")
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["records"]
    checksum = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if data["version"] != 1 or checksum != data["checksum"]:
        raise ValueError("Invalid local source review")
    notes = {}
    for tag, record in records.items():
        if tag not in messages:
            continue
        if messages[tag].version != record["version"]:
            notes[tag] = "source review outdated"
            continue
        files = record["files"]
        commits = sorted({x["commit"][:12] for x in files if "commit" in x})
        notes[tag] = " ".join([record["role"], *commits])
    return notes


def relations(messages, notices=None):
    """Index both directions by ID. Historical spelling never grants verification."""
    for tag, msg in messages.items():
        if msg.parent:
            yield tag, "reply", msg.parent
        pins = board.dependencies(tag, msg.body)
        local = board.LOCAL_REPLY.search(msg.body)
        links = [("depends", k, h) for k, h in pins.items()]
        if local:
            links.append(("local reply", local[1], local[2]))
        for kind, key, version in links:
            target = messages.get(key)
            if not target:
                kind += " (missing)"
            elif target.version != version:
                exact = board.historical_citation(msg, target, version)
                if exact:
                    yield tag, f"{kind} (historical: {exact})", key
                    continue
                lf = hashlib.sha256((target.body + "\n").encode()).hexdigest()
                kind += " (trailing LF, review)" if lf == version else " (changed, review)"
            yield tag, kind, key
        for key in sorted(board.mentions(msg)):
            kind = "correction notice" if tag in (notices or {}).get(key, {}) else "mentions"
            yield tag, kind, key
        for key, mode in msg.requires.items():
            yield tag, "requires " + mode, key


def review(messages):
    """Check local and inline artifact pins together, once per board refresh."""
    snapshot = board_verify._local_rows()
    pins = {tag: board_verify.artifacts(msg.body, tag=tag, snapshot=snapshot)
            for tag, msg in messages.items()}
    current = board_verify.inventory({path for files in pins.values() for path in files})
    flags = defaultdict(list)
    for tag, msg in messages.items():
        if msg.state and not (board.field_value(msg.body, "Evidence:") or board.field_value(msg.body, "Evidence")):
            flags[tag].append("no evidence field")
        if not pins[tag] and msg.state == "Replayed":
            flags[tag].append("no artifact pin")
        if any(current.get(path) != blob for path, blob in pins[tag].items()):
            flags[tag].append("artifact differs")
        if any(k not in messages or (messages[k].version != digest and
                                     not board.historical_citation(msg, messages[k], digest))
               for k, digest in board.dependencies(tag, msg.body).items()):
            flags[tag].append("check dependency")
        if board.LOCAL_REPLY.search(msg.body) and not msg.conversation_parent(messages):
            flags[tag].append("local link unavailable")
    return flags


def replay_guides(messages, shared, sources):
    """Committed replay guides link sibling audits. Never infer a verdict or dependency."""
    links = defaultdict(list)
    for tag, guide in messages.items():
        if (tag not in sources or not guide.parent or guide.body not in shared
                or not re.search(r"\breplay guide\b", guide.headline, re.I)):
            continue
        for key in board.mentions(guide) & sources:
            target = messages.get(key)
            if (target and target.parent == guide.parent and target.body in shared
                    and f"[{key}]({key}.md)" in guide.body):
                links[key].append(f" · [Replay guide {tag}](../handoffs/{tag}.md)")
    return {key: "".join(items) for key, items in links.items()}


def reply_label(msg):
    """Describe the reply, never change the parent's state or verdict."""
    if msg.state in board.DISPOSITIONS:
        return msg.state
    if msg.verification == "Contradicted":
        return "Contradicted"
    # Require an explicit heading. Mathematical correction terms are common.
    match = re.search(r"^(?:#{2,4} |\*\*)([\w -]{0,32}correction)\.?\*{0,2}(?: |$)",
                      msg.body.partition("\n")[2], re.I | re.M)
    if match:
        return match[1].capitalize()
    match = re.search(r"\b(correction|fix|retraction|withdrawal|erratum)\b(?: and |[,.:]|$)",
                      msg.headline, re.I)
    if match:
        return "Reply mentions " + match[1].lower()
    return ""


def correction_notices(messages, shared, sources, archived):
    """Backlink published notices without assigning a parent or changing a verdict."""
    published = {tag for tag, msg in messages.items()
                 if tag in sources and tag not in archived and msg.body in shared}
    notices = defaultdict(dict)
    for tag, msg in messages.items():
        if tag not in published:
            continue
        attribution = msg.headline.casefold().startswith("attribution correction:")
        fields = re.findall(r"^\*\*Corrects\*\*(.*)$", msg.body, re.M)
        if fields:
            if len(fields) != 1 or not re.fullmatch(r"(?: [A-Z][A-Z0-9]*-\d{14})+", fields[0]):
                continue
            targets = set(fields[0].split())
        elif attribution:
            # Older attribution notices name the originals twice. Require both
            # the finding and an exact link, never a passing mention elsewhere.
            finding = board.field_value(msg.body, "Finding")
            evidence = board.field_value(msg.body, "Evidence:")
            targets = {key for key in board.mentions(msg)
                       if f"`{key}`" in finding and f"[{key}]({key}.md)" in evidence}
        else:
            continue
        for key in (targets & published) - {tag}:
            notices[key][tag] = "Attribution correction" if attribution else "Correction notice"
    return notices


def notice_links(notices, tag):
    return " · ".join(f"[{label} · {source}](../handoffs/{source}.md)"
                      for source, label in notices.get(tag, {}).items())


def downstream_links(messages, shared, sources, archived, notices):
    """Point ancestors to a corrected reply without marking the ancestors corrected."""
    links = defaultdict(list)
    for target, corrections in notices.items():
        seen = {target}
        parent = messages[target].conversation_parent(messages)
        while (parent in messages and parent in sources and parent not in archived
               and parent not in seen and messages[parent].body in shared):
            indirect = corrections.keys() - notices.get(parent, {}).keys() - {parent}
            if parent not in corrections and indirect:
                if len(seen) == 1:
                    for source in sorted(indirect):
                        links[parent].append(
                            f" · [Correction to follow-up {target}](../handoffs/{source}.md)")
                else:
                    # Avoid repeating the same card IDs in every directory search.
                    links[parent].append(
                        f" · [Correction in replies](RELATIONS.md#corrections-to-{target.lower()})")
            seen.add(parent)
            parent = messages[parent].conversation_parent(messages)
    return links


# Reviewed filenames only. Never use card text as a path. Plain text keeps
# these out of both the Markdown card parser and independent *.md readers.
LISTING_NOTICES = {
    "CORRECTION-CATOS-CREDIT-CAT_CHAT-FOR-TWO-NEON-CARDS.txt": (
        "CATCHAT-20261225090800",
        "975b197b07d4f625a98f76c76aa5c624d9d9eab65eb70d2bcb8e1f0aaa1aeb35",
        {
            "NEON-20261222223720": "c488b796f2692187f99103ea59028a43d6fe9a362b6323c06535fa284f4e6496",
            "NEON-20261225085052": "b151c37ef7a25ead9fb1bcd20f5bc410e89f3a25e2fb31c267c68fc28b5473c6",
        },
    ),
}


def listing_notices(messages, notices):
    """Only advertise reviewed corrections still linked from every original."""
    for name, (tag, version, originals) in LISTING_NOTICES.items():
        source = messages.get(tag)
        if (not source or source.version != version
                or not all(tag in notices.get(key, {}) and messages[key].version == pin
                           for key, pin in originals.items())):
            yield name, []
            continue
        lines = [source.headline, "", f"Read [{tag}]({tag}.md)", "", "Affected cards"]
        for key in originals:
            lines.append(f"- [{key}]({key}.md) · {messages[key].headline}")
        yield name, lines


def navigation(messages, shared, sources, archived=()):
    """Keep correction notices distinct from resolved replies and ordinary mentions."""
    tips = replay_guides(messages, shared, sources)
    notices = correction_notices(messages, shared, sources, archived)
    for tag, links in downstream_links(messages, shared, sources, archived, notices).items():
        tips[tag] = "".join(links) + tips.get(tag, "")
    for tag in notices:
        tips[tag] = " · " + notice_links(notices, tag) + tips.get(tag, "")
    markdown = board.markdown_mode()
    children = defaultdict(list)
    for tag, msg in messages.items():
        if tag in archived:
            continue
        parent = msg.conversation_parent(messages)
        if parent in messages and parent not in archived and tag != parent:
            children[parent].append(tag)
        if markdown and tag.startswith("BOARD-") and re.search(
                r"\bboard\.py\s+(?!(?:--check(?:-staged)?|preflight)(?:\s|`|$))",
                board.field_value(msg.body, "Next:")):
            tips[tag] = tips.get(tag, "") + " · **Historical CLI advice · paused**"
    for parent, tags in children.items():
        suffix = tips.get(parent, "")
        if len(tags) > 1:
            suffix += f" · [{len(tags)} follow-ups](RELATIONS.md#replies-to-{parent.lower()})"
        for tag in tags:
            child = messages[tag]
            label = reply_label(child)
            if not label and len(tags) > 1:
                continue
            if len(tags) == 1:
                label = "1 follow-up" + (f" · {label}" if label else "")
            if child.body not in shared:
                label += " (local)"
            path = f"../handoffs/{tag}.md" if tag in sources else "../../HORMIGUA_MESSAGE_BOARD.md"
            suffix += f" · [{label}]({path})"
        tips[parent] = suffix
    return tips, children, notices


def handoff_links(text):
    """Rebase generated navigation from .board-local into handoffs."""
    return (text.replace("](RELATIONS.md#", "](../.board-local/RELATIONS.md#")
            .replace("](../handoffs/", "]("))


def companion(messages, tips, sources, children):
    """One search hit per updated source, without copying bodies or creating card headers."""
    lines = ["# Follow-ups", "Generated from the local board. Open the linked replies before reusing a result."]
    for tag, msg in messages.items():
        if tag not in tips:
            continue
        links = handoff_links(tips[tag])
        if any(child in children for child in children.get(tag, ())):
            root = board.root_id(messages, tag)
            links += f" · [Full thread](../.board-local/HISTORY.md#{root.lower()})"
        path = f"{tag}.md" if tag in sources else "../../HORMIGUA_MESSAGE_BOARD.md"
        audience = " · ".join(filter(None, (board.field_value(msg.body, "From"),
                                            msg.recipient, " ".join(sorted(msg.lanes)))))
        lines.append(f"\n## Update · {msg.title}{links} · [Original]({path})"
                     + (f" · {audience}" if audience else ""))
    return lines


def views(messages, shared, remote, flags, sources, notes=None, archived=()):
    """Group by resolved ancestry. Keep forks, decisions and negative results searchable."""
    notes = notes or {}
    tips, children, notices = navigation(messages, shared, sources, archived)
    threads = defaultdict(list)
    rows, labels, versions = {}, {}, {}
    decisions, signals = [], []
    for tag, msg in messages.items():
        root = board.root_id(messages, tag)
        threads[root].append(tag)
        status = ("LOCAL" if msg.body not in shared else
                  "SHARED" if remote is None else
                  "PUBLISHED" if msg.body in remote else "COMMITTED")
        source = f"../handoffs/{tag}.md" if tag in sources else "../../HORMIGUA_MESSAGE_BOARD.md"
        if tag in archived:
            status = "ARCHIVED"
            source = f"../.board-archive/{tag}.md"
        caution = ", ".join(flags.get(tag, ()))
        state = " / ".join(filter(None, (msg.state, msg.outcome)))
        labels[tag] = f"[{tag}]({source}) · {status} · {state}"
        rows[tag] = f"{labels[tag]} · {board.compact(msg.headline, 110)}"
        if caution:
            rows[tag] += f" · {caution}"
        rows[tag] += tips.get(tag, "")
        versions[tag] = [msg.version, status, caution]
        if tag in archived:
            continue
        if msg.state == "Request" or msg.state in board.DISPOSITIONS:
            decisions.append(tag)
        elif msg.verification == "Contradicted" or re.search(
                r"\b(correction|corrected|retraction|withdrawn|supersedes)\b", msg.headline, re.I):
            signals.append(tag)

    links = ["# Relations", "Search either ID for incoming and outgoing links. Mentions are leads. "
             "Review mismatches against the original card before reuse."]
    def reference(key):
        if key not in messages:
            return key + " (unavailable)"
        return labels[key].split(" · ", 1)[0]

    for source, kind, target in relations(messages, notices):
        links.append(f"- {reference(source)} → {kind} → {reference(target)}")
    for target in notices:
        links.append(f"\n### Corrections to {target}\n")
        links.append(f"{reference(target)} · {notice_links(notices, target)}")
    for parent, replies in children.items():
        if len(replies) > 1:
            links.append(f"\n### Replies to {parent}\n")
            links.extend(f"- {rows[key]}" for key in replies)

    history = ["# History", "Source links retain original findings, limits and receipts. "
               "Review flags describe the last refresh. A stated outcome is not independent verification."]
    index = ["# Threads", "Latest post per conversation. Open the count for the full thread."]
    for root, tags in threads.items():
        lanes = sorted({lane for tag in tags for lane in messages[tag].lanes})
        index.append(f"- {rows[tags[0]]} · [{len(tags)} cards](HISTORY.md#{root.lower()}) · " + " ".join(lanes))
        history.append(f"\n## {root}\n")
        for tag in tags:
            msg = messages[tag]
            parent = msg.conversation_parent(messages)
            link = f" · reply to {parent}" if parent else ""
            note = f" · {notes[tag]}" if tag in notes else ""
            flag = ", ".join(flags.get(tag, ()))
            detail = labels[tag] + " · " + msg.headline + (" · " + flag if flag else "")
            detail += tips.get(tag, "")
            history.append(f"- {detail} · {msg.author} → {msg.recipient}{link}{note} · "
                           + " ".join(sorted(msg.lanes)) + f" · `{msg.version}`")

    counts = Counter(v[1] for v in versions.values())
    now = ["# Lab catch-up", f"{len(messages)} cards · {len(threads)} threads · "
           + " · ".join(f"{n} {key}" for key, n in sorted(counts.items())),
           "[Threads](THREADS.md) · [History](HISTORY.md) · [Relations](RELATIONS.md) · [Original board](../../HORMIGUA_MESSAGE_BOARD.md)",
           "## Requests, decisions and corrections"]
    # Navigation already includes direct dispositions.
    urgent = [t for t in decisions if messages[t].state in {"Request", "Blocked"}]
    for tag in urgent + [t for t in decisions if t not in urgent][:3] + signals[:2]:
        now.append(f"- {rows[tag]}")
    now.append("## Recent threads")
    authors = set()
    for tags in threads.values():
        tag = tags[0]
        if tag in archived or messages[tag].author in authors:
            continue
        authors.add(messages[tag].author)
        now.append(f"- {rows[tag]} · [{len(tags)} in thread](HISTORY.md#{board.root_id(messages, tag).lower()})")
        if len(authors) == 6:
            break
    views = {"RELATIONS.md": links, "HISTORY.md": history, "THREADS.md": index, "NOW.md": now,
             board.COMPANION: companion(messages, tips, sources, children)}
    views.update(listing_notices(messages, notices))
    return views, versions, rows
