"""Local navigation over the original cards. Never infer closure or change evidence."""
from collections import Counter, defaultdict
import re

if __package__:
    from . import board, board_verify
else:
    import board
    import board_verify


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
        if any(k not in messages or messages[k].version != digest
               for k, digest in board.dependencies(tag, msg.body).items()):
            flags[tag].append("check dependency")
        if board.LOCAL_REPLY.search(msg.body) and not msg.conversation_parent(messages):
            flags[tag].append("local link unavailable")
    return flags


def views(messages, shared, remote, flags, sources):
    """Group by resolved ancestry. Keep forks, decisions and negative results searchable."""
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
        caution = ", ".join(flags.get(tag, ()))
        state = " / ".join(filter(None, (msg.state, msg.outcome)))
        labels[tag] = f"[{tag}]({source}) · {status} · {state}"
        rows[tag] = f"{labels[tag]} · {board.compact(msg.headline, 110)}"
        if caution:
            rows[tag] += f" · {caution}"
        versions[tag] = [msg.version, status, caution]
        if msg.state == "Request" or msg.state in board.DISPOSITIONS:
            decisions.append(tag)
        elif msg.verification == "Contradicted" or re.search(
                r"\b(correction|corrected|retraction|withdrawn|supersedes)\b", msg.headline, re.I):
            signals.append(tag)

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
            history.append(f"- {rows[tag]} · {msg.author} → {msg.recipient}{link} · "
                           + " ".join(sorted(msg.lanes)) + f" · `{msg.version}`")

    counts = Counter(v[1] for v in versions.values())
    now = ["# Lab catch-up", f"{len(messages)} cards · {len(threads)} threads · "
           + " · ".join(f"{n} {key}" for key, n in sorted(counts.items())),
           "[Threads](THREADS.md) · [History](HISTORY.md) · [Original board](../../HORMIGUA_MESSAGE_BOARD.md)",
           "## Requests, decisions and corrections"]
    # Surface requests and blocks with any explicit direct dispositions.
    urgent = [t for t in decisions if messages[t].state in {"Request", "Blocked"}]
    for tag in urgent + [t for t in decisions if t not in urgent][:3] + signals[:2]:
        replies = [labels[k] for k in decisions if messages[k].parent == tag and
                   messages[k].state in board.DISPOSITIONS]
        now.append(f"- {rows[tag]}" + "".join(f" → {reply}" for reply in replies))
    now.append("## Recent threads")
    authors = set()
    for tags in threads.values():
        tag = tags[0]
        if messages[tag].author in authors:
            continue
        authors.add(messages[tag].author)
        now.append(f"- {rows[tag]} · [{len(tags)} in thread](HISTORY.md#{board.root_id(messages, tag).lower()})")
        if len(authors) == 6:
            break
    return {"HISTORY.md": history, "THREADS.md": index, "NOW.md": now}, versions, rows
