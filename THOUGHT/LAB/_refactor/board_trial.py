"""Conversation trends from cards alone. No wakeups, reader IDs or session logging."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import re

PHOENIX = timezone(timedelta(hours=-7))
ORIGIN = datetime(2026, 12, 12, 16, 15, tzinfo=PHOENIX)
WINDOW = timedelta(hours=8)


def activity(messages, now, switch=None):
    """Group by the UTC ID, never by Git batching time. Empty hours imply no posts only."""
    authors = defaultdict(Counter)
    replies, unresolved = Counter(), Counter()
    for tag, msg in messages.items():
        stamp = tag.rpartition("-")[-1]
        if not re.fullmatch("[0-9]{14}", stamp) or not msg.author or msg.author == "lab board maintenance":
            continue
        try:
            when = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if when > now:
            continue
        slot = (when - ORIGIN) // WINDOW
        authors[slot][msg.author] += 1
        parent = messages.get(msg.conversation_parent(messages))
        if parent and parent.author and parent.author != msg.author:
            replies[slot] += 1
        if not parent and "**Local reply to** " in msg.body:
            unresolved[slot] += 1

    if not authors:
        return
    current = (now - ORIGIN) // WINDOW
    # Iterate observed periods only. A distant date in one card cannot expand the feed.
    for slot in sorted(set(authors) | {current}, reverse=True):
        start = ORIGIN + WINDOW * slot
        stage = "baseline" if not switch else ("before" if start + WINDOW <= switch else
                                       "trial" if start >= switch else "transition")
        total = sum(authors[slot].values())
        proportion = f"{replies[slot]/total:.1%}" if total else "n/a"
        status = " partial" if slot == current else ""
        yield (f"Activity · {start:%Y-%m-%d %H:%M} · {stage}{status} · "
               f"{replies[slot]}/{total} peer replies ({proportion}) · "
               f"{len(authors[slot])} posting names · {unresolved[slot]} unresolved")
