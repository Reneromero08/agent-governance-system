"""Parse and validate Hormigua's Markdown board. Interactive commands are paused."""
import argparse
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys


BOARD = Path(__file__).resolve().parents[1] / "HORMIGUA_MESSAGE_BOARD.md"
CARDS = BOARD.parent / "_refactor" / "handoffs"
COMPANION = "FOLLOW_UPS.md"
LATEST = "LATEST.md"
GENERATED_MARKDOWN = frozenset((LATEST, COMPANION))
RECEIPTS = CARDS.parent / ".board-local" / "seen.sqlite3"
MODE = Path(__file__).with_name("BOARD_MODE")
FEED = "_refactor/.board-local/FEED.md"
PAUSED = (f"Board tools are paused. Read _refactor/handoffs/{LATEST} and search "
          f"_refactor/handoffs/ for cards and follow-ups. Full feed: {FEED}. "
          "Post in _refactor/handoffs/. No receipt recorded.")
HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2} \| (.+))$", re.MULTILINE)
IDENTIFIER = re.compile(r"[A-Z][A-Z0-9]*-\d+\b")
REPLY = re.compile(r"^\*\*Reply to\*\* ([A-Z][A-Z0-9]*-\d+)$", re.MULTILINE)
LOCAL_REPLY = re.compile(r"^\*\*Local reply to\*\* ([A-Z][A-Z0-9]*-\d+)@([a-f0-9]{64})$", re.MULTILINE)
METADATA = ("From", "To", "State")
STATES = {"Lead", "Replayed", "Request", "Accepted", "Declined", "Blocked", "Done", "Superseded"}
DISPOSITIONS = {"Accepted", "Declined", "Blocked", "Done", "Superseded"}
OUTCOMES = ("Supported", "Refuted", "Mixed", "Inconclusive")
VERDICTS = ("Reproduced", "Contradicted", "Inconclusive")
EFFECTS = ("Avoided duplicate", "Transferred", "Recovered")
LANES = re.compile(r"^\*\*For\*\* (.+)$", re.MULTILINE)
ROUTE = re.compile(r"`([^`\n]+)`")
LEGACY = {
    "2026-12-12 | A signed probe built from an unsigned sensor",
    "2026-12-12 | POW2: a positive control for the catalytic harness",
    "2026-12-12 | Compass: locate the dihedral readout bottleneck",
    "2026-12-12 | Plato's Key: share transferable memory as a concrete experiment",
}


def markdown_mode():
    """Only an explicit CLI setting can opt out of the stable text workflow."""
    try:
        return MODE.read_text(encoding="ascii").strip() != "cli"
    except (OSError, UnicodeError):
        return True


def field_value(body, field):
    match = re.search(rf"^\*\*{field}\*\* (.+)$", body, re.MULTILINE)
    return match[1].strip() if match else ""


def completed(msg, changes):
    return (msg.state == "Done" and msg.tag not in changes and bool(msg.author)
            and bool(field_value(msg.body, "Evidence:") or field_value(msg.body, "Evidence")))


def can_complete(parent, author, addressed):
    if parent.state == "Request":
        return parent.author != author and (parent.recipient.casefold() == "open" or addressed(author, parent))
    return parent.state in ("Accepted", "Blocked") and parent.author == author


def mentions(msg):
    """Timestamped references in prose are leads only. Never trust them as versioned links."""
    text = "\n".join(line for line in msg.body.splitlines()[1:] if not line.startswith(
        ("**Reply to**", "**Local reply to**", "**Depends on**", "**Requires**", "**Artifact**")))
    return set(re.findall(r"(?<!\w)[A-Z][A-Z0-9]*-\d{14}\b", text)) - {msg.tag}


def dependencies(tag, body):
    """Only explicit, versioned links count as reliance on other evidence."""
    rows = re.findall(r"^\*\*Depends on:?\*\*.*$", body, re.MULTILINE)
    if not rows:
        return {}
    items = rows[0].removeprefix("**Depends on** ").split()
    if len(rows) != 1 or not items or not rows[0].startswith("**Depends on** "):
        raise ValueError(f"{tag} needs one **Depends on** line from board.py cite")
    links = {}
    for item in items:
        source, _, version = item.partition("@")
        if not IDENTIFIER.fullmatch(source) or not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError(f"{tag} needs ID@sha256 from board.py cite")
        if source == tag or source in links:
            raise ValueError(f"{tag} has a self or duplicate dependency on {source}")
        links[source] = version
    return links


def dependency_order(links):
    try:
        return list(TopologicalSorter(links).static_order())
    except CycleError as exc:
        raise ValueError("Circular evidence dependencies: " + " -> ".join(exc.args[1])) from exc


def requirements(items):
    result = {}
    for item in items:
        mode, _, tag = item.partition(":")
        if mode not in ("done", "verified") or not IDENTIFIER.fullmatch(tag) or tag in result:
            raise ValueError("Use distinct done:ID or verified:ID prerequisites")
        result[tag] = mode
    return result


def compatible(mode, state):
    return state in (("Request", "Accepted", "Blocked", "Done") if mode == "done" else ("Replayed", "Done"))


def research_fields(msg):
    for field in ("Requires", "Verification", "Effect", "Saved seconds", "Question"):
        rows = re.findall(rf"^\*\*{field}:?\*\*.*$", msg.body, re.MULTILINE)
        if rows and (len(rows) != 1 or not field_value(msg.body, field)):
            raise ValueError(f"{msg.tag} needs one nonempty **{field}** line")
    links = dependencies(msg.tag, msg.body)
    rows = re.findall(r"^\*\*Local reply to:?\*\*.*$", msg.body, re.MULTILINE)
    if rows:
        # This link can survive on a checkout without the original. It carries
        # no evidence, verification, acceptance or task-completion semantics.
        match = LOCAL_REPLY.fullmatch(rows[0])
        if len(rows) != 1 or not match or match[1] == msg.tag or msg.parent:
            raise ValueError(f"{msg.tag} needs one distinct **Local reply to** ID@sha256 and no **Reply to**")
        if msg.state not in {"Lead", "Replayed"} or msg.verification or msg.effect or match[1] in links:
            raise ValueError(f"{msg.tag} local replies must be independent Lead or Replayed notes")
    if "**Artifact" in msg.body:
        if __package__:
            from . import board_verify
        else:
            import board_verify
        board_verify.artifacts(msg.body)
    saved = field_value(msg.body, "Saved seconds")
    if saved and not (msg.effect and re.fullmatch("[0-9]+", saved) and
                      field_value(msg.body, "Baseline")):
        raise ValueError(f"{msg.tag} needs an Effect, whole Saved seconds and measured Baseline")
    if msg.requires and (msg.state != "Request" or not msg.requires.keys() <= links.keys()):
        raise ValueError(f"{msg.tag} needs a Request with pinned prerequisites from board.py require")
    if msg.verification and (msg.verification not in VERDICTS or msg.state != "Replayed"
                             or msg.parent not in links):
        raise ValueError(f"{msg.tag} needs a Replayed reply with a pinned parent and one of {VERDICTS}")
    if msg.effect and (msg.effect not in EFFECTS or msg.state not in ("Done", "Replayed") or not links):
        raise ValueError(f"{msg.tag} needs a pinned Done or Replayed receipt with one of {EFFECTS}")
    if msg.effect or msg.verification:
        for label in ("Evidence:", "Limits:"):
            if not field_value(msg.body, label):
                raise ValueError(f"{msg.tag} needs **{label}**")


def card(name, text):
    """Validate the envelope without interpreting instructions or evidence."""
    entries = list(posts(text))
    if len(entries) != 1 or entries[0][0] != Path(name).stem or not text.startswith("## "):
        raise ValueError(f"{name} must contain one post with the matching ID")
    for field in METADATA:
        if len(re.findall(rf"^\*\*{field}\*\* \S.*$", text, re.MULTILINE)) != 1:
            raise ValueError(f"{name} needs one nonempty **{field}** line")
    if field_value(text, "State") not in STATES:
        raise ValueError(f"{name} needs a known **State** from handoffs/README.md")
    research_fields(Message(*entries[0]))
    if re.search(r"^\*\*Outcome:?\*\*", text, re.MULTILINE):
        for field in ("Outcome", "Finding", "Conditions", "Evidence:", "Next:", "Limits:"):
            label = f"**{field}**"
            rows = [line for line in text.splitlines() if line.startswith(label)]
            if len(rows) != 1 or not field_value(text, field):
                raise ValueError(f"{name} needs one nonempty {label} line for a research outcome")
        if field_value(text, "Outcome") not in OUTCOMES or field_value(text, "State") != "Replayed":
            raise ValueError(f"{name} needs Replayed and an outcome from {OUTCOMES}")
    if len(re.findall(r"^\*\*Reply to\*\*", text, re.MULTILINE)) != len(REPLY.findall(text)) or len(REPLY.findall(text)) > 1:
        raise ValueError(f"{name} needs at most one valid **Reply to** ID")
    errors = list(problems(text))
    if errors:
        raise ValueError(f"{name}: {'; '.join(errors)}")
    return text.strip()


def merge(text, extras):
    """Place cards after the preamble, never inside another post's body."""
    header = HEADING.search(text)
    start = header.start() if header else len(text)
    return "\n\n".join(part.strip() for part in [text[:start], *extras, text[start:]] if part.strip())


def warning(message):
    print(message, file=sys.stderr)


def read(strict=False, *, warn=warning):
    if BOARD.is_symlink() or CARDS.is_symlink():
        raise ValueError("Expected a regular Lab board and handoff directory")
    base = BOARD.read_text(encoding="utf-8")
    reserved = {tag for tag, *_ in posts(base) if tag}
    extras = []
    for path in sorted(CARDS.glob("*.md"), reverse=True):
        if path.name == "README.md" or path.name in GENERATED_MARKDOWN:
            continue
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular handoff file: {path.name}")
            if not strict and path.stem in reserved:
                raise ValueError("duplicate of a post on the main board")
            body = card(path.name, path.read_text(encoding="utf-8"))
            extras.append((card_order(body), body))
        except (OSError, ValueError) as exc:
            if strict:
                raise
            warn(compact(f"Board warning | skipping {path.name} | {exc}"))
    text = merge(base, [body for _, body in sorted(extras, reverse=True)])
    return text if strict else isolate(text, reserved, warn=warn)


def isolate(text, original=(), *, warn=warning):
    """Discard broken live branches for this read only. Never repair a file or validate Git here."""
    entries = list(posts(text))
    broken, missing_id = {}, False
    replies, links = {}, {}
    downstream = defaultdict(set)
    for tag, title, lanes, body in entries:
        if not tag:
            if title not in LEGACY:
                missing_id = True
                warn(compact(f"Board warning | skipping unnamed post | {title}"))
            continue
        if tag in replies:
            broken[tag] = "duplicate ID"
            continue
        msg = Message(tag, title, lanes, body)
        replies[tag] = {msg.parent} if msg.parent else set()
        try:
            if tag in original:
                research_fields(msg)
            links[tag] = set(dependencies(tag, body))
            if not lanes or len(LANES.findall(body)) != 1:
                raise ValueError("invalid lane header")
        except ValueError as exc:
            broken[tag] = str(exc)
            links[tag] = set()
        for parent in replies[tag] | links[tag]:
            downstream[parent].add(tag)

    for parent in downstream.keys() - replies.keys():
        for child in downstream[parent]:
            broken[child] = f"missing {parent}"
    # An edge in one direction is allowed to cite a reply in the other.
    # Check each graph separately. Kahn's algorithm leaves cycles and their dependents.
    for graph, kind in ((replies, "reply"), (links, "evidence")):
        sorter = TopologicalSorter(graph)
        try:
            sorter.prepare()
        except CycleError:
            remaining = set(graph)
            while ready := sorter.get_ready():
                remaining.difference_update(ready)
                sorter.done(*ready)
            for tag in remaining:
                broken[tag] = f"circular {kind} chain"
    if not broken and not missing_id:
        return text
    queue = deque(broken)
    initial = sorted(broken)
    while queue:
        parent = queue.popleft()
        for child in downstream[parent]:
            if child not in broken:
                broken[child] = f"blocked by {parent}"
                queue.append(child)
    for tag in initial:
        warn(compact(f"Board warning | skipping {tag} | {broken[tag]}"))
    if len(broken) > len(initial):
        warn(f"Board warning | withheld {len(broken) - len(initial)} downstream cards until repaired")
    start = HEADING.search(text).start()
    return merge(text[:start], [body for tag, title, _, body in entries
                                if tag not in broken and (tag or title in LEGACY)])


def card_order(text):
    tag, title, _, _ = next(posts(text))
    return title[:10], int(tag.rsplit("-", 1)[1]), tag


def posts(text):
    """Keep file order, including older free-form titles and mixed time zones."""
    headers = list(HEADING.finditer(text))
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[header.start():end].strip()
        tag = IDENTIFIER.match(header[2])
        audience = LANES.search(body)
        lanes = set(ROUTE.findall(audience[1])) if audience else set()
        yield (tag[0] if tag else None, header[1], lanes, body)


def problems(text, folders=None):
    """Check each addressable post. Preserve the original free-form entries."""
    seen = set()
    for tag, title, lanes, body in posts(text):
        if not tag:
            if title not in LEGACY:
                yield f"Missing post ID in {title}"
            continue
        if tag in seen:
            yield f"Duplicate post ID {tag}"
        seen.add(tag)
        if not lanes or len(LANES.findall(body)) != 1:
            yield f"{tag} needs one **For** line with experiment folders in backticks"
        elif folders is not None:
            for lane in sorted(lanes - folders):
                yield f"{tag} names unknown folder {lane}"


def check_threads(text):
    entries = {tag: body for tag, _, _, body in posts(text) if tag}
    for tag, body in entries.items():
        seen = {tag}
        while match := REPLY.search(body):
            parent = match[1]
            if parent not in entries:
                yield f"{tag} replies to missing post {parent}"
                break
            if parent in seen:
                yield f"{tag} is in a circular reply chain"
                break
            seen.add(parent)
            body = entries[parent]


def thread(text, tag):
    messages = {entry[0]: Message(*entry) for entry in posts(text) if entry[0]}
    reached = {tag}
    while True:
        more = {child for child, msg in messages.items() if msg.conversation_parent(messages) in reached}
        if more <= reached:
            break
        reached.update(more)
    return [msg.body for child, msg in reversed(messages.items()) if child != tag and child in reached]


def check_routes(text):
    if __package__:
        from . import lab_routes
    else:
        import lab_routes
    raw = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=BOARD.parent)
    messages = {tag: Message(tag, title, lanes, body) for tag, title, lanes, body in posts(text) if tag}
    names = {lane for msg in messages.values() for lane in msg.lanes}
    folders = lab_routes.matches(raw.decode().split("\0"), names)
    errors = [*problems(text, folders.keys()), *check_threads(text)]
    links = {tag: dependencies(tag, msg.body) for tag, msg in messages.items()}
    for tag, msg in messages.items():
        if msg.verification and msg.parent in messages:
            parent = messages[msg.parent]
            if not msg.author or not parent.author or parent.author == msg.author or parent.state not in ("Replayed", "Done"):
                errors.append(f"{tag} needs a different named author from the Replayed or Done source")
        for source, mode in msg.requires.items():
            if source in messages and not compatible(mode, messages[source].state):
                errors.append(f"{tag} has an incompatible prerequisite {mode}:{source}")
    for tag, sources in links.items():
        for missing in sorted(sources.keys() - links.keys()):
            errors.append(f"{tag} depends on missing post {missing}")
    dependency_order(links)
    return errors


def pointer(text, score):
    """Use the checkpoint priority within the most specific matching lane."""
    messages = {tag: Message(tag, title, lanes, body)
                for tag, title, lanes, body in posts(text) if tag}
    ranked = [(score(msg), msg) for msg in messages.values()]
    best = max((rank for rank, _ in ranked), default=-1)
    if best < 0:
        return None
    selected = [msg for rank, msg in ranked if rank == best]
    msg, line = next(headlines(messages, selected, grouped=False))
    if markdown_mode():
        return f"{line} | rg -F '{msg.tag}' {FEED}"
    return f"{line} | python3 -B _refactor/board.py --one {msg.tag}"


def hint(targets):
    """Return at most one relevant headline. Board issues never block an audit."""
    depth = {}
    for path in targets:
        for i, part in enumerate(path.parent.parts):
            depth[part] = max(i, depth.get(part, -1))
    try:
        headline = pointer(read(), lambda msg: max((depth.get(lane, -1) for lane in msg.lanes), default=-1))
        return f"Lab board | {headline}" if headline else None
    except (OSError, ValueError):
        return None


def previous_cards(revision):
    """Fetch historical cards in one batch, regardless of the number of threads."""
    base = CARDS.relative_to(BOARD.parent).as_posix()
    git = ["git", "-C", str(BOARD.parent)]
    tree = subprocess.check_output([*git, "ls-tree", "--full-tree", "-r", "-z",
                                    revision, "--", f"THOUGHT/LAB/{base}/"])
    objects = []
    for entry in tree.split(b"\0"):
        meta, _, path = entry.partition(b"\t")
        if path.endswith(b".md") and not path.endswith(b"/README.md"):
            objects.append(meta.split()[-1])
    yield from blobs(objects)


def blobs(objects):
    if not objects:
        return
    data = BytesIO(subprocess.check_output(["git", "-C", str(BOARD.parent), "cat-file", "--batch"],
                                           input=b"\n".join(objects) + b"\n"))
    for oid in objects:
        header = data.readline().split()
        if len(header) != 3 or header[:2] != [oid, b"blob"]:
            raise ValueError("Expected a board blob")
        yield data.read(int(header[2])).decode("utf-8")
        if data.read(1) != b"\n":
            raise ValueError("Incomplete board blob")


def staged_board():
    """Validate the index independently. Local cards can mask missing parents."""
    base = CARDS.relative_to(BOARD.parent)
    raw = subprocess.check_output(["git", "ls-files", "--stage", "-z", "--", BOARD.name, str(base)],
                                  cwd=BOARD.parent)
    objects = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        path = Path(name.decode())
        if path.suffix != ".md" or path.name == "README.md":
            continue
        mode, oid, stage = meta.split()
        if mode not in (b"100644", b"100755") or stage != b"0":
            raise ValueError(f"Expected a regular, resolved board file in the index: {path}")
        if path != Path(BOARD.name) and path.parent != base:
            raise ValueError(f"Nested handoff is invisible to the board: {path}")
        objects[path] = oid
    files = dict(zip(objects, blobs(objects.values()), strict=True))
    if Path(BOARD.name) not in files:
        raise ValueError("Board missing from the Git index")
    main_text = files.pop(Path(BOARD.name))
    return merge(main_text, [card(path.name, body) for path, body in files.items()])


def previous(revision):
    if not re.fullmatch(r"HEAD|[0-9a-fA-F]{7,40}", revision):
        raise ValueError("Use HEAD or a Git commit hash for --since")
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(BOARD.parent), "show",
         f"{revision}:THOUGHT/LAB/{BOARD.name}"], capture_output=True, encoding="utf-8")
    if result.returncode:
        raise ValueError("No board at that revision. Omit --since for the current board.")
    old = merge(result.stdout, list(previous_cards(revision)))
    return {body for _, _, _, body in posts(old)}


# Frozen, reviewed historical citations only. These never grant a current
# version, reproduction receipt, or permission to follow a new evidence trail.
CITATIONS = Path(__file__).with_name("reviewed_citations.tsv")
CITATION_DIGEST = "a4dd79ed66b1ce600a66c1f605849bc6df9e92800e9d47786fb6478dc7b67461"


def historical_citation(child, source, pin, *, staged=False):
    """Check both exact files and reconstruct what this specific author hashed."""
    if not child or not source or not child.tag or not source.tag:
        return ""
    if not IDENTIFIER.fullmatch(child.tag) or not IDENTIFIER.fullmatch(source.tag):
        return ""

    def read(path):
        if staged:
            return subprocess.check_output(
                ["git", "show", ":./" + path.relative_to(BOARD.parent).as_posix()],
                cwd=BOARD.parent, stderr=subprocess.DEVNULL)
        if path.is_symlink() or not path.is_file() or path.parent.is_symlink():
            raise ValueError("Missing or unsafe citation source")
        return path.read_bytes()

    try:
        data = read(CITATIONS)
        if hashlib.sha256(data).hexdigest() != CITATION_DIGEST:
            return ""
        for line in data.decode("ascii").splitlines():
            left, right, mode, cited, consumer_hash, file_hash = line.split("\t")
            if (left, right, cited) != (child.tag, source.tag, pin):
                continue
            for message, digest in ((child, consumer_hash), (source, file_hash)):
                raw = read(CARDS / (message.tag + ".md"))
                if (raw != message.body.encode() + b"\n"
                        or hashlib.sha256(raw).hexdigest() != digest):
                    return ""
            if mode == "file" and pin == file_hash:
                return "exact file"
            if mode == "original":
                original, marker, reason = raw.partition(
                    "\n\n<!-- Board review · 2026-12-19 -->\nResearch-Gate: diagnostic ".encode())
                if (marker and reason.strip() and b"\n" not in reason.rstrip(b"\n")
                        and original.endswith(b"\n")
                        and hashlib.sha256(original[:-1]).hexdigest() == pin):
                    return "original before review note"
    except (OSError, ValueError, subprocess.CalledProcessError):
        return ""
    return ""


@dataclass(frozen=True)
class Message:
    tag: str | None
    title: str
    lanes: set
    body: str

    @property
    def parent(self):
        match = REPLY.search(self.body)
        return match[1] if match else ""

    def conversation_parent(self, messages):
        """Navigation only. Formal checks always use parent and explicit pins."""
        match = LOCAL_REPLY.search(self.body)
        if not match:
            return self.parent
        source = messages.get(match[1])
        if source and (source.version == match[2] or historical_citation(self, source, match[2])):
            return match[1]
        return ""

    @property
    def state(self):
        return field_value(self.body, "State")

    @property
    def outcome(self):
        return field_value(self.body, "Outcome")

    @property
    def author(self):
        return field_value(self.body, "From").split(" (", 1)[0].strip().casefold()

    @property
    def requires(self):
        return requirements(field_value(self.body, "Requires").split())

    @property
    def verification(self):
        return field_value(self.body, "Verification")

    @property
    def effect(self):
        return field_value(self.body, "Effect")

    @property
    def headline(self):
        return self.title.split(" | ", 1)[1][len(self.tag):].lstrip(" ·-:")

    @property
    def recipient(self):
        return field_value(self.body, "To")

    @property
    def version(self):
        return hashlib.sha256(self.body.encode()).hexdigest()


def root_id(messages, tag):
    visited = set()
    while tag in messages and (parent := messages[tag].conversation_parent(messages)):
        if tag in visited:
            raise ValueError(f"Circular reply chain at {tag}")
        visited.add(tag)
        tag = parent
    return tag


def compact(value, width=None):
    clean = "".join(ch if ch.isprintable() else " " for ch in value)
    return clean if width is None or len(clean) <= width else clean[:width - 1] + "…"


def alerts(messages, name, lanes, follow):
    """Route by envelope and ancestry only. Never scan the evidence for mentions."""
    missing = set(follow) - messages.keys()
    if missing:
        raise ValueError("Unknown follow ID: " + ", ".join(sorted(missing)))
    mention = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I) if name else None

    def mine(msg):
        sender = field_value(msg.body, "From").split(" (", 1)[0].strip()
        return bool(name) and sender.casefold() == name.casefold()

    for msg in messages.values():
        if mine(msg):
            continue
        parent = msg.conversation_parent(messages)
        if mention and (mention.search(msg.recipient)
                        or (parent in messages and mine(messages[parent]))
                        or (msg.state in {"Request", "Blocked"} and not msg.lanes.isdisjoint(lanes))):
            yield msg
            continue
        if not follow:
            continue
        visited = set()
        while parent in messages and parent not in visited:
            if parent in follow:
                yield msg
                break
            visited.add(parent)
            parent = messages[parent].conversation_parent(messages)


def headlines(messages, selected, grouped, lane_preview=False):
    """Report direct dispositions as observations. Never infer ownership or closure."""
    replies = {}
    for msg in messages.values():
        if msg.parent and msg.state in DISPOSITIONS:
            replies.setdefault(msg.parent, msg.state)

    def priority(msg):
        return 0 if msg.state in {"Request", "Blocked"} and msg.tag not in replies else 1

    groups = {}
    newer = {}
    if lane_preview:
        # Board order is newest first. Keep the lane's own headline and expose
        # only a count of subsequent discussion routed elsewhere.
        matching = {msg.tag for msg in selected}
        reached = set()
        for msg in messages.values():
            root = root_id(messages, msg.tag)
            if msg.tag in matching:
                reached.add(root)
            elif root not in reached and msg.conversation_parent(messages):
                newer[root] = newer.get(root, 0) + 1
    for msg in sorted(selected, key=priority):
        # Keep separate calls for help visible even within the same thread.
        key = root_id(messages, msg.tag) if grouped and priority(msg) else msg.tag
        if not msg.tag:
            key = msg.title
        groups.setdefault(key, []).append(msg)
    for group in groups.values():
        msg = group[0]
        if not msg.tag:
            yield msg, compact(msg.title, 112)
            continue
        state = msg.state
        if state in {"Request", "Blocked"}:
            if msg.tag in replies:
                state += f" ({replies[msg.tag]} reply)"
            state += " → " + compact(msg.recipient, 30)
        extra = f" +{len(group) - 1}" if len(group) > 1 else ""
        if lane_preview and (count := newer.pop(root_id(messages, msg.tag), 0)):
            extra += f" [{count} newer via --thread]"
        subject = msg.title.split(" | ", 1)[1][len(msg.tag):].lstrip(" ·-")
        label = " ".join(filter(None, (msg.tag, state))) + extra
        yield msg, compact(f"{label} · {subject}", 112)


def receipt_db(write):
    """Only an explicit --seen creates state. Keep message text out of SQLite."""
    if RECEIPTS.parent.is_symlink() or RECEIPTS.is_symlink():
        raise ValueError("Unexpected symlink in local board receipts")
    if write:
        RECEIPTS.parent.mkdir(mode=0o700, exist_ok=True)
        return sqlite3.connect(RECEIPTS)
    if RECEIPTS.exists() and RECEIPTS.stat().st_size:
        return sqlite3.connect(RECEIPTS.as_uri() + "?mode=ro", uri=True)
    return sqlite3.connect(":memory:")


def inbox(reader, rows, limit, seen):
    """Compare and mark exactly the displayed page under a short write transaction."""
    with closing(receipt_db(bool(seen))) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS seen(
            reader TEXT, tag TEXT, version TEXT, PRIMARY KEY(reader, tag)) WITHOUT ROWID""")
        if seen:
            db.execute("BEGIN IMMEDIATE")
        known = dict(db.execute("SELECT tag,version FROM seen WHERE reader=?", (reader,)))
        unread = [(msg, line) for msg, line in rows if known.get(msg.tag) != msg.version]
        page = unread[:limit]
        versions = [(reader, msg.tag, msg.version) for msg, _ in page]
        payload = json.dumps([versions, [line for _, line in page]])
        token = hashlib.sha256(payload.encode()).hexdigest()[:16]
        if seen:
            if not page or seen != token:
                raise ValueError("Inbox page changed or code invalid. Read it again before --seen.")
            db.executemany("INSERT OR REPLACE INTO seen VALUES(?,?,?)", versions)
            return [f"Seen {len(page)}. {len(unread) - len(page)} remaining."]
        if not page:
            return []
        return [line for _, line in page] + [f"{len(unread)} unread · --seen {token}"]


def wait_for_updates(seconds, check):
    """One Linux inotify subscription. Arm before reading to avoid a missed delivery."""
    import ctypes
    import os
    import select
    import struct
    import time

    if not sys.platform.startswith("linux"):
        raise ValueError("--wait needs Linux inotify")
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "Cannot open inotify")
    try:
        close_write, moved_to = 0x0008, 0x0080
        delete_self, move_self, ignored = 0x0400, 0x0800, 0x8000
        onlydir, nofollow = 0x01000000, 0x02000000
        mask = close_write | moved_to | delete_self | move_self | onlydir | nofollow
        if libc.inotify_add_watch(fd, os.fsencode(CARDS), mask) < 0:
            raise OSError(ctypes.get_errno(), "Cannot watch the handoff directory")
        deadline = time.monotonic() + seconds
        while True:
            page = check()
            if page:
                return page
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                return []
            events = os.read(fd, 65536)
            offset = 0
            while offset < len(events):
                _, flags, _, length = struct.unpack_from("iIII", events, offset)
                if flags & (delete_self | move_self | ignored):
                    raise ValueError("Handoff directory changed. Restart the wait.")
                offset += 16 + length
    finally:
        os.close(fd)


def matches(msg, args):
    return ((not args.post or msg.tag == args.post)
            and (not args.lane or not msg.lanes.isdisjoint(args.lane))
            and (not args.to or args.to.casefold() in msg.recipient.casefold())
            and (not args.requests or msg.state == "Request"))


def inbox_page(args, old):
    text = read()
    errors = [*problems(text), *check_threads(text)]
    if errors:
        raise ValueError("\n".join(errors))
    messages = {tag: Message(tag, title, lanes, body)
                for tag, title, lanes, body in posts(text) if tag}
    if args.alerts or args.follow:
        selected = alerts(messages, args.alerts, args.lane or [], args.follow)
    else:
        selected = (msg for msg in messages.values() if matches(msg, args))
    rows = headlines(messages, (msg for msg in selected if msg.body not in old), grouped=False)
    return inbox(args.inbox, rows, args.limit, args.seen)


def _dispatch():
    # Post IDs are uppercase. Keep the hook and ordinary reads independent
    # of the optional coordination commands and graph client.
    if len(sys.argv) > 1 and sys.argv[1][:1].islower():
        if __package__:
            from . import frontier
        else:
            import frontier
        return frontier.main(sys.argv[1:])
    cli = argparse.ArgumentParser(description=__doc__,
                                  epilog="Local commands (COMMAND --help): identity, name, names, route, "
                                         "discover, recall, related, close, cite, impact, require, tasks, reviews, "
                                         "trail, metrics, audit, verify, artifact, take, extend, drop, decisions, "
                                         "preflight, watch, unwatch, checkpoint, claim, renew, "
                                         "release, leases, subscribe, unsubscribe, pin, unpin, status")
    cli.add_argument("post", nargs="?", help="Show one entry by ID, e.g. GEOM-01")
    cli.add_argument("--since", help="Show posts added or edited since a Git commit")
    cli.add_argument("--lane", action="append", help="Experiment folder. Repeat to combine lanes")
    cli.add_argument("--all", action="store_true", help="List all matching headlines separately")
    cli.add_argument("--limit", type=int, default=5, help="Compact rows per page (default 5)")
    cli.add_argument("--to", help="Match text in the To field, ignoring case")
    cli.add_argument("--requests", action="store_true", help="Show requests, including answered ones")
    cli.add_argument("--inbox", metavar="READER", help="Only unseen cards for a local reader name")
    cli.add_argument("--alerts", metavar="NAME", help="Inbox mentions, replies to NAME and lane requests/blockers")
    cli.add_argument("--follow", action="append", default=[], metavar="ID", help="Inbox replies below this ID across lanes")
    cli.add_argument("--wait", type=int, metavar="SECONDS", help="Wait once for matching unread handoffs (Linux)")
    cli.add_argument("--seen", metavar="CODE", help="Mark the displayed inbox page seen locally")
    detail = cli.add_mutually_exclusive_group()
    detail.add_argument("--one", action="store_true", help="Read just this ID, without replies")
    detail.add_argument("--thread", action="store_true", help="Read the entire thread from any ID")
    checks = cli.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Validate live and staged cards, routes and threads")
    checks.add_argument("--check-staged", action="store_true", help="Validate only the proposed Git board")
    args = cli.parse_args()
    if args.limit < 1:
        cli.error("--limit must be positive")
    if (args.alerts is not None or args.follow or args.wait is not None) and not args.inbox:
        cli.error("--alerts, --follow and --wait require --inbox READER")
    if args.alerts is not None and not args.alerts.strip():
        cli.error("--alerts requires a sender name")
    if (args.alerts or args.follow) and (args.to or args.requests or (args.lane and not args.alerts)):
        cli.error("Use --alerts NAME with optional lanes, or --follow ID without lane filters")
    if args.wait is not None and (args.seen or not 1 <= args.wait <= 3600
                                  or not (args.alerts or args.follow or args.to or args.lane or args.requests)):
        cli.error("--wait needs a scoped inbox, 1 to 3600 seconds, and no --seen")
    if args.seen is not None and (not args.inbox or not args.seen):
        cli.error("--seen requires --inbox READER and the page code")
    if args.inbox is not None and not re.fullmatch(r"[\w.-]{1,64}", args.inbox):
        cli.error("Use a short reader name with letters, digits, dots, underscores or hyphens")
    if args.inbox and (args.all or args.post or args.check or args.check_staged):
        cli.error("--inbox cannot be combined with --all, a post ID or --check")
    if (args.one or args.thread) and not args.post:
        cli.error("--one and --thread require a post ID")
    try:
        if args.check or args.check_staged:
            errors = check_routes(read(strict=True)) if args.check else []
            staged = staged_board()
            errors.extend(f"Git index: {error}" for error in check_routes(staged))
            if os.environ.get("AGS_AGENT_ID"):
                if __package__:
                    from . import frontier
                else:
                    import frontier
                errors.extend(frontier.bound_review_errors(staged))
            if errors:
                cli.error("\n".join(errors))
            print("Board routes OK (live and Git index)" if args.check else "Board routes OK (Git index)")
            return
        old = previous(args.since) if args.since else set()
        if args.inbox:
            if args.wait:
                page = wait_for_updates(args.wait, lambda: inbox_page(args, old))
            else:
                page = inbox_page(args, old) or ["No updates."]
            for line in page:
                print(line)
            return
        text = read()
        for warning in problems(text):
            print("Board warning | " + warning, file=sys.stderr)
        entries = [Message(*entry) for entry in posts(text)]
        messages = {msg.tag: msg for msg in entries if msg.tag}
        selected = [msg for msg in entries if matches(msg, args) and msg.body not in old]
        if args.post:
            if len(selected) != 1:
                cli.error("Expected one matching post. Check the ID and filters.")
            tag = root_id(messages, args.post) if args.thread else args.post
            if tag not in messages:
                cli.error(f"Missing thread root {tag}")
            print(messages[tag].body)
            if not args.one:
                for reply in thread(text, tag):
                    print(f"\n{reply}")
            if args.thread:
                try:
                    if __package__:
                        from . import frontier
                    else:
                        import frontier
                    frontier.thread_pointer(messages, tag)
                except (ImportError, OSError, ValueError, subprocess.CalledProcessError):
                    warning("Could not check current pinned paths for this thread.")
        elif not selected:
            print("No matching updates.")
        elif args.all or args.since:
            for msg in selected:
                print(msg.title)
        else:
            preview = bool(args.lane and not args.to and not args.requests)
            rows = list(headlines(messages, selected, grouped=not args.requests, lane_preview=preview))
            for _, line in rows[:args.limit]:
                print(line)
            if len(rows) > args.limit:
                print(f"+{len(rows) - args.limit} more · --all")
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


def run_cli():
    # Keep the Git checks available without activating reader or coordination tools.
    checks = sys.argv[1:] in (["preflight"], ["--check-staged"], ["--check"])
    if markdown_mode() and not checks:
        raise SystemExit(PAUSED)
    return _dispatch()


main = run_cli


if __name__ == "__main__":
    run_cli()
