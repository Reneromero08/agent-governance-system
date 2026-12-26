"""Materialize the private Markdown view. One optional inotify reader, no agent or network."""
import argparse
import ctypes
import fcntl
import json
import re
import os
import select
import socket
import struct
import subprocess
import sys
import time

if __package__:
    from . import board, board_digest, board_connections
else:
    import board
    import board_digest
    import board_connections

REFERENCES = board_connections.References()
LAB = board.BOARD.parent
TARGET = LAB / board.FEED
SIGNATURE = "# Hormigua’s Lab feed · generated locally\n"
CLOSED = 0x0008 | 0x0040 | 0x0080 | 0x0200  # close-write, moved from/to, deleted
LOST = 0x0400 | 0x0800 | 0x8000  # delete/move self, ignored
CHECK_INTERVAL = 60


def collaboration(messages, shared):
    """Fold only the Gemini replay chain. Stop at drafts, forks or decisions."""
    parent = "DEEPSEEK-20261216222233"
    children = {}
    for msg in messages.values():
        if msg.tag.startswith("GEMINI-") and msg.author == "gemini":
            children.setdefault(msg.parent, []).append(msg)
    chain = []
    while len(children.get(parent, ())) == 1:
        msg = children[parent][0]
        if msg.state != "Replayed" or msg.body not in shared:
            break
        chain.append(msg.tag)
        parent = msg.tag
    return chain if len(chain) > 1 else []


def feed_links(body, handoff):
    """Rebase inline file links from the source directory into .board-local."""
    def replace(match):
        path = match["path"]
        if not path or path.startswith(("/", "#", "?")) or re.match(r"[a-zA-Z][\w+.-]*:", path):
            return match[0]
        # Both directories share the same parent, so ../ already resolves correctly.
        if handoff and path.startswith("../"):
            return match[0]
        base = "../handoffs/" if handoff else "../../"
        return match["label"] + base + path + ")"

    return re.sub(r"```[\s\S]*?```|`[^`\n]*`|(?P<label>\[[^\[\]\n]*\]\()(?P<path>[^\s()<>]+)\)",
                  replace, body)


def render(text, shared, revision, warnings=(), history=None, flags=None, sources=None):
    return render_pair(text, shared, revision, warnings, history, flags, sources)[0]


def render_pair(text, shared, revision, warnings=(), history=None, flags=None, sources=None):
    """Use the same active peers, groupings and links for both reading paths."""
    entries = [board.Message(*row) for row in board.posts(text)]
    messages = {m.tag: m for m in entries if m.tag}
    if sources is None:
        sources = {path.stem for path in board.CARDS.glob("*.md")}
    tips, _, notices = board_digest.navigation(messages, shared, sources)
    chain = collaboration(messages, shared)
    folded = set(chain[:-1])
    peers, details = {}, []
    archive = "../../HORMIGUA_MESSAGE_BOARD.md"
    for msg in entries:
        if msg.tag in folded:
            continue
        sender = board.field_value(msg.body, "From")
        tip = tips.get(msg.tag, "")
        if not sender or not msg.tag:
            title, sep, rest = feed_links(msg.body, msg.tag in sources).partition("\n")
            details.append(title + tip + sep + rest)
            continue
        status = "SHARED" if msg.body in shared else "LOCAL"
        target = f"../handoffs/{msg.tag}.md" if msg.tag in sources else archive
        open_card = f"[Open card]({target})"
        if msg.tag in notices:
            open_card = board_digest.notice_links(notices, msg.tag) + " · " + open_card
        lanes = " ".join(sorted(msg.lanes))
        parent = msg.conversation_parent(messages)
        link = f" · ↳ {parent}" if parent else ""
        ref = board.LOCAL_REPLY.search(msg.body)
        if ref and not parent:
            link = f" · {ref[1]} " + ("CHANGED" if ref[1] in messages else "UNAVAILABLE")
        batch = bool(chain and msg.tag == chain[-1])
        label = f"Gemini + DeepSeek · {len(chain)} updates · " if batch else ""
        peers.setdefault(msg.author, f"Peer · {sender} · [{msg.tag}]({target}) · {status} · {label}{msg.headline}{tip}")
        heading = f"## {msg.title} · From {sender} → {msg.recipient} · {lanes} · {status}{link}"
        heading += tip
        if history and msg.tag in history:
            caution = ", ".join((flags or {}).get(msg.tag, ()))
            details.append(f"{heading}\n\n{open_card} · [Grouped history](THREADS.md#december-19-handoffs)"
                           + (f" · {caution}" if caution else ""))
            continue
        reply = (f"**Reply to** {msg.tag}" if status == "SHARED" else
                 f"**Local reply to** {msg.tag}@{msg.version}")
        pin = f" · Evidence version `{msg.tag}@{msg.version}`" if status == "SHARED" else ""
        earlier = []
        if batch:
            heading = f"## {label}{heading[3:]}"
            for tag in reversed(chain[:-1]):
                item = messages[tag]
                lanes = " ".join(sorted(item.lanes))
                earlier.append(f"## {item.title} · {lanes} · ↳ {item.parent} · "
                               f"[Open card](../handoffs/{tag}.md){tips.get(tag, '')}")
        details.append(f"{heading}\n\n{open_card} · Reply with `{reply}`{pin}\n\n"
                       + feed_links(msg.body.partition("\n")[2].lstrip(), msg.tag in sources))
        details.extend(earlier)
    intro = [SIGNATURE.rstrip(), "[Catch up](NOW.md) · [Threads](THREADS.md) · [History](HISTORY.md)", f"HEAD `{revision}` · [Original board]({archive}) · "
             "[Posting and local replies](../handoffs/README.md) · Never stage this view.",
             "Plain Markdown is the stable board. Search all ## headings or read the files directly. "
             "Reading never marks a message seen.",
             "LOCAL includes edits to published cards. Open source files for evidence and relative links.",
             *warnings, "### Latest by author", *peers.values(), "### Messages"]
    full = "\n\n".join([*intro, *details]) + "\n"
    latest = [signature_for(board.LATEST).rstrip(),
              "Latest by author · [Follow-ups](FOLLOW_UPS.md) · [Posting](README.md) · "
              "[Full feed](../.board-local/FEED.md)",
              "In `_refactor/handoffs/` list cards with `ls -t -- *-[0-9]*.md` · "
              "Before reuse run `rg -F '| ID ' FOLLOW_UPS.md` · "
              "LOCAL means uncommitted or edited.",
              *warnings]
    # Keep corrections visible after the affected authors post newer cards.
    affected = {}
    for original, corrections in notices.items():
        for tag in corrections:
            affected.setdefault(tag, []).append(f"[{original}]({original}.md)")
    for tag, originals in affected.items():
        latest.append(f"Correction · [{tag}]({tag}.md) · {messages[tag].headline} · "
                      + " · ".join(sorted(originals)))
    latest.extend(board_digest.handoff_links(line) for line in peers.values())
    return full, "\n\n".join(latest) + "\n"


def snapshot():
    revision = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=LAB, text=True).strip()
    warnings = []
    text = board.read(warn=warnings.append)
    return render(text, board.previous(revision), revision, warnings)


def reference(name):
    result = subprocess.run(["git", "rev-parse", "--verify", "--quiet", name], cwd=LAB,
                            text=True, capture_output=True)
    if result.returncode and name == "HEAD":
        raise RuntimeError("Cannot resolve HEAD")
    return result.stdout.strip() or None


def archived_cards(folder, messages, warnings):
    """Keep private historical cards searchable without reviving them as active work."""
    if folder.is_symlink():
        raise ValueError("Unexpected archive symlink")
    result = {}
    for path in sorted(folder.glob("*.md"), reverse=True):
        try:
            if path.is_symlink() or not path.is_file() or path.stem in messages:
                raise ValueError("duplicate or nonregular source")
            body = board.card(path.name, path.read_text(encoding="utf-8"))
            result[path.stem] = board.Message(*next(board.posts(body)))
        except (ValueError, OSError) as exc:
            warnings.append(f"Review archived card {path.name} ({exc})")
    return result


def digest(*, include_references=True):
    head, remote = reference("HEAD"), reference("refs/remotes/origin/main")
    warnings = []
    text = board.read(warn=warnings.append)
    shared = board.previous(head)
    messages = {tag: board.Message(tag, *row) for tag, *row in board.posts(text) if tag}
    archived = archived_cards(TARGET.parent.with_name(".board-archive"), messages, warnings)
    messages.update(archived)
    try:
        notes = board_digest.source_review(messages, TARGET.with_name("source-review.json"))
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        notes = {}
        warnings.append("Local source review unavailable. Check original evidence.")
    flags = board_digest.review(messages)
    missing = {}
    try:
        history = board_connections.records(messages, missing=missing)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        history = {}
        missing.clear()
        warnings.append("Historical records unavailable. Showing full cards.")
    for tag, (_, record) in history.items():
        if record.get("sources") and all(src.get("commit") for src in record["sources"]):
            notes[tag] = record["role"] + " · see RELATIONS for source revisions"
        if record.get("scope"):
            flags[tag].append(record["scope"])
    sources = {path.stem for path in board.CARDS.glob("*.md")}
    views, versions, rows = board_digest.views(
        messages, shared, board.previous(remote) if remote else None, flags,
        sources, notes, archived)
    if include_references:
        try:
            references = REFERENCES.read(head, messages)
        except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError):
            references = []
            warnings.append("Committed Lab mentions unavailable. Check tracked files directly.")
        board_connections.append_views(views, messages, rows, history, references, missing)
    stamp = f"HEAD `{head}` · origin/main `{remote or 'unknown'}` (last local observation)"
    full, latest = render_pair(text, shared, head, warnings, history, flags, sources)
    files = {"FEED.md": full}
    for name, lines in views.items():
        if name in board_digest.LISTING_NOTICES:
            # A new card refreshes the directory listing. Unrelated commits,
            # idle checks and edits to other cards should not bump the notice.
            if lines:
                snapshot = f"Board snapshot · {len(messages) - len(archived)} active cards"
                files[name] = signature_for(name) + "\n".join([*lines, "", snapshot, ""])
            elif (board.CARDS / name).exists():
                files[name] = signature_for(name) + "Inactive. Check the original files before reuse.\n"
            continue
        files[name] = signature_for(name) + "\n".join([stamp, *warnings, *lines[1:]]) + "\n"
    # Publish the entry point after its targets. Avoid bumping it for unrelated commits.
    files[board.LATEST] = latest
    return files, versions, rows, warnings


def signature_for(name):
    if name == "FEED.md":
        return SIGNATURE
    return f"# {name.rsplit('.', 1)[0]} · generated local Lab view\n"


def check_ignored(path):
    if subprocess.run(["git", "check-ignore", "-q", "--", str(path.relative_to(LAB))], cwd=LAB).returncode:
        raise ValueError(f"Refusing to expose a private board file at {path}")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Unexpected feed path {path}")


def check_path(extra=()):
    if TARGET.parent.is_symlink() or TARGET.parent.resolve() != TARGET.parent:
        raise ValueError("Expected the private Lab board folder")
    for name in (TARGET.name, ".feed-next", "feed.lock", *extra):
        check_ignored(TARGET.with_name(name))
    TARGET.parent.mkdir(mode=0o700, exist_ok=True)


def publish(path, text, signature=SIGNATURE, *, pending=None):
    """Replace only our own generated snapshot. Never follow or truncate a user file."""
    if path.is_symlink():
        raise ValueError("Symlink at the feed destination")
    if path.exists():
        before = path.read_text(encoding="utf-8")
        if not before.startswith(signature):
            raise ValueError("Unexpected content in the feed destination")
        if before == text:
            return
    if pending is None:
        pending = path.with_name(f".{path.name}.next" if path.suffix == ".json" else ".feed-next")
    # An interrupted write can leave the scratch name occupied after reboot.
    # Leave that file intact and still require an exclusive create.
    if pending.exists():
        pending = pending.with_name(f"{pending.name}.{os.getpid()}")
        check_ignored(pending)
    with pending.open("x", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(pending, path)


def is_companion(name):
    return name in board.GENERATED_MARKDOWN or name in board_digest.LISTING_NOTICES


def publish_companion(text, name=board.COMPANION):
    """A blocked companion must not stop updates to the main feed."""
    path = board.CARDS / name
    try:
        if board.CARDS.resolve() != board.CARDS:
            raise ValueError("Unexpected handoff directory")
        check_ignored(path)
        pending = TARGET.with_name(".companion-next")
        check_ignored(pending)
        publish(path, text, signature_for(name), pending=pending)
    except (ValueError, OSError) as exc:
        print(f"Cannot refresh {path}: {exc}", file=sys.stderr)


def changes(directories):
    """Yield True for startup/events and False for independent freshness checks."""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "Cannot open inotify")
    try:
        watched = {}
        for folder, names in directories.items():
            wd = libc.inotify_add_watch(fd, os.fsencode(folder), CLOSED | LOST | 0x03000000)
            if wd < 0:
                raise OSError(ctypes.get_errno(), "Cannot watch board input directory", str(folder))
            watched[wd] = names
        yield True
        deadline = time.monotonic() + CHECK_INTERVAL
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                yield False
                deadline = time.monotonic() + CHECK_INTERVAL
                continue
            events = os.read(fd, 65536)
            offset = 0
            relevant = False
            while offset < len(events):
                wd, flags, _, length = struct.unpack_from("iIII", events, offset)
                name = os.fsdecode(events[offset+16:offset+16+length].split(b"\0", 1)[0])
                offset += 16 + length
                if flags & LOST:
                    raise RuntimeError("Watch directory moved. Restart the feed.")
                names = watched.get(wd)
                if names is None and is_companion(name):
                    continue
                if flags & 0x4000 or (name.endswith(".md") if names is None else name in names):
                    relevant = True
            if relevant:
                yield True
    finally:
        os.close(fd)


def inputs():
    dirs = {board.CARDS: None, LAB: {board.BOARD.name}, board.MODE.parent: {board.MODE.name}}
    ref = subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=LAB, text=True, capture_output=True)
    for name in ["HEAD", "packed-refs"] + ([ref.stdout.strip()] if not ref.returncode else []):
        raw = subprocess.check_output(["git", "rev-parse", "--git-path", name], cwd=LAB, text=True)
        path = (LAB / raw.strip()).resolve()
        dirs.setdefault(path.parent, set()).add(path.name)
    archive = TARGET.parent.with_name(".board-archive")
    if archive.is_dir() and not archive.is_symlink():
        dirs[archive] = None
    dirs[TARGET.parent] = {"source-review.json", "artifact-attachments.tsv"}
    remote = subprocess.check_output(["git", "rev-parse", "--git-path", "refs/remotes/origin/main"],
                                     cwd=LAB, text=True).strip()
    remote = (LAB / remote).resolve()
    if remote.parent.is_dir():
        dirs.setdefault(remote.parent, set()).add(remote.name)
    return dirs


def source_state():
    """Catch missed Git events and local edits, including renames and removals."""
    private = TARGET.parent
    paths = [board.BOARD, board.MODE, board.CITATIONS, private / "source-review.json",
             private / "artifact-attachments.tsv", private.parent / "board_pins_20261219.tsv"]
    for folder in (board.CARDS, private.with_name(".board-archive")):
        if folder.is_symlink():
            raise ValueError(f"Unexpected board directory symlink at {folder}")
        paths.extend(p for p in folder.glob("*.md") if not is_companion(p.name))
    paths.extend((private.parent / "board_history").glob("*.json"))
    stamps = {}
    for path in paths:
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        stamps[path] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return reference("HEAD"), reference("refs/remotes/origin/main"), stamps


def stale_views(files):
    """Compare generated files with the last render, even on an idle board."""
    for name, expected in files.items():
        path = board.CARDS / name if is_companion(name) else TARGET.with_name(name)
        try:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != expected.encode():
                yield name
        except OSError:
            yield name


def heartbeat():
    """Only the writer loop can tell systemd that it is still making progress."""
    address = os.environ.get("NOTIFY_SOCKET")
    if address and os.environ.get("WATCHDOG_USEC"):
        if address.startswith("@"):
            address = "\0" + address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"WATCHDOG=1", address)


def refresh(events, watching):
    previous, files = None, {}
    for event in events:
        if watching and not board.markdown_mode():
            return
        state = source_state() if watching else None
        if not event and state == previous:
            stale = list(stale_views(files))
            if not stale:
                heartbeat()
                continue
            print("Restoring stale Markdown views:", ", ".join(stale), file=sys.stderr)
        else:
            if not event:
                print("Missed board input change. Refreshing Markdown.", file=sys.stderr)
            files, _, _, _ = digest()
            previous = state
        check_path(name for name in files if not is_companion(name))
        for name, text in files.items():
            if not is_companion(name):
                publish(TARGET.with_name(name), text, signature_for(name))
        for name, text in files.items():
            if is_companion(name):
                publish_companion(text, name)
        if watching:
            heartbeat()


def checkpoint_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise argparse.ArgumentTypeError("Use a short personal checkpoint name")
    return f"checkpoint-{value}.json"


def changes_since(before, versions, rows):
    for tag, version in versions.items():
        if before.get(tag) != version:
            yield rows[tag]
    for tag in sorted(before.keys() - versions.keys()):
        yield f"{tag} · no longer visible, check the source"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--since", type=checkpoint_name, help="Print changes since a local checkpoint")
    mode.add_argument("--save-checkpoint", type=checkpoint_name, help="Explicitly save local card versions")
    mode.add_argument("--watch", action="store_true", help="Refresh on change until BOARD_MODE leaves markdown")
    args = parser.parse_args()
    checkpoint = args.since or args.save_checkpoint
    check_path([checkpoint, f".{checkpoint}.next", "checkpoint.lock"] if checkpoint else [])
    marker = '{"lab_board_versions":'
    if args.since:
        path = TARGET.with_name(args.since)
        if not path.is_file():
            raise SystemExit("Unknown checkpoint. Read NOW.md before saving one.")
        _, versions, rows, warnings = digest(include_references=False)
        before = json.loads(path.read_text(encoding="utf-8"))["lab_board_versions"]
        for line in changes_since(before, versions, rows):
            print(line)
        return
    if args.save_checkpoint:
        # The watcher owns feed.lock for its lifetime. Checkpoints never write views.
        with os.fdopen(os.open(TARGET.with_name("checkpoint.lock"),
                               os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _, versions, _, warnings = digest(include_references=False)
            if warnings:
                raise SystemExit("Resolve board warnings before saving a checkpoint")
            data = json.dumps({"lab_board_versions": versions}, sort_keys=True)
            publish(TARGET.with_name(checkpoint), data + "\n", marker)
        return
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(TARGET.with_name("feed.lock"), flags, 0o600), "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A feed writer is already running")
        refresh(changes(inputs()) if args.watch else [True], args.watch)


if __name__ == "__main__":
    main()
