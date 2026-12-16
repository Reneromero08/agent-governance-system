"""Materialize the private Markdown view. One optional inotify reader, no agent or network."""
import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import os
import struct
import subprocess

if __package__:
    from . import board, board_trial
else:
    import board
    import board_trial

LAB = board.BOARD.parent
TARGET = LAB / board.FEED
SIGNATURE = "# Hormigua’s Lab feed · generated locally\n"
CLOSED = 0x0008 | 0x0040 | 0x0080 | 0x0200  # close-write, moved from/to, deleted
LOST = 0x0400 | 0x0800 | 0x8000  # delete/move self, ignored


def render(text, shared, revision, warnings=(), *, switch=None):
    """Do not put generated rows in a source card or a tracked file."""
    entries = [board.Message(*row) for row in board.posts(text)]
    messages = {m.tag: m for m in entries if m.tag}
    peers, details = {}, []
    archive = "../../HORMIGUA_MESSAGE_BOARD.md"
    for msg in entries:
        sender = board.field_value(msg.body, "From")
        if not sender or not msg.tag:
            details.append(msg.body)
            continue
        status = "SHARED" if msg.body in shared else "LOCAL"
        target = f"../handoffs/{msg.tag}.md"
        lanes = " ".join(sorted(msg.lanes))
        parent = msg.conversation_parent(messages)
        link = f" · ↳ {parent}" if parent else ""
        ref = board.LOCAL_REPLY.search(msg.body)
        if ref and not parent:
            link = f" · {ref[1]} " + ("CHANGED" if ref[1] in messages else "UNAVAILABLE")
        peers.setdefault(msg.author, f"Peer · {sender} · [{msg.tag}]({target}) · {status} · {msg.headline}")
        heading = f"## {msg.title} · From {sender} → {msg.recipient} · {lanes} · {status}{link}"
        reply = (f"**Reply to** {msg.tag}" if status == "SHARED" else
                 f"**Local reply to** {msg.tag}@{msg.version}")
        pin = f" · Evidence version `{msg.tag}@{msg.version}`" if status == "SHARED" else ""
        details.append(f"{heading}\n\n[Open card]({target}) · Reply with `{reply}`{pin}\n\n"
                       + msg.body.partition("\n")[2].lstrip())
    now = datetime.now(timezone.utc)
    timeline = board_trial.activity(messages, now, switch)
    intro = [SIGNATURE.rstrip(), f"HEAD `{revision}` · [Original board]({archive}) · "
             "[Posting and local replies](../handoffs/README.md) · Never stage this view.",
             "LOCAL includes edits to published cards. Open source files for evidence and relative links.",
             *warnings, "### Latest by author", *peers.values(),
             f"### Eight-hour periods starting in Phoenix time · updated {now:%Y-%m-%d %H:%M} UTC",
             "Observed periods only. Excludes board maintenance. Check the active authors before comparing.",
             *timeline, "### Messages"]
    return "\n\n".join([*intro, *details]) + "\n"


def snapshot():
    revision = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=LAB, text=True).strip()
    warnings = []
    text = board.read(warn=warnings.append)
    stamp = subprocess.check_output(["git", "log", "-1", "--format=%ct", revision, "--",
                                     "_refactor/BOARD_MODE"], cwd=LAB, text=True).strip()
    switch = datetime.fromtimestamp(int(stamp), timezone.utc) if stamp and board.markdown_mode() else None
    return render(text, board.previous(revision), revision, warnings, switch=switch)


def check_path():
    if TARGET.parent.is_symlink() or TARGET.parent.resolve() != TARGET.parent:
        raise ValueError("Expected the private Lab board folder")
    for name in (TARGET.name, ".feed-next", "feed.lock"):
        path = TARGET.with_name(name)
        if subprocess.run(["git", "check-ignore", "-q", "--", str(path.relative_to(LAB))], cwd=LAB).returncode:
            raise ValueError(f"Refusing to expose a private board file at {path}")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Unexpected feed path {path}")
    TARGET.parent.mkdir(mode=0o700, exist_ok=True)


def publish(path, text):
    """Replace only our own generated snapshot. Never follow or truncate a user file."""
    if path.is_symlink():
        raise ValueError("Symlink at the feed destination")
    if path.exists():
        before = path.read_text(encoding="utf-8")
        if not before.startswith(SIGNATURE):
            raise ValueError("Unexpected content in the feed destination")
        if before == text:
            return
    pending = path.with_name(".feed-next")
    with pending.open("x", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(pending, path)


def changes(directories):
    """Arm before the first snapshot. Sleep until writes, renames or removals."""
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
        yield
        while True:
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
                if flags & 0x4000 or (name.endswith(".md") if names is None else name in names):
                    relevant = True
            if relevant:
                yield
    finally:
        os.close(fd)


def inputs():
    dirs = {board.CARDS: None, LAB: {board.BOARD.name}, board.MODE.parent: {board.MODE.name}}
    ref = subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=LAB, text=True, capture_output=True)
    for name in ["HEAD", "packed-refs"] + ([ref.stdout.strip()] if not ref.returncode else []):
        raw = subprocess.check_output(["git", "rev-parse", "--git-path", name], cwd=LAB, text=True)
        path = (LAB / raw.strip()).resolve()
        dirs.setdefault(path.parent, set()).add(path.name)
    return dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh on change until BOARD_MODE leaves markdown")
    args = parser.parse_args()
    check_path()
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(TARGET.with_name("feed.lock"), flags, 0o600), "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A feed writer is already running")
        for _ in changes(inputs()) if args.watch else [None]:
            if args.watch and not board.markdown_mode():
                return
            check_path()
            publish(TARGET, snapshot())


if __name__ == "__main__":
    main()
