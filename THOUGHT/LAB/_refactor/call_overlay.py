"""Read-only views of recently edited sources for the serialized calls worker."""
from contextlib import contextmanager, ExitStack
import hashlib
import os
from pathlib import Path
import stat


ROOTS = ("THOUGHT/LAB/",)
SUFFIXES = (".py", ".lean", ".c", ".h", ".S", ".cpp", ".rs", ".sh", ".inc", ".ld", ".hpp", ".cc", ".s", ".asm")
# Other source types present in the native Lab manifest. Ignore files are
# inputs too, but must never be the subject of generated ignore rules.
SUFFIXES += (".html", ".js", ".css", ".toml", ".yaml", ".yml", ".ps1", ".bib")


def bindable(name):
    return name.startswith(ROOTS) and (name.endswith(SUFFIXES) or name.endswith("/.gitignore"))


class InputMoved(Exception):
    """The watcher has not yet observed a new version."""


def moved_path(root, error, names):
    """Map a missing parent to one affected leaf in the old snapshot."""
    if error.filename:
        parent = Path(error.filename).relative_to(root).as_posix()
        if parent in names:
            return parent
        for name in names:
            if name.startswith(parent + "/"):
                return name
    raise error


def recent(db, files, cutoff):
    """Use the same SQLite read transaction as the generation, including drafts."""
    return {name: files[name] for name, in db.execute(
        "SELECT path FROM stamps WHERE mtime >= ? OR ctime >= ?", (cutoff, cutoff))
        if name in files and bindable(name)}


@contextmanager
def slot(path):
    # Slots are flat, private disk cache files outside the worker's writable job.
    # The calls lock covers their entire lifetime, including native verification.
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as stream:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or
                st.st_uid != os.getuid() or st.st_mode & 0o077):
            raise ValueError("Unsafe calls cache slot")
        try:
            stream.truncate(0)
            yield stream
        finally:
            stream.truncate(0)


@contextmanager
def bindings(root, cache, inputs, scan):
    """Only mount exact graph bytes. Never follow links or mask gitlinks."""
    cache.mkdir(mode=0o700, exist_ok=True)
    if (cache.resolve(strict=True) != cache or cache.stat().st_mode & 0o077
            or cache.stat().st_uid != os.getuid()):
        raise ValueError("Unsafe calls cache directory")
    with ExitStack() as stack:
        mounts = []
        for name, sha in sorted(inputs.items()):
            relative = Path(name)
            if (not bindable(name)
                    or relative.as_posix() != name or ".." in relative.parts):
                raise ValueError("Invalid calls source")
            source = root / relative
            path = cache / str(len(mounts) // 3)
            target = stack.enter_context(slot(path))
            try:
                before = scan.regular_stat(relative)
                fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except (FileNotFoundError, NotADirectoryError) as exc:
                raise InputMoved(name) from exc
            digest = hashlib.sha256()
            with os.fdopen(fd, "rb") as reader:
                if not os.path.samestat(before, os.fstat(fd)):
                    raise InputMoved(name)
                remaining = before.st_size
                while remaining:
                    chunk = reader.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise InputMoved(name)
                    target.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                if reader.read(1) or digest.hexdigest() != sha:
                    raise InputMoved(name)
            target.flush()
            mounts.extend(["--ro-bind", str(path), str(source)])
        try:
            scan.verify()
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise InputMoved(moved_path(root, exc, inputs)) from exc
        yield mounts
