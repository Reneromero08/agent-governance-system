"""Protect recorded outputs during first capture, including absent tracked files."""
import os
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[4]


def _reserved(path):
    """Both the current index and the committed tree own their paths."""
    if not path.is_relative_to(REPO):
        return False
    name = path.relative_to(REPO).as_posix()
    # A case-insensitive drive can redirect a different spelling after a deletion.
    spec = ":(icase,literal)" + name
    git = ["git", "--no-optional-locks", "-C", str(REPO)]
    if subprocess.check_output([*git, "ls-files", "--cached", "-z", "--", spec]):
        return True
    # ls-tree does not implement icase. Walk the committed names once per capture.
    names = subprocess.check_output([*git, "ls-tree", "-rz", "--name-only", "HEAD"])
    return any(os.fsdecode(p).casefold() == name.casefold() for p in names.split(b"\0"))


def record(path, value, *, check=True):
    """Opt into first-capture protection without changing sealed historical imports."""
    from _lib.experiments import _compact, record as replay
    if check is False:
        create_once(path, (_compact(value) + "\n").encode("ascii"))
    else:
        replay(path, value, check=check)


def create_once(path, data):
    """Only first capture calls this. Replay must never create a missing output."""
    path = Path(path).absolute()
    if not isinstance(data, bytes) or path.resolve() != path:
        raise ValueError("Expected bytes and an unredirected capture path")
    if _reserved(path):
        raise FileExistsError(f"Tracked capture path: {path}")
    # Resolve each parent through the opened directory to reject link swaps.
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    parent = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=parent)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    finally:
        os.close(parent)
