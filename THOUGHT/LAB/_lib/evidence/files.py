"""Stream regular local artifacts. Use experiments.inputs when the caller needs the bytes."""
from hashlib import sha256
import os
from pathlib import Path
import stat


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _regular(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError(f"Expected an unredirected regular file: {path}")
    return _stamp(info)


def _read_flags(path, flags):
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def sha256_file(path, *, expected=None):
    """Hash one stable file in bounded memory. Check an optional lowercase SHA-256 pin."""
    path = Path(path).absolute()
    before = _regular(path)
    h = sha256()
    size = 0
    with open(path, "rb", opener=_read_flags) as stream:
        if _stamp(os.fstat(stream.fileno())) != before:
            raise ValueError(f"Replaced before hashing: {path}")
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            h.update(block)
        if (_stamp(os.fstat(stream.fileno())) != before or size != before[2]
                or _regular(path) != before):
            raise ValueError(f"Changed while hashing: {path}")
    digest = h.hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Changed input: {path}")
    return digest
