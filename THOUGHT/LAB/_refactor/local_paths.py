"""Local replay inputs must stay inside the requested root without redirection."""
from pathlib import Path, PureWindowsPath


def local_path(root, relative, *, require_file=True):
    path = Path(relative)
    windows = PureWindowsPath(str(relative))
    if (path.is_absolute() or windows.anchor or ".." in windows.parts
            or ".." in path.parts or path == Path(".")):
        raise ValueError(f"Expected a relative file: {relative}")
    disk = root / path
    if disk.resolve() != disk:
        raise ValueError(f"Refusing redirected path: {relative}")
    if require_file and not disk.is_file():
        raise ValueError(f"Missing regular file: {relative}")
    return disk
