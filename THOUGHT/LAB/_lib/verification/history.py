"""Compile the pinned history of a standalone, append-only Lean audit."""
from hashlib import sha256
from pathlib import PurePosixPath
import re
import subprocess

from _lib import verification


def blob(root, path, revision, digest):
    rel = PurePosixPath(path)
    if (rel.is_absolute() or rel.as_posix() != path or ".." in rel.parts
            or rel.suffix != ".lean" or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Expected a Lab-relative Lean source and full Git commit")
    data = subprocess.check_output(
        ["git", "cat-file", "blob", f"{revision}:THOUGHT/LAB/{path}"], cwd=root)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Lean historical source drift at {revision}")
    return data


def verify(root, path, versions, binary, current):
    """Check every Git version and require byte equality to the supplied last version."""
    verification.require_checks()
    if (not versions or len({v[0] for v in versions}) != len(versions)
            or any(type(n) is not int or n <= 0 for _, _, n in versions)):
        raise ValueError("Invalid proof history")
    if sha256(current).hexdigest() != versions[-1][1]:
        raise ValueError("Lean live source drift")
    sources = [blob(root, path, rev, pin) for rev, pin, _ in versions]
    if current != sources[-1]:
        raise ValueError("Lean last revision mismatch")
    results = []
    for (rev, _, count), data in zip(versions, sources, strict=True):
        report = verification.reports(binary, data, expected=count)
        if results:
            previous = results[-1]
            for key in ("names", "axioms"):
                if report[key][:len(previous[key])] != previous[key]:
                    raise ValueError(f"Lean original {key} changed at {rev}")
        results.append(dict(commit=rev, **report))
    return results
