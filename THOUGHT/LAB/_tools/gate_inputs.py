"""Strict, per-invocation Git reads. No disk cache or worktree fallback."""
from __future__ import annotations

import hashlib
import re
import subprocess


def entries(raw, *, staged, names=None):
    """Parse relative ls-tree or ls-files -z records. Ignore unrelated index paths."""
    selected = None if names is None else {name.encode() for name in names}
    if raw and not raw.endswith(b"\0"):
        raise ValueError("truncated Git listing")
    found = {}
    for row in raw.split(b"\0")[:-1]:
        header, sep, path = row.partition(b"\t")
        if not sep or not path:
            raise ValueError("invalid Git listing")
        if selected is not None and path not in selected:
            continue
        name = path.decode()
        mode, second, third = header.split()
        oid, kind = (second, third) if staged else (third, second)
        if (mode not in (b"100644", b"100755") or kind != (b"0" if staged else b"blob")
                or name in found or not re.fullmatch(rb"(?:[a-f0-9]{40}|[a-f0-9]{64})", oid)):
            raise ValueError(f"nonregular, unresolved or invalid Git entry: {name}")
        found[name] = oid
    if selected is not None:
        missing = selected.difference(name.encode() for name in found)
        if missing:
            raise ValueError(f"missing regular file: {min(missing).decode()}")
    return found


def blobs(lab, *indexes):
    """Read each object once by full ID. Reject missing, reordered or corrupt responses."""
    ids = dict.fromkeys(oid for index in indexes for oid in index.values())
    if not ids:
        return {}
    raw = subprocess.check_output(
        ["git", "cat-file", "--batch"], cwd=lab,
        input=b"".join(oid + b"\n" for oid in ids))
    pos = 0
    result = {}
    for oid in ids:
        end = raw.index(b"\n", pos)
        header = raw[pos:end].split(b" ")
        if len(header) != 3 or header[:2] != [oid, b"blob"] or not header[2].isdigit():
            raise ValueError(f"invalid Git blob header for {oid!r}")
        pos = end + 1 + int(header[2])
        data = raw[end + 1:pos]
        if raw[pos:pos + 1] != b"\n":
            raise ValueError(f"truncated Git blob for {oid!r}")
        hasher = hashlib.sha1 if len(oid) == 40 else hashlib.sha256
        if hasher(b"blob " + header[2] + b"\0" + data).hexdigest().encode() != oid:
            raise ValueError(f"wrong Git blob content for {oid!r}")
        result[oid] = data
        pos += 1
    if pos != len(raw):
        raise ValueError("trailing bytes in Git batch")
    return result
