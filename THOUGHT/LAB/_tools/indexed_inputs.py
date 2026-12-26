"""Stream immutable Lab evidence by full object ID. No imports from research lanes."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import subprocess

from _tools.gate_inputs import entries, read_one


LAB = Path(__file__).resolve().parents[1]


def _listing(*args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "--no-optional-locks", "--literal-pathspecs", *args], cwd=LAB)


def objects(head, names, *, registry=None, listing=_listing):
    """Resolve regular files once. Optional registry matching includes unexpected entries."""
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", head):
        raise ValueError("Expected a full indexed Git revision")
    wanted = set(names)
    if not wanted and not registry:
        return {}
    for name in wanted:
        path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name
                or any(c in name for c in "\r\n\0\\")):
            raise ValueError("Expected Lab-relative evidence path")
    args = [registry] if registry else sorted(wanted)
    if sum(len(name.encode()) + 1 for name in args) >= 64000:
        args = ["."]
    raw = listing("ls-tree", "-r", "-z", head, "--", *args)
    if registry:
        ids = entries(raw, staged=False)
        if ids.keys() != wanted:
            raise ValueError("registry differs from the indexed file set")
        return ids
    # Only missing leaves are optional for historical comparisons. Never
    # silently downgrade a nonregular or malformed entry to a missing leaf.
    if raw and not raw.endswith(b"\0"):
        raise ValueError("truncated Git listing")
    selected = {s.encode() for s in wanted}
    rows = []
    for row in raw.split(b"\0")[:-1]:
        _, sep, name = row.partition(b"\t")
        if not sep or not name:
            raise ValueError("invalid Git listing")
        if name in selected:
            rows.append(row + b"\0")
    return entries(b"".join(rows), staged=False)


def stream(head, names, issues, indexed=None, *, registry=None, listing=_listing):
    """Record changed or absent indexed paths. Unindexed history may predate an input."""
    wanted = set(names)
    ids = objects(head, wanted, registry=registry, listing=listing)
    if indexed is not None:
        issues.extend(sorted(wanted - ids.keys()))
    if not ids:
        return
    with subprocess.Popen(["git", "--no-replace-objects", "--no-optional-locks", "cat-file", "--batch"],
                          cwd=LAB, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cat:
        for name in sorted(ids):
            oid = ids[name]
            cat.stdin.write(oid + b"\n")
            cat.stdin.flush()
            data = read_one(cat.stdout, oid)
            if indexed is not None and sha256(data).hexdigest() != indexed.get(name):
                issues.append(name)
                continue
            yield name, data
        cat.stdin.close()
        if cat.stdout.read(1) or cat.wait():
            raise ValueError("Unexpected output or failed Git batch")


def verified(head, files, names, *, pins=None, registry=None, listing=_listing):
    """Require complete coverage, graph digests and optional independent receipt pins."""
    wanted = set(names)
    if pins is not None and (wanted != pins.keys() or any(files.get(p) != pins[p] for p in wanted)):
        raise ValueError("Missing or changed pinned evidence")
    issues = []
    data = dict(stream(head, wanted, issues, files, registry=registry, listing=listing))
    if issues or data.keys() != wanted:
        raise ValueError(f"Unverified indexed evidence: {sorted(wanted - data.keys() | set(issues))}")
    return data
