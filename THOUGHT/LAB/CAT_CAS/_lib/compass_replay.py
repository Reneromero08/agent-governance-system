"""Read-only source and journal checks for Compass experiments.

FRAME: calibration. A frozen report digest anchors the input chain.
Historical paths remain data, never a module search path.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

from .compass_beliefs import Rules, SITES, visible


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def journal(rows):
    return b"".join((json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                     + "\n").encode("ascii") for row in rows)


def _source(home, name):
    """Accept canonical local or sibling paths inside the experiment family."""
    if not name or Path(name).is_absolute():
        raise ValueError(f"Invalid source path: {name}")
    path = Path(os.path.normpath(home / name))
    if (not path.is_relative_to(home.parent) or os.path.relpath(path, home) != name
            or path.resolve() != path or not path.is_file()):
        raise ValueError(f"Invalid or missing source: {name}")
    return path


def source_hashes(home, names, *, inherit=None):
    """Add local inputs to an optional (parent directory, verified hashes) pair."""
    home = Path(home).resolve()
    expected = {}
    if inherit is not None:
        parent, hashes = inherit
        parent = Path(parent).resolve()
        if parent.parent != home.parent or parent == home:
            raise ValueError("Expected a sibling experiment")
        for name, sha in hashes.items():
            if not isinstance(sha, str):
                raise ValueError(f"Invalid inherited digest: {name}")
            expected[os.path.relpath(_source(parent, name), home)] = sha
    for name in names:
        if name in expected:
            raise ValueError(f"Duplicate source: {name}")
        expected[name] = None
    result = {}
    for name, sha in expected.items():
        digest = sha256(_source(home, name).read_bytes()).hexdigest()
        if sha is not None and sha != digest:
            raise ValueError(f"Inherited source drift: {name}")
        result[name] = digest
    return result


class Evidence:
    """Check every input at first use and again after scoring."""

    def __init__(self, home):
        self.home = Path(home).resolve()
        self.pins = {}

    def read(self, name, sha):
        raw = _source(self.home, name).read_bytes()
        if sha256(raw).hexdigest() != sha or self.pins.setdefault(name, sha) != sha:
            raise ValueError(f"Evidence drift: {name}")
        return raw

    def sources(self, hashes):
        if not hashes:
            raise ValueError("Source list is empty")
        for name, sha in hashes.items():
            self.read(name, sha)

    def tape(self, sources):
        """Follow a pinned report's source map to the measured sensor rows."""
        self.sources(sources)
        tape = json.loads(self.read("tape.json", sources["tape.json"]))
        self.sources(tape["hashes"])
        return self.read("records.jsonl", tape["records"])

    def verify(self):
        self.sources(self.pins)

    def compare(self, name, actual):
        if actual != self.read(name, self.pins[name]):
            raise ValueError(f"Replay differs: {name}")


def ordered_rows(raw, order):
    """Reject missing, extra and reordered (stream, sensor) records."""
    for line, expected in zip(raw.splitlines(), order, strict=True):
        row = json.loads(line)
        if (row["s"], row["i"]) != expected:
            raise ValueError(f"Unexpected journal order at {expected}")
        yield row


def public_rules(zero, public):
    """Decode only the 48 public measurements of a recorded panel."""
    if len(zero) != 64 or not 0 <= public < (1 << 48):
        raise ValueError("Invalid recorded panel")
    return Rules(visible([256 - n if (public >> j) & 1 else n for j, n in enumerate(zero[:48])]))


def buyer(zero, truth):
    """Give one buyer a single observation from the fourth face."""
    spent = False

    def buy(site):
        nonlocal spent
        if spent or site not in SITES:
            raise ValueError("Expected exactly one purchase at a valid site")
        spent = True
        count = zero[48 + site]
        return 256 - count if (truth >> site) & 1 else count

    return buy
