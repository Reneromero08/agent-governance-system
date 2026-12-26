"""Reviewed external uses of Lab files. Graph queries never open a sibling repository."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from _refactor.local_paths import local_path


LAB = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Consumer:
    project: str
    revision: str
    driver: str
    source: str
    source_sha: str
    target: str
    digest: str
    lab_revision: str

    @property
    def label(self):
        return f"{self.project}@{self.revision[:9]} {self.driver}"


OP253 = Consumer(
    "Neo3000", "10ec5f2f9eec80640d8d3d90acd8dbd6a40a9d4e", "tools/eigen253/grouped.py",
    "_refactor/handoffs/NEO-20261226095131.md",
    "5da083f3d6361ab3b188672a70ed14692f55f9413550383c1c42518734eb1916",
    "_lib/experiments/blind.py", "59cc52865734239b556944f19f963daa4683d81ee7f5fba827f344b1ef413796",
    "c3a0be7358ef7e64f2d6bb5af9a2fa99a7858032")
CONSUMERS = (OP253,)
OP253_PINS = {
    "grouped.py": "b9301796a0131c4aa9e0dacf7545b9ed1fb6339f12e5a2cf147c239befaf53eb",
    "groups.json": "3fdd174a699cd27fe75b54f0d21cb9b908de2253d0a209052d6107f9395d859f",
    "evidence/outcome.json": "6c459be111fcb36ccb3fdfcd36892a86e329d916d88b53819ee076545f7e8ff8",
}


def holds(wanted):
    # The dependency survives missing receipts, a modified target and offline storage.
    return [(c.target, c.label) for c in CONSUMERS if c.target in wanted]


def links(files, issues):
    for c in CONSUMERS:
        changed = [name for name, pin in ((c.source, c.source_sha), (c.target, c.digest))
                   if files.get(name) != pin]
        if changed:
            issues.extend(changed)
        yield dict(path=c.source, target=c.target, line=1, name=c.label, revision=c.revision,
                   lab_revision=c.lab_revision, sha256=c.digest, source_sha=c.source_sha,
                   kind="consumer pin mismatch or absent" if changed else "registered external pin")


def _read(root, revision, name):
    if root.resolve(strict=True) != root or (root / ".git").resolve(strict=True) != root / ".git":
        raise ValueError("Expected direct Git repository")
    return subprocess.check_output(
        ["git", "--no-replace-objects", "--no-optional-locks", "--git-dir", str(root / ".git"),
         "cat-file", "blob", revision + ":" + name], env={"PATH": "/usr/bin:/bin", "GIT_NO_LAZY_FETCH": "1"})


def verify_op253():
    """Explicit local object replay only. Never import or run the other project's code."""
    c = OP253
    for name, pin in ((c.target, c.digest), (c.source, c.source_sha)):
        if sha256(local_path(LAB, name).read_bytes()).hexdigest() != pin:
            raise ValueError("Lab checkout drift: " + name)
    original = _read(LAB.parents[1], c.lab_revision, "THOUGHT/LAB/" + c.target)
    if sha256(original).hexdigest() != c.digest:
        raise ValueError("Historical Lab input mismatch")
    data = {}
    for name, pin in OP253_PINS.items():
        blob = _read(LAB.parents[2] / c.project, c.revision, "tools/eigen253/" + name)
        if sha256(blob).hexdigest() != pin:
            raise ValueError("OP253 evidence changed: " + name)
        data[name] = blob
    if json.loads(data["groups.json"])["scorer"] != c.digest:
        raise ValueError("OP253 names a different scorer")
    return data


if __name__ == "__main__":
    verify_op253()
    print(OP253.label, "verified against", OP253.target, OP253.digest)
