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
    "evidence/blind-choices.json": "83218ea439832b8f830014c928756d866e3df0904811820055a653e6099add39",
    "evidence/blind-draw.json": "9d0da63653fe51f48f6df90e31de40bc93f159f8201e17bc9f1d8fa37043be81",
    "evidence/blind-products.json": "1d994adc1027e3ef0dfff88cf5dc0deae7c7491fc86b6a84d3d445b70cfcaa76",
    "evidence/blind-score.json": "8f98e646fc03ff9a6e2b179230a0993da665c531c7a2119ec57d85ab199696a3",
    "evidence/public-choices.json": "9ad1a3b9ebf920e4408e2beaebac89c54f78b1fe8fe584f5d3dd65e8c2116182",
    "evidence/public-draw.json": "c5017c92d7e469c436b0dd31aec264ebd81ea01b69f310f2a15417eb73588822",
    "evidence/public-products.json": "010fcd6198eadf24837f2581fab48f88cdd29c66a58a355a2366d4e32174ce59",
    "evidence/public-score.json": "fe952d0894a4f1fa709587004b7a6a71cc5d3f0824877f79958a0d10d1ca5bf4",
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
        extra = {}
        if c == OP253 and "_tools/op253_replay.py" in files and "_lib/experiments/decisions.py" in files:
            extra = dict(replay="_tools/op253_replay.py", companion="_lib/experiments/decisions.py",
                         inputs=OP253_PINS, reuse="python -B -m _tools.op253_replay (local object replay)")
        yield dict(path=c.source, target=c.target, line=1, name=c.label, revision=c.revision, **extra,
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
