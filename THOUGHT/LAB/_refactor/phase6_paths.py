"""Read-only Gate A inventory. Never import the adapter or authorize execution."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from _lib.env_paths import lab_root, repo_root
from CAT_CAS._lib.paths import resolve_path
from .local_paths import local_path

GATE = Path("CAT_CAS/active/small_wall_phase6/phase6b6/acquisition/gate_a")
MANIFESTS = {
    "adapter/GATE_A_EXECUTION_BUNDLE_MANIFEST.json":
        "9fda0730579383278ec88a5bf416ee3254216dc7927eaaa74ba5f162011cecca",
    "frequency_preparation/GATE_A_FREQUENCY_PREPARATION_BUNDLE_MANIFEST.json":
        "4f69274032534379fe961097b7ff93caeccde9b7916683326ba623c8bfc2fa5d",
}
PREFIX = "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/"


def check_entry(row):
    source = row["source_repository_path"]
    oid = row["git_blob_sha1"]
    if (not source.startswith(PREFIX) or ".." in Path(source).parts
            or not re.fullmatch("[0-9a-f]{40}", oid) or row["git_mode"] != "100644"):
        raise ValueError(f"Invalid source or blob for {source}")
    target = resolve_path(source.removeprefix("THOUGHT/LAB/CAT_CAS/"))
    relative = target.relative_to(lab_root() / "CAT_CAS/active/small_wall_phase6")
    disk = local_path(lab_root(), target.relative_to(lab_root()))
    data = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=repo_root())
    if len(data) != row["byte_size"] or sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Historical source mismatch for {relative}")
    return relative, "exact" if disk.read_bytes() == data else "historical-only"


def audit():
    for name, expected in MANIFESTS.items():
        raw = local_path(lab_root(), GATE / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unreviewed manifest change in {name}")
        for row in json.loads(raw)["files"]:
            yield check_entry(row)


if __name__ == "__main__":
    counts = Counter()
    for path, state in audit():
        counts[state] += 1
        if state != "exact":
            print(state, path)
    print("Historical source checks only", dict(counts))
