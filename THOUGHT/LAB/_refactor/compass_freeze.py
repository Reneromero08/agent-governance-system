"""Check named Compass dependencies against the commit candidate or a Git tree.

Run from THOUGHT/LAB with python3 -B -m _refactor.compass_freeze --staged.
Verify hashes from Git blobs only. Report inferred, unpinned imports separately.
"""
import argparse
import ast
import json
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from CAT_CAS._lib.compass_measurements import COMPASS, EXTERNAL, LIB, is_record
from CAT_CAS._lib.compass_paths import physical, recorded
from CAT_CAS._lib.compass_store import Measurements
from . import repo_graph as graph


# The V15.1 and V16 kernel records stored basenames for these imports.
# Keep each lookup local to the declaring directory and the exact producer.
BRIDGE = COMPASS / "neon_compass_aids/knowability_bridge"
BRIDGE_ALIASES = {}
for experiment, producer, filenames in (
    ("audit_v15_1", "v11_modular_core", ("plugin_factored_neural_patch.c",)),
    ("audit_v15_1", "", ("unite_4pillars_grand_v15_1.py",)),
    ("v16", "", ("compass_wall3_linear_s2m_50pct_clean_results.json",
                 "compass_wall3_sub2m_and_10ary_tree_results.json",
                 "unite_4pillars_closed_loop_v2.py", "unite_4pillars_grand_v3.py",
                 "holo_qemu_unified_4pillar_vm_v10.c")),
    ("v16", "v11_modular_core", ("plugin_factored_neural_patch.c", "plugin_wall4_gf2_probsat.c",
                                 "v11_legacy_ops.c", "v11_core_registry.c")),
    ("v16", "audit_v15_1", ("regression.py", "guarded_regression_receipt.json",
                            "hardening_receipt.json", "guarded_feedback_receipt.json", "guarded_feedback.py")),
):
    for filename in filenames:
        BRIDGE_ALIASES[BRIDGE / experiment, filename] = BRIDGE / producer / filename


TAPE_LIBRARIES = ("beliefs", "generation", "measurements", "panels", "replay")
TAPES = {COMPASS / name / "tape.json" for name in (
    "anonymous_memory", "asking_for_help", "challenge_memory", "commitment_distance",
    "future_questions", "steering_inquiry", "timing_inquiry",
)}


class FrozenMeasurements(Measurements):
    """Extend the Git verifier without changing the reader pinned by the tapes."""

    def _pin(self, path, digest, parent=None):
        if parent is not None and path.parent == parent.parent:
            path = BRIDGE_ALIASES.get((parent.parent, path.name), path)
        super()._pin(path, digest, parent)

    def record(self, path, digest=None):
        data = super().record(path, digest)
        if path in TAPES:
            libraries = data.get("libraries")
            if not isinstance(libraries, dict) or not set(TAPE_LIBRARIES) <= libraries.keys():
                raise ValueError(f"Incomplete library pins in {path}")
            for key, sha in libraries.items():
                if not key.isidentifier():
                    raise ValueError(f"Invalid library name in {path}")
                self._pin(LIB / f"compass_{key}.py", sha, path)
        return data


def staged():
    raw = graph.git("diff", "--cached", "--no-renames", "--diff-filter=AMT", "--name-only",
                    "-z", "--", str(graph.LAB / COMPASS))
    paths = (Path(os.fsdecode(p)).relative_to(graph.LAB) for p in raw.split(b"\0") if p)
    return [p for p in paths if is_record(p)]


def inventory(revision):
    """Snapshot stage zero or a single resolved tree. Exclude links and submodules."""
    roots = [str(graph.LAB / p) for p in (COMPASS, LIB, *sorted(EXTERNAL))]
    if revision is None:
        raw = graph.git("ls-files", "--stage", "-z", "--", *roots)
    else:
        tree = graph.git("rev-parse", "--verify", "--end-of-options", revision + "^{tree}").strip()
        raw = graph.git("ls-tree", "-rz", tree.decode("ascii"), "--", *roots)
    blobs = {}
    for row in raw.split(b"\0"):
        if not row:
            continue
        fields, name = row.split(b"\t", 1)
        mode, second, third = fields.split()
        if mode not in (b"100644", b"100755") or (revision is None and third != b"0"):
            continue
        path = Path(os.fsdecode(name)).relative_to(graph.LAB)
        blobs[path] = (second if revision is None else third).decode("ascii")
    return blobs


def dirty_scripts():
    raw = graph.git("ls-files", "-z", "--modified", "--others", "--exclude-standard",
                    "--", str(graph.LAB / COMPASS), str(graph.LAB / LIB))
    return {Path(os.fsdecode(p)).relative_to(graph.LAB) for p in raw.split(b"\0") if p.endswith(b".py")}


def import_targets(blobs, dirty, read):
    """Parse each script once per snapshot. Each record still checks its own pins."""
    files = {p for p in blobs if p.suffix == ".py"} | dirty
    resolver = graph.impact.ScriptImports(files, graph.ROOT / graph.LAB,
                                          read=lambda p: read(p) if p in blobs else b"")

    @cache
    def targets(source):
        try:
            tree = ast.parse(read(source), filename=str(source))
        except (SyntaxError, ValueError):
            return None
        return tuple(resolver.targets(source, tree))
    return targets


def import_warnings(pins, blobs, dirty, read, *, targets=None):
    """Use staged Python bodies. A possible import cannot establish what ran."""
    suspect = dirty - pins.keys()
    if not suspect:
        return
    if targets is None:
        targets = import_targets(blobs, dirty, read)
    pending = {p for p in pins if p.suffix == ".py"}
    seen = set()
    while pending:
        source = pending.pop()
        seen.add(source)
        edges = targets(source)
        if edges is None:
            yield f"Could not inspect imports of {source}"
            continue
        for target, line, _ in edges:
            if target in suspect:
                state = "unstaged" if target in blobs else "untracked"
                yield f"{source}:{line} may import {state} {target} without a recorded hash"
            if target in blobs and target not in seen:
                pending.add(target)


# FormalGen 2a610d8c3 replaced certification envelopes in place. These
# exact parents still bind the original bytes. Never substitute a new digest.
RESEALED = {
    "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/hidden_41/corollary.json": {
        "revision": "8e0708cc77d58213993f0fe5a815e052bbe3ff50",
        "root_sha256": "967a97ea05f6437a8186bd048f5994f114d6f849cc3b2167c4e38f99fdbfdbd4",
        "certified": {
            "evidence_lower.json": "d3deab791a184499d3849076c1db04362b26d97748cac2002528bc6d7a98437f",
            "evidence_upper.json": "d0581bb67485017591238186b9832682afef970eb6dab7afc1c784e51f59a196"
        }
    },
    "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/t200_locks.json": {
        "revision": "535994eb251a3b73c6c3247b0b8cd11f69a0565d",
        "root_sha256": "7392d0a9945625e779ddfe0a0c7dafd7713bee3f13b799c0d260649f5d43524d",
        "certified": {
            "evidence_difference.json": "4df1a8bfaae2ab3e139ccf075180c61b3a19b4b64df41c6d16c63f2f1c5ed11e",
            "evidence_inversion.json": "26d634f0473c4e8e704b4f222dae7f25941d80b6d9091efb8c02951d059660e7"
        }
    }
}


def historical_reader(root, read, restored):
    rule = RESEALED.get(root.as_posix())
    if not rule or sha256(read(root)).hexdigest() != rule["root_sha256"]:
        return read

    def original(path):
        live = read(path)
        if path.parent != root.parent or path.name not in rule["certified"]:
            return live
        if sha256(live).hexdigest() != rule["certified"][path.name]:
            return live  # The ordinary pin check still applies.
        old = graph.git("show", f'{rule["revision"]}:THOUGHT/LAB/{path}')
        before, after = json.loads(old), json.loads(live)
        for key in ("receipt", "formalgen_certification"):
            before.pop(key)
            after.pop(key)
        if before != after:
            raise ValueError(f"Measurement changed in reseal: {path}")
        restored.add(path)
        return old  # Measurements checks the original hash and nested pins.

    return original


def check(roots, revision=None):
    if not roots:
        return True
    blobs = inventory(revision)
    # A revision has one layout. Never fall back from a missing moved input
    # to a stale flat copy, and never resolve a staged pin from the worktree.
    grouped = any(p.is_relative_to(COMPASS / "studies") for p in blobs)
    label = revision or "Git index"
    dirty = dirty_scripts() if revision is None else set()

    @cache
    def read(path):
        if grouped:
            path = physical(path)
        if path not in blobs:
            raise ValueError(f"Missing regular file in {label}: {path}")
        return graph.git("cat-file", "blob", blobs[path])

    passed = True
    warnings = set()
    targets = import_targets(blobs, dirty, read) if dirty else None
    for root in roots:
        try:
            if not is_record(root) or ".." in root.parts:
                raise ValueError(f"Expected a Lab-relative Compass record: {root}")
            if grouped:
                if root in blobs and physical(root) != root:
                    raise ValueError(f"Duplicate flat study in {label}: {root}")
                root = recorded(root)
            restored = set()
            inputs = FrozenMeasurements(historical_reader(root, read, restored))
            inputs.record(root, sha256(read(root)).hexdigest())
            inputs.verify()
            if restored:
                print(f"[compass] Historical receipts verified for {root}: {len(restored)} resealed inputs")
            if len(inputs.pins) == 1:
                print(f"[compass] SKIP {root}: no recognized file fields")
                continue
            sources = {physical(p): h for p, h in inputs.pins.items()} if grouped else inputs.pins
            warnings.update(import_warnings(sources, blobs, dirty, read, targets=targets))
            print(f"[compass] OK {label} {root}: {len(inputs.pins) - 1} pinned inputs")
        except (KeyError, TypeError, ValueError) as error:
            passed = False
            print(f"[compass] FAIL {label} {root}: {error}", file=sys.stderr)
    for message in sorted(warnings):
        print(f"[compass] WARNING {message}", file=sys.stderr)
    return passed


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check newly staged records by default")
    mode.add_argument("--revision", metavar="COMMIT", help="check explicit records at this revision")
    cli.add_argument("records", nargs="*", type=Path, help="Lab-relative record paths")
    args = cli.parse_args(argv)
    if args.revision is not None and not args.records:
        cli.error("--revision requires a record path")
    try:
        return int(not check(args.records or staged(), args.revision))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"[compass] Could not read Git snapshot: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
