"""Check named Compass dependencies against the commit candidate or a Git tree.

Run from THOUGHT/LAB with python3 -B -m _refactor.compass_freeze --staged.
Verify hashes from Git blobs only. Report inferred, unpinned imports separately.
"""
import argparse
import ast
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from CAT_CAS._lib.compass_measurements import COMPASS, EXTERNAL, LIB, Measurements, is_record
from . import repo_graph as graph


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


def import_warnings(pins, blobs, dirty, read):
    """Use staged Python bodies. A possible import cannot establish what ran."""
    suspect = dirty - pins.keys()
    if not suspect:
        return
    files = {p for p in blobs if p.suffix == ".py"} | suspect
    resolver = graph.impact.ScriptImports(files, graph.ROOT / graph.LAB,
                                          read=lambda p: read(p) if p in blobs else b"")
    pending = {p for p in pins if p.suffix == ".py"}
    seen = set()
    while pending:
        source = pending.pop()
        seen.add(source)
        try:
            tree = ast.parse(read(source), filename=str(source))
        except (SyntaxError, ValueError):
            yield f"Could not inspect imports of {source}"
            continue
        for target, line, _ in resolver.targets(source, tree):
            if target in suspect:
                state = "unstaged" if target in blobs else "untracked"
                yield f"{source}:{line} may import {state} {target} without a recorded hash"
            if target in blobs and target not in seen:
                pending.add(target)


def check(roots, revision=None):
    if not roots:
        return True
    blobs = inventory(revision)
    label = revision or "Git index"
    dirty = dirty_scripts() if revision is None else set()

    @cache
    def read(path):
        if path not in blobs:
            raise ValueError(f"Missing regular file in {label}: {path}")
        return graph.git("cat-file", "blob", blobs[path])

    passed = True
    warnings = set()
    for root in roots:
        try:
            if not is_record(root) or ".." in root.parts:
                raise ValueError(f"Expected a Lab-relative Compass record: {root}")
            inputs = Measurements(read)
            inputs.record(root, sha256(read(root)).hexdigest())
            inputs.verify()
            if len(inputs.pins) == 1:
                print(f"[compass] SKIP {root}: no recognized file fields")
                continue
            warnings.update(import_warnings(inputs.pins, blobs, dirty, read))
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
