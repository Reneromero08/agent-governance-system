"""Survey tracked Lab Python paths at a single revision without importing studies."""
import argparse
import ast
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import subprocess
import warnings

from . import holo_replay, impact, root_check
from .replay_audit import blobs

HOST = re.compile(r"^(?:[A-Za-z]:[\\/]|/home/[^/]+/|/run/media/[^/]+/)")


def findings(path, source):
    if not any(token in source for token in (b"__file__", b".git", b"/home/", b"/run/media/", b":/", b":\\")):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
        for line, _ in root_check.checks(source):
            yield line, "git-marker"
    names = {"__file__": impact.PREFIX / path}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            value = impact.path_value(stmt.value, names)
            names[key] = value
            if value is None or value.is_absolute():
                continue
            if key.strip("_") in ("LAB", "LAB_ROOT", "LAB_DIR") and value != impact.PREFIX:
                yield stmt.lineno, "lab-depth"
            if key.strip("_") in ("REPO_ROOT", "REPO") and value != Path():
                yield stmt.lineno, "repo-depth"
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and HOST.match(node.value):
            yield node.lineno, "host-literal"


def sources(head):
    rows = subprocess.check_output(["git", "ls-tree", "-rz", head, "--", "."], cwd=impact.LAB).split(b"\0")
    files = []
    for row in rows:
        if row.startswith((b"100644 ", b"100755 ")) and row.endswith(b".py"):
            meta, name = row.split(b"\t", 1)
            files.append((meta.split()[2].decode(), Path(os.fsdecode(name))))
    for start in range(0, len(files), 128):
        batch = files[start:start + 128]
        contents = blobs([oid for oid, _ in batch])
        for (_, path), (_, source) in zip(batch, contents, strict=True):
            yield path, source


def classify(path, source, routes):
    for line, kind in findings(path, source):
        if kind == "git-marker" and routes.get(path) == hashlib.sha256(source).hexdigest():
            kind = "git-marker-holo"
        yield line, kind


def recorded_markers(head, markers):
    """Report evidence matches without suppressing any root-search finding."""
    if not markers:
        return []
    args = ["git", "grep", "-IohFw"]
    for digest in sorted(set(markers.values())):
        args.extend(["-e", digest])
    args.extend([head, "--", "*.sha256", "*MANIFEST*.json", "*FREEZE*.json",
                 "*BINDING*.json", ":(exclude)_refactor/handoffs/**"])
    found = subprocess.run(args, cwd=impact.LAB, stdout=subprocess.PIPE)
    if found.returncode == 1:
        return []
    found.check_returncode()
    hits = set(found.stdout.decode("ascii").splitlines())
    return [path for path, digest in markers.items() if digest in hits]


def root_reviews():
    """Reviewed consequences only. A pin never exempts a root search."""
    reviews = {}
    for row in Path(__file__).with_name("root_reviews.tsv").read_text().splitlines():
        name, digest, impact_kind = row.split("\t")
        path = Path(name)
        if (path in reviews or path.is_absolute() or ".." in path.parts
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or impact_kind not in {"unused-value", "archive-default", "offline-inventory",
                                       "git-context", "child-cwd", "evidence-path"}):
            raise ValueError(f"Invalid root review for {name}")
        reviews[path] = (digest, impact_kind)
    return reviews


def root_impact(path, digest, reviews):
    pin, label = reviews.get(path, (None, None))
    return label if pin == digest else "unreviewed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=impact.LAB).decode().strip()
    counts = Counter()
    markers = {}
    routes = holo_replay.sources()
    print("Lab .git shadows upward searches:", (impact.LAB / ".git").exists())
    for path, source in sources(head):
        counts["files"] += 1
        try:
            rows = list(classify(path, source, routes))
        except (SyntaxError, ValueError) as error:
            rows = [(getattr(error, "lineno", 0), "unparsed")]
        counts.update({kind for _, kind in rows})
        if args.detail:
            for line, kind in rows:
                print(f"{path}:{line} {kind}")
                if kind == "git-marker":
                    markers[path] = hashlib.sha256(source).hexdigest()
    if markers:
        reviews = root_reviews()
        impacts = Counter()
        for path, digest in markers.items():
            label = root_impact(path, digest, reviews)
            impacts[label] += 1
            print(f"Root impact {label}  {path}")
        print("Root impact totals", dict(impacts))
    for path in recorded_markers(head, markers):
        print(f"Recorded source SHA-256 {markers[path]}  {path}")
    print(head, dict(counts))


if __name__ == "__main__":
    main()
