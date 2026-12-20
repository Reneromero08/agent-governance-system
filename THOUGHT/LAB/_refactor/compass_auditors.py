"""Resolve Compass verification pins against local Git without checking out code."""
import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
BASE = "CAT_CAS/active/birth_of_a_compass"
AUDITOR = "formalgen/lean_certifier.py"
PROOF_REV = "c73aa346a05231fbbff236255417b0bbb25bca75"
CASES = ("asking_for_help", "anonymous_memory", "steering_inquiry")


def git(*args, data=None):
    return subprocess.check_output(["git", *args], cwd=LAB, input=data)


def unique_keys(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def pins(record):
    found = {}

    def walk(node):
        if isinstance(node, list):
            for child in node:
                walk(child)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key.startswith("THOUGHT/LAB/FORMALGEN/") and key.endswith(".py") and isinstance(value, dict):
                    key = key.removeprefix("THOUGHT/LAB/FORMALGEN/")
                    value = value.get("sha256")
                if key in ("auditor", "formalgen"):
                    key = AUDITOR
                if key == "cli.py" or key.startswith("formalgen/") and key.endswith(".py"):
                    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                        raise ValueError(f"invalid pin for {key}")
                    if found.setdefault(key, value) != value:
                        raise ValueError(f"conflicting pins for {key}")
                else:
                    walk(value)

    walk(record)
    if AUDITOR not in found:
        raise ValueError("missing auditor")
    return found


def tree(rev):
    files = {}
    for row in git("ls-tree", "-r", rev, "--", "FORMALGEN/formalgen", "FORMALGEN/cli.py").decode().splitlines():
        meta, path = row.split("\t", 1)
        mode, kind, oid = meta.split()
        if path.endswith(".py") and kind == "blob" and mode in ("100644", "100755"):
            files[path.removeprefix("FORMALGEN/")] = oid
    return files


def hashes(ids):
    raw = git("cat-file", "--batch", data="".join(oid + "\n" for oid in ids).encode())
    result = {}
    pos = 0
    for expected in ids:
        end = raw.index(b"\n", pos)
        oid, kind, size = raw[pos:end].decode().split()
        if oid != expected or kind != "blob":
            raise ValueError("unexpected Git object")
        pos = end + 1 + int(size)
        result[oid] = hashlib.sha256(raw[end + 1:pos]).hexdigest()
        pos += 1
    return result


def catalog(head):
    revisions = git("log", "--format=%H", head, "--", "FORMALGEN/formalgen", "FORMALGEN/cli.py")
    trees = {rev: tree(rev) for rev in revisions.decode().splitlines()}
    digests = hashes(sorted({oid for files in trees.values() for oid in files.values()}))
    return {rev: {p: digests[o] for p, o in files.items()} for rev, files in trees.items()}


def matches(required, versions):
    return [rev for rev, files in versions.items()
            if all(files.get(p) == h for p, h in required.items())]


def proof_modules():
    # Only this reviewed package and these three cases are executable.
    files = tree(PROOF_REV)
    digest = hashes([files[AUDITOR]])[files[AUDITOR]]
    for case in CASES:
        path = f"{BASE}/{case}/proofs.json"
        raw = (LAB / path).read_bytes()
        if raw != git("show", f"{PROOF_REV}:THOUGHT/LAB/{path}") or pins(json.loads(raw, object_pairs_hook=unique_keys))[AUDITOR] != digest:
            raise ValueError(f"proof record mismatch: {path}")
    for path, oid in files.items():
        if re.fullmatch(r"formalgen/\w+\.py", path):
            yield f"FORMALGEN/{path} {oid}"


def audit(detail=False):
    head = git("rev-parse", "HEAD").decode().strip()
    versions = catalog(head)
    counts = Counter()
    pattern = '"(auditor|formalgen|(THOUGHT/LAB/FORMALGEN/)?formalgen/lean_certifier[.]py)"[[:space:]]*:'
    paths = git("grep", "-IlzE", pattern, head, "--", BASE + "/*.json")
    for item in paths.decode().strip("\0").split("\0"):
        path = item.removeprefix(head + ":")
        try:
            raw = git("show", f"{head}:THOUGHT/LAB/{path}")
            required = pins(json.loads(raw, object_pairs_hook=unique_keys))
            candidates = matches(required, versions)
            if not candidates:
                raise ValueError("no matching revision")
        except ValueError as error:
            counts["unresolved"] += 1
            print(path, error)
            continue
        counts["auditor_only" if len(required) == 1 else "multi_pin"] += 1
        if detail:
            print(path, len(required), *candidates)
    print(dict(counts))
    return int(bool(counts["unresolved"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--proof-modules", action="store_true")
    args = parser.parse_args()
    if args.proof_modules:
        print(*proof_modules(), sep="\n")
    else:
        raise SystemExit(audit(args.detail))
