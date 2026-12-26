"""Verify nested Compass inputs, separating file bytes, history and Lean skeleton locks."""
from collections import Counter
from hashlib import file_digest
import json

from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes
from _refactor import evidence_links as links, repo_graph
from _refactor.local_paths import local_path


def verify():
    from FORMALGEN.formalgen.lean_certifier import extract_locked_skeleton

    root = lab_root()
    catalog = links.input_catalog(root.parents[1])
    history = json.loads(local_path(root, links.REGISTRY.relative_to(links.LAB)).read_bytes())["history"]
    counts = Counter()
    used = set()
    unresolved = []
    for relative, sha in catalog["files"].items():
        src = (links.COMPASS / relative).relative_to(links.LAB)
        raw = checked_bytes(local_path(root, src), sha)
        fields = links.coordinates(raw)["inputs"]
        for field, pin in links.input_fields(fields):
            used.add(pin)
            if pin in catalog["targets"]:
                counts["file"] += 1
            elif pin in catalog["skeletons"]:
                name, digest = catalog["skeletons"][pin]
                data = checked_bytes(local_path(root, name), digest)
                if extract_locked_skeleton(data.decode())[1] != pin:
                    raise ValueError(f"Changed lock at {relative} {field}")
                counts["skeleton"] += 1
            elif pin in catalog["history"]:
                name = catalog["history"][pin]
                match, = [r for r in history if r["record"] == str(src) and r["record_sha256"] == sha
                          and r["path"] == name and r["sha256"] == pin]
                if not links.historical(repo_graph.git, match["revision"], links.LAB / name, pin):
                    raise ValueError(f"Missing historical input at {relative} {field}")
                counts["history"] += 1
            elif field == "inputs/" + catalog["unresolved"][pin]:
                unresolved.append((relative, field, pin))
            else:
                raise ValueError(f"Unexpected input at {relative} {field}")
    for pin, name in catalog["targets"].items():
        with local_path(root, name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != pin:
                raise ValueError(f"Changed input {name}")
    groups = [catalog[k] for k in ("targets", "skeletons", "history", "unresolved")]
    if used != set().union(*groups) or len(used) != sum(map(len, groups)):
        raise ValueError("Uncovered or ambiguous inputs")
    return len(catalog["files"]), dict(counts), unresolved


if __name__ == "__main__":
    files, counts, unresolved = verify()
    print(files, "records", counts)
    for row in unresolved:
        print("UNRESOLVED", *row)
    if unresolved:
        raise SystemExit(1)
