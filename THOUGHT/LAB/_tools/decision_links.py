"""Replay the indexed research register. This view grants no promotion authority."""
from collections import Counter
from pathlib import PurePosixPath
import re

from _tools import research_gate as gate


def pinned(head, files, paths, *, registry=False):
    if not paths and not registry:
        return {}
    args = [gate.REGISTRY] if registry else sorted(paths)
    if sum(len(s.encode()) + 1 for s in args) >= 64000:
        args = ["."]
    listing = gate.git("ls-tree", "-r", "-z", head, "--", *args)
    ids = gate.entries(listing, staged=False, names=None if registry else paths)
    if ids.keys() != paths:
        raise ValueError("registry differs from the indexed file set")
    pool = gate.blobs(gate.LAB, ids)
    for name, oid in ids.items():
        if gate.digest(pool[oid]) != files.get(name):
            raise ValueError(f"missing or stale indexed research input: {name}")
    return {name: pool[oid] for name, oid in ids.items()}


def replay(records, evidence):
    rows = []
    latest = gate.evaluate(records, records, evidence.__getitem__, decisions=rows)
    closed = {}
    for row in rows:
        key = row["name"]
        stem = f"{gate.REGISTRY}/{key}."
        plan = stem + "plan.json"
        source = next(stem + k + ".json" for k in ("result", "stop", "plan")
                      if stem + k + ".json" in records)
        kind = gate.EVENT.fullmatch(source)[2]
        data = gate.decode(records[source])
        row.update(path=source, line=1, kind=kind, current=latest[key.split("/")[0]][0] == key,
                   target=plan if plan in records else "", prior=closed.get(row["previous"]),
                   evidence=data["evidence"] if kind == "result" else None,
                   note=data.get("limits") if kind == "result" else data.get("evidence"))
        closed[key] = source
    return rows


def links(head, files, scope=None):
    if not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", head):
        raise ValueError("full indexed commit required")
    paths = {p for p in files if p.startswith(gate.REGISTRY + "/")}
    records = pinned(head, files, paths, registry=True)
    rows = replay(records, pinned(head, files, gate.evidence_paths(records)))
    if not scope:
        return rows
    root = PurePosixPath(scope.removeprefix("THOUGHT/LAB/"))
    if root.is_absolute() or ".." in root.parts:
        raise ValueError("expected a Lab path or lane")
    return [row for row in rows if any(row[k] and PurePosixPath(row[k]).is_relative_to(root)
                                       for k in ("path", "target", "evidence", "scope", "name", "prior"))]


def edges(rows, prefix):
    for row in rows:
        for field, role in (("target", "plan"), ("prior", "successor"), ("evidence", "evidence")):
            if row[field] and row[field] != row["path"]:
                state = "current" if row["current"] else "superseded"
                count = len(row["comparisons"])
                yield (prefix + row["path"], prefix + row[field], "decision", role, 0,
                       f"{row['name']} {row['status']} ({state}, paired holdouts={count})")


def display(report, limit):
    rows = report["inventory"]
    counts = Counter(row["status"] for row in rows)
    yield (f"Decisions at {report['head'][:9]} | {len(rows)} studies | "
           + " | ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    yield "Snapshot replay only. Run the live research gate before tuning."
    for row in sorted(rows, key=lambda r: (not r["current"], r["name"]))[:limit]:
        state = "current" if row["current"] else "superseded"
        yield f"{row['name']} {row['status']} ({state}) | {row['scope']}"
        if row["reasons"]:
            yield f"  {len(row['reasons'])} reasons | {row['reasons'][0][:155]}"
