"""Attach original Git evidence to graph drift without forgiving a current mismatch."""
from collections import defaultdict
from pathlib import Path
import subprocess

from _lib.experiments import decode
from _refactor import replay_audit as replay
from _tools.lab_drift import blobs, PREFIX

FOLDER = "_refactor/replay_manifests/"


def review(db, head, files, issues):
    registered = {FOLDER + name + ".json": case for name, case in replay.CASES.items()}
    edges = defaultdict(list)
    for src, dst, digest, role, present, tracked in db.execute("""
        SELECT r.src,r.dst,r.sha,r.kind,f.sha,f.tracked FROM replays r
        LEFT JOIN files f ON f.path=r.dst WHERE instr(r.src,?)=1
    """, (PREFIX + FOLDER,)):
        edges[src[len(PREFIX):]].append((dst.removeprefix(PREFIX), digest, role, present, tracked))
    paths = registered.keys() | edges.keys() | {p for p in files if p.startswith(FOLDER) and p.endswith(".json")}
    manifests = dict(blobs(head, paths, issues, files))
    cache = {}
    for path in sorted(paths):
        case = registered.get(path)
        problem = ""
        try:
            if case is None or path not in manifests:
                raise ValueError("Unknown or absent indexed manifest")
            saved = decode(manifests[path])
            expected = sorted((p, sha, role) for role in replay.graph.REPLAY_GROUPS
                              for p, sha in saved[role].items())
            if expected != sorted(item[:3] for item in edges[path]):
                raise ValueError("Indexed pin set differs from saved manifest")
            count = replay.verify_history(case, saved, cache)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.CalledProcessError) as exc:
            if path not in issues:
                issues.append(path)
            problem = str(exc) or "Unverified manifest"
            count = 0
        base = dict(path=path, name=Path(path).stem, line=1, revision=case.revision if case else None,
                    verified_pins=count, error=problem)
        if problem:
            yield dict(base, target=path, kind="unverified history", role="manifest")
        for target, digest, role, current, tracked in edges[path]:
            if digest == current and tracked:
                continue
            status = "absent" if current is None else "draft" if not tracked else "changed"
            yield dict(base, target=target, role=role, expected=digest, current=current,
                       kind=status + " " + role, history_verified=not problem)
