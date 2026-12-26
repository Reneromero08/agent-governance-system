"""Target-side experiments. No access to forecasts, FormalGen or predictor code."""
from fractions import Fraction
from hashlib import shake_256
from itertools import combinations
from pathlib import Path
import sys

from .questions import COMPASS, DICT, PIN, require, key, load, wire


def residents(jobs, destination):
    from _tools import holo_history as h
    destination.mkdir()
    runs, roots = [], {}
    full, blocks, read_bytes = 0, 0, 0
    with h.reader(h.holo_native.registry()["readers"]) as native:
        for job in jobs:
            group = tuple(job["layout"])
            tokens = [shake_256(wire([group, k])).digest(128) for k in range(18)]
            if group not in roots:
                batch = []
                for j, slot in enumerate(group):
                    file = destination / f"array{len(roots)}-{j}.holo"
                    require(not file.exists() and not file.is_symlink(), "fresh resident required")
                    # Independent circular schedule: six base and twelve intermediate modes.
                    modes = [i for i in range(6) if slot in range(i,24,6)]
                    modes += [6+i for i in range(12) if slot in (i, i+12)]
                    with native(file, 1, 1798270554000000000, shake_256(wire([group, j])).digest(16),
                                bytes(16), episodes=[], compress_codec=0) as d:
                        for mode in modes:
                            d.put_slot("probe", str(mode), tokens[mode], compress=False)
                        rec = d.commit(note="transfer")
                    batch.append((file, rec["super_root_sha256"]))
                    stat = file.stat()
                    full += stat.st_size
                    blocks += stat.st_blocks * 512
                roots[group] = batch
            seen = []
            for j in job["keep"]:
                file, pin = roots[group][j]
                d, info = native.mount(file, full_audit=True)
                with d:
                    require(info["commit_id"] == pin and info["full_audit"], "resident mismatch")
                    contents = {}
                    for owner, k in d.slots:
                        payload = d.get_slot(owner, k)
                        require(payload == tokens[int(k)], "wrong recovered bytes")
                        contents[int(k)] = payload
                    seen.append(contents)
                read_bytes += file.stat().st_size
            # Zero state and independent single changes. Each nonzero word
            # represents a distinguishable slot identity in the returned set.
            rows = [[0]*len(seen)] + [[m+1 if m in s else 0 for s in seen] for m in job["request"]]
            success = all(any(m in s for s in seen) for m in job["request"])
            runs.append(dict(label="yes" if success else "no", readings=rows, answers=list(range(len(rows)))))
    return runs, dict(files=len(roots)*24, file_bytes=full, allocated=blocks, reads=read_bytes,
                      mounts=sum(len(j["keep"]) for j in jobs), trusted_bytes=32*24*len(roots))


def sensor(jobs):
    original = sys.path.copy()
    sys.path.insert(0, str(COMPASS))
    try:
        import compass_world as w
    finally:
        sys.path[:] = original
    require(Path(w.__file__).resolve() == COMPASS/"compass_world.py", "sensor path")
    audit = w.Audit()
    runs = []
    for job in jobs:
        observed, truth, buckets = [], [], {}
        for s in range(w.N):
            case = w.Case(tuple(job["routes"]), s, job["state"])
            raw = w.panel(audit, case)
            answer = int(w.witness_values(case)[job["pair"]])
            buckets.setdefault(raw, set()).add(answer)
            observed.append(list(map(int, raw)))
            truth.append(answer)
        success = all(len(v) == 1 for v in buckets.values())
        runs.append(dict(label="yes" if success else "no", readings=observed, answers=truth))
    require(audit.pre.digest() == audit.post.digest(), "tape return")
    return runs, dict(calls=audit.calls, moves=audit.moves, state_digest=audit.pre.hexdigest(),
                      disturbed=audit.disturbed, frames=len(jobs)*w.N)


def instrument(panel, jobs):
    """Exact rational boxes using the published 68-fractional-bit instrument."""
    require(key(DICT.read_bytes()) == PIN, "dictionary drift")
    table = load(DICT)[panel[:-3]]
    scale = 1 << 68
    results = []
    for job in jobs:
        mixtures = [{a:101} for a in range(7)]
        for (a, b), w in zip(combinations(range(7), 2), job["weights"], strict=True):
            mixtures.append({a:w, b:101-w})
        rows, boxes = [], []
        radius = Fraction(1, job["noise_den"])
        for weights in mixtures:
            r = []
            for axis in job["axes"]:
                for part in range(2):
                    r.append(sum(table[axis][i][part]*mass for i, mass in weights.items()))
            rows.append(r)
            center = [Fraction(t, 101*scale) for t in r]
            boxes.append([(v-radius, v+radius) for v in center])
        collide = any(all(max(l1,l2) <= min(h1,h2) for (l1,h1),(l2,h2) in zip(a,b))
                      for a,b in combinations(boxes, 2))
        labels = [tuple(sorted(w)) for w in mixtures]
        require(len(set(labels)) == 28, "different supports required")
        results.append(dict(label="no" if collide else "yes", readings=rows, answers=list(range(28))))
    return results, dict(dictionary_bytes=DICT.stat().st_size, precision=68, supports=28*len(jobs),
                         complex_readings=28*sum(len(j["axes"]) for j in jobs))


def execute(panel, jobs, dest):
    if panel == "resident24":
        return residents(jobs, dest)
    if panel == "compass384":
        return sensor(jobs)
    return instrument(panel, jobs)
