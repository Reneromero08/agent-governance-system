"""Rebuild the lap tables by direct word counting and a product of site channels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from itertools import combinations
from math import comb

import numpy as np

from origin_source import HOME, check, read, rows, seal, source_hashes
from lap_law import INDEX, REP, WEIGHT, SIZE, emission, grouped, joint, rank
from partial_observer import Q, tables
from freeze_partial import trials
from trials_origin import diagnostic, labels

PIN = "4c354100af1c73196f97d634f3193c6b0a8937599b564d134f22811f65d398ce"


def masks():
    def rep(x):
        word = f"{x:011b}"
        return min(int((s+s)[k:k+11], 2) for s in (word, word[::-1]) for k in range(11))
    keys = list(map(rep, range(2048)))
    classes = sorted(set(keys))
    idx = np.array([classes.index(k) for k in keys])
    check(classes == REP and np.array_equal(idx, INDEX), "Shape indexing")
    return idx


def hidden(idx):
    # Split each literal word into two laps. For either parity, the
    # orientation and starting site have already been removed.
    word = np.fromiter((sum(1 << i for i in x) for x in combinations(range(22), 8)),
                       dtype=int)
    n = len(REP)
    x, y = idx[word % 2048], idx[word >> 11]
    aligned = np.bincount(n*x+x, minlength=n*n)
    opposite = np.bincount(n*x+y, minlength=n*n)
    return (aligned+opposite).reshape(n, n)


def channel(idx, r, t):
    span = 67**r
    p = [span-sum(comb(r, j)*a**j*(67-a)**(r-j) for j in range(t)) for a in (2, 30)]
    e = np.eye(len(REP), dtype=object)[idx]
    for k in range(11):
        step = 1 << k
        z = e.reshape(-1, 2, step, len(REP))
        diff = z[:, 1]-z[:, 0]
        lo = span*z[:, 0]
        z[:, 0], z[:, 1] = lo+p[0]*diff, lo+p[1]*diff
    return e[REP]


def check_laws(idx, h, r, t):
    e = channel(idx, r, t)
    check(np.array_equal(e[WEIGHT <= 8], emission(r, t, True)[0]), "Emissions")
    a, b, den = joint(r, t)
    z = e.T @ h.astype(object) @ e
    check(np.array_equal(z*comb(22, 8), a), "Direct word sum")
    marginal = a.sum(axis=1)
    check(np.array_equal(np.outer(marginal, marginal), den*b), "Independent law")
    return dict(rank=rank(a-b), count_rank=rank(grouped(a-b)), cells=a.size, repeats=r)


def factorization():
    a, c, b = tables()
    ca, cb = grouped(a), grouped(b)
    check(np.array_equal(ca, grouped(c)), "C/R count law")
    ix = np.ix_(WEIGHT, WEIGHT)
    check(np.array_equal(c*cb[ix], b*ca[ix]), "C/I shape law given counts")
    # Under I the conditional mean of R/C given counts is one.
    # Under C and R, I/C has mean one without conditioning.
    check(c.sum() == b.sum() == a.sum(), "Evidence mass")
    return dict(arrangement=rank(a-c), count=rank(c-b), combined=rank(a-b))


def evidence(idx, z, r, t, counts=False):
    marks = np.count_nonzero(z, axis=3) >= t
    raw = np.packbits(marks, axis=-1, bitorder="little")
    masks = raw[:, :, 0]+256*raw[:, :, 1].astype(int)
    return (marks.sum(axis=2) if counts else idx[masks]).tolist()


def two(cells, a, b):
    x = y = 1
    for k, (i, j) in enumerate(cells, 1):
        x *= a[i, j]
        y *= b[i, j]
        if x >= 100*y:
            return "R", k
        if y >= 100*x:
            return "I", k
    return "?", len(cells)


def three(cells, a, c, b):
    x = y = z = 1
    answer = "?"
    for k, (i, j) in enumerate(cells, 1):
        x, y, z = x*a[i, j], y*c[i, j], z*b[i, j]
        flags = (x >= 200*y, y >= 200*max(x, z), z >= 200*y)
        if any(flags):
            if sum(flags) == 1:
                answer = "RCI"[flags.index(True)]
            break
    m, n = (Q*v//(x+y+z) for v in (x, y))
    return answer, k, [m, n, Q-m-n]


def verify_paths(idx):
    n = 0
    a, c, b = tables()
    for row in rows("new_paths.jsonl"):
        data = trials(row["panel"], row["slot"])
        for paths, z in zip(row["paths"], data, strict=True):
            cells = evidence(idx, z, 12, 3)
            u, v = paths["two"], paths["three"]
            check(two(cells, a, b) == (u["answer"], u["time"]), "Two-model decision")
            check(three(cells, a, c, b) == (v["answer"], v["time"], v["weights"]),
                  "Three-model decision or forecast")
            n += 1
    # Independently test the bounded-precision comparisons against
    # full products, including every original single-read trajectory.
    qa, qb, _ = joint(1, 1)
    ca, cb = grouped(a), grouped(b)
    for row in rows("choices.jsonl"):
        p, s = row["panel"], row["slot"]
        for repeat in (1, 12):
            data = diagnostic(p, s, repeat)
            rng = np.random.default_rng([792365, p, s, repeat])
            mix = data["R"].copy()
            for k in range(len(mix)):
                mix[k, 1] = mix[k, 1, rng.permutation(11)]
            data["perm"] = mix
            for j, name in enumerate(labels(p, s)[1]):
                for key, r, t, u, v in (("single", 1, 1, qa, qb), ("shape", 12, 3, a, b),
                                         ("matched", 12, 3, ca, cb)):
                    if r != repeat:
                        continue
                    path = row["diagnosis"][key][j]
                    cells = evidence(idx, data[name], r, t, key == "matched")
                    check(two(cells, u, v) == (path["answer"], path["time"]), "Exact products")
                    n += 1
            check(row["diagnosis"]["matched"] == row["diagnosis"]["count"], "Count settings")
    return n


def run(write=False):
    check(source_hashes(HOME, ["partial_scores.json"])["partial_scores.json"] == PIN, "Scores")
    idx = masks()
    h = hidden(idx)
    records = [check_laws(idx, h, r, t) for r, t in ((1, 1), (12, 3))]
    result = dict(hashes=source_hashes(HOME, ["partial_scores.json", "audit_origin.py"]),
                  hidden=int(h.sum()), laws=records, ranks=factorization(), cases=verify_paths(idx))
    seal("audit.json", result, write)
    print("Verified", result["cases"], "sets of decisions against full products", flush=True)
    return result
