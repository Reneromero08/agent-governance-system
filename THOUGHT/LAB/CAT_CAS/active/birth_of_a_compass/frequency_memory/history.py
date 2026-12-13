"""Bind the earlier experiment and index possible edge sets under action permutations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
import numpy as np

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"buying_stability"
sys.path.insert(1, str(OLD))
from possibilities import (COMPASS, LAB, Measurements, check, encode, source_hashes)
from edges import (COVER, EDGES, EVERY, POPS, POS, WITH, bounds, mixed, states)
from one_purchase import HORIZON, setup, total

PINS = {
    "PROTOCOL.md": "43819c0113a729abe9079d52b99151f4ee38b7b00fd2a81c01bf4f575a591997",
    "../buying_stability/SHA256SUMS": "8d27d3454082734a5196234d35d7e25b953f97a2dacf2ee07961d7ce1ef21948",
    "../buying_stability/proofs.json": "dccd99bb2e96b4a91a816cb7e59d2b5266cc767f6943238bc5320945f92ac9ef",
    "../buying_stability/one_purchase.json": "a345c8d5a36fe062c2d34dddd935e5a52f8e9a694026dee81233660b004b5cdf",
    "../buying_stability/edge_check.json": "b14d128d53ce12cbcd7b7b7778332c9398a669af2fe6967de56a17fa97cf0cff"
}


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def seal(name, data, write=False):
    raw = encode(data)
    path = HOME/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "Different record "+name)


def verify():
    check(source_hashes(HOME, PINS) == PINS, "Different input")
    graph = Measurements()
    graph.record(COMPASS/OLD.name/"proofs.json", PINS["../buying_stability/proofs.json"])
    graph.verify()
    for record in (OLD/"SHA256SUMS").read_text().splitlines():
        code, name = record.split("  ")
        check(digest(OLD/name) == code, "Different predecessor "+name)
    return graph


def symmetry(axes):
    vertices = [sum(bit for i, bit in enumerate(axes) if x >> i & 1) for x in range(8)]
    p = tuple(EDGES.index(tuple(sorted((vertices[a], vertices[b])))) for a, b in EDGES)
    q = tuple(POPS.index({vertices[x] for x in w}) for w in POPS)
    check(len(set(p)) == 12 and len(set(q)) == 70, "Not bijective")
    for w, u in enumerate(q):
        check(POS >> w & 1 == POS >> u & 1, "Different target")
        for e, f in enumerate(p):
            check({vertices[x] for x in POPS[w].intersection(EDGES[e])}
                  == POPS[u].intersection(EDGES[f]), "Different observation")
    return p, q


SYMMETRIES = [symmetry(p) for p in permutations([1, 2, 4])]
ORBIT = [sorted({q[w] for p, q in SYMMETRIES}) for w in range(70)]
MASKS = [m for size in range(13) for m in combinations(range(12), size)]
ARITY = np.array([[len(w.intersection(e)) for e in EDGES] for w in POPS], dtype=np.int16)


@cache
def canonical(m):
    # Lexicographically smallest set, first permutation in ties.
    return min(((tuple(sorted(p[e] for e in m)), p) for p, q in SYMMETRIES), key=lambda x: x[0])


@cache
def family(m):
    s = EVERY
    for e in m:
        s &= COVER[e]
    return s


@cache
def worlds(m):
    s = family(m)
    return np.array([w for w in range(70) if s >> w & 1])


REPS = [m for m in MASKS if canonical(m)[0] == m]
ROW = dict(zip(states(), np.cumsum([0]+[s.bit_count() for s in states()[:-1]])))


@cache
def rows(m):
    return ROW[family(m)] + np.arange(len(worlds(m)))


@cache
def doubles(m):
    hits = ARITY[worlds(m)][:, m]
    check((hits > 0).all(), "Inconsistent family")
    return (hits-1).T.copy()


@cache
def transition(m, e):
    if e in m:
        return m, m.index(e)
    full = m+(e,)
    target, p = canonical(tuple(sorted(full)))
    return target, tuple(full.index(p.index(i)) for i in target)


def baseline():
    return read(OLD/"one_purchase.json")["counts"][str(HORIZON)]["by_world"]


def prepare():
    labels, edge, succ, certain, group, starts, receipt = setup()
    check(receipt == read(OLD/"one_purchase.json")["tape_receipt"], "Different event table")
    check(list(starts) == list(ROW.values()), "Ordering disagreement")
    for m in REPS:
        check(labels[rows(m)].tolist() == [sorted(POPS[w]) for w in worlds(m)], "Wrong slots")
    return edge, succ, certain.astype(np.int64), receipt
