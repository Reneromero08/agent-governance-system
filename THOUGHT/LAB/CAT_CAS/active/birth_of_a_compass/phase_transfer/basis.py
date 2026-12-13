"""Bind the earlier uniform game and provide reference choices for the evaluator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np

HOME = Path(__file__).resolve().parent
OLD = HOME.parent/"frequency_memory"
sys.path.insert(1, str(OLD))
from history import (ARITY, COMPASS, COVER, EDGES, EVERY, HORIZON, LAB, MASKS, Measurements,
                     POPS, POS, WITH, canonical, check, encode, family, mixed, prepare, rows,
                     source_hashes, worlds)
from histograms import Layer, likelihood, live, splits
from optimum import BITS, decision, locate, offers
from possibilities import borrow

PINS = {
    "PROTOCOL.md": "e0c51d882e38a6f250ccdf2dc3d911782104700dd0d36ce3422142c15abd6089",
    "../frequency_memory/SHA256SUMS": "394de1cae7342b8d176eae81bb1f368537b06c8dd23aa1c5c3ee02b80d7fc370",
    "../frequency_memory/proofs.json": "f465dc5f6d5de282e823021575d692b49823e5cf361fd82e3b5dfa9a3208d97b",
    "../frequency_memory/frequency.json": "65bc66cab0b7f30a6fe050ef9a55737ea30cacc9577a690e3e2410766e16cb91",
    "../frequency_memory/counters.json": "081d2e8fc8b7d1649513326cbc088613988a7cbdb9d824effcb4d83698e75460",
}
BOXES = tuple(combinations(range(8), 4))
check([set(w) for w in BOXES] == POPS, "Population order")


def read(name):
    return json.loads((HOME/name).read_bytes())


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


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
    graph.record(COMPASS/OLD.name/"proofs.json", PINS["../frequency_memory/proofs.json"])
    graph.verify()
    for entry in (OLD/"SHA256SUMS").read_text().splitlines():
        want, name = entry.split("  ")
        check(digest(OLD/name) == want, "Changed predecessor "+name)
    return graph


def challenges():
    a = read(OLD/"frequency.json")["witness"]["cases"]
    b = read(OLD/"counters.json")["witness"]["cases"]
    return [tuple(g[k]["prefix"]) for g in (a, b) for k in ("buy", "wait")]


def exact(prefix):
    # Independent reference from literal multiplicities. -1 means impossible.
    out = [0]*70
    for e in prefix:
        for w, a in enumerate(ARITY[:, e].tolist()):
            out[w] = -1 if not a or out[w] < 0 else out[w]+a-1
    return tuple(out)


def index(prefix):
    counts = Counter(prefix)
    m = tuple(sorted(counts))
    return locate(m, [counts[e] for e in m])


@cache
def solve():
    # Replay the pinned recursion, retaining all continuation counts
    # so a strict decision can be audited beyond the first ten draws.
    prepared = prepare()
    flags, values, tables = {}, {}, {}
    baseline = read(OLD/"frequency.json")
    for t, gain in offers(HORIZON, prepared):
        layer, trace = Layer(t), sha256()
        flags[t], values[t], tables[t] = {}, {}, {}
        for m in live(t):
            tables[t][m] = gain[rows(m)]
            buy = likelihood(t, m) @ tables[t][m]
            wait = np.zeros_like(buy)
            if t+1 < HORIZON:
                for e in range(12):
                    s, ids = layer.next(m, e)
                    wait[:, e] = values[t+1][s][ids]
            rule = (buy >= wait) @ BITS
            values[t][m] = np.maximum(buy, wait).sum(axis=1)
            flags[t][m] = rule
            trace.update(rule.astype("<u2").tobytes())
        check(trace.hexdigest() == baseline["policy_by_time"][t], "Different policy")
    check(values[0][()][0] == baseline["totals"]["frequency"]["all"], "Different value")
    return dict(flags=flags, tables=tables, values=values, tape=prepared[-1])


def prices(prefix, e):
    s = solve()
    t = len(prefix)
    c, p, j = index(prefix)
    L = likelihood(t, c)[j]
    take = int(L @ s["tables"][t][c][:, p[e]])
    keep = 0
    if t+1 < HORIZON:
        after, _, k = index(prefix+(e,))
        keep = int(s["values"][t+1][after][k])
    den = sum(1 << z for z in exact(prefix+(e,)) if z >= 0)*12**(19-t)
    check(0 <= min(take, keep) <= max(take, keep) <= den, "Bad prices")
    check(decision(s, prefix, e) == (take >= keep), "Mismatched price")
    return dict(take=take, wait=keep, paths=den)
