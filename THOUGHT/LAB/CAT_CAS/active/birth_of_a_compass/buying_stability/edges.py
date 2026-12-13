"""Enumerate reachable edge histories and test the single-observation limit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter
from itertools import combinations, product
import numpy as np

from audit_trials import EVERY, NEG, POPS, POS, WITH, family, mixed, space
from possibilities import HOME, borrow, check, digest, encode, seal, source_hashes

LOCK = {"renewal.json": "c22d76f6b6481a8ab39fb459b34c63a445511e95b542e0f49eb157a6da447862",
        "ONE_USE.md": "1b2682b2c99484f7609714ceb6fa6fca30b493f4faae01b16c20b8dd45d0aa63"}
EDGES = sorted((x, y) for x, y in combinations(range(8), 2) if (x ^ y).bit_count() == 1)
COVER = [WITH[a] | WITH[b] for a, b in EDGES]
EVEN = POPS.index({0, 3, 5, 6})
ODD = POPS.index({1, 2, 4, 7})


def incident(w):
    return {e for e, (x, y) in enumerate(EDGES) if x in w or y in w}


def covers_edges(w, u):
    return all(x ^ b in u for x in w-u for b in (1, 2, 4))


def bounds():
    check(all(mask >> EVEN & 1 and mask >> ODD & 1 for mask in COVER), "Parity")
    table, difficult = [], []
    for j, w in enumerate(POPS):
        signature = sorted(incident(w))
        survivors = EVERY
        for e in signature:
            survivors &= COVER[e]
        check(mixed(survivors), "Decided with pairs")
        for i, u in enumerate(POPS):
            check(bool(survivors >> i & 1) == covers_edges(w, u), "Neighbor criterion")
        useful = {x for x in w if not mixed(survivors & WITH[x])}
        check(useful, "No one-purchase certificate")
        best = 0.0
        for e in signature:
            endpoints = w.intersection(EDGES[e])
            best = max(best, len(endpoints & useful)/len(endpoints))
        if best < 1:
            check(best == .5 and len(useful) == 1, "Unexpected upper bound")
            x = next(iter(useful))
            check(w == {x, x ^ 1, x ^ 2, x ^ 4}, "Different neighbors")
            difficult.append(j)
        table.append(dict(support=sorted(w), signature=signature, helpful=sorted(useful),
                          best_conditional=best, remaining=survivors))
    check(len(difficult) == 3, "Unexpected difficult group")
    return table, difficult


def partial_geometry():
    faces = set()
    for pattern in product("01*", repeat=3):
        f = sum(1 << x for x in range(8) if all(s == "*" or x >> i & 1 == int(s)
                                                for i, s in enumerate(pattern)))
        if f.bit_count() >= 2:
            faces.add(f)
    direct, double = Counter(), []
    for r in sorted(space()[0]):
        for f in sorted(faces):
            s = r & family(f)
            if s and not mixed(s):
                check(not s & POS and f in (136, 160, 192), "Unexpected direct decision")
                direct[f] += 1
            if not mixed(s):
                continue
            for g in sorted(faces):
                if g <= f or not mixed(r & family(g)):
                    continue
                t = s & family(g)
                if t and not mixed(t):
                    known = [x for x, h in enumerate(WITH) if r & h == r]
                    check(t & POS and len(known) == 3 and (f & g).bit_count() == 1, "Unexpected pair")
                    double.append([known, f, g])
    check(sum(direct.values()) == 63 and len(double) == 30, "Unexpected edge collapse")
    return dict(single=direct, pairs=double)


def states():
    pool = {EVERY}
    for edge in COVER:
        pool.update({r & edge for r in pool})
    check(len(pool) == 3518 and all(map(mixed, pool)), "Incorrect edge state count")
    return sorted(pool, reverse=True)


def draws():
    # For each true population the twelve raw draws are equiprobable.
    # The second field is the local slot of the hidden vertex.
    events = np.asarray([[(EDGES.index(tuple(sorted((x, x ^ bit)))), i)
                          for i, x in enumerate(sorted(w)) for bit in (1, 2, 4)] for w in POPS],
                        dtype=np.uint8)
    check(events.shape == (70, 12, 2), "Different events")
    return borrow(events, 7600000000)


def report(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Changed plan")
    table, difficult = bounds()
    data = dict(hashes=source_hashes(HOME, [*LOCK, "edges.py"]), bounds=table, difficult=difficult,
                geometry=partial_geometry(), states=len(states()), edges=EDGES)
    seal("edges.json", encode(data), write)
    print("Pair-only ambiguity", data["states"], "families, difficult populations", difficult)
    return data
