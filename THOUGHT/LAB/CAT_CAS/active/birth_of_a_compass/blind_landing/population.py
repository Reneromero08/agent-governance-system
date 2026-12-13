"""Verify the motion grammar, population partitions and reading law by full word counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from fractions import Fraction
from itertools import combinations, islice, product
from math import comb

import numpy as np

from landing_source import HOME, check, seal, source_hashes
from motion import (ACTIONS, ADJ, CLOCKS, DIRECTION, FIXED, ID, KEYS, NEXT, adaptive_path,
                    available, mask, matching, partition)
from detector import DEN, DISTINCT, SAME
from apparatus import ring
from link_source import graphs


def channel():
    # Count actual sensor products on all 22 x 22 named pairs.
    totals = np.zeros((22, 22), dtype=np.int64)
    singles = np.zeros(22, dtype=np.int64)
    words = combinations(range(22), 8)
    seen = 0
    while block := list(islice(words, 4096)):
        rates = np.full((len(block), 22), 2, dtype=np.int64)
        rates[np.arange(len(block))[:, None], np.array(block)] = 30
        totals += rates.T @ rates
        singles += rates.sum(axis=0)
        seen += len(block)
    check(seen == comb(22, 8), "Subsets")
    norm = seen*67**2
    for i, j in product(range(22), repeat=2):
        hh, first, last = int(totals[i, j]), int(singles[i])*67, int(singles[j])*67
        actual = [norm-first-last+hh, last-hh, first-hh, hh]
        expect = SAME if i == j else DISTINCT
        check(first*11 == last*11 == 2*norm, "One sensor")
        check(all(a*DEN == b*norm for a, b in zip(actual, expect)), "Sensor law")
    check(min(SAME+DISTINCT) > 0 and sum(SAME) == sum(DISTINCT) == DEN, "Support")
    check(Fraction(SAME[3]-DISTINCT[3], DEN) == Fraction(8*14*28**2, 22*21*67**2),
          "Covariance")
    return dict(words=seen, same=SAME, distinct=DISTINCT, denominator=DEN)


def grammar():
    check(len(set(NEXT)) == len(CLOCKS) == 44 and len(KEYS) == 22, "Motion family")
    check(set(map(tuple, ADJ.reshape(22, -1))) == set(map(tuple, graphs().T)), "Parent family")
    check(np.all(np.bincount(ID) == 2), "Two orientations")
    names = set()
    for k in range(44):
        r = ring(k)
        step = tuple(r[(r.index(i)+1) % 22] for i in range(22))
        c = NEXT.index(step)
        names.add(c)
        for q in ACTIONS:
            lag, i, ref = q
            check((r[(r.index(i)+lag) % 22] == ref) == bool(mask(q)[c]), "Landing")
    check(len(names) == 44, "Apparatus coverage")
    check(len(ACTIONS) == 726 and len(available((0, 1, 2))[0]) == 125, "Grammar coverage")
    check({q for q in ACTIONS if q[0] == 1 and any(mask(q))} ==
          {matching(i, j) for i, j in product(range(11), repeat=2)}, "Bipartite tests")
    check({mask(q) for q in ACTIONS if q[0] == 2 and any(mask(q))} ==
          {mask(DIRECTION), tuple(1-v for v in mask(DIRECTION))}, "Two-tick tests")
    groups = {}
    for delays in ((0,), (1,), (2,), (1, 2)):
        classes = partition(available(delays)[0])
        sizes = sorted(set(len({int(ID[c]) for c in cl}) for cl in classes))
        groups[str(delays)] = [len(classes), sizes]
    check(list(groups.values()) == [[1, [22]], [22, [2]], [2, [22]], [44, [1]]],
          "Identification")
    check(len(set(FIXED)) == 15 and len(partition(FIXED)) == 44, "Fixed panel")
    paths = []
    for c in range(44):
        qs = adaptive_path(c)
        check([v for v in partition(qs) if c in v] == [[c]], "Adaptive panel")
        for j in range(len(qs)):
            live = next(v for v in partition(qs[:j]) if c in v)
            check(all(adaptive_path(i)[:j+1] == qs[:j+1] for i in live), "Noncausal policy")
        paths.append(len(qs))
    check(max(paths) == 12, "Adaptive depth")
    return dict(queries=len(ACTIONS), masks=len(available((0, 1, 2))[0]),
                groups=groups, panel=FIXED, paths=paths)


def run(write=False):
    out = dict(hashes=source_hashes(HOME, ["population.py", "frozen.json"]),
               motion=grammar(), law=channel())
    seal("population.json", out, write)
    print("Population", out["motion"]["groups"], out["law"]["words"], flush=True)
    return out
