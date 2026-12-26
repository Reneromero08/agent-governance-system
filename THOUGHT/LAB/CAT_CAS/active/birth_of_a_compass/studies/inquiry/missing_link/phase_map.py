"""Check the transported action names and read out the posterior of the offset.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import Counter
from fractions import Fraction

import numpy as np

from link_source import (UNIT, bits, canonical, check, graphs, read, rows)
from anonymous_fit import PAIRS, components
from two_queries import stencil


def transport():
    # Read only the anonymous two-tick fit and its predicted family.
    tests = {e: i for i, e in enumerate(PAIRS)}
    incidence = graphs()
    full = [r for r in rows("../hidden_order/predictions.jsonl") if r["size"] == 131072]
    check(len(full) == len({(r["setting"], r["chart"]) for r in full}) == 32, "Panel")
    for r in full:
        a, b = components(r["tasks"]["two"]["edges"])
        check(len(a) == len(b) == 11, "Two cycles")
        proposed = [tests[tuple(sorted((i, j)))] for i in a for j in b]
        worlds = [sorted(proposed[k] for k in np.flatnonzero(col)) for col in incidence.T]
        check(sorted(worlds) == sorted(r["family"]), "Candidate orders")
        # Apply every possible public test in the names of this chart.
        tags = np.array([[edge in w for w in worlds] for edge in proposed])
        check(np.array_equal(tags, incidence), "Action relabeling")
    # Also check reflection/rotation of the warm record. Mapping the A
    # coordinates of every question must permute whole graphs together.
    maps = set()
    for h in range(2048):
        k, j, d = canonical(h)
        mapping = tuple((j+d*i) % 11 for i in range(11))
        check(tuple(bits(h)[i] for i in mapping) == bits(k), "Rotated record")
        maps.add(mapping)
    family = set(map(tuple, incidence.T))
    for mapping in maps:
        rotated = incidence.reshape(11, 11, 22)[list(mapping), :, :].reshape(121, 22)
        check(set(map(tuple, rotated.T)) == family, "Rotated family")
    return len(full), len(maps)


def offset():
    g = graphs()
    between = g[:11]*g[11:22]
    check(np.all(between.sum(axis=0) == 1), "Unique midpoint")
    j = between.argmax(axis=0)
    check(np.array_equal(j, np.arange(22) % 11), "Offset names")
    dist = {}
    for answer in ("", "0", "1", "10", "11"):
        weights = np.ones(22, dtype=np.int64)
        for b, row in zip(answer, g[66:68]):
            weights *= np.where(row == int(b), 9, 1)
        check(np.all(weights > 0) and np.array_equal(weights[:11], weights[11:]),
              "Posterior direction symmetry")
        dist[answer] = weights[:11].tolist()
    yes = g[66] == 1
    check(set(zip(j[yes], g[67][yes])) == {(5, 0), (6, 1)}, "Midpoint alternatives")
    return dist


def examine():
    charts, maps = transport()
    report = read("stopping.json")
    records = {r["h"]: r for r in rows("stopping.jsonl")}
    count = {r["h"]: r["multiplicity"] for r in rows("trees.jsonl")}
    grand = report["path_weight"]
    stats = Counter()
    for h, r in records.items():
        w = stencil(h)
        starts = r["all_first"]
        # Exploratory control. Allow any reading but only the direct
        # maxima of the two-question stencil if opening with a link.
        direct = max([0]+[v for k, v in starts if k < 22 or w[k//11-2] == max(w)])
        sensor = max([0]+[v for k, v in starts if k < 22])
        gap = r["feedback"]-direct
        check(gap >= 0 and r["feedback"] == r["restricted"], "Indirect comparator")
        strict = r["feedback"] > r["stopping"]
        check(strict == (r["feedback"] > sensor), "Rerouting and first kind")
        stats["strict"] += int(strict)
        stats["strict_records"] += count[h]*strict
        stats["direct_loss"] += count[h]*gap
        stats["direct_mass"] += count[h]*r["weight"]*(gap > 0)
        stats["direct_classes"] += int(gap > 0)
    ex = records[3]
    check(ex["best_first"] == [88] and ex["best_two_links"] == [22, 33, 88], "Opposite link")
    check(ex["selected"] == [88, [0, 0, [22, 0, 1]], [89, [5, 0, 1], [6, 0, 1]]], "Routing")
    check(len(ex["all_first"]) == 23, "First-action coverage")
    return dict(charts=charts, rotations=maps, offset=offset(), totals=dict(stats),
                example_starts=ex["all_first"],
                probability_direct_loss=str(Fraction(stats["direct_mass"], grand)),
                direct_loss=str(Fraction(stats["direct_loss"], grand*UNIT)))
