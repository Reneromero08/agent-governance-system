"""Enumerate compatible one-step graphs and price partial disclosure on complete words.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from fractions import Fraction
from math import comb

import numpy as np

from order_source import HOME, check, seal, source_hashes

LOCK = {
    "ANCHORS.md": "f89f0d56f92d9de986977fce92aed20d6d9b76b8f618b388ca24eeadade263c0",
    "score.json": "a67ecc1f483223743f64d8350dc1f6338a119c4feefc9b90a417b2f2a17ec3ed",
}


def graphs():
    # Fix A0 and its step-two traversal. Every remaining freedom
    # is the initial B position and the direction on that cycle.
    for sign in (1, -1):
        for initial in range(11):
            w = np.zeros((11, 11), dtype=np.int64)
            for i in range(11):
                w[i, (initial+sign*i) % 11] = 1
                w[i, (initial+sign*(i-1)) % 11] = 1
            yield w


def families():
    all_graphs = list(graphs())
    check(len(set(w.tobytes() for w in all_graphs)) == 22 and
          np.all(sum(all_graphs) == 4), "Incomplete family")
    single = [w for w in all_graphs if w[0, 0]]
    both = [w for w in single if w[0, 10]]
    two = [w for w in both if w[1, 0] and w[1, 1]]
    groups = dict(none=all_graphs, edge=single, neighbors=both, full=two)
    check(list(map(len, groups.values())) == [22, 4, 2, 1], "Unexpected counts")
    # Verify these counts for each possible disclosure and check
    # symmetry by rotating and reflecting the B labels.
    for w in all_graphs:
        a = [z for z in all_graphs if np.array_equal(z[0], w[0])]
        b = [z for z in a if np.array_equal(z[1], w[1])]
        check(len(a) == 2 and len(b) == 1, "Disclosure classes")
        for group, key in ((a, "neighbors"), (b, "full")):
            m, target = sum(group), sum(groups[key])
            check(any(np.array_equal(np.roll(m[:, ::sign], offset, axis=1), target)
                      for sign in (1, -1) for offset in range(11)), "Disclosure symmetry")
    for j in range(11):
        m = sum(w for w in all_graphs if w[0, j])
        check(np.array_equal(np.roll(m, -j, axis=1), sum(single)), "Edge symmetry")
    return {k: sum(group) for k, group in groups.items()}


def full_values(w):
    # W stores how many possible one-step clocks include each edge.
    mult = int(w.sum())//22
    x = (np.arange(2048)[:, None] >> np.arange(11)) & 1
    density = x.sum(axis=1)
    population = buy = net = tied = 0
    for s in range(9):
        left, right = x[density == s], x[density == 8-s]
        high_high = (left @ w) @ right.T
        g = 11*high_high-32*mult
        if mult == 22:
            check(np.all(g == -2*(s-4)**2*mult), "Passive identity")
        population += g.size
        buy += int((g > 0).sum())
        tied += int((g == 0).sum())
        net += int(np.maximum(g, 0).sum())
    check(population == comb(22, 8), "Word count")
    value = Fraction(196*net, 8978*mult*population)
    return dict(graphs=mult, weights=w.tolist(), words=population, favorable=buy,
                ties=tied, exact=str(value), value=float(value))


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Calibration or anchor change")
    cases = {k: full_values(w) for k, w in families().items()}
    out = dict(hashes=source_hashes(HOME, [*LOCK, "lifts.py"]), cases=cases)
    seal("lifts.json", out, write)
    print("Complete-word values", {k: v["value"] for k, v in cases.items()}, flush=True)
    return out
