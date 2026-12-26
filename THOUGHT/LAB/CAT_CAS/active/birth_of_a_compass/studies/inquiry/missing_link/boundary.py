"""Find every two-purchase sign boundary and test compression across budgets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from collections import defaultdict
from fractions import Fraction

import numpy as np

from link_source import (HOME, MAIN, SETTING, UNIT, bits, check, graphs, rows, seal, source_hashes)
from edge_moments import likelihood
from shape_certificate import describe
from two_queries import corners, single, stencil
import phase_map

LOCK = {"stopping.json": "bacd9f15ad96b8d4b8d15a575f1e01854dfdda6cc897948afb41a0d7d2fbe981"}


def attainable():
    # Rotate the position read to B0. Count its warm hit neighbors
    # directly in each graph and then in each link's four graphs.
    g = graphs()
    warm = np.asarray([bits(h) for h in range(2048)])
    counts = warm @ g[::11, :]
    check(np.all(counts.sum(axis=1) == 4*warm.sum(axis=1)), "All graphs")
    grid = (counts @ g.T).reshape(2048, 11, 11)
    i, j = np.indices((11, 11))
    w = np.asarray([stencil(h) for h in range(2048)])
    check(np.array_equal(grid, w[:, (i-j) % 11]+w[:, (i+j) % 11]), "Stencil")
    check(np.array_equal(grid.max(axis=(1, 2)), 2*w.max(axis=1)), "Direct optimum")
    return [sorted(set(grid[warm.sum(axis=1) == m].ravel().tolist())) for m in range(12)]


def endpoints():
    certificates, breaks = [], []
    for m, attainable_t in enumerate(attainable()):
        perfect, blind = [corners(m, a, d)[0] for a, d in ((0, 1), (1, 2))]
        _, coefs = single(m)
        check(len(attainable_t) == 1 or coefs[1][1] > 0, "Increasing hit score")
        for t in attainable_t:
            (u, v), (w, x) = perfect[t]
            check(max(u, v, w, u+v, w+x) <= 0 and blind[t] == (
                (u+v, u+v), (w+x, w+x)), "Any endpoint except double positive")
            if x > 0:
                breaks.append((Fraction(x, x-w), m, t))
            certificates.append([m, t, u, v, w, x])
    q, m, t = max(breaks)
    check(sum(r == q for r, _, _ in breaks) == 1 and 0 < q < Fraction(1, 2), "Last cutoff")
    return dict(pairs=certificates, cutoff=str(q), cutoff_at=[m, t],
                breaks=[[i, j, str(r)] for r, i, j in sorted(breaks)])


def price(h, q, fee):
    # Both positive answers are necessary. Once committed, query
    # the instrument less likely to succeed and stop on failure.
    m = h.bit_count()
    n = single(m)[0]
    t = 2*max(stencil(h))
    signed = corners(m, q.numerator, q.denominator)[0][t][1][1]
    reward = Fraction(196*max(0, signed), 22*n*67*q.denominator*8978)
    high = likelihood(SETTING, m, 0, 0, 1)
    p = Fraction(2*n+28*high, 67*n)
    r = (4+14*q)/22
    return max(0, reward-fee*(1+min(p, r))), p, r


def profiles():
    data = defaultdict(lambda: defaultdict(dict))
    checked = 0
    for record in rows("trees.jsonl"):
        h = record["h"]
        key = describe(h)[0]
        for plan in record["policies"]:
            cap, fee = plan["cap"], plan["fee"]
            value = Fraction(plan["net"], record["weight"]*UNIT)
            if cap == 2:
                exact, p, r = price(h, Fraction(1, 10), Fraction(fee, UNIT))
                check(value == exact, "Two-purchase formula")
                if exact and fee and p != r:
                    check((plan["tree"][0] == 0) == (p < r), "First instrument")
                checked += 1
            if fee in (0, MAIN):
                data[cap, fee][key].setdefault(value, h)
    result = []
    for (cap, fee), tab in sorted(data.items()):
        splits = [dict(key=k, witnesses=[[h, str(v)] for v, h in z.items()])
                  for k, z in tab.items() if len(z) > 1]
        check(len(tab) == 26, "Parent profiles")
        result.append(dict(cap=cap, fee=fee, split=splits,
                           refinements=sum(map(len, tab.values()))))
    return dict(tested=checked, comparisons=result)


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Stopped comparisons")
    out = dict(hashes=source_hashes(HOME, [*LOCK, "boundary.py", "phase_map.py"]),
               **endpoints(), **profiles(), **phase_map.examine())
    seal("boundary.json", out, write)
    print("Endpoint pairs", len(out["pairs"]), "last error cutoff", out["cutoff"],
          "at", out["cutoff_at"], "charts", out["charts"], flush=True)
    return out
