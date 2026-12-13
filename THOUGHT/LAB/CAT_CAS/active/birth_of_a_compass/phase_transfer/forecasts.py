"""Test whether one-step predictions preserve control and audit repeat probabilities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from math import gcd
import numpy as np

from basis import (ARITY, BOXES, COVER, EDGES, EVERY, HOME, check, decision, exact, family,
                   prices, seal, solve, source_hashes)

PROFILE = np.array([[int(v in w) for v in range(8)] for w in BOXES], dtype=np.int64)


def project(state):
    weights = np.array([1 << n if n >= 0 else 0 for n in state], dtype=np.int64)
    z = int(weights.sum())
    first = weights @ ARITY
    second = weights @ (ARITY**2)
    # Probability of no compatible endpoint, scaled by 2*Z.
    absent = 2*z-3*first+second
    possible = EVERY
    for e, count in enumerate(absent):
        check(count >= 0, "Negative mass")
        if count == 0:
            possible &= COVER[e]
    check(possible == sum(1 << i for i, n in enumerate(state) if n >= 0), "Support lost")
    return dict(mass=z, partial=first.tolist(), repeat=second.tolist(),
                full=(weights @ PROFILE).tolist(), survivors=possible.bit_count())


def ratio(xs):
    unit = gcd(*xs)
    return tuple(x//unit for x in xs)


def contrast(h, k, e):
    left, right = project(exact(h)), project(exact(k))
    return dict(edge=e, histories=[dict(prefix=p, predictions=f, offer=prices(p, e),
                                       waits=[prices(p[:i], x) for i, x in enumerate(p)])
                                   for p, f in ((h, left), (k, right))])


def run(write=False):
    s = solve()
    results, example = [], None
    for t in range(6):
        seen, pairs = defaultdict(list), {}
        live = equal = flips = 0
        for h in combinations_with_replacement(range(12), t):
            if any(decision(s, h[:i], e) for i, e in enumerate(h)):
                continue
            live += 1
            state = exact(h)
            x = project(state)
            key = ratio(x["partial"])
            signature = ratio(x["partial"]+x["repeat"])
            check(pairs.setdefault(signature, state) == state, "Repeated predictions collided")
            for k in seen[key]:
                equal += 1
                for e in range(12):
                    if decision(s, h, e) == decision(s, k, e):
                        continue
                    a, b = prices(h, e), prices(k, e)
                    if (a["take"]-a["wait"])*(b["take"]-b["wait"]) >= 0:
                        continue
                    flips += 1
                    if example is None and ratio(x["full"]) == ratio(project(exact(k))["full"]):
                        example = contrast(h, k, e)
            seen[key].append(h)
        results.append(dict(t=t, sorted_unspent=live, equal_pairs=equal,
                            strict_reversals=flips, two_step=len(pairs)))
    check(example, "No forecast witness")
    rows = example["histories"]
    a, b = [row["predictions"] for row in rows]
    check(all(a[k] == b[k] for k in ("mass", "partial", "full", "survivors"))
          and a["repeat"] != b["repeat"], "Wrong signature")
    check(all(r["wait"] > r["take"] for row in rows for r in row["waits"]), "Early resolution")
    rec = dict(hashes=source_hashes(HOME, ["book.json", "forecasts.py"]), scan=results,
               witness=example)
    seal("forecasts.json", rec, write)
    print("One-step tests", results[-1], flush=True)
    return rec
