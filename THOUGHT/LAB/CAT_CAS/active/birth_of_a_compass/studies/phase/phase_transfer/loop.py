"""Look for opposite strict actions after eight extra visits to different edges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from itertools import combinations

from basis import (EDGES, HOME, decision, check, exact, family, index, prices, seal, solve, source_hashes)
from rays import emit


def inspect(h, e):
    early = [prices(h[:i], x) for i, x in enumerate(h)]
    check(all(r["take"] < r["wait"] for r in early), "Spent before offer")
    return dict(prefix=h, earlier=early, offer=prices(h, e))


def run(write=False):
    result = solve()
    n, different, strict = 0, 0, 0
    witness = None
    for a, b in combinations(range(12), 2):
        x, y = (a,)*9+(b,), (b,)*9+(a,)
        u, left = emit(tuple(EDGES), x)
        v, right = emit(tuple(EDGES), y)
        check(left == right and family(x) == family(y), "Did not close")
        check((u, v) == (exact(x), exact(y)), "Wrong receiver evidence")
        unspent = all(not decision(result, h[:i], e) for h in (x, y) for i, e in enumerate(h))
        for e in range(12):
            n += 1
            if decision(result, x, e) == decision(result, y, e):
                continue
            different += 1
            p, q = prices(x, e), prices(y, e)
            if not unspent or (p["take"]-p["wait"])*(q["take"]-q["wait"]) >= 0:
                continue
            strict += 1
            if witness is None:
                witness = dict(edge=e, a=inspect(x, e), b=inspect(y, e),
                               rays=left, survivors=family(x).bit_count(),
                               unequal=sum(i != j for i, j in zip(u, v)),
                               powers_a=u, powers_b=v)
    check(witness and n == 792, "No strict witness or incomplete search")
    rec = dict(hashes=source_hashes(HOME, ["rays.json", "loop.py"]), compared=n,
               different=different, strict_reachable=strict, witness=witness)
    seal("loop.json", rec, write)
    print("Matched final rays", n, different, strict, witness["a"]["offer"], witness["b"]["offer"])
    return rec
