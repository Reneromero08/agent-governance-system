"""Generate hidden coordinate panels and independently price each ordering.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache
from itertools import product, permutations
from math import prod
from random import Random

from planner import check
from shells import Loan, anonymous, bench


def points(sizes, fill="axes", seed=0):
    if fill == "full":
        return list(product(*(range(k) for k in sizes)))
    n = len(sizes)
    base = [tuple(v if i == j else 0 for i in range(n))
            for j in range(n) for v in range(1, sizes[j])]
    if fill == "axes":
        return base
    rng = Random(seed)
    extra = set()
    goal = min(prod(sizes)-len(base), int(fill))
    while len(extra) < goal:
        point = tuple(rng.randrange(k) for k in sizes)
        if point not in base:
            extra.add(point)
    return base+sorted(extra)


def generate(sizes, edges, members):
    """Index the hidden observer set first. A directed edge gives full support."""
    r, n = len(sizes), len(sizes)+len(members)
    table = [[3 if p == i else 4 for i in range(n)] for p in range(n)]
    for p, k in enumerate(sizes):
        for i, j in edges:
            if j == p:
                table[p][i] = (1 << (k+2))-4
        for i, coords in enumerate(members, r):
            table[p][i] = 4 << coords[p]
    return table


@cache
def enumerate_widths(k, f):
    # Inspect the available binary strings at each width separately.
    c = 2*f+2
    b = h = None
    while b is None or h is None:
        if b is None and sum(f < x.bit_count() < c-f for x in range(1 << c)) >= k:
            b = c
        if h is None and sum(x >> (c-f-1) == 0 for x in range(1 << c)) >= k:
            h = c
        c += 1
    # Each axis contains k-1 distinct ordinary witnesses. If d are low,
    # the k-1-d others each pay at least one extra copy.
    for price, limited in [(b, False), (h, True)]:
        for width in range(2*f+1, price):
            cap = sum(f < x.bit_count() < width-f for x in range(1 << width))
            if limited:
                cap = min(cap, 1 << (width-f-1))
            check(width+max(0, k-1-cap) >= price, ("Cheaper axis", k, f, width))
    return b, h


def independent(sizes, edges, f):
    """Build an elimination order from scratch. Charge a blocked first choice."""
    r = len(sizes)
    width = [enumerate_widths(k, f) for k in sizes]
    incoming = [sum(1 << i for i, j in edges if j == p) for p in range(r)]

    @cache
    def cheapest(left):
        if not left:
            return 0
        return min(width[p][bool(incoming[p] & left)]+cheapest(left ^ (1 << p))
                   for p in range(r) if left >> p & 1)
    result = cheapest((1 << r)-1)
    cheapest.cache_clear()
    return result, sum(b for b, _ in width)


def arcs(n, bits):
    return {(i, j) for m, (i, j) in enumerate(permutations(range(n), 2)) if bits >> m & 1}


def degree(n, edges):
    return tuple(sorted((sum(i == p for i, j in edges), sum(j == p for i, j in edges))
                        for p in range(n)))
