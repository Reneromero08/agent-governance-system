"""Check the six pair readings and rebuild the confidence atlas from the sign cube.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

from world import INPUTS, MAPS, act, require
from atlas import PAIRS, dist, tails


def phi(x):
    return tuple(x[i]*x[j] for i, j in PAIRS)


def inner(x, y):
    return sum(a*b for a,b in zip(x, y, strict=True))


def induced(m):
    """The signed six-axis action on pair readings, with one-based axes."""
    out = []
    for i,j in PAIRS:
        p = tuple(sorted((abs(m[i])-1, abs(m[j])-1)))
        out.append((1 if m[i]*m[j] > 0 else -1)*(1+PAIRS.index(p)))
    return tuple(out)


def project(action, lifts):
    """Average each pair observable over changes of frame preserving the button."""
    group = [lifts[r] for r in MAPS if act(action,r) == act(r,action)]
    n = len(group)
    entries = [0]*36
    for op in group:
        for i,j in enumerate(op):
            entries[6*i+abs(j)-1] += 1 if j > 0 else -1
    # Verify symmetry and idempotence before identifying this average with
    # the posterior second moment. Uniform pair features have covariance I.
    rows = [entries[i:i+6] for i in range(0,36,6)]
    for i, j in product(range(6), repeat=2):
        require(rows[i][j] == rows[j][i] and inner(rows[i], rows[j]) == n*rows[i][j],
                "Invalid pair projector")
    votes = Counter(F(n+abs(inner(rows[0], phi(x))), 2*n) for x in INPUTS)
    return dist(votes), tuple(F(z,n) for z in entries)


def check(atlas):
    edges = [(x,y) for x,y in combinations(INPUTS,2) if inner(x,y) == 2]
    require(len(edges) == 32 and len(INPUTS) == 16, "Wrong cube")
    lifts = {m: induced(m) for m in MAPS}
    require(len(lifts) == 384 and len(set(lifts.values())) == 192, "Wrong symmetry count")
    require(all(lifts[m] == lifts[tuple(-i for i in m)] for m in MAPS), "Central inversion")
    for m, lift in lifts.items():
        require(all(inner(act(m,x), act(m,y)) == 2 for x,y in edges), "Broken edge")
        require(all(act(lift, phi(x)) == phi(act(m,x)) for x in INPUTS), "Noncommuting map")
    groups = defaultdict(set)
    for x in INPUTS:
        groups[prod(x)].add(phi(x))
    require([len(groups[s]) for s in (-1,1)] == [4,4], "Missing sign classes")
    for points in groups.values():
        require(all(sum(axis) == 0 for axis in zip(*points, strict=True)), "Off center")
        require(all(inner(x,y) == (6 if x == y else -2) for x,y in product(points,repeat=2)),
                "Irregular tetrahedron")
    require(all(inner(x,y) == 0 for x,y in product(groups[-1], groups[1])), "Nonorthogonal")
    shadow = {x[:3] for side in groups.values() for x in side}
    require(shadow == set(product((-1,1),repeat=3)), "Incomplete cube projection")
    diagonals = {tuple(sorted((x[:3], y[:3]))) for side in groups.values()
                 for x,y in combinations(side,2)}
    require(len(diagonals) == 12 and all(inner(x,y) == -1 for x,y in diagonals),
            "Projected edges must be face diagonals")
    for button, predicted in atlas.items():
        h, matrix = project(button,lifts)
        require((h, matrix) == (predicted.hist, predicted.matrix), "Projection mismatch")
    return dict(vertices=len(INPUTS), edges=len(edges), symmetries=len(lifts),
                pair_actions=len(set(lifts.values())), paired_vertices=len(set(map(phi,INPUTS))),
                shadow_vertices=len(shadow), shadow_diagonals=len(diagonals),
                pair_order=[[i+1,j+1] for i,j in PAIRS],
                tetrahedra={str(k):sorted(v) for k,v in groups.items()},
                gram=dict(self_dot=6, same_parity=-2, opposite_parity=0),
                confidence_profiles=len({tails(p.hist) for p in atlas.values()}),
                matched_curves_and_matrices=len(atlas))
