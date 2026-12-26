"""Reconstruct hull vertices, certify the facets and compare matched plans.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from atlas import (MAPS, IDS, LEVELS, combine, extremal, moments, pilot,
                   require, tails, vector_text)


def barycentric(point, simplex):
    """Solve for affine weights on an independent subset by rational elimination."""
    rows = [[*row, b] for row, b in zip(zip(*simplex, strict=True), point, strict=True)]
    k = len(simplex)
    rows.append([F(1)]*(k+1))
    for c in range(k):
        pivot = next((p for p in range(c, len(rows)) if rows[p][c]), None)
        if pivot is None:
            return None
        rows[c], rows[pivot] = rows[pivot], rows[c]
        rows[c] = [z/rows[c][c] for z in rows[c]]
        for i in range(len(rows)):
            if c != i:
                rows[i] = [v-rows[i][c]*w for v, w in zip(rows[i], rows[c], strict=True)]
    if any(row[-1] for row in rows[k:]):
        return None
    return tuple(row[-1] for row in rows[:k])


def hull(histograms):
    """Infer the confidence support and extreme distributions from observations."""
    levels = sorted({x for hist in histograms for x, _ in hist})
    points = sorted({tuple(dict(hist).get(c, F(0)) for c in levels) for hist in histograms})
    vertices = []
    for point in points:
        others = [p for p in points if p != point]
        inside = any(weights and min(weights) >= 0
                     for k in range(1, min(len(levels), len(others))+1)
                     for simplex in combinations(others, k)
                     for weights in [barycentric(point, simplex)])
        if not inside:
            vertices.append(point)
    return dict(support=vector_text(levels), distinct=len(points),
                vertices=[vector_text(p) for p in vertices])


def weights(hist):
    u, v, w = tails(hist)
    return (1-u, 4*(u-v)/3, v-w, w-(u-v)/3)


def check_facet(hist):
    u, v, w = tails(hist)
    e, second = moments(hist)
    require(min(weights(hist)) >= 0 and sum(weights(hist)) == 1, "Outside the hull")
    require((6*e, 36*second) == (2*u+v+3*w, 4*u+5*v+27*w), "Wrong moments")
    # First two moments plus certainty locate the entire confidence curve.
    require((5*e-6*second+2*w, 12*second-4*e-7*w) == (u, v), "Bad inverse")


def matched(atlas, make, expected_gap):
    plans = make()
    x, y = [combine(atlas, p) for p in plans]
    for z in (x, y):
        check_facet(z.hist)
    require(moments(x.hist) == moments(y.hist) and x.df == y.df and x.score == y.score,
            "Formula inputs differ")
    delta = tuple(a-b for a, b in zip(tails(x.hist), tails(y.hist), strict=True))
    require(delta == (2*expected_gap, -7*expected_gap, expected_gap), "Wrong separation")
    return dict(A=x.export(), B=y.export(), gaps=vector_text(delta),
                tickets=[{str(IDS[r]): w for r, w in p.items()} for p in plans])


def study(atlas):
    for z in atlas.values():
        check_facet(z.hist)
    records = Counter(tails(p.hist) for p in atlas.values())
    space = hull([p.hist for p in atlas.values()])
    require(len(space["vertices"]) == 4 and len(records) == 6, "Geometry changed")
    # Same confidence, different effects on the other five questions.
    a, b = (atlas[r] for r in [(2, 1, 4, 3), (3, 4, 2, 1)])
    require(a.hist == b.hist and a.df != b.df, "Dimension witness failed")
    return dict(probes=len(MAPS), frames=len(MAPS), thresholds=vector_text(LEVELS),
                hull=space, profiles=[dict(tails=vector_text(k), count=w)
                                     for k, w in sorted(records.items())],
                pilot=matched(atlas, pilot, F(1, 24)),
                extremal=matched(atlas, extremal, F(1, 12)),
                different_dimensions=[a.export(), b.export()])
