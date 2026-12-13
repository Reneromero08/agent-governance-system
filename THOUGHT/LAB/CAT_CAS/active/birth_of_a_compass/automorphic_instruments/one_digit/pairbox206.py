"""Compute and witness the sharp range of a signed error with one measured difference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pairbox206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band206 import require

CUT = Q(1, 1000)
FLOORS = {"unit": Q(1), "primary": Q(3, 1000), "none": Q(0)}


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Q(0))


def sign(v):
    return (v > 0)-(v < 0)


def classify(lo, hi):
    if lo > hi:
        return "inconsistent"
    if -CUT <= lo and hi <= CUT:
        return "pass"
    if hi < -CUT or lo > CUT:
        return "miss"
    return "open"


def vector(fit, floor):
    raw = list(map(Q, fit["response"]))
    require(len(raw) == 51, "Expected 11 rounding, five tail and 35 numerical coordinates")
    return raw[:16]+[v*floor for v in raw[16:]]


def witness(a, g, d, lam, endpoint, direction):
    # Saturate nonzero reduced costs. Any tied components can supply the
    # remaining difference. Use a common fractional magnitude in the tie.
    residual = [u-lam*v for u, v in zip(a, g, strict=True)]
    z = [Q(direction*sign(v)) for v in residual]
    gap = d-dot(g, z)
    cap = sum((abs(v) for v, h in zip(g, residual, strict=True) if not h), Q(0))
    require(abs(gap) <= cap, "Dual optimum has no primal completion")
    for i, h in enumerate(residual):
        if not h and g[i]:
            z[i] = sign(g[i])*gap/cap
    require(all(abs(v) <= 1 for v in z) and dot(g, z) == d and dot(a, z) == endpoint, "Endpoint")
    return dict(multiplier=str(lam), error=str(endpoint), support=str(sum(map(abs, residual))),
                world=[str(v) for v in z])


def bounds(y, x, a, b):
    """Return error of the first observation, y minus the unknown common signal."""
    g = [v-w for v, w in zip(a, b, strict=True)]
    d = y-x
    separate = (max(-sum(map(abs, a)), d-sum(map(abs, b))),
                min(sum(map(abs, a)), d+sum(map(abs, b))))
    capacity = sum(map(abs, g))
    result = dict(separate=list(map(str, separate)), independent=classify(*separate),
                  delta=str(d), capacity=str(capacity), decision="inconsistent", midpoint=None)
    if abs(d) > capacity:
        return result
    candidates = sorted({Q(0), Q(1), *(v/w for v, w in zip(a, g, strict=True) if w)})
    def both(t):
        u = t*d
        r = sum(abs(v-t*w) for v, w in zip(a, g, strict=True))
        return (u-r, t), (u+r, t)
    low, high = zip(*(both(t) for t in candidates), strict=True)
    lo, left = max(low)
    hi, right = min(high)
    require(separate[0] <= lo <= hi <= separate[1], "Box inclusion")
    return dict(result, decision=classify(lo, hi), midpoint=str(y-(lo+hi)/2),
                lower=witness(a, g, d, left, lo, -1), upper=witness(a, g, d, right, hi, 1))


def intervals(fits):
    a, b = fits["A"], fits["B"]
    return {k: bounds(Q(a["raw"][8]), Q(b["raw"][8]), vector(a, scale), vector(b, scale))
            for k, scale in FLOORS.items()}
