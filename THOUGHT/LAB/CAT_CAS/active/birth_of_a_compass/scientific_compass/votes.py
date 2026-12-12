"""Exact conditional votes without searching the factorial-size frame space.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import log2, sqrt

import numpy as np

from worlds import require, frame_count
from predict import forecast, extend
from _lib.formula import r_full, r_simple

LOW, HIGH = F(2, 3), F(1)
LEVELS = (LOW, F(3, 4), F(4, 5), HIGH)


def transport(src, dst, i, start):
    """Extend a positive seed along a m = m b on the queried component."""
    todo = [i]
    wire = {i: start+1}
    used = {start+1}
    while todo:
        k = todo.pop()
        v = wire[k]
        for a, b in zip(src, dst, strict=True):
            p = abs(a[k])-1
            target = b[abs(v)-1]*(1 if a[k]*v > 0 else -1)
            if p in wire:
                if wire[p] != target:
                    return None
            elif abs(target) in used:
                return None
            else:
                wire[p] = target
                used.add(abs(target))
                todo.append(p)
    return wire


def images(src, pair, dst=None):
    """Signed versions of the question. Empty denotes forced balance."""
    i, j = pair
    targets = {}
    for start in range(len(src[0])):
        m = (extend(src, i, start) if dst is None else transport(src, dst, i, start))
        if m is None:
            continue
        if j not in m:
            return ()
        u, v = m[i], m[j]
        key = tuple(sorted((abs(u)-1, abs(v)-1)))
        sign = 1 if u*v > 0 else -1
        if key in targets and targets[key] != sign:
            return ()
        targets[key] = sign
    require(targets, "No compatible image")
    return tuple((a, b, s) for (a, b), s in sorted(targets.items()))


def key(routes, pair):
    """Only public rewritings. No conditional frequencies or labels."""
    orbit = images(routes, pair)
    if not orbit:
        return (1, 0, 0)
    return (0, len(orbit), len({p for a, b, _ in orbit for p in (a, b)}))


def vote(orbit, x):
    if not orbit:
        return F(1, 2)
    return F(sum(s*x[i]*x[j] > 0 for i, j, s in orbit), len(orbit))


def confidence(p):
    return max(p, 1-p)


def symmetry_count(routes):
    """Assign each component to any unoccupied isomorphic component.

    The number of available copies is independent of which copy we use.
    Counting choices and removing the identity copy suffices at each step.
    """
    free = set(range(len(routes[0])))
    count = 1
    while free:
        i = min(free)
        count *= 2*sum(extend(routes, i, p) is not None for p in free)
        free.difference_update(extend(routes, i, i))
    return count


def dimension(routes):
    # The signed-pair projector has diagonal 1/orbit_size for each
    # unopposed pair. Its trace equals its participation ratio.
    pairs = combinations(range(len(routes[0])), 2)
    value = sum((F(1, len(o)) for pair in pairs if (o := images(routes, pair))), F(0))
    require(value.denominator == 1, "Nonintegral projector trace")
    return int(value)


@lru_cache(maxsize=6)
def cube(n):
    return 1-2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)


def histogram(routes, pair):
    n = len(routes[0])
    orbit = images(routes, pair)
    if not orbit:
        return {F(1, 2): 1 << n}
    x = cube(n)
    signed = sum(s*x[:, a]*x[:, b] for a, b, s in orbit)
    counts = np.bincount(np.abs(signed))
    return {F(len(orbit)+k, 2*len(orbit)): int(v) for k, v in enumerate(counts) if v}


def coverage(hist, t):
    return F(sum(w for c, w in hist.items() if c >= t), sum(hist.values()))


def correct(hist, t):
    return sum((c*w for c, w in hist.items() if c >= t), F(0))/sum(hist.values())


def information(hist):
    def entropy(c):
        return sum(-float(p)*log2(float(p)) for p in (c, 1-c) if p)
    return 1-sum(w*entropy(c) for c, w in hist.items())/sum(hist.values())


def metrics(hist, df, n):
    total = sum(hist.values())
    e = sum((2*c-1)*w for c, w in hist.items())/total
    second = sum((2*c-1)**2*w for c, w in hist.items())/total
    variance = second-e**2
    grad = max(sqrt(variance), 1/frame_count(n))
    # Lower expected disagreement is preferred.
    dissent = (1-second)/2
    return dict(E=float(e), variance=float(variance), Df=df, R=r_full(float(e), grad, 0.27, df),
                ratio=r_simple(float(e), grad), negative_dissent=-float(dissent),
                information=information(hist))


def describe(routes, pair, singles):
    hist = histogram(routes, pair)
    require(coverage(hist, HIGH) == forecast(routes, *pair).probability, "Rank mismatch")
    n = len(routes[0])
    scores = metrics(hist, dimension(routes), n)
    s, t = singles
    scores["excess"] = scores["information"] - s[0] - t[0]
    scores["coupling"] = log2(frame_count(n)*symmetry_count(routes)/(s[1]*t[1]))
    return hist, scores
