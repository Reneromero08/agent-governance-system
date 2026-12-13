"""Retain every deadline of each row and relax only the unknown future panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from collections import Counter
from functools import cache
from itertools import product

from learner import ALL, target_sets, check


def profile(layers):
    """Bit j of a row's profile means the row can still finish in j+1 steps."""
    used = {}
    for j, (rows, need) in enumerate(layers):
        while rows:
            h = rows & -rows
            used[h] = used.get(h, 0) | (1 << j)
            rows ^= h
    return used


def canonical(group):
    return tuple(sorted(Counter(group).items()))


def cuts(counts):
    """Rows with the same remaining deadlines are interchangeable in the relaxation."""
    for k in product(*(range(n+1) for mask, n in counts)):
        yield tuple((mask, n-x, x) for (mask, n), x in zip(counts, k, strict=True))


def side(parts, gap, y):
    after = []
    for profile_mask, zeros, ones in parts:
        for n, keep in ((zeros, gap if y else ~gap), (ones, ~gap if y else gap)):
            if n:
                still = profile_mask & keep
                if still & 1:
                    return None
                if still:
                    after.extend([still >> 1]*n)
    return canonical(after)


@cache
def upper(counts, gap, r):
    if counts is None:
        return 1 << r
    if not counts:
        return 0
    check(r > 0, "Live row with no time")
    return max(sum(upper(side(parts, gap, y), gap, r-1) for y in (0, 1)) for parts in cuts(counts))


def rank(layers, cols, gap):
    r = len(layers)
    used = profile(layers)
    scores = []
    for col in cols:
        parts = tuple((mask, int(not h & col), int(bool(h & col))) for h, mask in used.items())
        value = sum(upper(side(parts, gap, y), gap, r-1) for y in (0, 1))
        # Original capped-volume policy for ties.
        raw = [sum((1 << (r-1-j))*(rows & (col ^ ((need ^ (1-y))*ALL))).bit_count()
                   for j, (rows, need) in enumerate(layers)) for y in (0, 1)]
        a, b = (min(v, 1 << (r-1)) for v in raw)
        scores.append((value, a+b, min(a, b)))
    best = max(scores)
    return scores.index(best), best[0], [s[0] for s in scores]


def select(past, gap, remaining, cols):
    return rank(target_sets(past, gap, remaining), cols, gap)


def evaluate(past, gap, boards):
    """Policy sees the current board only. Evaluator follows both possible answers."""
    def walk(history, i):
        layers = target_sets(history, gap, 4-i)
        if not any(rows for rows, bit in layers):
            return 0, 0
        site, ceiling, _ = rank(layers, boards[i], gap)
        count = 0
        for bad in (boards[i][site], ALL ^ boards[i][site]):
            if layers[0][0] & (bad if gap & 1 else ~bad):
                count += 1 << (3-i)
            elif i < 3:
                count += walk(history[1:]+[bad], i+1)[0]
        check(count <= ceiling, "Relaxation underestimated a real path")
        return count, ceiling
    return walk(past[-10:], 0)
