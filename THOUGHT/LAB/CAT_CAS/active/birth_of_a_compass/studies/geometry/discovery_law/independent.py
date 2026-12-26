"""Literal response partitions for small worlds. No symmetry or rank shortcuts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product


def group(n):
    return [tuple(b * e for b, e in zip(a, s)) for a in permutations(range(1, n+1))
            for s in product((1, -1), repeat=n)]


def act(m, x):
    return tuple(x[v-1] if v > 0 else -x[-v-1] for v in m)


def inverse(m):
    return tuple(m.index(i)+1 if i in m else -m.index(-i)-1 for i in range(1, len(m)+1))


def replies(a, frames, backs):
    return [act(b, act(a, f)) for b, f in zip(backs, frames, strict=True)]


def votes(frames, x, pairs):
    mask = (1 << len(pairs)) - 1
    for frame in frames:
        y = act(frame, x)
        yes = sum(1 << q for q, (i, j) in enumerate(pairs) if y[i] == y[j])
        yield yes | ((mask ^ yes) << len(pairs))


def count(columns, ballots, size):
    """Every frame votes once, with the other voters in its response class."""
    bins = {}
    keys = list(zip(*columns, strict=True))
    for key, ballot in zip(keys, ballots, strict=True):
        bins[key] = bins.get(key, 0) | ballot
    # A question has conflicting answers iff both corresponding bits are set.
    conflicts = {k: v & (v >> size) for k, v in bins.items()}
    hits = [0] * size
    for mask, weight in Counter(conflicts[key] for key in keys).items():
        for q in range(size):
            if not mask & (1 << q):
                hits[q] += weight
    return tuple(Fraction(h, len(keys)) for h in hits)
