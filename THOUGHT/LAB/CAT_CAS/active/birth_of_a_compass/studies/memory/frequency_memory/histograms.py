"""Index positive compositions of an exact draw count and transport them across edges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from functools import cache
from itertools import chain, combinations
from math import comb
import numpy as np

from history import HORIZON, REPS, check, doubles, transition

BINOM = np.array([[comb(n, k) for k in range(13)] for n in range(HORIZON+1)], dtype=np.int32)


def rank(a, t):
    # Lexicographic rank of the k-1 cuts. Count all later choices at
    # each first differing position, then subtract from the final rank.
    k = a.shape[1]
    if k < 2:
        return np.zeros(len(a), dtype=np.int32)
    r = np.full(len(a), comb(t-1, k-1)-1, dtype=np.int32)
    remaining = np.full(len(a), t-1, dtype=np.int16)
    for j in range(k-1):
        remaining -= a[:, j]
        r -= BINOM[remaining, k-1-j]
    return r


@cache
def splits(t, k):
    if not k:
        check(t == 0, "No edges with positive count")
        return np.zeros((1, 0), dtype=np.int16)
    n = comb(t-1, k-1)
    cuts = np.empty((n, k+1), dtype=np.int16)
    cuts[:, 0] = 0
    cuts[:, -1] = t
    if k > 1:
        data = chain.from_iterable(combinations(range(1, t), k-1))
        cuts[:, 1:-1] = np.fromiter(data, dtype=np.int16, count=n*(k-1)).reshape(n, k-1)
    ans = np.diff(cuts)
    check(np.array_equal(rank(ans, t), np.arange(n)), "Cuts out of order")
    return ans


def live(t):
    return [m for m in REPS if 0 < len(m) <= t] if t else [()]


def likelihood(t, m):
    power = splits(t, len(m)) @ doubles(m)
    return np.left_shift(np.int64(1), power, dtype=np.int64)


class Layer:
    def __init__(self, t):
        self.t = t
        self.cache = {}

    def next(self, m, e):
        target, move = transition(m, e)
        k = len(m)
        if (k, move) not in self.cache:
            a = splits(self.t, k)
            if isinstance(move, tuple):
                new = np.column_stack((a, np.ones(len(a), dtype=a.dtype)))[:, move]
            else:
                new = a.copy()
                new[:, move] += 1
            ids = rank(new, self.t+1)
            # Adding one known reading and permuting the columns is
            # injective. The inverse rank check licenses scatter-add.
            check(np.array_equal(splits(self.t+1, len(target))[ids], new), "Bad transition")
            self.cache[k, move] = ids
        return target, self.cache[k, move]
