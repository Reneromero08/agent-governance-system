"""Select a timed pair from the candidate motions using only previous binary replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from functools import cache
from math import prod

import numpy as np

from landing_source import BLOCK, check
from motion import FIXED, ID, available, mask

# Joint probabilities scaled to a common denominator. Index = 2*first+second.
DEN = 148137
DISTINCT = (98881, 22322, 22322, 4612)
SAME = (105153, 16050, 16050, 10884)
Q = 2**24
MENUS = {k: available(d) for k, d in {
    "both": (0, 1, 2), "one": (1,), "two": (2,)
}.items()}


@cache
def factors(a, b, c):
    check(a+b+c == BLOCK and min(a, b, c) >= 0, "Reply block")
    return tuple(prod(n**r for n, r in zip((row[0], row[1], row[3]), (a, b, c)))
                 for row in (DISTINCT, SAME))


def bins(paid):
    check(paid.shape == (BLOCK, 2) and np.all(paid < 2), "Two sensor replies")
    counts = np.bincount(paid.sum(axis=1, dtype=np.int64), minlength=3)
    return tuple(counts.tolist())


def truncate(weights):
    # Keep all exact products between observations. Truncation is
    # confined to action selection and the message to the next observer.
    total = sum(weights)
    return [v*Q//total for v in weights]


def forecast(weights):
    p = [0]*22
    for value, key in zip(truncate(weights), ID):
        p[key] += value
    check(Q-44 < sum(p) <= Q, "Transfer precision")
    return p


class Reader:
    def __init__(self, rule):
        self.rule = rule
        self.weights = [1]*44
        self.number = 0

    def choose(self):
        if self.rule == "fixed":
            return FIXED[self.number % len(FIXED)]
        choices, classes = MENUS[self.rule]
        public = np.asarray(truncate(self.weights), dtype=np.int64)
        return choices[int(np.abs(2*(classes @ public)-public.sum()).argmin())]

    def accept(self, q, counts):
        different, same = factors(*counts)
        self.weights = [w*(same if t else different) for w, t in zip(self.weights, mask(q))]
        self.number += 1
