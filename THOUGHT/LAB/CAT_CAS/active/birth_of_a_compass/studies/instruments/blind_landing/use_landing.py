"""Convert a forecast over clocks to a static sensor choice and price all histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from fractions import Fraction
from functools import cache

import numpy as np

from landing_source import FEE_SCALE, SCALE, bits, check
from motion import ADJ, ID
from two_queries import single

READ_DEN = 8978*67
DENOM = FEE_SCALE*READ_DEN*SCALE
X = np.asarray([bits(h) for h in range(2048)], dtype=np.int64)
H = X.sum(axis=1)
ALL = np.arange(2048)
# Number of warm hits bordering a candidate B under each physical graph.
BORDER = (X @ ADJ).astype(np.int8)
UNIT = 196*FEE_SCALE


def parameters(m):
    n, ((u, v), (a, c)) = single(m)
    for t in range(max(0, m-9), min(2, m)+1):
        check(u+v*t <= 0 and a+u+(c+v)*t <= 0, "Miss or no observation")
    check(m == 0 or c > 0, "Monotone payoff")
    # The signed return on a hit minus the price of taking the reading,
    # in denominator units averaged over all possible next replies.
    return a*UNIT-n*READ_DEN, c*UNIT, n


COEFS = tuple(parameters(m) for m in range(12))
CELL = [a+b*c for a, c, n in COEFS for b in range(3)]


def margin(m, t):
    a, c, n = COEFS[m]
    return Fraction(a+c*t, n*FEE_SCALE*READ_DEN)


@cache
def cutoff(total):
    # A returned score must be strictly greater than this integer.
    return np.asarray([(((-a)*total)//c if m else 2*total)
                       for m, (a, c, _) in enumerate(COEFS)], dtype=np.int64)


def choose(p):
    # Public interface. The recipient gets no delivery clock or training
    # record. The number 11 stands for stop. Purchase the ticket only on a hit.
    total = sum(p)
    check(0 < total <= 2**24 and len(p) == 22 and min(p) >= 0, "Forecast")
    table = (np.asarray(p, dtype=np.int64) @ ADJ.reshape(22, -1)).reshape(11, 11)
    scores = X @ table
    best = scores.argmax(axis=1)
    go = scores[ALL, best] > cutoff(total)[H]
    return np.where(go, best, 11).astype(np.uint8)


def realized(policy, graph):
    # Disjoint oracle, invoked only after choosing.
    buy = policy != 11
    trials = 3*H[buy]+BORDER[graph, buy, policy[buy]]
    counts = np.bincount(trials, minlength=36).tolist()
    net = sum(x*y for x, y in zip(CELL, counts))
    asked = sum(COEFS[i//3][2]*k for i, k in enumerate(counts))
    return net, asked


def oracle():
    # Exact price under a distribution uniform on these clocks.
    def group(indices):
        p = np.bincount([ID[k] for k in indices], minlength=22).tolist()
        plan = choose(p)
        return Fraction(sum(realized(plan, ID[i])[0] for i in indices), len(indices)*DENOM)
    full = {group([i]) for i in range(44)}
    known = {group([i, i+1]) for i in range(0, 44, 2)}
    check(len(full) == len(known) == 1, "Orientation invariance")
    none = group(range(44))
    two = [group(range(i, 44, 2)) for i in (0, 1)]
    check(all(v == none == 0 for v in two), "Blind value")
    return dict(stationary=none, two=two[0], one=known.pop(), both=full.pop())
