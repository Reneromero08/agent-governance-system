"""Retain the count and conditional arrangement evidence separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from functools import cache

import numpy as np

from origin_source import BUDGET, check
from lap_law import INDEX, joint
from observer_origin import trace
from transfer_origin import scrambled

Q = 1 << 40
BAR = 200


@cache
def tables():
    r, i, den = joint(12, 3)
    c, multiplier = scrambled(r)
    return r*multiplier, c, i*multiplier


def decide(r, c, i):
    local = r >= BAR*c
    free = BAR*c <= i
    if local and free:
        return "?"
    if local:
        return "R"
    if free:
        return "I"
    if BAR*r <= c and c >= BAR*i:
        return "C"
    return None


def message(r, c, i):
    total = r+c+i
    full, reduced = Q*r//total, Q*c//total
    return [full, reduced, Q-full-reduced]


def observe(stream):
    take, finish = trace(stream)
    a, b, d = tables()
    r = c = i = 1
    for step in range(1, BUDGET//12+1):
        z = take()
        check(z.shape == (2, 11, 12) and np.all(z < 2), "Invalid lap pair")
        x, y = INDEX[(z.sum(axis=2) >= 3) @ (1 << np.arange(11))]
        r *= a[x, y]
        c *= b[x, y]
        i *= d[x, y]
        decision = decide(r, c, i)
        if decision is not None:
            break
    return dict(finish(decision or "?", step), weights=message(r, c, i))
