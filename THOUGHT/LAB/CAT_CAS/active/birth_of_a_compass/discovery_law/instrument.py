"""Search for a stable pair reading in learned latent forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from fractions import Fraction

import numpy as np

from observer import HORIZON


def symbol(xi, xj):
    """Order table entries as (++), (+-), (-+), (--)."""
    return 2 * (xi < 0) + (xj < 0)


def trajectory(model, pair, states):
    """Decode the two queried ports at every lag for a batch of preparations."""
    i, j = pair
    context = states @ model.basis
    projection = model.basis.T[:, [i, j]]
    operators = [projection]
    for _ in range(HORIZON):
        operators.append(model.transition @ operators[-1])
    readings = context @ np.concatenate(operators, axis=1)
    return symbol(readings[:, ::2], readings[:, 1::2])


def census(model, pair):
    """Histogram of sets of observed two-bit symbols. No hidden target map."""
    n = len(model.basis)
    bins = np.zeros(16, dtype=np.int64)
    for lo in range(0, 1 << n, 4096):
        ids = np.arange(lo, min(lo + 4096, 1 << n))
        signs = 1 - 2*((ids[:, None] >> np.arange(n)) & 1)
        path = trajectory(model, pair, signs)
        visited = np.bitwise_or.reduce(1 << path, axis=1)
        bins += np.bincount(visited, minlength=16)
    return tuple(map(int, bins))


def stability(hist, table):
    count = sum(hits for mask, hits in enumerate(hist) if mask & table in (0, mask))
    return Fraction(count, sum(hist))


def learn(examples):
    loss = [sum(abs(stability(hist, table) - target) for hist, target in examples)
            for table in range(16)]
    return [i for i, e in enumerate(loss) if e == min(loss)], list(map(str, loss))
