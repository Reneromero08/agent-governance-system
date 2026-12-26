"""Compare state partitions after fitting. Enumerate all balanced alternatives exactly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from functools import cache
from itertools import combinations

import numpy as np

from worlds import STATES, require


def cut(bits):
    """A partition and its global complement have the same integer code."""
    return sum(int(value != bits[0]) << j for j, value in enumerate(bits))


def degree(code):
    # Recover the Boolean polynomial coefficients by subset differences.
    values = [(code >> i) & 1 for i in STATES]
    for step in (1, 2, 4, 8):
        for i in STATES:
            if i & step:
                values[i] ^= values[i ^ step]
    return max((i.bit_count() for i in STATES if values[i]), default=0)


def score(model, grid, old, target):
    out = model.read(grid)
    stable = bool(np.all(out == out[:, :1]))
    key = cut(out[:, 0])
    signatures = len(set(zip(old, out[:, 0].tolist(), strict=True)))
    valid = stable and signatures == len(old)
    return dict(stable=stable, key=key, valid=valid, hit=valid and key == target,
                signatures=signatures, ties=model.ties, degree=degree(key))


def compare(a, b):
    both = a["valid"] and b["valid"]
    return dict(both=both, agree=both and a["key"] == b["key"])


@cache
def balanced():
    # Normalize state zero to output zero. A valid cut splits every opposite pair.
    rows = np.zeros((6435, 16), dtype=np.int64)
    for j, subset in enumerate(combinations(range(1, 16), 8)):
        rows[j, list(subset)] = 1
    valid = np.all(rows[:, ::-1] != rows, axis=1)
    degrees = np.array([degree(cut(row)) for row in rows])
    return rows, valid, degrees


def transition(rates):
    weights = [round(100*p) for p in rates]
    counts = []
    for move in STATES:
        n = 1
        for j, w in enumerate(weights):
            n *= w if (move >> j) & 1 else 100-w
        counts.append(n)
    require(sum(counts) == 100**4, "Bad transition weights")
    return np.array(counts, dtype=np.int64)


def population(z, rates):
    weights = transition(rates)
    kernel = weights[z[:, None] ^ z[None, :]]
    rows, valid, degrees = balanced()
    # Directed disagreements, with one common denominator 16 * 100^4.
    losses = np.sum((rows @ kernel)*(1-rows), axis=1)*2
    out = {}
    for name, cap in (("parity", 1), ("products", 2), ("all", 4)):
        allowed = degrees <= cap
        best = losses[allowed].min()
        winners = (losses == best) & allowed
        out[name] = dict(balanced=int(allowed.sum()), valid=int((allowed & valid).sum()),
                         best=int(best), ties=int(winners.sum()), valid_ties=int((winners & valid).sum()),
                         best_valid=int(losses[allowed & valid].min()))
    return out
