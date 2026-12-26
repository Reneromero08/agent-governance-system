"""Discover and execute Boolean dependencies using only a binary matrix.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple


class Model(NamedTuple):
    size: int
    kept: int
    gates: tuple
    effects: dict
    related: tuple


def indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


def group(rows):
    """Transpose to bit sets of training examples."""
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Rectangular observations required")
    if any(max(row) > 1 or min(row) < 0 for row in rows):
        raise ValueError("Non-binary observation")
    return tuple(sum(bit << r for r, bit in enumerate(column)) for column in zip(*rows))


def tables(columns, full):
    """Look for any genuinely two-input function. No preferred gate."""
    address = {mask: i for i, mask in enumerate(columns)}
    gates = [[] for _ in columns]
    for i, j in combinations(range(len(columns)), 2):
        x, y = columns[i], columns[j]
        cells = (full ^ (x | y), y & ~x, x & ~y, x & y)
        if not all(cells):
            continue
        # One true cell, its complement, XOR and equivalence exhaust
        # the functions that depend on both inputs.
        for code, mask in ((1, cells[0]), (2, cells[1]), (4, cells[2]),
                           (8, cells[3]), (6, x ^ y)):
            if mask in address:
                gates[address[mask]].append((i, j, code))
            if full ^ mask in address:
                gates[address[full ^ mask]].append((i, j, 15 ^ code))
    return gates


def fit(rows):
    """Return a reusable program or withhold on an ambiguous calibration."""
    columns = group(rows)
    full = (1 << len(rows))-1
    signatures = {min(c, full ^ c) for c in columns}
    if 0 in signatures or len(signatures) != len(columns):
        return None
    options = tables(columns, full)
    kept = sum(1 << i for i, choices in enumerate(options) if not choices)
    known = kept
    gates = []
    while known.bit_count() != len(columns):
        before = known
        for out, choices in enumerate(options):
            if known & (1 << out):
                continue
            for i, j, code in choices:
                if known & (1 << i) and known & (1 << j):
                    gates.append((out, i, j, code))
                    known |= 1 << out
                    break
        if known == before:
            return None

    effects = {}
    related = []
    for i in indices(kept):
        answers = []
        for subset in (full ^ columns[i], columns[i]):
            fixed = positive = 0
            for j in indices(kept):
                hits = columns[j] & subset
                if hits == 0 or hits == subset:
                    fixed |= 1 << j
                    if hits:
                        positive |= 1 << j
                    if j > i:
                        related.append((i, j))
            answers.append((fixed, positive))
        effects[i] = tuple(answers)
    return Model(len(columns), kept, tuple(gates), effects, tuple(related))


def planner(model, strategy):
    if strategy not in ("fixed", "order", "adaptive"):
        raise ValueError(strategy)
    if model is None:
        return lambda ask: None

    @lru_cache(2048)
    def next_button(missing):
        def score(i):
            a, b = ((mask & missing).bit_count() for mask, _ in model.effects[i])
            return min(a, b), a+b, -i
        return max(indices(missing), key=score)

    def predict(ask):
        known = values = 0
        while missing := model.kept & ~known:
            i = next_button(missing) if strategy == "adaptive" else next(indices(missing))
            bit = ask(i)
            if bit not in (0, 1):
                raise ValueError("Non-binary reading")
            if strategy == "fixed":
                new, ones = 1 << i, bit << i
            else:
                new, ones = model.effects[i][bit]
            if (ones ^ values) & known & new:
                return None
            known |= new
            values |= ones
        for out, i, j, code in model.gates:
            cell = 2*((values >> i) & 1) + ((values >> j) & 1)
            values |= ((code >> cell) & 1) << out
        return bytes((values >> i) & 1 for i in range(model.size))

    return predict
