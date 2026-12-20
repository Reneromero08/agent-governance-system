"""Estimate consequences from training feedback before pricing the test.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, training interventions, current lamps, target, guard and price
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run81.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, value causal tests by guarded control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from fractions import Fraction
from itertools import permutations
from reader79 import learn

PAIRS = list(permutations(range(6), 2))
VIEWS = ("full", "projection", "affine", "pooled")


def vote(bits):
    return "1" if bits == {1} else "0" if bits == {0} else "?"


def features(rows):
    x, lamps = rows[0]
    result = []
    for j, masks in enumerate(learn(rows)):
        affine = [m for m in range(256) if all(
            ((x ^ z) & m).bit_count() % 2 == (lamps[j] ^ y[j]) for z, y in rows)]
        cells = [(m, {z & m: y[j] ^ lamps[j] for z, y in rows}) for m in masks]
        signatures = []
        for b in range(8):
            dest = x ^ (1 << b)
            p = vote({table.get(dest & m) for m, table in cells})
            a = vote({(m >> b) & 1 for m in affine})
            signatures.append(p + a)
        result.append(signatures)
    return result


def keys(f, t, g, view):
    part = {"full": slice(None), "affine": slice(1, 2),
            "projection": slice(0, 1), "pooled": slice(0, 0)}[view]
    return [a[part] + b[part] for a, b in zip(f[t], f[g], strict=True)]


def success(before, after, t, g):
    return before[t] != after[t] and before[g] == after[g]


def fit(samples):
    tables = {v: {} for v in VIEWS}
    for rows, replies in samples:
        f = features(rows)
        for t, g in PAIRS:
            wins = [success(rows[0][1], y, t, g) for y in replies]
            for v in VIEWS:
                for key, win in zip(keys(f, t, g, v), wins, strict=True):
                    counts = tables[v].setdefault(key, [1, 2])
                    counts[0] += int(win)
                    counts[1] += 1
    return tables


def rank(tables, f, t, g, v):
    odds = [Fraction(*tables[v].get(k, [1, 2])) for k in keys(f, t, g, v)]
    p = max(odds)
    return odds.index(p), p


def choose(p, cost, arm):
    if arm in ("direct", "skip", "test"):
        return arm
    values = {"skip": 0, "direct": 20*p - 10}
    if arm != "disabled":
        values["test"] = 10*p - (3 if arm == "masked" else cost)
    return max(values, key=values.get)
