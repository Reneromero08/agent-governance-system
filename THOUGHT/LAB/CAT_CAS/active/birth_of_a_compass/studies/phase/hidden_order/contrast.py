"""Verify the population third moment for every labeled pair by summing the actual hidden words.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from fractions import Fraction
from itertools import combinations, islice
from math import comb

import numpy as np

from order_source import HOME, SETTINGS, check, digest, seal, source_hashes
from private_panel import successors
from anonymous_fit import PAIRS

PIN = "a67ecc1f483223743f64d8350dc1f6338a119c4feefc9b90a417b2f2a17ec3ed"


def full(setting):
    k, low, high = setting
    following = successors()
    one = np.zeros((3, 22), dtype=np.int64)
    sensor = np.zeros((22, 22), dtype=np.int64)
    joint = np.zeros((3, 22, 22), dtype=np.int64)
    total = 0
    iterator = combinations(range(22), k)
    while block := list(islice(iterator, 4096)):
        x = np.zeros((len(block), 22), dtype=np.int64)
        x[np.arange(len(block))[:, None], np.array(block)] = 1
        a = low+(high-low)*x
        sensor += a.T @ a
        w = 1+14*x
        for j, dest in enumerate(following):
            ticket = (w*w[:, dest]).sum(axis=1)
            one[j] += ticket @ a
            joint[j] += a.T @ (a*ticket[:, None])
        total += len(x)
    check(total == comb(22, k), "Word coverage")
    check(len({sensor[i, j] for i, j in PAIRS}) == 1, "Reading-only distinction")
    numerator = 196*(high-low)**2*comb(18, k-2)
    rows = []
    for q, dest in enumerate(following):
        check(len(set(one[q])) == 1, "Single handle distinction")
        values = [set(), set()]
        for i, j in PAIRS:
            linked = int(dest[i] == j or dest[j] == i)
            values[linked].add(int(joint[q, i, j]))
        check(list(map(len, values)) == [1, 1], "Third level")
        base, edge = [v.pop() for v in values]
        check(edge-base == numerator > 0, "Contrast identity")
        rows.append([base, edge])
    den = total*67**3*(22+14*k)
    return dict(words=total, sensor=setting, joint_sums=rows, numerator=numerator,
                denominator=den, gap=str(Fraction(numerator, den)))


def run(write=False):
    check(digest("score.json") == PIN, "Score lock")
    laws = [full(setting) for setting in SETTINGS]
    out = dict(hashes=source_hashes(HOME, ["score.json", "contrast.py"]), laws=laws)
    seal("contrast.json", out, write)
    print("Third-moment gaps", [float(Fraction(z["gap"])) for z in laws], flush=True)
    return out
