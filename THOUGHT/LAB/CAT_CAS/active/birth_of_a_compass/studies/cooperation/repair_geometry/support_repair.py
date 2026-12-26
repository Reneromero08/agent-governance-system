"""Recover a healthy prior from paired supports and an adaptive triple.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

import numpy as np

from blind_maps import candidates, image_table, masks
from learner_repair import Instrument, N, demand


def accepted(s, raw):
    demand(raw.ndim == 3 and raw.shape[1:] == (N, 32) and np.all(raw <= 1), "Bad calibration")
    hits = raw.sum(axis=2)
    high = hits >= 8
    valid = ((hits <= 3) | high).all(axis=1) & (high.sum(axis=1) == s.bit_count())
    labels = high[valid] @ (1 << np.arange(N))
    return set(labels.tolist()), len(labels)


def swap(s, i, j):
    if ((s >> i) ^ (s >> j)) & 1:
        return s ^ (1 << i) ^ (1 << j)
    return s


def questions(paired, family):
    twins = [(i, j) for i, j in combinations(range(N), 2)
             if all(paired[swap(s, i, j)] == v for s, v in paired.items())]
    table = image_table(N, family)
    counts = {s: len(set(table[s].tolist())) for s in masks(N, 3)
              if all(s == swap(s, x, y) for x, y in twins)}
    return twins, counts


def healthy(family):
    demand(len(family) > 0, "No surviving map")
    table = image_table(N, family)
    return {s: {t: F(count, len(family)) for t, count in Counter(table[s].tolist()).items()}
            for k in (1, 2, 3) for s in masks(N, k)}


def calibrate(ask, report):
    paired = {}
    for s in masks(N, 2):
        paired[s] = ask(s, 1536)
    demand(all(paired.values()), "Empty pair")
    family = candidates(N, paired)
    demand(len(family) > 0, "Pair conflict")
    twins, choices = questions(paired, family)
    demand(choices, "No invariant triple")
    probe = max(choices, key=lambda s: (choices[s], -s))
    report.update(paired=len(family), triple=probe, exchanges=twins, options=len(choices))
    measured = ask(probe, 384)
    keep = [f for f, t in zip(family, image_table(N, family)[probe]) if int(t) in measured]
    demand(bool(keep), "Triple conflict")
    prior = healthy(keep)
    for s, row in {**paired, probe: measured}.items():
        demand(row == prior[s].keys(), "Unexplained calibration answer")
    model = Instrument(prior)
    demand(model.family == keep, "Support not closed")
    return model
