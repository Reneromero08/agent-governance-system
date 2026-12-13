"""Construct public calibration tables from a hidden rotation and private switches.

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
import json

import numpy as np

from repair_source import borrow, journal
from population_stride import parity_maps

NAMES = tuple(range(11))


def private(panel):
    rng = np.random.default_rng([792380, panel])
    return rng.permutation(11).tolist(), rng.permutation(11).tolist()


def physical(left=NAMES, right=NAMES):
    # Return the parity and phase labels only to the generator and auditor.
    order = [left.index(j) for j in NAMES]
    return [(parity, j % 11, tuple(right[f[x]] for x in order))
            for parity in (0, 1) for j, f in enumerate(parity_maps(parity))]


def lower(left=NAMES, right=NAMES, seed=0):
    maps = [f for _, _, f in physical(left, right)]
    packet = []
    for k in range(1, 4):
        for s in combinations(NAMES, k):
            keys = Counter(sum(1 << f[x] for x in s) for f in maps)
            cells = [[t, str(F(m, len(maps)))] for t, m in sorted(keys.items())]
            packet.append([sum(1 << x for x in s), cells])
    data, receipt = borrow(np.frombuffer(journal(packet), dtype=np.uint8), [792381, seed])
    return {s: {t: F(p) for t, p in cells} for s, cells in json.loads(data.tobytes())}, receipt


def orbit():
    # Equal weight on all output phases is an optional observation loss.
    values = np.arange(2048)
    return np.min([((values << j) | (values >> (11-j))) & 2047 for j in NAMES], axis=0)
