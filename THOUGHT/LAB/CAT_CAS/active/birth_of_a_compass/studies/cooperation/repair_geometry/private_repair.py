"""Provide paired anonymous trial data with fault labels hidden from the observer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from functools import cache

import numpy as np

from repair_source import check
from world_repair import physical, private

PANELS = 32
TYPES = ("healthy", "even", "odd", "balanced", "local", "mild")
ACTIONS = np.array([s for s in range(2048) if s.bit_count() == 4], dtype=int)


def secret(panel, slot):
    order = np.random.default_rng([792382, panel]).permutation(len(TYPES))
    tag = TYPES[order[slot]]
    rng = np.random.default_rng([792383, panel])
    bias = {"healthy": [0]*11, "even": [2]*11, "odd": [-2]*11, "mild": [1]*11,
            "balanced": [2, -2]*5+[0], "local": [2]+[0]*10}
    return tag, rng.permutation(bias[tag])


@cache
def book(panel):
    # Index maps by phase, parity and a within-class uniform draw.
    result = np.empty((11, 2, 8, 11), dtype=int)
    n = np.zeros((11, 2), dtype=int)
    for bit, phase, f in physical(*private(panel)):
        result[phase, bit, n[phase, bit]] = f
        n[phase, bit] += 1
    check(np.all(n == 8), "Switch sampling")
    return result


def trial_data(panel, slot, actions):
    n = len(actions)
    _, bias = secret(panel, slot)
    rng = np.random.default_rng([792385, panel, slot])
    r = rng.integers(11, size=n)
    parity = (rng.integers(4, size=n) >= 2+bias[r]).astype(int)
    maps = book(panel)[r, parity, rng.integers(8, size=n)]
    mask = (((actions[:, None] >> np.arange(11)) & 1) << maps).sum(axis=1)
    hidden = np.where(rng.integers(2, size=n), mask, rng.choice(ACTIONS, size=n))
    high = ((hidden[:, None] >> np.arange(11)) & 1).astype(np.uint8)
    noise = rng.integers(67, size=(n, 11, 12), dtype=np.uint8)
    return (noise < (2+28*high[:, :, None])).astype(np.uint8)
