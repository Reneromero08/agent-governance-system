"""Pair fresh populations with a protected reading that expires after each purchase.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from itertools import combinations, permutations
import numpy as np

from possibilities import (HOME, PERMS, POPULATIONS, REPS, borrow, check, library)
from commands import transforms, transform_losses

GENERATORS = {"balanced": 6800000000, "shifted": 6900000000}
WEIGHTS = sorted(set(permutations((1, 1, 2, 3))))
LIMIT = 288
N = len(POPULATIONS)*REPS


def physical(law):
    if law == "balanced":
        return library()[0]
    # Separate generator. Ordinary weak actions with two adjacent
    # losing paths before the random affine map, no exceptional type.
    check(law == "shifted", "Unknown generator")
    return {x: [0 if x >> a & 1 else 3 for a in range(3)] for x in range(8)}


def draw(law):
    seed = GENERATORS[law]
    rng = np.random.default_rng(seed)
    shape = (N, LIMIT)
    names = rng.integers(6, size=(N, 1), dtype=np.uint8)
    samples = np.tile(np.asarray(POPULATIONS, dtype=np.uint8), (REPS, 1))
    if law == "balanced":
        who = np.zeros((N, 1), dtype=np.uint8)
        pick = rng.integers(4, size=shape, dtype=np.uint8)
        profiles = samples[np.arange(N)[:, None], pick]
        source = np.zeros(shape, dtype=np.uint8)
        for x, options in enumerate(library()[1]):
            which = profiles == x
            source[which] = rng.choice(np.asarray(options, dtype=np.uint8), size=int(which.sum()))
    else:
        who = rng.integers(12, size=(N, 1), dtype=np.uint8)
        order = np.asarray([np.repeat(np.arange(4), row) for row in WEIGHTS], dtype=np.uint8)
        pick = order[who, rng.integers(7, size=shape, dtype=np.uint8)]
        source = samples[np.arange(N)[:, None], pick]
    maps = rng.integers(168, size=shape+(6,), dtype=np.uint8)
    starts = rng.integers(8, size=shape+(6,), dtype=np.uint8)
    raw = np.dstack((source, np.broadcast_to(names, shape), np.broadcast_to(who, shape), maps, starts))
    return borrow(raw, seed+1)


def boards(data, law):
    table = physical(law)
    named = np.zeros((256, 6, 6), dtype=np.uint8)
    group = transforms()
    lookup = np.zeros((256, len(group), 8), dtype=np.uint8)
    for m in {v for row in table.values() for v in row}:
        lookup[m] = [[transform_losses(m, g, b) for b in range(8)] for g in group]
    for b, values in table.items():
        for j, order in enumerate(PERMS):
            named[b, j] = np.repeat([values[i] for i in order], 2)
    losses = named[data[:, :, 0], data[:, :, 1]]
    board = lookup[losses, data[:, :, 3:9], data[:, :, 9:15]]
    board &= np.array([1, 254]*3, dtype=np.uint8)
    # Force both outcomes for every ordinary weak action on panel 0,
    # before policy selection. A graph-side negative control (SEED-01).
    pairs = np.bitwise_count(losses[:, 0, ::2]) == 2
    scout = board[:, 0, ::2] == 1
    long_two = np.bitwise_count(board[:, 0, 1::2]) == 2
    hits = int((pairs & scout & long_two).sum())
    check(hits > 0, "No evidence against map and origin reuse")
    return board, dict(weak=int(pairs.sum()), short_and_two=hits)


def reuse_control():
    counts = []
    for i, j in combinations(range(8), 2):
        mask = (1 << i) | (1 << j)
        # Short asks 0. Protected buys the other seven. The common
        # linear part can be taken as the identity for this count.
        seen = [transform_losses(mask, tuple(range(8)), b) for b in range(8)]
        joint = sum(bool(v & 1) and (w & 254).bit_count() == 2 for v in seen for w in seen)
        same = sum(bool(v & 1) and (v & 254).bit_count() == 2 for v in seen)
        counts.append((joint, same))
    check(counts == [(12, 0)]*28, "Reused seed control")
    return dict(pairs=len(counts), independent=[12, 64], reused=[0, 8])
