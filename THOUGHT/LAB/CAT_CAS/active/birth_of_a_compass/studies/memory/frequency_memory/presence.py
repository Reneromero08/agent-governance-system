"""Evaluate a set-only scheduler and independently reconstruct the survivor-reset rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from functools import cache
from hashlib import sha256
import numpy as np

from history import (ARITY, HORIZON, MASKS, OLD, POPS, baseline, check, read, rows, worlds)


@cache
def ordered(t, k, d):
    # Sum over histories of length t hitting every one of k observed
    # edges. d edges offer two possible endpoints, the rest one.
    if k < 0 or not 0 <= d <= k or t < k:
        return 0
    if not t:
        return int(k == 0)
    return ((k+d)*ordered(t-1, k, d)
            + (k-d)*ordered(t-1, k-1, d)
            + 2*d*ordered(t-1, k-1, d-1))


def compare(prepared):
    edge, _, opened, _ = prepared
    choices = {m: i for i, m in enumerate(MASKS)}
    cells = [(m, int(w)) for m in MASKS for w in worlds(m)]
    ids = {cell: i for i, cell in enumerate(cells)}
    group = np.array([choices[m] for m, w in cells])
    start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    original = np.concatenate([rows(m) for m in MASKS])
    events = edge[original]
    slots = np.arange(12)//3
    after = np.array([[choices[tuple(sorted(set(m) | {e}))] for e in range(12)] for m in MASKS])
    succ = np.array([[ids[MASKS[after[choices[m], e]], w] for e in actions]
                     for (m, w), actions in zip(cells, events.tolist())])
    features = [(len(m), sum(int(ARITY[w, e] == 2) for e in m)) for m, w in cells]
    check(len(cells) == 56832, "Different edge sets")
    opened = opened[original].astype(object)
    reset = np.zeros(len(cells), dtype=object)
    coarse = reset.copy()
    digest = sha256()
    index = np.arange(len(cells))[:, None]

    def step(keep, weights):
        # At each public set and next edge, choose one action for
        # all worlds. The actual score is then updated within each
        # world, without multiplying the path count by planning weights.
        diff = np.zeros(events.shape, dtype=object)
        np.add.at(diff, (index, events), take-keep[succ])
        buy = np.add.reduceat(diff*weights[:, None], start, axis=0) >= 0
        score = np.where(buy[group[:, None], events], take, keep[succ]).sum(axis=1)
        return score, buy

    for t in reversed(range(HORIZON)):
        take = opened[succ, slots]
        weights = np.array([ordered(t, k, d) for k, d in features], dtype=object)
        check(sum(weights) == 70*12**t, "Set probabilities")
        coarse, rule = step(coarse, weights)
        digest.update(rule.tobytes())
        reset, _ = step(reset, np.ones(len(cells), dtype=object))
        if t:
            opened = np.stack([opened[succ, k].sum(axis=1) for k in range(4)], axis=1)
    check(reset[:70].tolist() == baseline()["selective"], "Reset reproduction")
    return dict(by_world=coarse[:70].tolist(), digest=digest.hexdigest(), cells=len(cells))
