"""Schedule anonymous checks after crediting the current decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B speed.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from typing import NamedTuple

import guard
import renewal


def horizon(size, mandatory, budget):
    if budget < 1 or mandatory < 0 or mandatory > size:
        raise ValueError("Invalid renewal capacity")
    return max(1, (size-mandatory+budget-1)//budget)


def choose(last, now, verified, window, budget):
    """Greedily satisfy every due prefix, then compact the remaining slots."""
    if not (0 < window and 0 < budget):
        raise ValueError("Invalid schedule")
    remaining = sorted((t, i) for i, t in enumerate(last) if i not in verified)
    if len(remaining) > budget*window:
        raise ValueError("Insufficient mandatory checks")
    need = 0
    for rank, (stamp, _) in enumerate(remaining, 1):
        slack = stamp+window-now
        if not 0 <= slack < window:
            raise ValueError("Expired or future stamp")
        need = max(need, rank-slack*budget)
    if need > budget:
        raise ValueError("Earlier decision overspent slack")
    return tuple(i for _, i in remaining[:need])


class Record(NamedTuple):
    prediction: bytes
    required: tuple
    extra: tuple
    repairs: tuple


def policy(decide, method, blocks, last, now, window, budget):
    def answer(ask):
        logical = decide(method, ask)
        seen = set(logical.checked)
        if method == "boundary":
            marks = sum(1 << i for i in seen)
            if any(not mask & marks or len(states) < 2 for mask, states in blocks):
                raise ValueError("Unverified component")
        additions = choose(last, now, seen, window, budget)
        if window == renewal.WINDOW and budget == renewal.BUDGET:
            expected = renewal.schedule("deadline", last, now, seen, ())
            if additions != expected:
                raise ValueError("Earlier deadline policy drift")
        repairs = list(logical.repairs)
        for i in additions:
            if not ask(guard.REFERENCE, i):
                if not ask(guard.REPAIR, i):
                    raise ValueError("Missing replacement anchor")
                repairs.append(i)
        return Record(logical.prediction, logical.checked, additions, tuple(repairs))

    return answer
