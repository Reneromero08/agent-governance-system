"""Schedule and replay checks using only the age of verified measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stream.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from typing import NamedTuple

import guard

WINDOW = 24
BUDGET = 4
METHODS = ("none", "random", "fixed", "oldest", "deadline")


def due(last, now, remaining, window=WINDOW, budget=BUDGET):
    """Return the smallest current quota safe without future free checks."""
    if budget <= 0 or window <= 0 or len(last) > window*budget:
        raise ValueError("Capacity cannot span the panel")
    ordered = sorted(remaining, key=lambda i: (last[i], i))
    quota = 0
    for rank, i in enumerate(ordered, 1):
        room = last[i]+window-now
        if room < 0:
            raise ValueError("Expired before this round")
        quota = max(quota, rank-budget*room)
    if quota > budget:
        raise ValueError("Infeasible deadline history")
    return tuple(ordered[:quota])


def schedule(method, last, now, already, uniform):
    remaining = [i for i in range(len(last)) if i not in already]
    if method == "none":
        return ()
    if method == "random":
        return tuple(i for i in uniform if i not in already)[:BUDGET]
    if method == "fixed":
        return tuple(i for i in remaining if i % WINDOW == (now-1) % WINDOW)
    if method == "oldest":
        return tuple(sorted(remaining, key=lambda i: (last[i], i))[:BUDGET])
    if method == "deadline":
        return due(last, now, remaining)
    raise ValueError(method)


class Tick(NamedTuple):
    prediction: bytes
    checked: tuple
    repairs: tuple
    extra: tuple
    late_repairs: tuple


def tick(ask, decide, method, last, now, uniform):
    result = decide("joint", ask)
    current = set(result.checked)
    extra = schedule(method, last, now, current, uniform)
    if len(extra) > BUDGET or current.intersection(extra) or len(set(extra)) != len(extra):
        raise ValueError("Invalid monitoring charge")
    late = []
    for i in extra:
        if not ask(guard.REFERENCE, i):
            if not ask(guard.REPAIR, i):
                raise ValueError("No valid anchor")
            late.append(i)
    return Tick(result.prediction, result.checked+extra, result.repairs+tuple(late), extra, tuple(late))
