"""Carry coupled alternatives at eight swaps, then design one additional test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B boundary.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from itertools import product
from typing import NamedTuple

import observer
import votes


class Local(NamedTuple):
    ordinary: votes.Service
    odds: tuple


def prepare(old, signals):
    ordinary = votes.compile_service(old, signals, 8)
    if ordinary is not None:
        return Local(ordinary, ())
    if len(old.effects) != 64 or len(signals) != 6 or old.root % 2 == 0:
        raise ValueError("Uncertified tray")
    lower = votes.compile_service(old, signals[:-1], 8)
    if lower is None or sum(x == signals[-1][0] for x in signals[-1]) != 1:
        raise ValueError("Uncertified lower levels")
    odds = sorted((old.root*pow(x, -1, 64) % 64, j) for j, x in enumerate(old.effects) if x % 2)
    if len(odds) != 32:
        raise ValueError("Incomplete odd chart")
    return Local(lower, tuple(odds))


def decide(odds, fire):
    """Assumes the preparation already passed 32. Test old odd labels only."""
    misses = []
    hits = 0
    for k, j in odds:
        if fire((j,)*k):
            hits += 1
            if hits == 17:
                return (1,), "majority"
        else:
            misses.append((k, j))
            if len(misses) == 17:
                return (0,), "majority"
    if len(misses) != hits or hits != 16:
        raise ValueError("Invalid ballot")
    for k, j in misses:
        if not fire((j,)*((k+32) % 64)):
            return (1,), "broken_tie"
    return (0, 1), "paired"


def measure(service, ask):
    depths, _ = votes.interrogate(service.ordinary, ask)
    if not service.odds or max(depths) < 5:
        return (depths,), "lower"
    side = depths.index(5)
    other = 1-side
    options, kind = decide(service.odds, lambda word: ask(side, word))
    equal = None
    if depths[other] == 5:
        j = next(j for j in range(64) if ask(side, (j,)))
        equal = bool(ask(other, (j,)))
    pairs = []
    for bit in options:
        pair = list(depths)
        pair[side] += bit
        if equal is not None:
            pair[other] += bit if equal else 1-bit
        pairs.append(tuple(pair))
    return tuple(pairs), kind


def family(model, zero, plan, read):
    axes = [read(i, group) for i, group in zip(plan.witnesses, plan.groups, strict=True)]
    return tuple(tuple(observer.expand(model, zero, plan.groups, row) for row in zip(*choice))
                 for choice in product(*axes))


class Intervention(NamedTuple):
    tray: int
    side: int
    column: int


def design(plan, answers):
    if len(answers) == 1:
        return None
    if len(answers) != 2:
        raise ValueError("Unexpected family")
    a, b = answers
    for i, group in zip(plan.witnesses, plan.groups, strict=True):
        j = group[-1]
        for s in (0, 1):
            if a[s][j] != b[s][j]:
                return Intervention(i, s, j)
    raise ValueError("No disputed level")


def scan(test, size, ask):
    return next(j for j in range(size) if ask(1-test.side, (j,)))


def choose(answers, zero, test, bit):
    if bit not in (0, 1):
        raise ValueError("Invalid reply")
    match, = [a for a in answers if (a[test.side][test.column] == zero[test.column]) == bool(bit)]
    return match
