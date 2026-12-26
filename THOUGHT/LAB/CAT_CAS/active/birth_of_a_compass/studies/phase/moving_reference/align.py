"""Bound the loss of calibration by the distance between alternative command charts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B swaps.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from functools import lru_cache
from math import gcd
from typing import NamedTuple

from observer import chains, guard, pulse, RESET, TASK


class Chart(NamedTuple):
    effects: tuple
    root: int
    task: int | None


def chart(size, ask, old=None):
    """Walk backwards by one local generator. No numeric effects are supplied."""
    pulse_at = lambda word: ask(RESET, word)
    local = old or pulse.discover(size, pulse_at)
    if local is None or local.step is None:
        raise ValueError("No certified cycle")
    x = local.anchor
    path = [x]
    for _ in range(size-1):
        complement = next(y for y in range(size) if pulse_at((x, y)))
        if len(path) == 1:
            null = complement
        # effect(complement) = root - effect(x). A hit at the next
        # label requires the effect of x minus one generator step.
        x = next(y for y in range(size) if pulse_at((complement, local.step, y)))
        path.append(x)
    if len(set(path)) != size:
        raise ValueError("Incomplete chart")
    root = path.index(null)
    effects = [None]*size
    for k, label in enumerate(path):
        effects[label] = (root-k) % size
    if effects[local.step] != 1:
        raise ValueError("Wrong generator")
    task = None if old else effects[next(j for j in range(size) if ask(TASK, (j,)))]
    return Chart(tuple(effects), root, task)


def distance(before, after):
    """Cycle length minus one per cycle of the relative permutation."""
    n = len(before)
    if len(after) != n:
        raise ValueError("Mismatched sizes")
    inverse = [0]*n
    for i, x in enumerate(before):
        inverse[x] = i
    used = bytearray(n)
    result = n
    for i in range(n):
        if not used[i]:
            result -= 1
            while not used[i]:
                used[i] = 1
                i = inverse[after[i]]
    return result


@lru_cache(None)
def scales(size):
    base = tuple(range(size))
    return tuple((u, distance(base, tuple(u*j % size for j in base)))
                 for u in range(1, size) if gcd(size, u) == 1)


def protection(old, readings):
    """readings is the observed target bit along the tray's original sweep."""
    n = len(old.effects)
    if len(readings) != n:
        raise ValueError("Truncated comparison table")
    return min((cost for u, cost in scales(n)
                if readings[(1-u)*old.root % n] != readings[0]), default=None)


def inventory(model, full):
    return tuple(range(model.size)) if full else tuple(guard.learner.indices(model.kept))


class Plan(NamedTuple):
    groups: tuple
    witnesses: tuple
    distances: tuple
    bound: int


def select(model, zero, table, full, local_distance):
    """Maximize the guaranteed distance without numeric measurement labels."""
    groups = chains(model, zero)
    selected, distances = [], []
    for group in groups:
        top = group[-1]
        available = []
        for i in inventory(model, full):
            if all(row[top] == zero[top] for row in table if row[i] == zero[i]):
                rating = local_distance(i, top)
                available.append((rating is not None, -(rating or 0), i))
        if not available:
            raise ValueError("No witness")
        finite, negative, i = min(available)
        selected.append(i)
        distances.append(-negative if finite else None)
    worst = min(v for v in distances if v is not None)
    return Plan(groups, tuple(selected), tuple(distances), (worst-1)//2)


def candidates(old, new, budget):
    n = len(old.effects)
    for u, _ in scales(n):
        if distance(old.effects, tuple(u*v % n for v in new.effects)) <= budget:
            yield ((old.root-u*new.root) % n, (old.root-u*new.task) % n)


def predict(model, plan, local):
    """Consume only the possible original bit patterns of each component."""
    masks = [0, 0]
    for group, i in zip(plan.groups, plan.witnesses, strict=True):
        pairs = local(i, group)
        if len(pairs) != 1:
            return None
        for k, state in enumerate(next(iter(pairs))):
            for j, bit in zip(group, state, strict=True):
                masks[k] |= bit << j
    values = [guard.expand(model, mask) for mask in masks]
    return tuple(bytes((v >> j) & 1 for j in range(model.size)) for v in values)
