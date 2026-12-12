"""Retain every compatible pair in a chart inferred from paid pulse words.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from math import gcd, prod
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"calibration_drift"))
import guard
import pulse

RESET, TASK = 0, 1


def chains(model, zero):
    """Order each signed implication chain from weakest to strongest."""
    result = []
    for group, states in guard.partitions(model):
        ordered = sorted(guard.learner.indices(group),
                         key=lambda j: model.effects[j][zero[j]][0].bit_count())
        seen = 0
        for i in ordered:
            seen |= 1 << i
            if model.effects[i][zero[i]][0] != seen:
                raise ValueError("Not a chain")
        if len(states) != len(ordered)+1:
            raise ValueError("Incomplete chain")
        result.append(tuple(ordered))
    for out, i, j, code in model.gates:
        for a in (0, 1):
            for b in (0, 1):
                agrees = (code >> (2*a+b)) & 1 == zero[out]
                if agrees != (a == zero[i] and b == zero[j]):
                    raise ValueError("Non-monotone table")
    return tuple(result)


def coordinate(size, step, ask):
    return next(k % size for k in range(1, size+1) if ask((step,)*k))


def local_chart(size, ask):
    """A generator selected using the reset is valid for both inputs."""
    unit = pulse.discover(size, lambda word: ask(RESET, word))
    if unit is None or unit.step is None:
        raise ValueError("Incomplete pulse tray")
    return tuple(coordinate(size, unit.step, lambda word: ask(side, word))
                 for side in (RESET, TASK))


class Axis(NamedTuple):
    joint: tuple
    relative: int


def orders(size, levels):
    base = next((v for v in range(2, size+1) if v**levels == size), None)
    if base is None:
        raise ValueError("Chain and local period disagree")
    return tuple(base**k for k in range(1, levels+1))


def local_family(size, levels, old, reset, task):
    """One unknown change of generator governs both absolute readings."""
    periods = orders(size, levels)

    def depth(value):
        return sum(value % d == 0 for d in periods)

    choices = {(depth(u*old-reset), depth(u*old-task))
               for u in range(1, size) if gcd(u, size) == 1}
    return Axis(tuple(sorted(choices)), depth(reset-task))


class Report(NamedTuple):
    axes: tuple
    relative: bytes
    bounds: tuple
    sizes: tuple


def expand(model, zero, groups, depths):
    state = 0
    for group, level in zip(groups, depths, strict=True):
        for k, i in enumerate(group):
            state |= (zero[i] ^ (k >= level)) << i
    value = guard.expand(model, state)
    return bytes((value >> j) & 1 for j in range(model.size))


def summarize(model, zero, groups, axes):
    """Each marginal extremum is attainable across all components."""
    sizes = []
    bounds = []
    for side in (RESET, TASK):
        feasible = [{pair[side] for pair in axis.joint} for axis in axes]
        sizes.append(prod(map(len, feasible)))
        bounds.append(tuple(expand(model, zero, groups, map(extreme, feasible))
                            for extreme in (min, max)))
    sizes.append(prod(len(axis.joint) for axis in axes))
    relative = expand(model, zero, groups, (a.relative for a in axes))
    return Report(tuple(axes), relative, tuple(bounds), tuple(sizes))


def estimate(model, zero, local):
    groups = chains(model, zero)
    axes = [local(group[-1], len(group)) for group in groups]
    return summarize(model, zero, groups, axes)
