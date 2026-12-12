"""Recover a joint family of two inputs and the identity of their operation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"moving_reference"))
import edge
import observer

LEFT, RIGHT, COMPOSED = 0, 1, 2


def identity(size, ask):
    """Return a local command turning the left input into the identity."""
    j = next(j for j in range(size) if ask(RIGHT, (j,)))
    return next(t for t in range(size) if ask(COMPOSED, (j, t)))


def join(ab, ac, bc):
    """Carry every jointly supported depth triple. Empty means a violated model."""
    choices = {(a, b, c) for a, b in ab for x, c in ac if a == x and (b, c) in bc}
    if not choices or len(choices) > 2:
        raise ValueError("Incompatible projections")
    return tuple(sorted(choices))


def local(service, ask):
    """The third row is virtual. Physical input 2 is the output of composition."""
    paid = lru_cache(None)(ask)
    t = identity(service.ordinary.size, paid)

    def query(i, word):
        if i == 2:
            return paid(LEFT, (t,)+word)
        return paid(i, word)

    def two(x, y):
        axes, _ = edge.measure(service, lambda side, word: query((x, y)[side], word))
        return axes

    return join(two(0, 1), two(0, 2), two(1, 2))


def collect(model, zero, plan, read):
    axes = [read(i, group) for i, group in zip(plan.witnesses, plan.groups, strict=True)]
    family = tuple(tuple(observer.expand(model, zero, plan.groups, levels)
                         for levels in zip(*choice, strict=True)) for choice in product(*axes))
    if len(family) not in (1, 2) or len(set(family)) != len(family):
        raise ValueError("Unexpected family")
    return family


def verdict(family, zero):
    if not family:
        raise ValueError("Missing evidence")
    values = {third == zero for _, _, third in family}
    if len(values) != 1:
        return "open"
    return "faithful" if True in values else "faulty"
