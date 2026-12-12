"""Simulated plant, including hidden laws, actuator reach and support readout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
from functools import lru_cache
from typing import NamedTuple

import calibrate as cal

CONDITIONS = ("identity", "shift", "double", "mixed", "stuck", "target_slip",
              "cycle", "spoof", "substitute")
ALLOWED = {"Raw": {cal.FINAL},
           "Zero": {cal.REF0, cal.FINAL},
           "Both": {cal.REF0, cal.REF1, cal.FINAL},
           "Reference": {cal.REF0, cal.REF1, cal.FINAL},
           "Local": {cal.SECOND, cal.TOTAL, cal.CHAIN, cal.FINAL}}


@lru_cache(None)
def affine(p, gain=1, offset=0):
    return tuple((m*gain + offset) % p for m in range(p))


def settings(p, rng):
    """Each bank gets a different assignment, shared for one block."""
    shift = rng.randrange(1, p)
    gain = rng.randrange(2, p)
    maps = [affine(p), affine(p, 1, shift), affine(p, gain),
            affine(p, rng.randrange(2, p), rng.randrange(1, p))]
    rng.shuffle(maps)
    cycle = (0, 1, *range(3, p), 2)
    return [dict(zip(CONDITIONS, (
        affine(p), affine(p, 1, 1), affine(p, 2), mixed, affine(p, 0, rng.randrange(p)),
        affine(p, 1, 1), cycle, affine(p, 1, 1), affine(p)), strict=True))
            for mixed in maps]


class Plant(NamedTuple):
    p: int
    standards: tuple
    row: tuple
    physical: tuple
    ref_map: tuple
    observed: tuple
    counterfactual: tuple | None


def setup(condition, p, refs, x, y, law):
    row = y if condition == "substitute" else x
    # In spoof, the dishonest readout simulates a perfect actuator even on
    # the references. Physical delivery is still scored using the slipped law.
    seen = affine(p) if condition == "spoof" else law
    ref_map = affine(p) if condition == "target_slip" else seen
    paired = row if condition in ("substitute", "spoof") else None
    return Plant(p, refs, row, law, ref_map, seen, paired)


def read(plant, channel, m):
    if channel in (cal.REF0, cal.REF1):
        a, b, _ = plant.standards[channel]
        return (b + plant.ref_map[m]*a) % plant.p == 0
    a, b, c = plant.row
    k = plant.observed[m]
    if channel == cal.CHAIN:
        k += plant.observed[0]
    term = c if channel == cal.TOTAL else b
    return (term + k*a) % plant.p == 0


def honest(plant, channel, m):
    """Ideal world. The second pulse in (m,0) leaves this copy unchanged."""
    row = plant.standards[channel] if channel < 2 else plant.counterfactual
    return (row[2 if channel == cal.TOTAL else 1] + m*row[0]) % plant.p == 0


def purchase(name, plant, t):
    p = plant.p
    allowed = ALLOWED[name]
    paid = []
    pulses = 0

    def ask(ch, m):
        nonlocal pulses
        if ch not in allowed or not 0 <= m < p:
            raise ValueError("Access outside interface")
        bit = read(plant, ch, m)
        if plant.counterfactual and bit != honest(plant, ch, m):
            raise ValueError("Paired worlds separated")
        paid.append((ch, m, bit))
        pulses += 1 + (ch == cal.CHAIN)
        return bit

    result = cal.decide(name, p, t, ask)
    if result.command is not None and paid[-1][:2] != (cal.FINAL, result.command):
        raise ValueError("Unpaid final challenge")
    if pulses > 4*p + 1:
        raise ValueError("Budget exceeded")

    # A second run sees only the transcript. Order, multiplicity and the
    # distinction between a diagnostic and a new purchase are significant.
    trace = iter(paid)

    def replay(ch, m):
        recorded, sent, bit = next(trace)
        if recorded != ch or sent != m:
            raise ValueError("Divergent replay")
        return bit

    if cal.decide(name, p, t, replay) != result or next(trace, None) is not None:
        raise ValueError("Transcript mismatch")
    return result, pulses, len(paid)
