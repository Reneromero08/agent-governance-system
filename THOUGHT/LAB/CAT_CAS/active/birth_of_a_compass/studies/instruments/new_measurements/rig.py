"""Private preparations, shuffles and receipts for two calibrated instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from functools import lru_cache
from hashlib import sha256
from math import prod
from pathlib import Path
import sys
from typing import NamedTuple

import invent

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"shared_world"))
import observer


class Reading(NamedTuple):
    signal: str
    pulses: int
    bits: int
    digest: str
    roots: tuple


class Local(NamedTuple):
    chart: observer.Chart | None
    pulses: int
    bits: int
    digest: bytes


@lru_cache(8192)
def train(word, a, b, law):
    """Feed full changed terms through the actual stages, retaining only a bit."""
    size = prod(word)
    paid = bytearray()
    pulses = 0

    def ask(total, first, second):
        nonlocal pulses
        if not 0 <= first < size or second is not None and not 0 <= second < size:
            raise ValueError("Illegal label")
        amount = law[first] + (0 if second is None else law[second])
        pulses += 1 if second is None else 2
        hit = invent.passes(word, b+(amount+total)*a)
        paid.extend((total, first, 255 if second is None else second, hit))
        return hit

    chart = observer.calibrate(size, ask)
    if pulses > 4*size*size-size+1:
        raise ValueError("Walk overspend")
    if chart is None and (pulses != size or any(paid[3::4])):
        raise ValueError("Only an exhaustive miss can mark a width unusable")
    trace = iter(paid)

    def replay(total, first, second):
        if (next(trace) != total or next(trace) != first or
                next(trace) != (255 if second is None else second)):
            raise ValueError("Unpaid reading")
        return bool(next(trace))

    if observer.calibrate(size, replay) != chart or next(trace, None) is not None:
        raise ValueError("Local replay drift")
    return Local(chart, pulses, len(paid)//4, sha256(paid).digest())


def purchase(word, row, delta, laws):
    """Return only signal to the planner. Journal the rest in the evaluator."""
    a, b, _ = row
    rows = (b, b+delta*a)
    left, right = (train(word, a, t, law) for t, law in zip(rows, laws, strict=True))
    digest = sha256(bytes(word)+left.digest+right.digest)
    pulses, bits = left.pulses+right.pulses, left.bits+right.bits
    if left.chart is None or right.chart is None:
        if left.chart is not right.chart:
            raise ValueError("Unpaired failure")
        return Reading(invent.DARK, pulses, bits, digest.hexdigest(), (None, None))

    roots = left.chart.root, right.chart.root
    signal = invent.MATCH if roots[0] == roots[1] else invent.DIFFER
    if signal == invent.DIFFER:
        # Fresh challenges at the same inferred coefficient on both full sums.
        for i, side in enumerate((left, right)):
            label = side.chart.inverse[roots[0]]
            hit = invent.passes(word, rows[i]+laws[i][label]*a)
            digest.update(bytes((label, hit)))
            pulses += 1
            bits += 1
            if hit != (i == 0):
                raise ValueError("Unconfirmed discrepancy")
    return Reading(signal, pulses, bits, digest.hexdigest(), roots)


def instrument_bank(limit, generators):
    return {m: tuple(tuple(rng.sample(range(m), m)) for rng in generators)
            for m in range(2, limit+1)}
