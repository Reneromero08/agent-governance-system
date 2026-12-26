"""Evaluate compatible physical worlds and composed preparations independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from types import SimpleNamespace

from shifted_lab import boundary, require
import oracle


def verify(session, offset, family):
    """The identity of addition with offset c has displacement -c."""
    device = session.device
    trial = SimpleNamespace(device=device, laws=session.laws, shifts=(*session.shifts, -offset))
    outer = boundary.independently(trial)
    require(set(family) == outer, "Inexact joint family")
    truth = tuple(device.live.measure(x) for x in trial.shifts)
    require(truth in outer, "Physical truth missing")
    return truth


def change(device, laws, pair, offset):
    """Scale the full period, changing the law as well as the preparations."""
    period = device.period
    u = oracle.lift(period, 64, 33)
    require(u == 1+period//2 and device.origin % 2 == 1, "Unexpected order or origin")
    (r, d, neg), new = oracle.transform(device, laws, (*pair, -offset), u)
    other = -neg % period
    require(other == (offset+(1-offset % 2)*(period//2)) % period, "Offset action")
    return (r, d), new, other


def trees(device, x, offset, y, other):
    """Every ordered labelled tree through five leaves, without merging values."""
    period = device.period
    u = oracle.lift(period, 64, 33)
    z = device.origin
    terms = {1: list(zip(x, y, strict=True))}
    for n in range(2, 6):
        terms[n] = [((a+b+offset) % period, (c+d+other) % period)
                    for k in range(1, n)
                    for a, c in terms[k] for b, d in terms[n-k]]
    count = 0
    for rows in terms.values():
        for a, b in rows:
            require((z+u*(a-z)-b) % period == 0, "Expression separated the worlds")
            count += 1
    return count
