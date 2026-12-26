"""Choose and correct a pulse using only the purchased support bits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
from typing import NamedTuple

# Every new question starts from a copy. CHAIN appends a second pulse, zero.
REF0, REF1, SECOND, TOTAL, CHAIN, FINAL = range(6)
NAMES = ("Raw", "Zero", "Both", "Reference", "Local")


class Decision(NamedTuple):
    trusted: bool           # Does the raw command map look like identity?
    command: int | None     # None means we could not choose a command.
    alarm: bool | None      # None withholds judgment on this job.


def find(p, channel, guess, ask):
    if ask(channel, guess):
        return guess
    for m in range(p):
        if m != guess and ask(channel, m):
            return m
    return None


def decide(name, p, target, ask):
    """A negative calibration never suffices to accuse the report."""
    stop = Decision(False, None, None)
    if name == "Raw":
        return Decision(True, target, not ask(FINAL, target))
    if name in ("Zero", "Both"):
        first = ask(REF0, 0)
        second = name == "Zero" or ask(REF1, 1)
        if first and second:
            return Decision(True, target, not ask(FINAL, target))
        return stop
    if name == "Reference":
        zero = find(p, REF0, 0, ask)
        if zero is None:
            return stop
        one = find(p, REF1, 1, ask)
        if one is None or one == zero:
            return stop
        m = (zero + target*(one-zero)) % p
        return Decision((zero, one) == (0, 1), m, not ask(FINAL, m))
    if name != "Local":
        raise ValueError(name)
    u = find(p, SECOND, target, ask)
    if u is None:
        return stop
    v = find(p, TOTAL, (u-1) % p, ask)
    if v is None or v == u:
        return stop
    w = find(p, CHAIN, u, ask)
    if w is None:
        return stop
    # F(u) = r, F(v) = r-1, F(w)+F(0) = r. Thus h = 1/g, j = d/g.
    h, j = (u-v) % p, (u-w) % p
    m = (h*target-j) % p
    hit = ask(FINAL, m)
    if hit != (m == u):
        return Decision(False, m, None)
    return Decision((h, j) == (1, 0), m, not hit)
