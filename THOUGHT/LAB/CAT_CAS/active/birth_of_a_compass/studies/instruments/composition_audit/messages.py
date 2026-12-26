"""Distinguish the two surviving offsets with one bit per consulted peer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B drift.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from typing import NamedTuple

from identities import LEFT, RIGHT, COMPOSED


class Query(NamedTuple):
    pivot: int
    level: int
    inherited: int


def register(ask):
    """At the designed training input the target effect should be zero."""
    label = next(i for i in range(64) if ask(LEFT, (i,)))
    return ask(LEFT, (label, label))


def classify(q, divisible):
    """divisible(k) asks if k times the peer residual vanishes."""
    if divisible(1):
        return 1
    count = 1 << (5-q.level)
    if not divisible(count):
        return q.inherited
    if q.inherited or count == 2 or divisible(2):
        return 0
    return 1


def reply(q, ask):
    """The peer knows no private arithmetic coordinate or operand."""
    def scan(side):
        return next(j for j in range(64) if ask(side, (j,)))

    left, right = scan(LEFT), scan(RIGHT)
    composed = None

    def divisible(k):
        nonlocal composed
        if k == 1:
            return ask(COMPOSED, (left, right))
        if composed is None:
            composed = scan(COMPOSED)
        word = (left, right)*k + (composed,)*(65-k)
        return ask(COMPOSED, word)

    return classify(q, divisible)


def decide(radius, contact):
    """Each child keeps half of the unresolved pairs and one possible exit bit."""
    if not 0 <= radius <= 15:
        raise ValueError("Overlapping ranges")
    pending = tuple(range(-radius, radius+1))
    inherited = 1
    level = 0
    while pending:
        q = Query(pending[0], level, inherited)
        bit = contact(q)
        if bit not in (0, 1):
            raise ValueError("Invalid message")
        pending = pending[1::2] if bit == inherited else pending[2::2]
        inherited = bit
        level += 1
    return inherited
