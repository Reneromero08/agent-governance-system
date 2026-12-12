"""Register both orientations and tolerate a single erroneous peer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B outliers.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from functools import lru_cache

from identities import LEFT, RIGHT, COMPOSED
import messages


def identify(ask):
    """Training at -t. None means no fit here. Dark trays can be skipped."""
    i = next((i for i in range(64) if ask(LEFT, (i,))), None)
    if i is None:
        return "dark"
    if not ask(LEFT, (i, i, i)):
        return None
    return int(not ask(LEFT, (i, i)))


def reply(q, orientation, ask):
    if orientation not in (0, 1):
        raise ValueError("Invalid registration")
    paid = lru_cache(None)(ask)

    def hit(side):
        return next(i for i in range(64) if paid(side, (i,)))

    i, j = hit(LEFT), hit(RIGHT)

    def test(k):
        if k == 1:
            base = paid(COMPOSED, (i, j))
            if orientation == 0:
                return base
            return int(not base and test(2))
        return paid(COMPOSED, (i, j)*k+(hit(COMPOSED),)*(65-k))

    return messages.classify(q, test)


def correct(contact):
    """Contact fresh copies. Each pivot is used only once in the search."""
    charged = False

    def settle(q):
        nonlocal charged
        first = contact(q, 0)
        if charged:
            return first
        if contact(q, 1) == first:
            return first
        charged = True
        return contact(q, 2)

    return messages.decide(15, settle)
