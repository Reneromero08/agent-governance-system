"""Search an unordered tray of local commands using only binary replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pulse_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from typing import NamedTuple


class Local(NamedTuple):
    anchor: int
    step: int | None


def discover(count, ask, blind_first=False):
    """None means dark. Local without a step means an uncertified tray."""
    if count < 1:
        raise ValueError("Empty tray")
    anchor = next((label for label in range(count) if ask((label,))), None)
    if anchor is None:
        return None
    if blind_first:
        return Local(anchor, 0)
    for label in range(count):
        for length in range(1, count+1):
            if ask((anchor,)+(label,)*length):
                if length == count:
                    return Local(anchor, label)
                break
        else:
            return Local(anchor, None)
    return Local(anchor, None)


def comparison(local, length):
    if local.step is None:
        raise ValueError("No certified step")
    return (local.anchor,)+(local.step,)*length
