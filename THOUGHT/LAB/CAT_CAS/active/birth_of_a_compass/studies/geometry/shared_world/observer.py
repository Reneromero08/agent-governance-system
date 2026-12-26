"""The local decision rules have no access to the simulator or other observer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from pathlib import Path
import sys
from typing import NamedTuple

sys.path.insert(1, str(Path(__file__).resolve().parent.parent/"intervention_calibration"))
import walk


class Chart(NamedTuple):
    inverse: tuple
    root: int


def calibrate(p, ask):
    """Use the first single hit in the previous walk to locate the root."""
    first = None

    def question(total, m, n):
        nonlocal first
        bit = ask(total, m, n)
        if bit and first is None and not total and n is None:
            first = m
        return bit

    result = walk.recover(p, 0, question)
    if not result.inverse or first is None:
        return None
    return Chart(result.inverse, result.inverse.index(first))


def send(chart, alphabet, secret):
    return chart.inverse[alphabet[secret]]


def listen(chart, alphabet, guess):
    """Commit a local label before the sender's action is visible."""
    return chart.inverse[(chart.root-alphabet[guess]) % len(chart.inverse)]


def decode(guess, bit):
    return guess if bit else 1-guess
