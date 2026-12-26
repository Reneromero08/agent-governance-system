"""Fit a single repeat-invariant Boolean feature by passive forecast error.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "independent_instruments"))
from switches import PARITY, basis, project


@dataclass(frozen=True)
class Forecast:
    checks: tuple
    mask: int
    head: np.ndarray
    ties: int

    def read(self, taps):
        return PARITY[project(taps, self.checks) & self.mask]


def fit(views, target):
    checks = basis(views)
    code = project(views[:, 0], checks)
    best, ties = None, 0
    for mask in range(1, 1 << len(checks)):
        bit = PARITY[code & mask]
        n = np.bincount(bit, minlength=2)
        if not n.all():
            continue
        sums = np.stack([target[bit == b].sum(axis=0) for b in range(2)])
        # Within-class squared loss = total energy minus this explained energy.
        score = sum(Fraction(int(v @ v), int(k)) for v, k in zip(sums, n, strict=True))
        if best is None or score > best:
            best, winner, head, ties = score, mask, sums/n[:, None], 1
        elif score == best:
            ties += 1
    if best is None:
        raise ValueError("No nonconstant parity available")
    head.setflags(write=False)
    return Forecast(checks, winner, head, ties)
