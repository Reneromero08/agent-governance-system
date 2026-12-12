"""Choose between keeping and reversing from randomized reward contrasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    weights: np.ndarray
    dimension: int

    def read(self, taps):
        return ((taps @ self.weights) > 1e-9).astype(int)


def fit(views, actions, reward):
    # Find directions in which changing the loan has no effect.
    _, s, vt = np.linalg.svd(views[:, 0] - views[:, 1], full_matrices=False)
    basis = vt[s <= s.max()*1e-9].T
    # With equal exploration, the conditional mean is E[r|stay] - E[r|reverse].
    contrast = actions * (2*reward - 1)
    coeff = np.linalg.lstsq(views[:, 0] @ basis, contrast, rcond=1e-9)[0]
    weights = basis @ coeff
    weights.setflags(write=False)
    return Policy(weights, basis.shape[1])
