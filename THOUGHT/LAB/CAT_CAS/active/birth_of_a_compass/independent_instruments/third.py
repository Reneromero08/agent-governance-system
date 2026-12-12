"""Fresh-seed extension of the discrete observer with three-way products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B followup.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from switches import basis, project


def monomials(values, width):
    bits = [(values >> i) & 1 for i in range(width)]
    columns = [np.bitwise_and.reduce(subset) for size in (1, 2, 3)
               for subset in combinations(bits, size)]
    return np.column_stack(columns).astype(np.uint16)


@dataclass(frozen=True)
class Cubic:
    checks: tuple
    coefficients: int
    ties: int

    def read(self, values):
        projected = project(values, self.checks).ravel()
        matrix = monomials(projected, len(self.checks))
        params = (self.coefficients >> np.arange(matrix.shape[1])) & 1
        return ((matrix @ params) % 2).reshape(values.shape)


def fit(examples):
    checks = basis(examples)
    alphabet, inverse = np.unique(project(examples[..., 0], checks).ravel(), return_inverse=True)
    count = len(alphabet)
    indices = inverse.reshape(-1, 2)
    edges = np.bincount(count*indices[:, 0] + indices[:, 1],
                        minlength=count**2).reshape(count, count)
    features = monomials(alphabet, len(checks))
    width = features.shape[1]
    if width > 15:
        raise ValueError("Missing independent repeats")
    labels = np.arange(1, 1 << width, dtype=np.uint16)
    truth = (((labels[:, None] >> np.arange(width)) & 1) @ features.T) % 2
    legal = truth.sum(axis=1)*2 == count
    truth = truth[legal]
    changes = np.sum((truth @ edges)*(1-truth) + ((1-truth) @ edges)*truth, axis=1)
    winners = labels[legal][changes == changes.min()]
    return Cubic(checks, int(winners[0]), len(winners))
