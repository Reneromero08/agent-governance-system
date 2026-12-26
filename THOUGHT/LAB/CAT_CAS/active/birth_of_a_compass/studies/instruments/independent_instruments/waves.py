"""Continuous observer. Derive a direction from repeat and time differences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import dataclass

import numpy as np


TOL = 1e-9


@dataclass(frozen=True)
class Filter:
    mean: np.ndarray
    direction: np.ndarray
    dimension: int
    ties: int

    def response(self, samples):
        return (samples - self.mean) @ self.direction

    def read(self, samples):
        return self.response(samples) > TOL


def fit(examples):
    width = examples.shape[-1]
    residual = (examples[:, :, 0] - examples[:, :, 1]).reshape(-1, width)
    _, size, axes = np.linalg.svd(residual, full_matrices=False)
    invariant = axes[size <= TOL*size[0]].T
    stream = examples[:, :, 0].reshape(-1, width)
    center = stream.mean(axis=0)
    projected = (stream-center) @ invariant
    _, size, axes = np.linalg.svd(projected, full_matrices=False)
    keep = size > TOL*size[0]
    whiten = invariant @ (axes[keep].T * (np.sqrt(len(stream))/size[keep]))
    normalized = ((stream-center) @ whiten).reshape(len(examples), 2, -1)
    delta = normalized[:, 1]-normalized[:, 0]
    _, loss, modes = np.linalg.svd(delta, full_matrices=False)
    tied = modes[(loss-loss[-1]) <= TOL*max(1.0, loss[0])]
    # In an exact tie choose the projection of the first available local
    # axis. This also fixes the arbitrary sign of a simple singular vector.
    subspace = whiten @ tied.T
    first = np.flatnonzero(np.linalg.norm(subspace, axis=1) > TOL)[0]
    coeff = subspace[first]
    direction = subspace @ (coeff/np.linalg.norm(coeff))
    return Filter(center, direction, int(keep.sum()), len(tied))
