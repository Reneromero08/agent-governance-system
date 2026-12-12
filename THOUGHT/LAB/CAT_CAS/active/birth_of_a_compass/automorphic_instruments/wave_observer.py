"""Predict the critical nodes by integrating an observed odd radial profile.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import numpy as np

from roots import first_three


def predict(grid, samples):
    weights = np.ones_like(samples)*(grid[1]-grid[0])
    weights[[0, -1]] *= .5
    weighted = samples*weights

    def evaluate(t):
        return np.sin(np.outer(t, grid)) @ weighted

    return first_three(evaluate)
