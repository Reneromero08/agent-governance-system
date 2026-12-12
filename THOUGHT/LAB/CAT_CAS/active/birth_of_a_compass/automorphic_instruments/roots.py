"""Extract the first three sign-change roots on a fixed interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import numpy as np
from scipy.optimize import brentq


GRID = np.arange(1, 289)*.125


def first_three(evaluate, values=None):
    if values is None:
        values = evaluate(GRID)
    zeros = []
    for j in range(len(GRID)-1):
        if values[j] == 0 and values[j+1] != 0:
            found = GRID[j]
        elif np.sign(values[j])*np.sign(values[j+1]) < 0:
            found = brentq(lambda t: float(evaluate([t])[0]), GRID[j], GRID[j+1],
                            xtol=1e-11)
        else:
            continue
        zeros.append(round(float(found), 9))
        if len(zeros) == 3:
            break
    return zeros
