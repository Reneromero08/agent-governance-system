"""Post-hoc reporting guard for exact signed dynamics and the learned relation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import numpy as np


def guarded(model, pair, table, estimate):
    """Treat a positive estimate as an upper bound until coverage is checked.

    Requires noiseless signed permutations, balanced inputs, and an exact
    predictive model. The forecasts are input-output correlations. Each
    column of a lag matrix points to the one supplying input coordinate.
    """
    if table not in (6, 9):
        return None, "unknown_relation"
    if estimate == 0:
        return 0, "zero_bound"
    i, j = pair
    n = len(model.basis)
    if len(model.forecasts) < n:
        return None, "short_horizon"
    path = np.abs(model.forecasts[:n, :, i])
    if not (np.all((path == 0) | (path == 1)) and np.all(path.sum(axis=1) == 1)):
        return None, "invalid_model"
    reached = path.any(axis=0)
    if reached.all():
        return estimate, "covered"
    if not reached[j]:
        return 0, "split"
    return None, "abstain"
