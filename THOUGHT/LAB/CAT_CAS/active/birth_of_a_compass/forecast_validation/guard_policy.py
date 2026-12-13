"""Choose the extent of a proposed change from a posterior over possible alignments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
import numpy as np

from learner_repair import Q, demand
from phase_code import alphabet


def guard(logs, learned, ids, g, code=None):
    factors = np.ones_like(logs)
    if code is not None:
        selected = ids == code
        demand(selected.any(), "Invalid class")
        factors[selected] += 3*len(ids)/selected.sum()
    mass = factors*np.exp(logs-logs.max())
    w = np.rint(Q*(mass @ learned)/mass.sum()).astype(np.int64)
    v = g @ w
    cost = int(w @ v)
    demand(0 <= cost and max(abs(w)) <= Q, "Invalid scale")
    # Terms in units of 1/(8Q) with a common positive multiplier removed.
    demand(int(abs(g).sum())*16*Q*Q < 2**63, "Comparison overflow")
    direction = (16*Q)*(learned @ v)
    for step in range(8, 0, -1):
        if 40*mass[direction <= step*cost].sum() <= mass.sum():
            return [w.tolist(), step]
    return [w.tolist(), 0]


def decide(logs, u, g, packet=None):
    table, ids = alphabet()
    return guard(logs, table @ u.T, ids, g, packet)
