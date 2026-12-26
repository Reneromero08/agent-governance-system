"""Certify the shortest noisy transcript permitting a positive deployment decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from fractions import Fraction
from itertools import product

import numpy as np

from landing_source import HOME, check, seal, source_hashes
from motion import ADJ, ID, available, mask
from detector import DEN, DISTINCT, SAME
from use_landing import COEFS, margin


def best_at_two():
    actions, design = available((0, 1, 2))
    # 01 and 10 have identical likelihood. Every shorter history
    # extends to length two via a constant mask.
    labels = [(i, y) for i in range(len(actions)) for y in (0, 1, 3)]
    table = np.asarray([np.where(design[i], SAME[y], DISTINCT[y]) for i, y in labels])
    check(table.shape == (375, 44) and 44*DEN**2*2 < 2**63, "Integer envelope")
    edges = ADJ[ID].reshape(44, 121)
    best = [Fraction(0) for _ in range(12)]
    # Ranking 11 adjacent weights separately for each B label gives
    # the best warm record of each size for that choice of reading.
    # Compare exact fractions by grouping common denominators.
    for row in table:
        w = row*table
        n = w.sum(axis=1)
        joint = (w @ edges).reshape(len(table), 11, 11)
        top = np.sort(joint, axis=1)[:, ::-1, :].cumsum(axis=1).max(axis=2)
        for den in set(n.tolist()):
            values = top[n == den].max(axis=0).tolist()
            for i, z in enumerate(values):
                best[i+1] = max(best[i+1], Fraction(z, den))
    check(best[-1] == 2 and all(c > 0 for a, c, n in COEFS[1:]), "Monotonicity")
    return best, len(table)**2


def run(write=False):
    best, checked = best_at_two()
    scores = [margin(i, x) for i, x in enumerate(best)]
    probe = (1, 0, 11)
    weights = [(SAME[3] if z else DISTINCT[3])**3 for z in mask(probe)]
    # Three repetitions on fresh words with two hits each, followed
    # by a new deployment with hits at A10, A0 and A1. Read B0.
    near = [(int(ADJ[k, [10, 0, 1], 0].sum())) for k in ID]
    t = Fraction(sum(v*b for v, b in zip(weights, near)), sum(weights))
    active = margin(3, t)
    check(max(scores) < 0 < active, "Minimum purchase count")
    check(sum(near) == 24 and all(near[i] == 2 for i, z in enumerate(mask(probe)) if z),
          "Three-hit stencil")
    out = dict(hashes=source_hashes(HOME, ["first_gain.py", "scores.json"]),
               ordered_pairs=checked, upper=list(map(str, best)), margins=list(map(str, scores)),
               probe=probe, probability=str(Fraction(sum(weights), 44*DEN**3)),
               witness=str(t), gain=str(active))
    seal("earliest.json", out, write)
    print("Best margin by two", float(max(scores)), "witness", float(active), flush=True)
    return out
