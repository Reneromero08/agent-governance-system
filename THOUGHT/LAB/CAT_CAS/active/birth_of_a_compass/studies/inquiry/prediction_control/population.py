"""Census of one-bit forecasts and optimal interventions using integer comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from fractions import Fraction

import numpy as np

from apparatus import RATES, STATES, active, require, signs


HORIZONS = (1, 2, 4, 8)
WEIGHTS = (92, 70, 46, 20)
require(np.allclose(np.array(WEIGHTS)/100, 1 - 2*np.array(RATES)), "Rates changed")


def partitions():
    # Set the reading at state zero to 0 to remove the global polarity.
    return (np.arange(1, 1 << 15)[:, None] << 1 >> np.arange(16)) & 1


def best_forecast(choices, z, h):
    """Count all maximizers, including unbalanced competitors. Use unbounded ints."""
    energy = (choices @ z)**2
    k = choices.sum(axis=1)
    weights = [w**(2*h) for w in WEIGHTS]
    best = Fraction(-1)
    winners = []
    for i, (row, size) in enumerate(zip(energy.tolist(), k.tolist(), strict=True)):
        num = sum(v*w for v, w in zip(row, weights, strict=True))
        gain = Fraction(num, 4*size*(16-size)*100**(2*h))
        if gain > best:
            best, winners = gain, [i]
        elif gain == best:
            winners.append(i)
    return best, choices[winners]


def census():
    z = signs(STATES)
    choices = partitions()
    # Finite hypotheses of Objectives.passive_gap, independent of the horizon.
    projections = (choices @ z)**2
    k = choices.sum(axis=1)
    bound = k*(16-k)
    require(np.all(projections.sum(axis=1) <= bound), "Excess projected energy")
    saturating = choices[projections[:, 0] == bound]
    require(np.array_equal(saturating, (z[:, 0] < 0)[None, :]), "Nonunique saturation")
    rows = {}
    for h in HORIZONS:
        gain, winners = best_forecast(choices, z, h)
        require(len(winners) == 1, "Nonunique passive optimum")
        slow = 1 - 2*winners[0]
        require(np.array_equal(slow, z[:, 0]), "Unexpected forecast partition")
        w = np.array([v**h for v in WEIGHTS], dtype=np.int64)
        matches, errors, returns, crossed = {}, {}, {}, {}
        for mask in range(1, 16):
            effects = np.where(active(mask), -1, 1)
            counts, scores, swaps = [], [], []
            for goal in z:
                values = z * goal * w
                stay = values.sum(axis=1)
                reverse = values @ effects
                require(np.all(stay != reverse), "Tied action")
                policy = np.where(stay > reverse, 1, -1)
                misses = int((policy != slow).sum())
                counts.append(min(misses, 16-misses))
                scores.append(int(np.maximum(stay, reverse).sum()))
                swaps.append(max(int(np.where(slow == b, stay, reverse).sum()) for b in (-1, 1)))
            require(len(set(counts)) == len(set(scores)) == len(set(swaps)) == 1,
                    "Goal symmetry changed")
            matches[str(mask)] = counts.count(0)
            errors[str(mask)] = counts[0]
            returns[str(mask)] = .5 + scores[0]/(16*8*100**h)
            crossed[str(mask)] = .5 + swaps[0]/(16*8*100**h)
        rows[str(h)] = dict(passive_gain=str(gain), winners=len(winners),
                            dominant_margin=int(w[0]-sum(w[1:])), denominator=100**h,
                            matched=sum(matches.values()), by_actuator=matches,
                            mismatches_per_goal=errors, optimal_reward=returns,
                            best_from_forecast=crossed)
    return dict(partitions=len(choices), goals=len(z), masks=15,
                saturating=len(saturating), horizons=rows)
