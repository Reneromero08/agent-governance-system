"""Maintain every four-pattern support and choose a subset to reduce uncertainty about the purchase.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from itertools import combinations

import numpy as np

SUPPORTS = list(combinations(range(8), 4))
MENUS = (1, 2, 4, 3, 5, 6, 7)
CAP = 72
ARMS = ("choose", "single", "pair", "all")


def output(population):
    # High actions score eight and low actions six. Maximize the
    # number of high scores available across all four panels.
    def total(menu):
        return sum(bool(row & menu) for row in population)
    return int(total(7) > max(map(total, (3, 5, 6))))


def mass(population, menu, misses):
    # A low action can pass all four attempts with probability 81/256.
    total = 0
    for row in population:
        if row & misses:
            continue
        low_hit = (menu & ~row & ~misses).bit_count()
        total += 175**misses.bit_count() * 81**low_hit * 256**(menu & row).bit_count()
    return total


def likelihoods():
    columns, locations, group = [], {}, []
    for j, mask in enumerate(MENUS):
        for result in range(8):
            if result & ~mask:
                continue
            locations[mask, result] = len(columns)
            group.append(j)
            columns.append([mass(w, mask, result)/(4*256**mask.bit_count()) for w in SUPPORTS])
    return np.array(columns), locations, np.array(group)


PROB, WHERE, GROUP = likelihoods()
UP = np.array([output(w) for w in SUPPORTS], dtype=bool)
POS = PROB[:, UP].copy()
SIZES = np.array([m.bit_count() for m in MENUS])


def pick(p, yes, budget, arm):
    if arm == "all":
        return 7 if budget >= 3 else 0
    predicted = PROB @ p
    diff = (POS @ p[UP]) - yes*predicted
    change = np.divide(diff*diff, predicted, out=np.zeros_like(diff), where=predicted > 0)
    gain = np.bincount(GROUP, weights=change)/SIZES
    top = (3, 6, 7)[min(budget, 3)-1]
    if arm == "single":
        top = 3
    if arm == "pair":
        top = min(top, 6)
    priority = np.round(gain[:top], 11)
    idx = int(priority.argmax())
    return MENUS[idx] if priority[idx] > 0 else 0


def recommend(arm, observe):
    """The only source of test information is the paid observation callback."""
    if arm not in ARMS:
        raise ValueError("Unknown policy")
    p = np.full(len(SUPPORTS), 1/len(SUPPORTS))
    left = CAP
    while True:
        yes = p[UP].sum()
        if yes >= .99 or yes <= .01:
            return int(yes >= .99), "confident"
        if not left:
            return None, "budget"
        mask = pick(p, yes, left, arm)
        if not mask:
            return None, "flat"
        observed = observe(mask)
        left -= mask.bit_count()
        p *= PROB[WHERE[mask, observed]]
        scale = p.sum()
        if scale <= 0:
            raise ValueError("Impossible observation")
        p /= scale
