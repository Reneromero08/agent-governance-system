"""Check the selected symmetric rule and the price of a no-regression requirement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from history import (HOME, HORIZON, baseline, check, prepare, seal, source_hashes)
from edges import EVEN, ODD
from protection import LOCK, evaluate, table

# (unit, even, three related upgrade worlds, odd). Exploratory
# choices, in order. The first and selected rules are replayed by
# default. The search mode additionally reruns all other proposals.
TRIALS = [
    (5, 10, 6, 10), (2, 10, 3, 40), (1, 25, 2, 100), (2, 200, 3, 140),
    (2, 800, 3, 200), (2, 230, 3, 190), (2, 260, 3, 210), (1, 102, 1, 90),
    (5, 515, 6, 445), (1, 94, 1, 88), (1, 94, 1, 85), (1, 98, 1, 88),
    (1, 92, 1, 87), (5, 459, 5, 434), (5, 462, 5, 434), (2, 185, 2, 174),
]
SELECTED = (5, 462, 5, 434)


def run(write=False, search=False):
    check((EVEN, ODD) == (28, 41), "Different parity worlds")
    payoff = table(prepare())

    def attempt(trial):
        b, e, g, o = trial
        return evaluate(payoff, b, {EVEN: e, 35: g, ODD: o})

    first = attempt(TRIALS[0])
    chosen = attempt(SELECTED)
    check(min(first["delta"]) < 0 < min(chosen["delta"]), "Protection failed")
    if search:
        for trial in TRIALS:
            if trial in (TRIALS[0], SELECTED):
                continue
            tested = attempt(trial)
            check(min(tested["delta"]) <= 0 or tested["totals"]["all"] <= chosen["totals"]["all"],
                  "Better proposal")
    b = chosen["unit"]
    floor = baseline()["selective"]
    minimum_bonus = sum((c-b)*x for c, x in zip(chosen["weights"], floor))
    numerator = chosen["weighted_optimum"]-minimum_bonus
    limit = b*70*12**HORIZON
    slack = numerator-b*chosen["totals"]["all"]
    check(0 <= slack and slack*1000000 < 11*limit, "Gap exceeds 0.0011 percentage points")
    files = [*LOCK, "protection.py", "floors.py"]
    record = dict(hashes=source_hashes(HOME, files), first=first, chosen=chosen,
                  trials=TRIALS, selected=SELECTED, floor_bonus=minimum_bonus,
                  upper_numerator=numerator, denominator=limit, gap_numerator=slack)
    seal("protected.json", record, write)
    return record
