"""Choose checks from the reported equation alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect coherent false equations with controlled observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a detection decision for calibration
"""
from math import prod

PANEL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
NAMES = ("Repeat", "Level", "Bracket", "Occupied", "Random", "Directed")


def directed(row, p):
    """For a fresh p the predicted second term vanishes modulo p."""
    a, b, _ = row
    return (-b*pow(a, -1, p)) % p


def shear_plan(row, primes, rng=None):
    a, b, _ = row
    checks = []
    for p in primes:
        m = directed(row, p) if rng is None else rng.randrange(p)
        checks.append((("shear", p, m), (b+m*a) % p == 0))
    return tuple(checks)


def plans(row, initial, cap, rng):
    """Both fresh-prime plans see the same shuffled panel without replacement."""
    whole = prod(row)
    occupied = [p for p in PANEL if whole % p == 0]
    fresh = [p for p in PANEL if whole % p != 0]
    rng.shuffle(fresh)
    rng.shuffle(occupied)
    bracket = []
    for p, term, e in initial:
        level = max(e, cap+1)
        bracket.append((("level", p, term, level), e >= level))
        if e > cap:
            bracket.append((("level", p, term, e+1), False))
    return ((), tuple(bracket[:1]), tuple(bracket), shear_plan(row, occupied, rng),
            shear_plan(row, fresh, rng), shear_plan(row, fresh))


def inspect(plan, limit, ask):
    """Only disagreements justify withholding the reported sum."""
    spent = 0
    for query, predicted in plan[:limit]:
        spent += 1
        if ask(query) != predicted:
            return True, spent
    return False, spent
