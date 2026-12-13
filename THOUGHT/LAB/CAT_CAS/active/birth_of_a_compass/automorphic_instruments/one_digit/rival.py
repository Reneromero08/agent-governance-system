"""Compute the first possible loss of a strict maximum-norm neighbor with integer noise.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stability192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from itertools import product

from digitbase import require

TICK = 10**9
LIMIT = 30_000_000


def distance(x, y):
    return max(abs(u-v) for u, v in zip(x, y, strict=True))


def clamp(x, y, e):
    return max(x-e, min(x+e, y))


def attempt(x, y, z):
    """Least integer perturbation for a competing distance no greater than the matched one."""
    D = distance(x, z)
    all_cases = []
    for j, sign in product(range(len(x)), (-1, 1)):
        s = sign*(x[j]-y[j])
        t = sign*(y[j]-z[j])
        e = max(0, (1-s)//2, (D-s+3)//4, (t+1)//2)
        all_cases.append((e, j, sign))
    return min(all_cases)


def shift(x, y, z, e, j, sign):
    a = [clamp(v, w, e) for v, w in zip(x, z, strict=True)]
    a[j] = x[j]+sign*e
    b = list(y)
    b[j] -= sign*e
    c = [clamp(v, w, e) for v, w in zip(z, a, strict=True)]
    require(distance(a, c) <= distance(a, b), "Rival did not reach partner")
    require(max(distance(x, a), distance(y, b), distance(z, c)) == e, "Incorrect displacement")
    return a, b, c


def reject(x, y):
    d = distance(x, y)
    require(d <= LIMIT, "Partner outside matching limit")
    e = (LIMIT-d)//2+1
    j = next(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if abs(a-b) == d)
    sign = 1 if x[j] >= y[j] else -1
    a, b = list(x), list(y)
    a[j] += e*sign
    b[j] -= e*sign
    require(distance(a, b) > LIMIT >= d+2*(e-1), "Gate witness")
    return e, a, b


def stable(rows):
    return all(0 < x[0] < x[1] < x[2] for x in rows)


def exhaustive():
    """Independent decision check over small signed one- and two-dimensional examples."""
    checked = 0
    for n in (1, 2):
        points = tuple(product((-1, 0, 1), repeat=n))
        for x, y, z in product(points, repeat=3):
            e, j, sign = attempt(x, y, z)
            shift(x, y, z, e, j, sign)
            # For a fixed changed center the partner can be moved away by
            # exactly r and the rival can be moved closer by up to r.
            def feasible(r):
                for u in product(*(range(v-r, v+r+1) for v in x)):
                    if distance(u, z) <= distance(u, y)+2*r:
                        return True
                return False

            require(feasible(e) and (e == 0 or not feasible(e-1)), "Threshold mismatch")
            checked += 1
    return checked
