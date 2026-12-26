"""Score predictive distributions on a new word with exact integer error bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from math import comb, lcm

import numpy as np

from origin_source import HOME, check, read, seal, source_hashes
from lap_law import REP, SIZE, WEIGHT, grouped, joint

UNIT = 10**20


def scrambled(a):
    # Integral law on a larger denominator. Removing either mask's
    # arrangement given both counts yields the same law as removing both.
    m = lcm(*(comb(11, j) for j in range(12)))
    z = np.array([m*int(n)//comb(11, int(k)) for k, n in zip(WEIGHT, SIZE)], dtype=object)
    forget = np.eye(12, dtype=object)[WEIGHT]
    expand = forget*z[:, None]
    c = expand @ grouped(a) @ expand.T
    check(np.all((a @ forget) @ expand.T*m == c), "Residual shape/count interaction")
    check(np.all(grouped(c) == grouped(a)*m**2), "Shuffling altered counts")
    return c, m*m


def distance(a, b, den):
    # Sum of rowwise squared predictive differences, averaged over
    # the named observations. Round each row down in integer units.
    rows = a.sum(axis=1)
    check(np.all(rows == b.sum(axis=1)) and rows.sum() == den, "Marginal")
    total = sum(UNIT*sum(v*v for v in row)//(den*x) for x, row in zip(rows, a-b))
    return [total, total+len(rows)]


def witness(a, b, c):
    i, j = REP.index(3), REP.index(5)
    check(SIZE[i] == SIZE[j] and WEIGHT[i] == WEIGHT[j] == 2, "Equal count")
    check(a[i, i] > a[i, j] and c[i, i] == c[i, j] and b[i, i] == b[i, j], "Arrangement")
    return {name: [round(x[i, k]/x[i].sum(), 12) for k in (i, j)]
            for name, x in (("R", a), ("I", b), ("perm", c))}


def run(write=False):
    cfg = read("design.json")["detected"]["shape"]
    a, b, den = joint(cfg["r"], cfg["t"])
    c, scale = scrambled(a)
    a, b, den = a*scale, b*scale, den*scale
    full = distance(a, b, den)
    count = distance(c, b, den)
    arrangement = distance(a, c, den)
    # The count forecast is a conditional expectation of the full
    # forecast. Orthogonality is within a named count, averaging masks
    # with their probabilities. Orbit sizes can differ within a count.
    for k in range(12):
        take = WEIGHT == k
        check(np.all((a-c)[take].sum(axis=0) == 0), "Projection residual")
        z = a[take].sum(axis=1)
        delta = (c-b)[take]
        check(np.all(delta*z[0] == z[:, None]*delta[0]), "Depends on named shape")
    check(full[0] <= count[1]+arrangement[1] and count[0]+arrangement[0] <= full[1],
          "Pythagorean decomposition")
    base = 1-(b.sum(axis=1)**2).sum()/(den**2)
    result = dict(hashes=source_hashes(HOME, ["frozen.json", "transfer_origin.py"]),
                  unit=UNIT, shape=full, count=count, arrangement=arrangement,
                  marginal_brier=round(base, 14), two_marks=witness(a, b, c))
    seal("transfer.json", result, write)
    return result
