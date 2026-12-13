"""Compute exact guarantees for uncertain probe menus and reconstruct all extremal witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_game210.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt

from band210 import require
from menu210 import CUTOFF, SITES, scores

K = tuple(range(4))


def array(table):
    require(len(table) == 7 and all(len(row) == 4 for row in table), "Score dimensions")
    require(all(isinstance(v, Q) and v >= 0 for r in table for v in r), "Nonnegative rational scores")


def game(table):
    """Values in squared units of the 1e-5 relative limit. All comparisons include equality."""
    array(table)
    small = [min(K, key=r.__getitem__) for r in table]
    large = [max(SITES, key=lambda j: table[j][k]) for k in K]
    s = max(SITES, key=lambda j: table[j][small[j]])
    t = min(K, key=lambda k: table[large[k]][k])
    a, b = table[s][small[s]], table[large[t]][t]
    require(all(a <= table[s][k] and b <= table[large[k]][k] for k in K)
            and all(table[j][small[j]] <= a and table[j][t] <= b for j in SITES), "Bounds")
    require(a <= b and scores(table, SITES) == (s, a, b), "Order or tie")
    return dict(a=a, b=b, s=s, t=t, small=small, large=large)


def signature(table):
    h = game(table)
    a, b, s, t = (h[k] for k in ("a", "b", "s", "t"))
    pivot, radius = (a+b)/2, (b-a)/2
    flat = [[x if x < a or b < x else pivot for x in row] for row in table]
    require(min(flat[s]) == pivot == max(row[t] for row in flat) and
            max(abs(x-y) for r, v in zip(table, flat, strict=True) for x, y in zip(r, v, strict=True)) == radius,
            "Flattening failed")
    obstructed = all(min(row) < 1 for row in table) and all(max(r[k] for r in table) >= 1 for k in K)
    require(obstructed == (a < 1 <= b), "Threshold equivalence")
    return dict(**dict(h, a=str(a), b=str(b)), pivot=str(pivot), radius=str(radius),
                one=a >= 1, menu=b >= 1, obstructed=obstructed)


def stability(pred, lower, selected):
    array(pred)
    array(lower)
    p, q = [list(map(min, v)) for v in (pred, lower)]
    require(selected == max(SITES, key=p.__getitem__), "Not the sealed maximin choice")
    diff = [y-x for x, y in zip(p, q, strict=True)]
    e = max(map(abs, diff))
    span = max(diff)-min(diff)
    order = sorted(SITES, key=p.__getitem__, reverse=True)
    gap = p[selected]-p[order[1]]
    loss = max(q)-q[selected]
    require(0 <= loss <= max(0, span-gap) <= span <= 2*e and
            all(q[j]-q[selected] <= span-(p[selected]-p[j]) for j in SITES), "Regret")
    return dict(e=str(e), span=str(span), predicted_gap=str(gap), lost=str(loss),
                best=loss == 0, preserved=gap >= 2*e, shifted=gap >= span,
                threshold=p[selected]-e >= 1, oracle_margin=max(q)-2*e >= 1,
                direct=q[selected] >= 1)


def mask(table, sites):
    return [max(table[j][k] for j in sites) >= 1 for k in K]


def best_sets(tables):
    # Minimal fixed observation menus. A single paid reading from a menu
    # can be chosen separately for each packet, with hindsight here.
    policies = {}
    for tag in ("single", "all"):
        for size in range(1, 8):
            winners = []
            for group in combinations(SITES, size):
                if all(scores(table, group)[1 if tag == "single" else 2] >= 1 for table in tables):
                    winners.append(group)
            if winners:
                policies[tag] = winners
                break
        else:
            policies[tag] = []
    return policies


def read_lower(record, keys):
    out = []
    for j in SITES:
        row = []
        for key in keys:
            cell = record["budgets"][key]["expanded"][j]
            v = Q(cell["distance2"][0], cell["denominator2"][1])/CUTOFF
            require((v >= 1) == (cell["state"] == "excluded"), "Incorrect exclusion")
            row.append(v)
        out.append(row)
    return out


def units(x):
    return sqrt(Q(x))
