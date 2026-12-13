"""Resolve doubtful comparisons by bounding the shared residual along one direction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh support210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt

from band210 import check, committed, finish, options, pins, require
from choose210 import LENGTHS
from gas_boxes208 import (ZERO, ONE, SITES, SCALE, sub, add, mul, times, delta,
                          factor, power_box, square_bounds)
from gas_gap208 import PRIMES, CUTS, bounds
from game210 import best_sets, mask, read_lower, signature
from menu210 import CUTOFF
from prove210 import upper
from witness210 import PAD, cases, inside

SRC = ("support210.py", "witness210.py", "prove210.py", "gas_boxes208.py",
       "gas_gap208.py", "game210.py", "menu210.py", "choose210.py", "batch210.py",
       "witnesses.json", "gas_gap.json", "decisions.json", "direct.json", "menu.json",
       "catalogue.json", "eleven.json", "extension.json", "predictions.json",
       "retry.json", "four.json", "fifth.json", "base.json", "high.json", "next.json")


def product(values):
    # Each argument is a complex rectangle with implicit denominator SCALE.
    full = ONE
    for v in values:
        full = times(full, v)
    return full


def negative(v):
    return delta((ZERO, ZERO), v)


def jet(cells, site):
    # Derivatives of the product of factors by prefix/suffix multiplication.
    primes = PRIMES[:len(cells)]
    factors = [factor(p, c, site) for p, c in zip(primes, cells, strict=True)]
    prefix = [ONE]
    for f in factors:
        prefix.append(times(prefix[-1], f))
    out, tail = [], ONE
    for i in reversed(range(len(cells))):
        g = times(times(prefix[i], tail), negative(power_box(primes[i], site)))
        out.append(g)
        tail = times(factors[i], tail)
    return prefix[-1], out[::-1]


def dot(v, z):
    # v is an unscaled integer pair. Keep the integer dot product unrounded.
    def component(h, interval):
        a, b = interval
        return (h*a, h*b) if h >= 0 else (h*b, h*a)
    return add(*(component(h, x) for h, x in zip(v, z, strict=True)))


def projected(cells, j, target, w, r):
    require(len(cells) == len(w) and len(target) == len(r) == 2, "Shape")
    points = [inside(c, x) for c, x in zip(cells, w, strict=True)]
    fixed = tuple(inside(c, x) for c, x in zip(target, r, strict=True))
    base, site = SITES[0], SITES[j+1]
    def point(s):
        return product(factor(p, x, s) for p, x in zip(PRIMES[:len(w)], points, strict=True))
    f = delta(point(base), times(fixed, point(site)))
    u = tuple(a+b for a, b in f)
    norm2 = sum(x*x for x in u)
    require(norm2 > 0, "No direction")
    _, da = jet(cells, base)
    d, dd = jet(cells, site)
    # Both factors see the SAME increment in each prime weight.
    partials = [delta(x, times(target, y)) for x, y in zip(da, dd, strict=True)]
    partials += [negative(d), (d[1], sub(ZERO, d[0]))]
    errors = [sub(c, x) for c, x in zip((*cells, *target), (*points, *fixed), strict=True)]
    h = dot(u, f)[0]
    terms = [mul(dot(u, grad), step)[0] for grad, step in zip(partials, errors, strict=True)]
    floor = max(0, h+sum(terms))
    den = square_bounds(times(target, d))[1]
    require(den > 0 and all(t <= 0 for t in terms), "Incorrect anchor or projection")
    score = Q(floor*floor, norm2*den)/CUTOFF
    return score, dict(direction=u, norm2=norm2, anchor=h, losses=terms, floor=floor,
                       denominator2=den, score=str(score))


def refine(row, case):
    choice, lower, refs, cells, *_ = case
    require(choice["index"] == row["index"] and signature(lower) == row["low"],
            "Wrong lower bound")
    high = upper(row)
    details = []
    for j, last in row["open_cells"]:
        k = LENGTHS.index(last)
        box = tuple(bounds(q, PAD) for q in zip(*(mesh[j] for mesh in refs), strict=True))
        trials = row["attempts"][k]
        tag = min(trials, key=lambda t: Q(trials[t]["padded"][j]))
        point = trials[tag]
        new, cert = projected(cells[:CUTS[k]], j, box, point["weights"], point["targets"][j])
        start = lower[j][k]
        require(start < 1 <= high[j][k] and new <= high[j][k], "Contradictory bounds")
        lower[j][k] = max(start, new)
        details.append(dict(j=j, last=last, tag=tag, initial=str(start), upper=str(high[j][k]), **cert))
        print(row["index"], j, last, *(round(sqrt(v), 8) for v in (start, new, high[j][k])))
    open_cells = [[j, LENGTHS[k]] for j in range(7) for k in range(4) if lower[j][k] < 1 <= high[j][k]]
    return lower, dict(index=row["index"], packet=row["packet"], valid=row["reference_ok"], changes=details,
                       game=signature(lower), unresolved=open_cells)


def run(write):
    committed("witnesses", "decisions", "proof")
    src = pins(*SRC)
    data = check("witnesses.json")["rows"]
    rows, tables = [], []
    for row, case in zip(data, cases(), strict=True):
        table, meta = refine(row, case)
        rows.append(meta)
        tables.append(table)
    used = [t for r, t in zip(rows, tables, strict=True) if r["valid"]]
    require(len(used) == 31 and [r["index"] for r in rows if not r["valid"]] == [17], "Reference gate")
    pairs = []
    for pair in combinations(range(7), 2):
        failures = [r["index"] for r, t in zip(rows, tables, strict=True)
                    if r["valid"] and not all(mask(t, pair))]
        hits = [dict(index=w["index"], last=p["last"], tag=p["direct"]) for w in data if w["reference_ok"]
                for p in w["pairs"] if tuple(p["sites"]) == pair and p["direct"] is not None]
        require(all(q["index"] in failures for q in hits), "Exclusion of feasible vector")
        pairs.append(dict(sites=pair, failures=failures, direct=hits))
    valid_menus, all_menus = best_sets(used), best_sets(tables)
    unproved = sum(len(r["unresolved"]) for r in rows)
    print("Unresolved cells", unproved, "usable", valid_menus, "arithmetic", all_menus,
          "other pairs with a passing vector", sum(bool(v["direct"]) for v in pairs))
    finish("support.json", src, write, rows=rows, valid_menus=valid_menus, all_menus=all_menus,
           pairs=pairs, unproved=unproved, excluded=[17],
           scope="Post hoc derivative enclosure. The original probe grades stay fixed. "
           "Usable comparisons exclude state 17. Counts conditional on the numerical input ranges.")


if __name__ == "__main__":
    run(options(__doc__).write)
