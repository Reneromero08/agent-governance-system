"""Check marginal and simultaneous uncertainty for each decimalized system.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B joint_uncertainty194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F
from math import isqrt, lcm

import numpy as np

from band194 import TARGETS, P, check, finish, options, pins, require
from shared194 import SOURCE, matrices
from exchange188 import align


def rat(x):
    return F(str(x))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def solve(mat, rhs):
    """Simultaneous exact solves. Integer elimination with exact pivot divisions."""
    n = len(mat)
    require(len(rhs) == n and all(len(row) == n for row in mat), "Dimensions")
    rows = [list(x)+list(y) for x, y in zip(mat, rhs, strict=True)]
    scaled = []
    for row in rows:
        common = lcm(*(v.denominator for v in row))
        scaled.append([v.numerator*(common//v.denominator) for v in row])
    prev = 1
    for i, x in enumerate(scaled):
        pivot = x[i]
        require(pivot > 0, "Positive definite matrix expected")
        for j, y in enumerate(scaled):
            if j == i:
                continue
            v = y[i]
            for k in range(i+1, len(y)):
                q, rem = divmod(pivot*y[k]-v*x[k], prev)
                require(rem == 0, "Nonintegral elimination")
                y[k] = q
        prev = pivot
    result = [[F(v, prev) for v in row[n:]] for row in scaled]
    for row, targets in zip(mat, rhs, strict=True):
        require([dot(row, col) for col in zip(*result)] == list(targets), "Exact linear solve")
    return result


def enclosure(square):
    require(square >= 0, "Invalid norm")
    lower = isqrt((10**24*square.numerator)//square.denominator)
    return [lower, lower+1]


def audit(packet, form, r, initial, estimated):
    a, d, _, y, b = matrices(np.array(packet)/10**6, r, initial)
    X = [list(map(rat, row)) for row in np.column_stack((a, d))]
    B = [list(map(rat, row)) for row in b]
    y = list(map(rat, y))
    C = [[dot(left, right) for right in B] for left in B]
    rhs = [[z, *row] for z, row in zip(y, X, strict=True)]
    solved = solve(C, rhs)
    weighted_y, *columns = list(zip(*solved))
    H = [[dot(row, col) for col in columns] for row in zip(*X)]
    g = [dot(row, weighted_y) for row in zip(*X)]
    inverse = solve(H, [[v, *(int(i==j) for j in range(4))] for i, v in enumerate(g)])
    theta = [t[0] for t in inverse]
    reported = [*estimated["raw"], estimated["extra"]]
    error = max(abs(z-rat(x)) for z, x in zip(theta, reported, strict=True))
    require(error < F("1e-7"), "Reconstruction disagreement")
    minimum = dot(y, weighted_y)-dot(theta, g)
    radii = [inverse[i][1+i] for i in range(4)]
    require(all(z > 0 for z in radii), "Unobservable direction")
    out = dict(index=form["index"], minimum=enclosure(minimum), possible=minimum <= 1,
               numerical_gap=float(error), radii=[enclosure(z) for z in radii])
    for side, param in (("first", "r"), ("second", "second_r")):
        t = [rat(form[side][p-1]) for p in TARGETS]+[rat(form[param])-rat(r)]
        diff = [x-z for x, z in zip(t, theta)]
        penalty = dot(diff, [dot(v, diff) for v in H])
        fixed = minimum+penalty
        # Validate by an independent expansion about the zero vector.
        require(fixed == dot(y, weighted_y)-2*dot(t, g)+dot(t, [dot(v,t) for v in H]),
                "Quadratic identity")
        known = [2*(10**6*rat(form[side][p-1])-c) for p,c in zip(P, packet, strict=True)]
        rem = [v-dot(row,t)-dot(err[:12],known) for v,row,err in zip(y,X,B,strict=True)]
        rest = np.linalg.lstsq(b[:,12:], np.array(list(map(float,rem))), rcond=None)[0]
        hidden = list(map(rat, rest[:-len(B)]))
        per_site = []
        for j, (target, row) in enumerate(zip(rem, B, strict=True)):
            tail = row[-len(B):]
            require(tail[j] > 0 and sum(map(abs,tail)) == tail[j], "Missing diagonal")
            per_site.append((target-dot(row[12:-len(B)], hidden))/tail[j])
        z = known+hidden+per_site
        require(all(dot(row,t)+dot(err,z) == value for row,err,value in zip(X,B,y,strict=True)),
                "Box reconstruction")
        out[side] = dict(fixed=enclosure(fixed), inside=fixed <= 1,
                         marginal=[diff[j]**2 <= radii[j] for j in range(4)],
                         forecast=[float(v) for v in diff],
                         known_max=float(max(map(abs,known))), remaining_max=float(max(map(abs,z[12:]))),
                         witness=[str(x) for x in hidden], box=max(map(abs,z)) <= 1)
    return out


def run(write):
    src = pins(*SOURCE, "joint_uncertainty194.py", "shared.json", "exchange188.py", "catalogue.json")
    packets = check("public.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets)
    priors = check("predictions.json")["rows"]["moving"]
    fits = check("shared.json")["rows"]
    jobs = list(zip(packets, forms, priors, fits, strict=True))
    rows = []
    for packet, form, prior, solved in (jobs if write else jobs[::-1]):
        w = prior["fit"]["wide"]
        rows.append(audit(packet,form,w["r"],w["raw"],solved["values"]["shared"]))
        if len(rows)%5 == 0:
            print("Exact systems", len(rows), flush=True)
    if not write:
        rows.reverse()
    complete = sum(r["possible"] for r in rows)
    summary = {}
    for side in ("first", "second"):
        summary[side] = dict(marginal=[sum(r[side]["marginal"][j] for r in rows) for j in range(4)],
                             inside=sum(r[side]["inside"] for r in rows),
                             box=sum(r[side]["box"] for r in rows),
                             max_free=max(r[side]["remaining_max"] for r in rows),
                             max_known=max(r[side]["known_max"] for r in rows))
    print("Feasible observations", complete, "checks", summary)
    finish("joint_uncertainty.json", src, write, records=rows, feasible=complete,
           summary=summary, scale=10**12, scope="Decimal linear systems with the design held fixed.")


if __name__ == "__main__":
    run(options(__doc__).write)
