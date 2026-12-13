"""Discover exact extrema with rational primal and dual certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B box194.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import lcm
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

from band194 import P, check, finish, options, pins, require
from shared194 import SOURCE, matrices
from joint_uncertainty194 import rat, dot
from exchange188 import align
from loss188 import dec, describe
from choose188 import loan

ORIGIN = (*SOURCE, "BOX194.md", "joint_uncertainty194.py", "shared.json", "box194.py")


def inverse(matrix):
    """Fraction-free elimination on the proposed nonsymmetric basis."""
    n = len(matrix)
    rows = []
    for i, row in enumerate(matrix):
        den = lcm(*(v.denominator for v in row))
        rows.append([v.numerator*(den//v.denominator) for v in row]+[den*int(i==j) for j in range(n)])
    prev = 1
    for i in range(n):
        k = next((j for j in range(i,n) if rows[j][i]), None)
        require(k is not None, "Singular basis")
        rows[k], rows[i] = rows[i], rows[k]
        x = rows[i]
        pivot = x[i]
        for j, y in enumerate(rows):
            if i == j:
                continue
            for col in range(i+1, 2*n):
                q, rem = divmod(pivot*y[col]-y[i]*x[col], prev)
                require(rem == 0, "Elimination error")
                y[col] = q
        prev = pivot
    return [[F(t,prev) for t in row[n:]] for row in rows]


def propose(X, B, y, center, sense):
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    w = u.T/s[:,None]
    design = w@X
    norm = np.linalg.norm(design,axis=0)
    m = np.column_stack((design/norm,w@B))
    n = B.shape[1]
    costs = np.zeros(n+4)
    costs[2] = -sense
    result = linprog(costs, A_eq=m, b_eq=w@(y-X@center),
                     bounds=[(None,None)]*4+[(-1,1)]*n, method="highs-ds",
                     options={"dual_feasibility_tolerance": 1e-10,
                              "primal_feasibility_tolerance": 1e-10})
    require(result.success, str(result.message))
    return sorted(map(int, np.argsort(abs(result.x[4:]))[:len(y)-4]))


def endpoint(X, B, y, sense, free):
    bt = list(zip(*B))
    seen = set()
    for attempt in range(100):
        require(tuple(free) not in seen, "Degenerate pivot")
        seen.add(tuple(free))
        rows = [x+[b[k] for k in free] for x,b in zip(X,B,strict=True)]
        inv = inverse(rows)
        dual = [sense*x for x in inv[2]]
        require([dot(dual, col) for col in zip(*X)] == [0,0,sense,0], "Unnormalized dual")
        costs = [dot(dual, col) for col in bt]
        require(all(costs[k] == 0 for k in free), "Nonzero basic cost")
        z = [1 if c < 0 else -1 if c > 0 else 0 for c in costs]
        values = [v-dot(b,z) for v,b in zip(y,B,strict=True)]
        solution = [dot(row,values) for row in inv]
        theta = solution[:4]
        for i, j in enumerate(free):
            z[j] = solution[4+i]
        require(all(dot(x,theta)+dot(b,z) == v for x,b,v in zip(X,B,y,strict=True)),
                "Equation violated")
        bad = next((i for i,j in enumerate(free) if abs(z[j])>1), None)
        if bad is None:
            bound = dot(dual,y)+sum(map(abs,costs))
            verify(X,B,y,theta,z,dual,sense)
            return dict(free=free, pivots=attempt, value=str(theta[2]), bound=str(bound))
        # If a nominal zero reduced cost has the wrong sign, move the dual
        # along the unique improving basic direction up to its next kink.
        direction = [(-1 if z[free[bad]]>1 else 1)*x for x in inv[4+bad]]
        steps = [(c,dot(direction,col),j) for j,(c,col) in enumerate(zip(costs,bt,strict=True))
                 if j not in free]
        _, enter = min((-c/v,j) for c,v,j in steps if v and c*v<0)
        free = free.copy()
        free[bad] = enter
        free.sort()
    raise ValueError("Pivot limit")


def verify(X, B, y, theta, z, dual, sense):
    require(sense in (-1,1) and max(map(abs,z)) <= 1, "Infeasible point")
    require([dot(dual, col) for col in zip(*X)] == [0,0,sense,0], "Wrong direction")
    require(all(dot(x,theta)+dot(b,z) == t for x,b,t in zip(X,B,y,strict=True)), "Wrong witness")
    require(sense*theta[2] == dot(dual,y)+sum(abs(dot(dual,col)) for col in zip(*B)), "Gap")


def bounds(packet, prior, est):
    v, receipt = loan([q/1e6 for q in packet])
    a, d, _, y, b = matrices(v,prior["r"],prior["raw"])
    x = np.column_stack((a,d))
    center = np.array([*est["raw"],est["extra"]])
    X, B, rhs = [list(map(rat,row)) for row in x], [list(map(rat,row)) for row in b], list(map(rat,y))
    low, high = [endpoint(X,B,rhs,s,propose(x,b,y,center,s)) for s in (-1,1)]
    lo, hi = F(low["value"]), F(high["value"])
    require(lo <= hi, "Reversed endpoints")
    return dict(receipt=receipt, lower=low, upper=high, midpoint=float((lo+hi)/2),
                radius=float((hi-lo)/2), old=est["box"][2])


def predict(write):
    src = pins(*ORIGIN)
    public = check("public.json")
    require(tuple(public["primes"]) == P, "Prime order")
    fits = check("predictions.json")["rows"]["moving"]
    shared = check("shared.json")["rows"]
    jobs = list(zip(public["packets"],fits,shared,strict=True))
    rows = []
    for packet, row, est in (jobs if write else jobs[::-1]):
        rows.append(bounds(packet,row["fit"]["wide"],est["values"]["shared"]))
        if len(rows)%5 == 0:
            print("Intervals completed", len(rows), flush=True)
    if not write:
        rows.reverse()
    print("Maximum radius",max(t["radius"] for t in rows))
    finish("box.json",src,write,rows=rows)


def score(write):
    src = pins(*ORIGIN,"box.json","exchange188.py","loss188.py","catalogue.json")
    forms = align(check("catalogue.json")["forms"],check("public.json")["packets"])
    rows = check("box.json")["rows"]
    stats = {}
    data = []
    for t, form in zip(rows,forms,strict=True):
        lo, hi = (F(t[k]["value"]) for k in ("lower","upper"))
        radius = (hi-lo)/2
        require(radius>=0 and float(radius) == t["radius"], "Incorrect radius")
        data.append(dict(index=form["index"], radius=float(radius), old=t["old"],
                         previous=rat(t["old"]) <= F(3,1000), smaller=radius<rat(t["old"]),
                         tight=radius <= F(3,1000), ordinary=radius <= F(1,100)))
    for k in ("first","second"):
        failures, errors = [], []
        for t, form in zip(rows,forms,strict=True):
            lo,hi = (F(t[j]["value"]) for j in ("lower","upper"))
            v = rat(form[k][46])
            if not lo <= v <= hi:
                failures.append(form["index"])
            error = (hi+lo)/2-v
            errors.append(dec(error.numerator)/dec(error.denominator))
        stats[k] = dict(outside=failures, center=describe(errors))
    counts = {k:sum(q[k] for q in data) for k in ("previous","smaller","tight","ordinary")}
    tests = dict(shrink=counts["smaller"]>=25, ambiguous=counts["tight"]<len(rows))
    print("Certified",counts,stats,tests)
    finish("box_score.json",src,write,results=stats,rows=data,counts=counts,tests=tests,
           scope="Exact linearized decimal systems. No certification of continuum model errors.")


if __name__ == "__main__":
    args = options(__doc__, ("predict","score"))
    (predict if args.stage == "predict" else score)(args.write)
