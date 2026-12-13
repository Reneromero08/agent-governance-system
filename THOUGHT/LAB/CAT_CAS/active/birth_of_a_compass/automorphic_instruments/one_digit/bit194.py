"""Check both answers to a proposed cut or a shared sensor value with conflicting targets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B bit194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog

from band194 import P, check, finish, options, pins, require
from shared194 import matrices
from joint_uncertainty194 import rat
from box194 import ORIGIN, propose, endpoint
from choose188 import loan

D = F(3,500)


def projections(X, B, y, center, bound, sign):
    # Only proposals. The subsequent checks use rationals from the original arrays.
    u, s, _ = np.linalg.svd(B,full_matrices=False)
    w = u.T/s[:,None]
    norm = np.linalg.norm(w@X,axis=0)
    m = np.column_stack(((w@X)/norm,w@B))
    rhs = w@(y-X@center)
    mask = np.zeros((1,m.shape[1]))
    mask[0,2] = sign
    limit = [sign*(float(bound)-center[2])*norm[2]]
    out = []
    for j in range(len(P)):
        obj = np.zeros(m.shape[1])
        obj[4+j] = 1.
        values = []
        for a in (1,-1):
            sol = linprog(a*obj,A_ub=mask,b_ub=limit,A_eq=m,b_eq=rhs,
                          bounds=[(None,None)]*4+[(-1,1)]*B.shape[1],method="highs-ds",
                          options={"primal_feasibility_tolerance":1e-10,
                                   "dual_feasibility_tolerance":1e-10})
            require(sol.success, str(sol.message))
            values.append(float(sol.x[4+j]))
        out.append(values)
    return out


def restrict(X,B,rhs,center,j,lo,hi,sense):
    # Reparameterize one interval by [-1,1]. A point has no free coordinate.
    require(-1 <= lo <= hi <= 1, "Subinterval")
    scale, shift = (hi-lo)/2, (lo+hi)/2
    y = [t-shift*b[j] for t,b in zip(rhs,B,strict=True)]
    reduced = [b[:j]+([b[j]*scale] if scale else [])+b[j+1:] for b in B]
    x0, b0, y0 = [np.array(t, dtype=float) for t in (X,reduced,y)]
    free = propose(x0,b0,y0,center,sense)
    result = endpoint(X,reduced,y,sense,free)
    return F(result["value"]), dict(free=result["free"],pivots=result["pivots"])


def trial(X,B,y,center,j,L,U,low,high):
    args = (X,B,y,center,j)
    orient = None
    if low[1] < high[0]:
        x, orient = (low[1]+high[0])/2, 1
    elif high[1] < low[0]:
        x, orient = (high[1]+low[0])/2, -1
    else:
        x = (max(low[0],high[0])+min(low[1],high[1]))/2
    c = max(F(-1), min(F(1), rat(x)))
    if orient:
        bottom, top = (F(-1),c), (c,F(1))
        if orient < 0:
            bottom,top = top,bottom
        a, aa = restrict(*args,*bottom,1)
        b, bb = restrict(*args,*top,-1)
        require(a <= L+D and b >= U-D, "Cut unresolved")
        margin = min(L+D-a, b-U+D)
        return dict(verdict="cut",orientation=orient,cut=str(c),margin=float(margin),
                    lower_max=aa,upper_min=bb)
    a, aa = restrict(*args,c,c,-1)
    b, bb = restrict(*args,c,c,1)
    require(a < U-D and b > L+D, "Collision unresolved")
    return dict(verdict="collision",reading=str(c),low=aa,high=bb,
                margin=float(min(U-D-a,b-L-D)),gap=float(b-a),unlimited_fails=b-a>D)


def investigate(packet,prior,estimate,L,U):
    v, receipt = loan([q/1e6 for q in packet])
    a,d,_,y,b = matrices(v,prior["r"],prior["raw"])
    x = np.column_stack((a,d))
    center = np.array([*estimate["raw"],estimate["extra"]])
    low = projections(x,b,y,center,U-D,1)
    high = projections(x,b,y,center,L+D,-1)
    X, B, rhs = [list(map(rat,row)) for row in x], [list(map(rat,row)) for row in b], list(map(rat,y))
    rows = {}
    for j,p in enumerate(P):
        try:
            rows[str(p)] = trial(X,B,rhs,center,j,L,U,low[j],high[j])
        except ValueError as e:
            rows[str(p)] = dict(verdict="unresolved",reason=str(e))
    cuts = [p for p in P if rows[str(p)]["verdict"] == "cut"]
    return dict(receipt=receipt,rows=rows,choices=cuts)


def run(write):
    src = pins(*ORIGIN,"bit194.py","BIT194.md","box.json")
    data = check("public.json")
    require(tuple(data["primes"]) == P, "Prime order")
    fits = check("predictions.json")["rows"]["moving"]
    centers = check("shared.json")["rows"]
    cases = check("box.json")["rows"]
    records = {}
    jobs = list(enumerate(zip(data["packets"],fits,centers,cases,strict=True)))
    for i,(packet,fit,center,row) in (jobs if write else jobs[::-1]):
        L,U = (F(row[k]["value"]) for k in ("lower","upper"))
        if U-L <= D:
            continue
        outcome = investigate(packet,fit["fit"]["wide"],center["values"]["shared"],L,U)
        print(i,outcome["choices"],[z.get("reason") for z in outcome["rows"].values()
                                   if z["verdict"]=="unresolved"],flush=True)
        records[str(i)] = outcome
    require(len(records) == 13, "Wrong ambiguous set")
    cells = [item for t in records.values() for item in t["rows"].values()]
    counts = {k:sum(x["verdict"]==k for x in cells) for k in ("collision","cut","unresolved")}
    blocked = sum(x.get("unlimited_fails",False) for x in cells)
    fixed = {str(p):sum(p in t["choices"] for t in records.values()) for p in P}
    adaptive = sum(bool(t["choices"]) for t in records.values())
    no_universal = all(any(t["rows"][str(p)]["verdict"] == "collision" for t in records.values())
                       for p in P)
    if not counts["unresolved"]:
        require(no_universal == (max(fixed.values()) < len(records)), "Universal policy tally")
    tests = dict(mixed=0<counts["cut"] and 0<counts["collision"],no_universal=no_universal)
    print(counts,"strong",blocked,"fixed",fixed,"adaptive",adaptive,tests)
    finish("bit.json",src,write,records=records,counts=counts,strong=blocked,fixed=fixed,
           adaptive=adaptive,tests=tests,scope="One binary question per unresolved linear system.")


if __name__ == "__main__":
    run(options(__doc__).write)
