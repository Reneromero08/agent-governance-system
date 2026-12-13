"""Test whether five independently fitted prime weights can erase every reflection constraint.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rank220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

import numpy as np

from band220 import WIDTH, check, committed, finish, options, pins, require
from choose188 import blind_map, loan
from prime_observer import Dirichlet, dirichlet_coefficients, gamma_log
from profile_compare220 import PARTS, SRC as PRIOR, merged
from shift212 import P
from window import grid

SRC = ("rank220.py","../prime_observer.py","../node_guard/window.py","profile220.py","shift212.py",
       "choose188.py","eleven.json",*PRIOR)
EXTRA = P[11:17]
FAR = (128,160,192)
OFFSETS = (0.,-.01,.01,-.0001,.0001)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def invert(m):
    n = len(m)
    a = [list(row)+[Q(i==j) for j in range(n)] for i,row in enumerate(m)]
    require(all(len(row)==2*n for row in a),"Not square")
    for j in range(n):
        pivot = max(range(j,n),key=lambda i:abs(a[i][j]))
        v = a[pivot][j]
        if not v:
            return None
        a[j],a[pivot] = a[pivot],a[j]
        a[j] = [u/v for u in a[j]]
        for i in range(n):
            if i!=j:
                a[i] = [u-a[i][j]*w for u,w in zip(a[i],a[j],strict=True)]
    out = [row[n:] for row in a]
    require(all(dot(r,c)==int(i==j) for i,r in enumerate(out) for j,c in enumerate(zip(*m,strict=True))),
            "Inverse identity")
    return out


def fit(rows,k):
    y = [r[0] for r in rows[:k]]
    m = [r[1:k+1] for r in rows[:k]]
    inv = invert(m)
    if inv is None:
        return dict(full=False)
    x = [-dot(row,y) for row in inv]
    require(all(q+dot(r,x)==0 for q,r in zip(y,m,strict=True)),"Residual")
    extra = rows[k][0]+dot(rows[k][1:k+1],x)
    norm = max(map(abs,y))
    require(norm>0,"Null observation")
    sizes = [sum(map(abs,row)) for row in inv]
    # Any fit with weights bounded by 2 must have residual infinity
    # norm at least this large. Normalize by max observed component.
    margin = max(max(Q(0),abs(z)-2)/s for z,s in zip(x,sizes,strict=True))/norm
    limit = Q(1)/(k*max(sizes)*norm)
    return dict(full=True,weights=[str(a) for a in x],max_weight=float(max(map(abs,x))),
                in_box=all(abs(q)<=2 for q in x),held=str(extra/norm),held_zero=extra==0,
                min_error=str(margin),invertibility=str(limit),box_perturbation=str(margin/(1+2*k)))


def sample(job):
    i,packet,r = job
    require(tuple(EXTRA)==(37,41,43,47,53,59) and EXTRA[0]**2>512,"Affine range")
    x,receipt = loan([q/10**6 for q in packet])
    line,kernel = grid(WIDTH,8)
    held = np.exp(-np.outer(line-.5,.02*np.array([-6,-5,5,6])))
    known = P[:11]
    base = Dirichlet(known,x).evaluate(line)
    v = np.stack([base,*[Dirichlet((*known,p),[*x,1.]).evaluate(line)-base for p in EXTRA]])
    v[:,[0,-1]] *= .5
    # Verify the disjoint coefficient supports, including every multiple.
    coeff = dirichlet_coefficients(known,x)
    delta = []
    for p in EXTRA:
        col = dirichlet_coefficients((*known,p),[*x,1.])-coeff
        test = np.zeros_like(col)
        test[p-1::p] = coeff[:512//p]
        require(np.array_equal(col,test),"Column changed")
        delta.append(col)
    require(max(np.count_nonzero(delta,axis=0))<=1,"Mixed hidden factors")
    out = []
    for index,t in enumerate([*FAR,*(r+d for d in OFFSETS)]):
        f = np.exp(gamma_log(line,t)-gamma_log(2.5,t).real)
        a,b = ((v*f)@kernel).real,((v*f)@held).real
        full = a+a[:,::-1]
        require(np.array_equal(full,full[:,::-1]),"Broken mirror")
        # Center through 0.08 are the five distinct mirror rows.
        # Use 0.10 and 0.12 for sequential checks.
        mx = np.column_stack([full[:,4:],b[:,1]+b[:,2],b[:,0]+b[:,3]]).T
        rows = [list(map(Q,row)) for row in mx.tolist()]
        out.append(dict(r=t,trial=index,controls=mx.tolist(),five=fit(rows,5),six=fit(rows,6)))
    return dict(packet=i,receipt=receipt,rows=out)


def run(args):
    committed(*PARTS,"eleven")
    src = pins(*SRC)
    data = {n:check(n+".json") for n in PARTS}
    dense,_ = merged(data)
    packets = check("eleven.json")["packets"]
    jobs = [(i,p,d["fit"]["wide"]["r"]) for i,(p,d) in enumerate(zip(packets,dense["rows"]["fixed"],strict=True))]
    args.workers = 1
    rows = blind_map(sample,jobs,args)
    report = {}
    for key in ("five","six"):
        result = {}
        for trial in range(len(FAR)+len(OFFSETS)):
            all_rows = [v["rows"][trial][key] for v in rows]
            ok = [v for v in all_rows if v["full"]]
            result[str(trial)] = dict(n=len(all_rows),full=len(ok),in_box=sum(v["in_box"] for v in ok),
                  held_zero=sum(v["held_zero"] for v in ok),
                  stable=sum(Q(v["invertibility"])>Q(1,10**12) for v in ok),
                  excludes=sum(Q(v["box_perturbation"])>Q(1,10**12) for v in ok))
        report[key] = result
        print(key,[(t,v["full"],v["in_box"],v["held_zero"],v["excludes"]) for t,v in result.items()])
    finish("rank.json",src,args.write,rows=rows,summary=report,far=FAR,offsets=OFFSETS,primes=EXTRA,
           scope="Retrospective, after triple matches. Exact rational algebra on the rounded columns, "
                 "including a sixth or seventh held site. No statement of exact integral rank. "
                 "The box [-2,2] is a design constraint. Stability is conditional on the stated perturbation.")


if __name__=="__main__":
    run(options(__doc__))
