"""Check how much of the free obstruction survives bounding nuisance coefficients by two.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bounded254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from flint import arb,arb_mat,ctx

from design254 import free,TARGETS,N
from minimax254 import bounds,ball,dictionary,SCALE
from transfer252 import angle
from peel227 import lock,digest,encoded,save,mode,need


def propose(p,b):
    x = np.asarray(list(map(float,free(p))))
    C = np.cos(np.outer(np.arange(N)/4,np.log(x)))
    pseudo = np.diag(x*x*9.5e-6/2**(b+1))
    M = np.vstack((C,pseudo[(x!=1)&(x!=p)]))
    q,r = np.linalg.qr(M)
    obj = np.linalg.solve(r.T,np.eye(len(x))[free(p).index(p)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*threads")
        fit = linprog(-obj/np.linalg.norm(obj),A_ub=np.vstack((q,-q)),b_ub=np.ones(2*len(M)),
                      bounds=(None,None),method="highs-ds",
                      options=dict(threads=1,dual_feasibility_tolerance=1e-9,
                                   primal_feasibility_tolerance=1e-9))
    need(fit.success,fit.message)
    return np.flatnonzero(np.diff(fit.ineqlin.marginals.reshape(2,-1),axis=0)[0]).tolist()


def certify(p,b,columns,active):
    # Pseudo-observations have value zero. They are known constraints,
    # not physical readings. Their error equals the negated hidden value.
    keys = free(p)
    j = keys.index(p)
    nuisance = [i for i,x in enumerate(keys) if x!=1 and x!=p]
    eps = arb(95)/(10**7*2**b)
    M = arb_mat([columns[t]+[eps*ball(t)**2/2 if i==k else arb(0) for k in nuisance]
                 for i,t in enumerate(keys)]).transpose()
    need(len(active)==len(set(active))==len(keys),"Support")
    B = arb_mat([[M[i,k] for k in range(len(keys))] for i in active])
    inv = B.inv()
    w = [inv[j,k] for k in range(len(keys))]
    need(all(abs(u)>0 for u in w),"Orientation of weights")
    s = [1 if u>0 else -1 for u in w]
    v = inv*arb_mat([[i] for i in s])
    gains = M*v
    used = set(active)
    rest = [abs(gains[i,0]) for i in range(M.nrows()) if i not in used]
    need(all(x<1 for x in rest),"Dual infeasible")
    # The active constraints hold exactly by definition of v. On real
    # rows, the constant column forces the weighting to have sum zero.
    effect = eps*p*p/(2*abs(ball(angle(TARGETS[p],64)[0])))
    real = sum(abs(u) for i,u in zip(active,w,strict=True) if i<N)
    prior = sum((abs(u) for i,u in zip(active,w,strict=True) if i>=N),arb(0))
    risk = effect*(real+prior)
    need(risk.overlaps(effect*v[j,0]),"Broken duality")
    limit = arb(3)/100
    need(risk<limit or risk>limit,"Unresolved tier")
    return dict(active=active,signs=s,measurements=sum(i<N for i in active),
                noise=bounds(effect*real),nuisance=bounds(effect*prior),
                risk=bounds(risk),passes=bool(risk<limit))


def run(write):
    ctx.threads,ctx.prec = 1,192
    cols = dictionary()
    data = json.loads(lock("minimax254.json"))
    need(data["scale"]==SCALE,"Units")
    certified = {}
    for p in TARGETS:
        item = data["rows"][str(p)]
        b = item["depth"]
        # The original upper bound still works. A budget-zero success
        # is already minimal. Recheck the 61 witness with box constraints.
        if b==0:
            continue
        if p==61:
            tests = {i:certify(p,i,cols,item["active"]) for i in (b-1,b)}
        else:
            # Floating search proposes a bracket only. Exact checks below
            # prove both prices and fail closed on any incorrect proposal.
            need(p==53,"Unexpected expensive target")
            tests = {i:certify(p,i,cols,propose(p,i)) for i in (4,5)}
        lo,hi = sorted(tests)
        need(lo+1==hi and not tests[lo]["passes"] and tests[hi]["passes"],"Price not pinned")
        certified[str(p)] = tests
        print(p,[(i,t["risk"][0]/SCALE,t["measurements"]) for i,t in tests.items()],flush=True)
    pins = {k:digest(lock(k)) for k in ("minimax254.py","minimax254.json","design254.py",
                                       "transfer252.py")}
    pins["bounded254.py"] = digest(Path(__file__).read_bytes())
    save("bounded254.json",encoded(dict(inputs=pins,tests=certified,scale=SCALE)),write)


if __name__=="__main__":
    run(mode())
