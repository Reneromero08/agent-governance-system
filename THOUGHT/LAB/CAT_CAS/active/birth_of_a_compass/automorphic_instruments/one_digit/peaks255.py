"""Build a deterministic sparse peak reader and verify its weights with Arb.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh peaks255.py --check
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

from design254 import free,TARGETS
from transfer252 import angle
from minimax254 import ball,bounds
from peel227 import need,save,encoded,lock,mode,digest

# Existence at these horizons only. Failure to find a shorter rule
# by a floating search supplies no lower bound.
SPAN = {53:1535,61:4300}


def propose(p):
    x = free(p)
    M = np.cos(np.outer(np.arange(SPAN[p]),np.pi*(np.log(list(map(float,x)))/np.log(p)-1)))
    q,r = np.linalg.qr(M)
    e = np.array([int(v==p) for v in x])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*threads")
        fit = linprog(np.zeros(len(M)),A_eq=q.T,b_eq=np.linalg.solve(r.T,e),
                      method="highs-ds",options=dict(threads=1,time_limit=30.,
                         dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
    need(fit.success,fit.message)
    return np.flatnonzero(fit.x).tolist()


def certify(p,ids):
    ctx.threads,ctx.prec = 1,192
    x = free(p)
    need(len(ids)==len(set(ids))==len(x) and min(ids)>=0 and max(ids)<SPAN[p],"Span")
    f = [arb.pi()*(ball(t).log()/arb(p).log()-1) for t in x]
    M = arb_mat([[(w*j).cos() for j in ids] for w in f])
    rhs = arb_mat([[int(t==p)] for t in x])
    # The exact weights are M^{-1}e_p. Positivity and nonsingularity
    # suffice. Decimal displays are not substituted in this equality.
    w = M.inv()*rhs
    entries = [w[i,0] for i in range(len(ids))]
    need(all(t>0 for t in entries) and sum(entries).contains(1),"Weight sign")
    need(sum((-1)**i*t for i,t in zip(ids,entries,strict=True)).contains(0),"Gain")
    err = arb(95)*p*p/(10**7*2*abs(ball(angle(TARGETS[p],64)[0])))
    need(err<arb(3)/100,"Insufficient depth")
    return dict(sites=ids,cardinality=len(ids),last=max(ids),min_weight=bounds(min(entries)),
                max_weight=bounds(max(entries)),risk=bounds(err))


if __name__=="__main__":
    write = mode()
    rows = {}
    for p in SPAN:
        ids = propose(p) if write else json.loads(lock("peaks255.json"))["rows"][str(p)]["sites"]
        rows[p] = z = certify(p,ids)
        print(p,z["last"],z["min_weight"],z["risk"],flush=True)
    src = {k:digest(lock(k)) for k in ("design254.py","minimax254.py","transfer252.py")}
    src["peaks255.py"] = digest(Path(__file__).read_bytes())
    save("peaks255.json",encoded(dict(inputs=src,scale=10**15,rows=rows)),write)
