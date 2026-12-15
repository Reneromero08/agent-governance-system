"""Contract the seed and nuisance coefficients jointly on the remaining price or clean-threshold disputes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolve257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import argparse
from math import ceil,pi
from pathlib import Path
import numpy as np
from flint import arb,arb_mat,ctx
from scipy.linalg import lstsq

from lower256 import Lower
from grade230 import enclose
from cosine257 import MODES,PRIMES,unpack
from grade254 import check,load
from narrow257 import lower
from peel227 import lock,save,encoded,digest,need



def solve(seed,shape,modes=MODES):
    ctx.threads,ctx.prec = 1,192
    parameters = shape
    s = Lower(seed,*parameters)
    a,d,e = s.equations()
    n = len(s.modes)
    arr,der = [np.array(z.tolist(),dtype=float) for z in (a,d)]
    low = [i for i,(u,v) in enumerate(s.modes) if i and u*u+v*v<=121]
    target = [s.modes.index(t) for t in modes]
    x = [arb(1)]+[arb(0,k) for k in s.sizes[1:]]
    # The higher-order terms and the omitted tail depend on absolute
    # row weights. Sum their column majorants before fitting the rows.
    sizes = arb_mat([[k] for k in s.sizes])
    env = (e*sizes)*s.delta**2
    tail = s.tail()
    penalty = arb_mat([[env[i,0]+tail] for i in range(env.nrows())])

    def fit(idx):
        z = arr[:,1:]
        scale = np.linalg.norm(z,axis=0)
        rhs = np.eye(z.shape[1])[np.asarray(idx)-1]
        w,_,_,_ = lstsq((z/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
        # Every proposed row is evaluated on the original Arb matrices.
        L = arb_mat(w.T.tolist())
        B,D,P = L*a,L*d,arb_mat(abs(w.T).tolist())*penalty
        out = []
        for j,col in enumerate(idx):
            leak = sum(abs(B[j,k]-int(k==col))*s.sizes[k] for k in range(1,n))
            drift = s.delta*abs(sum(D[j,k]*x[k] for k in range(n)))
            out.append(-B[j,0]+arb(0,leak+drift+P[j,0]))
        return out

    for i,box in zip(low,fit(low),strict=True):
        x[i] = x[i].intersection(box)
    # A final nuisance column buys a certified interval for the
    # spectral shift itself. Iterate simultaneous residual boxes.
    todo = sorted(set(low+target))
    v = np.asarray([float(t.mid()) for t in x])
    z = np.column_stack((arr[:,1:],der@v))
    scale = np.linalg.norm(z,axis=0)
    rhs = np.eye(n)[np.asarray(todo+[n])-1]
    w,_,_,_ = lstsq((z/scale).T,(rhs/scale).T,cond=1e-13,lapack_driver="gelsy")
    L = arb_mat(w.T.tolist())
    B,D = L*a,L*d
    C = arb_mat(abs(w.T).tolist())
    E = C*env
    T = [tail*sum(C[j,k] for k in range(C.ncols())) for j in range(C.nrows())]
    delta = arb(0,s.delta)
    log = []
    for _ in range(6):
        out = []
        for j,col in enumerate(todo+[n]):
            center = -B[j,0]-sum((B[j,k]-int(k==col))*x[k] for k in range(1,n))
            drift = (int(col==n)-sum(D[j,k]*x[k] for k in range(n)))*delta
            rest = E[j,0]*(delta.abs_upper()/s.delta)**2
            need(rest.is_finite() and center.is_finite() and drift.is_finite(),"Unbounded contribution")
            out.append(center+drift+arb(0,T[j]+rest))
        for i,b in zip(todo,out[:-1],strict=True):
            x[i] = x[i].intersection(b)
        delta = delta.intersection(out[-1])
        log.append([enclose(delta),max(enclose(x[i])[1]-enclose(x[i])[0] for i in target)])
    vals = [x[i] for i in target]
    bundles = {str(p):unpack(vals[:2]+vals[2+3*j:5+3*j],seed)
               for j,p in enumerate(PRIMES)}
    return dict(seed=seed,grid=parameters,checks=s.tests,primes=bundles,iterations=log)



def chosen():
    a = load("regrade257.json")
    check(a["inputs"])
    return [r["id"] for r in a["rows"]
            if min(v["lower"] for v in r["cost"]["0"].values())!=
               min(v["upper"] for v in r["cost"]["0"].values() if v["upper"] is not None)
            or any(r["cost"][str(p)]["4"]["clean"]["state"]=="open" for p in PRIMES)]


def grid(seed):
    h = max(335,lower(seed)[2][0])
    m = 2+ceil((pi*float(seed)/2+44)/(2*pi*h/1000))
    return m,m+1,(h,674)


def run(g,write):
    from cosine257 import seeds
    src = {f:digest(lock(f)) for f in ("regrade257.json","cosine257.py",
                     "lower256.py","narrow257.py","refine252.py","even230.py")}
    src["resolve257.py"] = digest(Path(__file__).read_bytes())
    levels = seeds()
    data = []
    for i in chosen()[g::3]:
        t = levels[i]
        v = solve(t,grid(t))
        data.append(dict(id=i,**v))
        print(i,v["grid"],[max(b-a for a,b in x["weights"]) for x in v["primes"].values()],
              flush=True)
    save(f"resolve257_{g}.json",encoded(dict(inputs=src,rows=data,precision=192,
                                              modes=MODES,localized_through=121)),write)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    opt = ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--write",action="store_true")
    opt.add_argument("--check",action="store_true")
    ap.add_argument("--group",type=int,choices=range(3))
    args = ap.parse_args()
    for g in (range(3) if args.group is None else [args.group]):
        run(g,args.write)
