"""Enclose all three ordered directions from one independent even-sector inversion per level.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine257.py --check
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
from cosine256 import seeds,BASE
from peel227 import lock,save,mode,encoded,digest,need



# Keep the order of products under conjugation. The first partner
# multiplies 2+i with pi, the second with its conjugate.
MODES = ((2,1),(4,3),(8,3),(14,13),(19,2),
         (8,5),(18,11),(21,2),(9,4),(17,14),(22,1))
PRIMES = (73,89,97)
GROUPS = 3


def check_modes():
    canonical = lambda a,b:tuple(sorted((abs(a),abs(b)),reverse=True))
    for j,p in enumerate(PRIMES):
        (x,y),a,b = MODES[2+3*j:5+3*j]
        need(x*x+y*y==p and a==canonical(2*x-y,x+2*y)
             and b==canonical(2*x+y,x-2*y),"Mixed product order")


def grid(seed):
    r = float(seed)
    h = max(335,min(505,int(8*r+110)))
    m = ceil((pi*r/2+44)/(2*pi*h/1000))
    need(m>=23,"Mixed radius")
    return m,m+1,(h,674)


def unpack(vals,seed):
    m,k,u,t,v = vals
    need(1+k-m*m>0,"Unresolved norm-five scale at "+seed)
    h = (1+k-m*m).sqrt()
    # Cross-check: t=(a*x+b*y)/2, v=(a*y+b*x)/2,
    # m=(a+b)/2, u=(x+y)/2. Never sort x and y independently.
    need((t+v-2*m*u).contains(0),"Product-sum discrepancy")
    deviations = [(t-m*u)/h,(m*u-v)/h,(t-v)/(2*h)]
    raw = [[enclose(u+d),enclose(u-d)] for d in deviations]
    d = deviations[0].intersection(deviations[1]).intersection(deviations[2])
    # Intersect the integer boxes too, because Arb stores a rounded radius.
    pair = []
    for w in zip(*raw,[enclose(u+d),enclose(u-d)],strict=True):
        lo,hi = max(z[0] for z in w),min(z[1] for z in w)
        need(lo<=hi,"Product estimates disagree")
        pair.append([lo,hi])
    return dict(anchor=enclose(2*h),coefficients=list(map(enclose,vals)),
                inputs_to_intersection=raw,weights=pair)


def solve(seed,shape=None,modes=MODES):
    ctx.threads,ctx.prec = 1,192
    parameters = shape or grid(seed)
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

    def fit(idx,cancel):
        z = arr[:,1:]
        if cancel:
            v = np.asarray([float(t.mid()) for t in x])
            z = np.column_stack((z,der@v))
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

    for i,box in zip(low,fit(low,False),strict=True):
        x[i] = x[i].intersection(box)
    vals = fit(target,True)
    bundles = {str(p):unpack(vals[:2]+vals[2+3*j:5+3*j],seed)
               for j,p in enumerate(PRIMES)}
    return dict(seed=seed,grid=parameters,checks=s.tests,primes=bundles)


def run(g,write):
    # Only hashes of sealed odd data are used. Even fits take seeds only.
    check_modes()
    seals = {k:digest(lock(k)) for k in ("prices257.json","sealed257.json")}
    src = {f:digest(lock(f)) for f in BASE+("cosine254.py","cosine256.py","lower256.py")}
    src["cosine257.py"] = digest(Path(__file__).read_bytes())
    data = []
    seq = seeds()
    for i in range(g,len(seq),GROUPS):
        v = solve(seq[i])
        data.append(dict(id=i,**v))
        widths = [max(y-x for x,y in row["weights"]) for row in v["primes"].values()]
        print(i,seq[i],v["grid"],widths,flush=True)
    save(f"cosine257_{g}.json",encoded(dict(inputs=src,seals=seals,rows=data,modes=MODES,
                                            precision=192)),write)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    flag = ap.add_mutually_exclusive_group(required=True)
    flag.add_argument("--write",action="store_true")
    flag.add_argument("--check",action="store_true")
    ap.add_argument("--group",type=int,choices=range(GROUPS))
    arg = ap.parse_args()
    for g in (range(GROUPS) if arg.group is None else [arg.group]):
        run(g,arg.write)
