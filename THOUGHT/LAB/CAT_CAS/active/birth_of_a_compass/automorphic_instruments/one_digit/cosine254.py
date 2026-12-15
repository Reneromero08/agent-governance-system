"""Enclose the norm-41 pair through both Gaussian products using only even Fourier equations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine254.py --check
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

from grade230 import enclose
from peel227 import need,lock,save,encoded,digest
from refine252 import Tight
from sample242 import seeds

MODES = ((2,1),(4,3),(5,4),(13,6),(14,3))
BASE = ("cosine252.py","refine252.py","grade230.py","even230.py","sample242.py",
        "scan239.json","levels240.json","levels241.json","levels242.json")


def grid(seed):
    r = float(seed)
    # Keep the two modes of norm 205 visible even at the lowest spectral center.
    height = max(505,min(616,int(1000*r/73)))
    m = ceil((pi*r/2+(44 if r<28 else 40))/(2*pi*height/1000))
    return m,m+1,(height,674)


def solve(seed,shape=None,modes=MODES):
    ctx.threads,ctx.prec = 1,192
    parameters = shape or grid(seed)
    s = Tight(seed,*parameters)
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
    return dict(seed=seed,grid=parameters,checks=s.tests,anchor=enclose(2*h),
                coefficients=list(map(enclose,vals)),inputs_to_intersection=raw,weights=pair)


def run(group,write):
    # Check that the sealed predictions exist in the current revision.
    # Never decode them or pass them to a numerical fit.
    seals = {k:digest(lock(k)) for k in ("prices254.json","sealed254.json")}
    src = {k:digest(lock(k)) for k in BASE}
    src["cosine254.py"] = digest(Path(__file__).read_bytes())
    levels = seeds()
    # Interleave expensive high levels for a balanced two-worker replay.
    rows = []
    for i in range(group,76,2):
        r = solve(levels[i])
        rows.append(dict(id=i,**r))
        print(i,"widths",[b-a for a,b in r["weights"]],flush=True)
    save("cosine254_"+str(group)+".json",
         encoded(dict(inputs=src,seals=seals,modes=MODES,precision=192,rows=rows)),write)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write",action="store_true")
    action.add_argument("--check",action="store_true")
    cli.add_argument("--group",type=int,choices=(0,1))
    args = cli.parse_args()
    for part in ((0,1) if args.group is None else (args.group,)):
        run(part,args.write)
