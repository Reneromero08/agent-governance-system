"""Check five even coefficients independently from each spectral center.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cosine239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import numpy as np
from scipy.linalg import lstsq
from flint import arb,ctx
from even230 import Inversion
from grade230 import enclose
from wave239 import args,seeds,PLAN
from bound235 import pins
from peel227 import save,encoded,need

TARGET = ((1,1),(2,1),(4,3),(3,2),(7,4))
SRC = ("cosine239.py","even230.py","grade230.py","scan239.json","wave239.py",PLAN)


def diagnostic(seed):
    # Replay the original even230 rank gate without relaxing its tolerance.
    v = Inversion(seed,25,23,(607,677))
    a,_,_ = v.equations()
    arr = np.array(a.tolist(),dtype=float)[:,1:]
    scale = np.linalg.norm(arr,axis=0)
    w = (arr/scale).T
    t = np.eye(len(v.modes))[[v.modes.index(z) for z in TARGET],1:]
    _,_,k,_ = lstsq(w,(t/scale).T,cond=1e-13,lapack_driver="gelsy")
    need(k==264 and w.shape[0]==265,"Expected original rank defect")
    return dict(original_q=23,rank=k,required=w.shape[0],seed=seed)


def read(seed):
    v = Inversion(seed,25,26,(607,677))
    v.cols = [v.modes.index(mu) for mu in TARGET]
    obs = [x+arb(0,sum(cost)) for x,*cost in v.certify()]
    _,m,c,s,t = obs
    need(1+c-m*m>0,"Uncertain orientation at "+seed)
    A = (1+c-m*m).sqrt()
    gaps = [enclose(2*A),enclose(2*(t-m*s)/A)]
    print(seed,"reference widths",[h-l for l,h in gaps],flush=True)
    return dict(seed=seed,coefficients=list(map(enclose,obs)),gaps=gaps)


def run(group,write):
    ctx.threads,ctx.prec = 1,160
    diag = diagnostic(seeds(group)[0]) if group=="low" else None
    out = [read(r) for r in seeds(group)]
    save(group+"_cosine239.json",encoded(dict(inputs=pins(*SRC),target=TARGET,q=26,
                                              failed=diag,rows=out)),write)


if __name__=="__main__":
    a = args()
    run(a.group,a.write)
