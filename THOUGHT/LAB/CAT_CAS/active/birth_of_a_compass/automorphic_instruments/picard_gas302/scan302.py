"""Independent location searches on a common odd inversion model.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.linalg import svdvals
from grade298 import check,ctx,Kernel
from picard230 import Odd,fit

LO,HI=65.85,67.35


def kernel(r):
    ctx.prec,ctx.threads=448,1
    k=Kernel(float(r))
    check(k.error<1e-7,"kernel")
    return k


def locate(second):
    with open("PLAN302.md","rb") as f:
        check(b"65.85" in f.read(),"protocol")
    if second:
        n,m,q,hs=20,28,61,(.513,.568,.623)
        grid=LO+(np.arange(-2,2002)+.5)*.00075
    else:
        n,m,q,hs=18,27,56,(.507,.591,.645)
        grid=LO+np.arange(-1,1502)*.001
    def matrix(r):
        return Odd(m,kernel(r),None).constraints(q,hs)
    x=np.cos(np.pi*(np.arange(n)+.5)/n)
    w=(-1.)**np.arange(n)*np.sqrt(1-x*x)
    mats=np.stack([matrix(66.60+.76*t) for t in x])
    flat=mats.reshape(n,-1)
    def interp(r):
        delta=(r-66.60)/.76-x
        if min(abs(delta))<1e-14:
            return mats[np.argmin(abs(delta))]
        v=w/delta
        return ((v/v.sum())@flat).reshape(mats.shape[1:])
    def scale(a):
        return a/np.linalg.norm(a,axis=0)
    def least(a):
        return float(svdvals(a)[-1])
    tests={"free":least}
    scores={key:[] for key in tests}
    for r in grid:
        a=scale(interp(r))
        for key,test in tests.items():
            scores[key].append(test(a))
    records={}
    for key,test in tests.items():
        y=scores[key]
        rows=[]
        for j in range(1,len(grid)-1):
            if y[j-1]>y[j]<y[j+1]:
                v=minimize_scalar(lambda r:test(scale(interp(r)))**2,
                    bracket=tuple(grid[j-1:j+2]),method="brent",tol=1e-12)
                check(v.success,"location")
                if LO<=v.x<HI:
                    accepted=bool(v.fun<1e-12)
                    direct=test(scale(matrix(v.x))) if accepted else None
                    rows.append(dict(r=float(v.x),value=float(v.fun),accepted=accepted,direct=direct))
        records[key]=rows
        print(key,len(rows),"minima",sum(r["accepted"] for r in rows),"accepted",flush=True)
    return records
