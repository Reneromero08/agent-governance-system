"""Search the band and fit only frequencies coprime to the withheld prime.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 mask both parities before predicting split primes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.linalg import lstsq
from geometry298 import LO,HI,NODES,FITS,SCAN,frozen,bank,kernel,check


def solve(mat):
    scale = np.linalg.norm(mat[:,1:],axis=0)
    check(min(scale)>0,"dead column")
    x,_,rank,_ = lstsq(mat[:,1:]/scale,-mat[:,0],cond=1e-13,lapack_driver="gelsy")
    check(rank==len(scale),"deficient")
    return np.r_[1.,x/scale]


def res(mat,x):
    return float(np.linalg.norm(mat@x)/np.linalg.norm(mat[:,0]))


def projected(rows,k):
    return np.vstack([b.mask@b.A(k) for b in rows])


def locate(rows,knots):
    # Barycentric interpolation at first-kind Chebyshev roots.
    mats = np.stack([projected(rows,k) for k in knots])
    flat = mats.reshape((len(mats),-1))
    w = (-1.)**np.arange(len(knots))*np.sqrt(1-NODES**2)
    def score(r):
        t = (r-61.30)/1.01-NODES
        if np.min(abs(t))<1e-14:
            M = mats[np.argmin(abs(t))]
        else:
            weights = w/t
            M = ((weights/weights.sum())@flat).reshape(mats.shape[1:])
        return res(M,solve(M))
    grid = np.linspace(LO-.005,HI+.005,403)
    y = list(map(score,grid))
    out = []
    for i in range(1,len(grid)-1):
        if y[i]<min(y[i-1],y[i+1]):
            v = minimize_scalar(lambda r:score(r)**2,bracket=tuple(grid[i-1:i+2]),
                                method="brent",tol=1e-12)
            check(v.success,"Brent")
            if LO<=v.x<HI:
                out.append([format(v.x,".9f"),float(v.fun)])
    return out


def masked(rows,k):
    blocks = [b.A(k) for b in rows]
    M = np.vstack([b.mask@v for b,v in zip(rows,blocks,strict=True)])
    x = solve(M)
    naive = np.vstack(blocks)
    return dict(coef=x.tolist(),residual=res(M,x),coupling=max(b.leak(k) for b in rows),
                zero_fill=res(naive,solve(naive)))


def refine(seed,odd,even,search):
    r = float(seed)
    a = projected(odd,kernel(r))
    x = solve(a)
    slope = (projected(odd,kernel(r+1e-6))-a)@x/1e-6
    dr = float(solve(np.column_stack((a@x,slope,a[:,1:])))[1])
    r += dr
    k = kernel(r)
    return dict(r=r,dr=dr,kernel=k.error,locator_leak=max(b.leak(k) for b in search),
                odd=masked(odd,k),even=masked(even,k))


def run():
    knots = bank()
    search = frozen(*SCAN,"odd",knots)
    panels = [[frozen(m,q,p,knots) for p in ("odd","even")] for m,q in FITS]
    minima = locate(search,knots)
    seeds = [s for s,v in minima if v<1e-10]
    print("minima",len(minima),"candidates",len(seeds),flush=True)
    result = []
    for s in seeds:
        row = dict(seed=s)
        try:
            fits = [refine(s,*blocks,search) for blocks in panels]
            drift = abs(fits[0]["r"]-fits[1]["r"])
            row.update(fits=fits,drift=drift)
            row["ok"] = bool(drift<1e-7 and all(LO<=u["r"]<HI and abs(u["dr"])<1e-6
                and max(u["kernel"],u[p]["residual"])<1e-7
                and max(u[p]["coupling"],u["locator_leak"])<1e-8
                for u in fits for p in ("odd","even")))
            print(s,row["ok"],fits[0]["odd"]["residual"],fits[0]["even"]["residual"],flush=True)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row.update(ok=False,error=str(e))
        result.append(row)
    return dict(minima=minima,addresses=[{p[0].parity:p[0].free for p in pair} for pair in panels],
                rows=result,ok=len(set(seeds))==len(seeds)>=6 and all(x["ok"] for x in result))
