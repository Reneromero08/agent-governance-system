"""Search the band and fit only frequencies coprime to the withheld prime.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard297.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.linalg import lstsq
from geometry297 import LO,HI,NODES,FITS,SCAN,frozen,bank,kernel,check,pin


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
        t = (r-59.25)/1.01-NODES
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


def refine(seed,rows):
    r = float(seed)
    a = projected(rows,kernel(r))
    x = solve(a)
    slope = (projected(rows,kernel(r+1e-6))-a)@x/1e-6
    dr = float(solve(np.column_stack([a@x,slope,a[:,1:]]))[1])
    r += dr
    k = kernel(r)
    parts = [b.A(k) for b in rows]
    mat = np.vstack([b.mask@u for b,u in zip(rows,parts,strict=True)])
    x = solve(mat)
    naive = np.vstack(parts)
    # Diagnostic only. No reuse of this zero-fill refit.
    return dict(r=r,dr=dr,coef=x.tolist(),residual=res(mat,x),kernel=k.error,
                coupling=max(b.leak(k) for b in rows),zero_fill=res(naive,solve(naive)))


def run():
    audit = json.loads(Path("geometry297.json").read_bytes())
    check(all(pin(p)==v for p,v in audit["inputs"].items()),"preflight")
    knots = bank()
    search = frozen(*SCAN,knots)
    panels = [frozen(m,q,knots) for m,q in FITS]
    minima = locate(search,knots)
    seeds = [s for s,v in minima if v<1e-10]
    print("minima",len(minima),"candidates",len(seeds),flush=True)
    result = []
    for s in seeds:
        row = dict(seed=s)
        try:
            fits = [refine(s,blocks) for blocks in panels]
            drift = abs(fits[0]["r"]-fits[1]["r"])
            row.update(fits=fits,drift=drift)
            row["ok"] = bool(drift<1e-7 and all(LO<=u["r"]<HI and abs(u["dr"])<1e-6
                and max(u["kernel"],u["residual"])<1e-7 and u["coupling"]<1e-8
                and u["zero_fill"]>1e-5 for u in fits))
            print(s,row["ok"],"fit/zero",fits[0]["residual"],fits[0]["zero_fill"],flush=True)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row.update(ok=False,error=str(e))
        result.append(row)
    return dict(minima=minima,addresses=[blocks[0].free for blocks in panels],rows=result,
                ok=len(set(seeds))==len(seeds)>=6 and all(x["ok"] for x in result))
