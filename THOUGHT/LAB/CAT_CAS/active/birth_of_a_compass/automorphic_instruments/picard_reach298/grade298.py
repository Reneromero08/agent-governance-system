"""Full reference search. No forecasts, masked coefficients or centers cross.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 audit masked prime recovery with an independent search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import sys
from types import ModuleType
from pathlib import Path
from math import pi,sqrt
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from measure290 import Grid,Kernel,ctx
from design282 import check


def block(*args,**kwargs):
    raise ValueError("legacy input")


for name,attrs in [("bound235","load pins"),("peel227","need mode save encoded")]:
    stub = ModuleType(name)
    for attr in attrs.split():
        setattr(stub,attr,check if attr=="need" else block)
    sys.modules[name] = stub
from levels240 import Scan,solve


def locate():
    scan = Scan(m=26,q=54,angle=1.32,h=.026)
    grid = np.linspace(60.295,62.305,403)
    y = list(map(scan.score,grid))
    minima = []
    for j in range(1,len(grid)-1):
        if y[j-1]>y[j]<y[j+1]:
            v = minimize_scalar(lambda x:scan.score(x)**2,bracket=tuple(grid[j-1:j+2]),
                                method="brent",tol=1e-12)
            check(v.success,"full Brent")
            if 60.30<=v.x<62.30:
                minima.append([format(v.x,".9f"),float(v.fun)])
    return minima


# Public test addresses only. This process cannot read the masked data or labels.
NORMS = (29,101,137,149,173,197,229,257,293,337,373,401,449,509,541)


def read(seed,grids):
    fits = []
    for j,(g,dims) in enumerate(zip(grids,[(27,60,256),(29,66,288)],strict=True)):
        w,err = solve(seed,*dims)
        r = float(w.k.r)
        ctx.prec,ctx.threads = 448,1
        k = Kernel(r)
        h = r/(36*pi)
        c,res = g.solve(k,[(h,1.11*h,.63),(.97*h,1.07*h,.66)][j])
        odd = {int(i*i+j*j):float(x) for i,j,x in zip(w.u,w.v,w.coef,strict=True)
               if i*i+j*j in NORMS}
        even = {i*i+j*j:float(v) for (i,j),v in zip(g.modes,c,strict=True)
                if i*i+j*j in NORMS}
        low = {(int(i),int(j)):float(x) for i,j,x in zip(w.u,w.v,w.coef,strict=True)}
        # Independent anchor from odd prime powers, no even anchor required.
        da = sqrt(2-low[11,2]-3*(low[4,3]/2)**2)
        check(da>0,"anchor")
        fits.append(dict(r=r,errors=list(map(float,err))+[float(res),float(k.error)],
                         odd=[odd[n] for n in NORMS],even=[even[n] for n in NORMS],
                         anchor_gap=da,full=[[even[n]+da*odd[n],even[n]-da*odd[n]] for n in NORMS]))
    return fits


def run():
    minima = locate()
    grids = [Grid(27,51),Grid(30,57)]
    rows = []
    for seed,v in minima:
        if v<1e-10:
            row = dict(seed=seed)
            try:
                row["fits"] = read(seed,grids)
            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as e:
                row.update(failure=str(e))
            print(seed,row.get("failure","reference"),flush=True)
            rows.append(row)
    return dict(norms=NORMS,minima=minima,rows=rows)
