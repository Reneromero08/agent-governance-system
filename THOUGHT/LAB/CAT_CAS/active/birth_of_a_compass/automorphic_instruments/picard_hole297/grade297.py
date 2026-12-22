"""Full reference search. No forecasts, masked coefficients or centers cross.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard297.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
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
    grid = np.linspace(58.245,60.255,403)
    y = list(map(scan.score,grid))
    minima = []
    for j in range(1,len(grid)-1):
        if y[j-1]>y[j]<y[j+1]:
            v = minimize_scalar(lambda x:scan.score(x)**2,bracket=tuple(grid[j-1:j+2]),
                                method="brent",tol=1e-12)
            check(v.success,"full Brent")
            if 58.25<=v.x<60.25:
                minima.append([format(v.x,".9f"),float(v.fun)])
    return minima


def read(seed,grids):
    w,err = solve(seed,29,66,288)
    low = {(int(i),int(j)):float(x) for i,j,x in zip(w.u,w.v,w.coef,strict=True)}
    def address(z):
        return tuple(sorted([abs(int(z.real)),abs(int(z.imag))],reverse=True))
    def W(z):
        i,j = z.real,z.imag
        return (1 if i*j*(abs(i)-abs(j))>0 else -1)*low[address(z)]
    p,a = 5+2j,2+1j
    modes = [p,p*a,p*a.conjugate()]
    odd = [W(z) for z in modes]
    r = float(w.k.r)
    ctx.prec,ctx.threads = 448,1
    k = Kernel(r)
    h = r/(36*pi)
    fits = []
    for g,heights in zip(grids,[(h,1.11*h,.63),(.97*h,1.07*h,.66)],strict=True):
        c,res = g.solve(k,heights)
        native = dict(zip(g.modes,c.tolist(),strict=True))
        ma = native[address(a)]
        da = sqrt(native[address(a*a)]+1-ma*ma)
        check(da>0,"reference anchor")
        m,u,v = [native[address(z)] for z in modes]
        d = (u-v)/(2*da)
        fits.append(dict(anchor=[ma,da],values=[m+d,m-d,m,u,v],
                         residual=float(res),mixed=abs((u+v)/2-ma*m)))
    return dict(r=r,errors=list(map(float,err))+[float(k.error)],odd=odd,fits=fits)


def run():
    minima = locate()
    grids = [Grid(27,51),Grid(30,57)]
    rows = []
    for seed,v in minima:
        if v<1e-10:
            row = dict(seed=seed)
            try:
                row.update(read(seed,grids))
            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as e:
                row.update(failure=str(e))
            print(seed,row.get("failure","reference"),flush=True)
            rows.append(row)
    return dict(minima=minima,rows=rows)
