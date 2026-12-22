"""Read prime powers directly on the even wave and integrate its inversion axis.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh cosine295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
from pathlib import Path
from math import pi,ceil
import json
import sys

import numpy as np
from scipy.special import roots_legendre,loggamma
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from measure290 import Grid,Kernel,fold,ctx
from design282 import check,pin,save

P = [2+1j,3+2j,4+1j]
Z = [p**k for k in (2,3) for p in P]+[P[0]**4,P[0]**5]


def address(z):
    return tuple(sorted((abs(int(z.real)),abs(int(z.imag))),reverse=True))


def project(grid,k,c,z,density):
    # A generic eight-element orbit has cosine basis 4*(cos cos + cos cos).
    # Its coefficient is the quadrant mean after multiplication by cos cos.
    a,b = address(z)
    check(a>b>0,"orbit")
    q = ceil(density*abs(z))+3
    h = k.r/(2*pi*abs(z))
    i,j = np.tril_indices(q)
    x,y = (i+.5)/(2*q),(j+.5)/(2*q)
    f = lambda t,u:np.cos(2*pi*t*a)*np.cos(2*pi*u*b)
    weights = f(x,y)+np.where(i!=j,f(y,x),0.)
    check(abs(4*weights@(f(x,y)+f(y,x))/q**2-1)<1e-11,"projection normalization")
    total = 0.
    for start in range(0,len(i),512):
        sl = slice(start,start+512)
        u,v,t = fold(x[sl],y[sl],h)
        field = (grid.cosines(u,v)*k(np.outer(t,grid.freq)))@c*t
        total += float(weights[sl]@field)
    return float(total/(q**2*h*k.turn))


def axis(g,k,c,n):
    x,w = roots_legendre(n)
    logy = (1+x)*np.log(20)/2
    y = np.exp(logy)
    fs = y*(k(np.outer(y,g.freq))@(c*g.orbit))
    result = []
    for s in (4,.5+1j):
        integrand = fs*2*np.cosh((2*s-1)*logy)
        integral = np.log(20)/2*(w@integrand)
        log_factor = (pi*k.r/2-2*s*np.log(pi)+loggamma(s+.5j*k.r)+loggamma(s-.5j*k.r))
        L = integral*np.exp(-log_factor)
        direct = np.sum(np.where(g.freq<=32*pi, g.orbit/4*c*(g.freq/(2*pi))**(-2*s),0))
        result.append(dict(completed=[float(integral.real),float(integral.imag)],
                           L=[float(L.real),float(L.imag)],
                           partial16=[float(direct.real),float(direct.imag)]))
    return result


def read(r,grids):
    ctx.prec,ctx.threads = 448,1
    k = Kernel(r)
    h = r/(36*pi)
    fits = []
    for g,heights,density,n in zip(grids,[(h,1.11*h,.63),(.97*h,1.07*h,.66)],
                                   [1.75,2.],[256,384],strict=True):
        c,res = g.solve(k,heights)
        native = {m:float(x) for m,x in zip(g.modes,c,strict=True)}
        targets = [native[address(z)] if address(z) in native else project(g,k,c,z,density)
                   for z in Z]
        fits.append(dict(primes=[native[address(p)] for p in P],values=targets,
                         residual=float(res),axis=axis(g,k,c,n)))
    spread = max(abs(x-y) for x,y in zip(*(f["values"] for f in fits)))
    return dict(fits=fits,spread=spread,kernel=k.error,passed=bool(
                max(k.error,spread,*[f["residual"] for f in fits])<1e-6))


def run():
    paths = ["centers295.json","cosine295.py","../one_digit/measure290.py"]
    grids = [Grid(27,51),Grid(30,57)]
    rows = []
    for r in json.loads(Path(paths[0]).read_bytes()):
        check(54.15<=r<56.15,"band")
        try:
            row = read(r,grids)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row = dict(passed=False,failure=str(e))
        print(r,row["passed"],row.get("spread",row.get("failure")),flush=True)
        rows.append(dict(r=r,**row))
    save("even295.json",dict(inputs={p:pin(p) for p in paths},addresses=[address(z) for z in Z],rows=rows))


if __name__=="__main__":
    run()
