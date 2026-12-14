"""Locate new G candidates without generating any gas measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh levels240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import numpy as np
from scipy.optimize import minimize_scalar

from bound235 import load,pins
from scan239 import Scan
from picard230 import Bessel,Odd,fit,ctx,solve as original
from peel227 import need,mode,save,encoded


class Radial(Bessel):
    """Increase ball precision before converting scaled K values to doubles."""
    def __init__(self,r,bits):
        self.bits = bits
        super().__init__(r,n=22)

    def ball(self,x):
        with ctx.workprec(self.bits):
            return super().ball(x)


def solve(seed,m=23,q=56,bits=224):
    def kernel(r):
        w = Odd(m,Radial(r,bits),None)
        return w,w.constraints(q,(.52,.61))
    r = float(seed)
    _,a = kernel(r)
    x = fit(a)
    _,forward = kernel(r+1e-6)
    derivative = (forward-a)@x/1e-6
    r += fit(np.column_stack((a@x,derivative,a[:,1:])))[1]
    need(abs(r-float(seed))<1e-7,"Spectral drift")
    w,a = kernel(r)
    w.coef = fit(a)
    def residual(b):
        return np.linalg.norm(b@w.coef)/np.linalg.norm(b[:,0])
    return w,[residual(a),residual(w.constraints(q+3,(.483,.653))),w.k.error()]


def locate():
    # Include the overlap [36,37) for the locator check only.
    grid = np.linspace(36,42.1,1221)
    scan = Scan(m=20,q=40,angle=1.32,h=.026)
    y = [scan.score(t) for t in grid]
    for j in range(1,len(y)-1):
        if y[j]<min(y[j-1],y[j+1]):
            point = minimize_scalar(lambda r:scan.score(r)**2,bracket=tuple(grid[j-1:j+2]),
                                    method="brent",tol=1e-12)
            need(point.success,"Locator")
            if point.fun<1e-10:
                yield format(point.x,".9f")


def run(write):
    rows = []
    for seed in locate():
        w,a = solve(seed,23,56)
        v,b = solve(seed,26,62,256)
        delta = abs(w.k.r-v.k.r)
        worst = max(*a,*b,delta)
        print(seed,format(worst,".2e"),flush=True)
        need(worst<1e-8,"Numerical check")
        rows.append(dict(seed=seed,refined=format(w.k.r,".12f"),
                         errors=[format(x,".3e") for x in (*a,*b,delta)]))
    overlap = [d for d in rows if float(d["seed"])<37]
    test = [d for d in rows if 37<=float(d["seed"])<42]
    need({r["seed"] for r in load("scan239.json")["levels"][-2:]}<=
         {r["seed"] for r in overlap},"Previous candidates")
    need(len(test)==16,"New population")
    src = pins("levels240.py","scan239.py","scan239.json","picard230.py","peel227.py","bound235.py")
    pilot = []
    for r in ("40.280252616","41.972774098"):
        _,d = original(r,26,62)
        need(max(d)>1e-8,"Original failure")
        pilot.append([r,*[format(v,".3e") for v in d]])
    save("levels240.json",encoded(dict(inputs=src,overlap=overlap,test=test,
                                       original=pilot)),write)


if __name__=="__main__":
    run(mode())
