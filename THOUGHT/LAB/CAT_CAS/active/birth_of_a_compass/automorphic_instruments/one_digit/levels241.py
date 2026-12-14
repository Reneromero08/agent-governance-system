"""Locate higher Picard candidates with two numerical checks before sampling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh levels241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

import numpy as np
from scipy.optimize import minimize_scalar

from bound235 import load,pins
from levels240 import Scan,solve
from peel227 import need,mode,save,encoded

SRC = ("levels241.py","levels240.json","levels240.py","scan239.py","picard230.py",
       "bound235.py","peel227.py")


def locate():
    grid = np.linspace(41.7,45.1,681)
    scan = Scan(m=21,q=42,angle=1.32,h=.026)
    y = [scan.score(t) for t in grid]
    for j in range(1,len(y)-1):
        if y[j]<min(y[j-1],y[j+1]):
            point = minimize_scalar(lambda r:scan.score(r)**2,bracket=tuple(grid[j-1:j+2]),
                                    method="brent",tol=1e-12)
            need(point.success,"Locator")
            if point.fun<1e-10:
                yield format(point.x,".9f")


def run(write):
    seeds = list(locate())
    print("Locations",seeds,flush=True)
    rows = []
    for seed in seeds:
        w,a = solve(seed,23,56,224)
        v,b = solve(seed,26,62,256)
        delta = abs(w.k.r-v.k.r)
        worst = max(*a,*b,delta)
        print(seed,format(worst,".3e"),flush=True)
        need(worst<1e-8,"Numerical check")
        rows.append(dict(seed=seed,refined=format(w.k.r,".12f"),
                         errors=[format(x,".3e") for x in (*a,*b,delta)]))
    overlap = [d for d in rows if float(d["seed"])<42]
    test = [d for d in rows if 42<=float(d["seed"])<45]
    need({r["seed"] for r in load("levels240.json")["test"][-3:]}<=
         {r["seed"] for r in overlap},"Previous candidates")
    need(test,"New population")
    save("levels241.json",encoded(dict(inputs=pins(*SRC),overlap=overlap,test=test)),write)


if __name__=="__main__":
    run(mode())
