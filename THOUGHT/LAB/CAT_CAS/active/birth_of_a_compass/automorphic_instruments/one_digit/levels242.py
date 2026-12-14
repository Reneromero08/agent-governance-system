"""Locate the next contiguous panel before using any companion or angular data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh levels242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""

import numpy as np
from scipy.optimize import minimize_scalar
from bound235 import load,pins
from levels240 import Scan,solve
from peel227 import need,mode,save,encoded

SRC = ("levels242.py","levels241.json","levels240.py","scan239.py","picard230.py",
       "bound235.py","peel227.py")


def locate():
    grid = np.linspace(44.3,51.05,1351)
    scan = Scan(m=22,q=44,angle=1.32,h=.026)
    scores = [scan.score(r) for r in grid]
    for j in range(1,len(grid)-1):
        if scores[j]<min(scores[j-1],scores[j+1]):
            result = minimize_scalar(lambda r:scan.score(r)**2,bracket=tuple(grid[j-1:j+2]),
                                     method="brent",tol=1e-12)
            need(result.success,"Locator")
            if result.fun<1e-10:
                yield format(result.x,".9f")


def run(write):
    seeds = list(locate())
    print("Locations",seeds,flush=True)
    rows = []
    for seed in seeds:
        w,a = solve(seed,23,56,224)
        v,b = solve(seed,26,62,256)
        delta = abs(w.k.r-v.k.r)
        print(seed,format(max(*a,*b,delta),".3e"),flush=True)
        need(max(*a,*b,delta)<1e-8,"Numerical check")
        rows.append(dict(seed=seed,refined=format(w.k.r,".12f"),
                         errors=[format(x,".3e") for x in (*a,*b,delta)]))
    overlap = [d for d in rows if float(d["seed"])<45]
    test = [d for d in rows if 45<=float(d["seed"])<51]
    need({r["seed"] for r in load("levels241.json")["test"][-2:]}<=
         {r["seed"] for r in overlap},"Previous candidates")
    need(test and len(seeds)==len(set(seeds)),"Test candidates")
    save("levels242.json",encoded(dict(inputs=pins(*SRC),overlap=overlap,test=test)),write)


if __name__=="__main__":
    run(mode())
