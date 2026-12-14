"""Generate four angular pairs from the odd wave after the independent forecast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gas240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import numpy as np
from flint import ctx
from levels240 import solve
from picard230 import extend,sum_rows
from produce230 import RADIUS,logs
from pilot238 import sites
from panel235 import points
from bound235 import load
from companion240 import PLAN
from peel227 import need,lock,mode,save,digest,encoded

MENU = (0,5,7,6)
SRC = (PLAN,"forecast240.json","levels240.json","levels240.py","gas240.py",
       "picard230.py","panel235.py","pilot238.py","produce230.py","bound235.py",
       "bound235.json","bound236.json","peel227.py")


def measure(seed,n,angles,t):
    w,d = solve(seed)
    need(max(d)<1e-8,"Sine calibration")
    _,even,odd,z = sum_rows(extend(w,RADIUS),RADIUS,(0,))
    A = np.exp(-1j*np.outer(angles,np.angle(z))-np.outer(6+1j*t,np.log(abs(z))))
    return [logs(A@(even+sign*odd),(n-7)*np.log(2.)) for sign in (1,-1)]


def run(write):
    ctx.threads,ctx.prec = 1,192
    src = {k:digest(lock(k)) for k in SRC}
    sites240 = points()+sites(load("bound236.json")["options"],MENU)
    angles,t = np.array([(k,float(z)) for k,z in sites240]).T
    rows = []
    for n,h in enumerate(load("levels240.json")["test"]):
        rows.extend(measure(h["seed"],n,angles,t))
        print(n,h["seed"],flush=True)
    need(len(rows)==32 and all(len(r)==24 for r in rows),"Angular layout")
    save("gas240.json",encoded(dict(inputs=src,menu=MENU,lifts=rows)),write)


if __name__=="__main__":
    run(mode())
