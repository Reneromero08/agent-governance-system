"""Choose a sum projection with a guard against frequencies outside the fitted interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from functools import cache
from pathlib import Path
import numpy as np
from transfer252 import support,quant,P,U,NOISE
from repair253 import projection
from peel227 import digest,lock,need,encoded,save,mode

# Post-grade experiment, synthetic design only. The bank does not
# consume any pilot or target. The outside penalty is a proxy.
GRID = np.geomspace(64,1024,1537)
T = np.arange(1535)/4
X = support()
M = np.cos(np.outer(T,np.log(X)))
TEST = np.cos(np.outer(T,np.log(GRID)))/GRID**2


def metrics(g,p):
    leak = np.abs((g@M)/(X*X)-(X==p)).sum(axis=1)
    outer = np.max(np.abs(g@TEST),axis=1)
    cost = NOISE/U*np.abs(g).sum(axis=1)
    return np.column_stack((leak,outer,cost,cost+2*leak+64*outer))


def inspect(w,p):
    g = np.array(w,dtype=float)/P
    need(sum(w)==0,"Gain sensitive")
    return dict(ticks=np.rint(metrics(g[None,:],p)[0]*U).astype(int).tolist(),
                peak=float(GRID[np.argmax(np.abs(g@TEST))]),hash=digest(encoded(w)))


@cache
def choose(p):
    survey = []
    best = None
    for beta in (8,12,17,22):
        w = np.kaiser(3069,beta)[1534:]
        w[0] *= .5
        for end in (64,76,96):
            y = np.arange(64.2,end,.4)
            H = np.column_stack((M,np.cos(np.outer(T,np.log(y)))))
            u,d,v = np.linalg.svd(np.sqrt(w)[:,None]*H,full_matrices=False)
            j = int(np.flatnonzero(X==p)[0])
            contributions = (v[:,j]/d)[:,None]*u.T*np.sqrt(w)*p**2
            g = np.cumsum(contributions[d/d[0]>=1e-11],axis=0)
            g -= g.mean(axis=1)[:,None]
            i = int(np.argmin(metrics(g,p)[:,3]))
            row = quant(g[i])
            spec = dict(beta=beta,end=end,rank=i+1,**inspect(row,p))
            survey.append(spec)
            price = spec["ticks"][3]
            if best is None or price<best[0]:
                best = price,row,spec
    return best[1],dict(original=inspect(projection(p),p),chosen=best[2],survey=survey)


if __name__=="__main__":
    wr = mode()
    w,z = choose(41)
    print(z["original"],z["chosen"])
    src = {k:digest(lock(k)) for k in ("transfer252.py","repair253.py","curiosity251.py")}
    src["guard254.py"] = digest(Path(__file__).read_bytes())
    save("guard254.json",encoded(dict(inputs=src,weights=w,**z)),wr)
