"""Render full-disk odd magnitudes on archived seeds, without constructing a Hecke branch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh waves251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from functools import cache
import math

import numpy as np

from angular229 import DESIGNS
from curiosity251 import R, RADII, SCALE, budget, choice
from levels240 import solve
from peel227 import digest,encoded,lock,mode,need,save
from picard230 import extend
from sample242 import seeds

SRC = ("PLAN251.md","curiosity251.py","waves251.py","observe251.py","sample242.py",
       "scan239.json","levels240.json","levels241.json","levels242.json",
       "levels240.py","picard230.py","angular229.py","peel227.py","bound235.py")


@cache
def kernel(n, sigma, baseline=False):
    # Pair conjugate directions analytically. A common -i remains.
    a,b = np.tril_indices(R+1,-1)
    take = (b>0)&(a*a+b*b<=R*R)
    a,b = a[take],b[take]
    norms,index = np.unique(a*a+b*b,return_inverse=True)
    t = (np.array(DESIGNS["eight"][0])*math.pi/(30*math.log(5))
         if baseline else np.arange(budget()))
    M = np.exp(-.5*np.outer(sigma+1j*t,np.log(norms)))
    return a,b,2*np.sin(n*np.arctan2(b,a)),index,M


def readings(tab,n,sigma,gain,baseline=False):
    a,b,ang,index,M = kernel(n,sigma,baseline)
    coeff = np.bincount(index,weights=ang*tab[a,b])
    z = M@coeff
    need(abs(z).min()>1e-13,"Small magnitude")
    row = np.rint(SCALE*(np.log(abs(z))+gain)).astype(np.int64)
    # Strip the arbitrary common offset before the observer sees a packet.
    return (row-row[0]).tolist(),int(np.sign(z[0].real))


def render(seed, j):
    w,err = solve(seed,26,62,256)
    need(max(err)<1e-8,"Unstable wave")
    # extend() supplies a square of side floor(sqrt(5)*31)+1, covering R=68.
    # No translated terms, inferred lift amplitude or cosine solution.
    tab = extend(w,31,q=228)
    need(len(tab)>R,"Gaussian disk")
    gain = ((j*37)%83-41)*math.log(2)
    out = {}
    for sigma in RADII:
        out[str(sigma)],orientation = readings(tab,choice(),sigma,gain)
        if sigma==RADII[0]:
            out["sign"] = orientation
    out["baseline"] = readings(tab,12,6,gain,True)[0]
    return out


def run(write):
    src = {p:digest(lock(p)) for p in SRC}
    rows = []
    for j,seed in enumerate(seeds()):
        rows.append(render(seed,j))
        if j%8==0:
            print("Odd wave",j+1,flush=True)
    raw = encoded(dict(inputs=src,scale=SCALE,n=choice(),budget=budget(),rows=rows))
    save("waves251.json",raw,write)
    print("Wave bank",len(rows),digest(raw))


if __name__=="__main__":
    run(mode())
