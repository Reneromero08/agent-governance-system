"""Factor out conjugation-fixed primes before fitting the four transfer lines at 61.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from functools import cache
from fractions import Fraction as F
from math import log, pi, sqrt
from pathlib import Path
import numpy as np

from design254 import ratios
from spacing255 import convert
from transfer252 import TARGETS, quant, P as UNIT, U, NOISE, discover
from peel227 import lock, mode, need, digest, encoded, save

P = 61
TARGETS[P] = (6,5)
N = 1535
R = (5,25,F(P,5),P)
STEP = pi/log(P)
STEPS = {"short":STEP,"long":sqrt(2)*STEP}
GRID = {"thin":"short","full":"short","wide":"long","wide_full":"long"}


@cache
def factor(n):
    out = []
    t = 2
    while t*t<=n:
        while n%t==0:
            out.append(t)
            n //= t
        t += 1
    if n>1:
        out.append(n)
    return tuple(out)


def allowed(r):
    # In the formal odd sector the factors fixed under conjugation
    # pull out before normalizing. Only pure powers survive their log.
    fs = set(factor(r.numerator))
    if all(p%4==1 for p in fs):
        return True
    return r.denominator==1 and len(fs)==1


def dictionary(m):
    return tuple(r for r in ratios() if "full" in m or allowed(r))


@cache
def rows(m,sigma):
    need(m in GRID and sigma in (4,5),"Grid")
    ratios0 = dictionary(m)
    times = np.arange(N)*STEPS[GRID[m]]
    H = np.cos(np.outer(times,.5*np.log(list(map(float,ratios0)))))
    w = np.kaiser(2*N-1,6)[N-1:]
    w[0] *= .5
    A = np.linalg.pinv(H*np.sqrt(w[:,None]),rcond=1e-10)*np.sqrt(w)
    A -= A.mean(axis=1)[:,None]
    vectors,offsets = convert(tuple(quant(A[ratios0.index(r)]*float(r)**2) for r in R))
    if sigma==5:
        def rescale(v,r):
            t = [round(x*sqrt(r)) for x in v]
            t[0] = -sum(t[1:])
            return tuple(t)
        vectors = tuple(rescale(v,r) for v,r in zip(vectors,R,strict=True))
    need(all(sum(v)==0 and len(v)==N for v in vectors),"Gain")
    return vectors,offsets


def run():
    need(len(dictionary("thin"))==88 and len(dictionary("full"))==154,"Support")
    delta = {}
    for m in GRID:
        coeff = rows(m,4)[0][3]
        n = sum(map(abs,coeff))
        v = np.array(coeff,dtype=float)/UNIT
        H = np.cos(np.outer(np.arange(N)*STEPS[GRID[m]],.5*np.log(list(map(float,ratios())))))
        model = {str(r):round(abs(float(v@H[:,i])/float(r)**2-(r==P))*U)
                 for i,r in enumerate(ratios())}
        delta[m] = dict(l1=n,rows={s:digest(encoded(rows(m,s))) for s in (4,5)},
                        response=model,step=str(STEPS[GRID[m]]),last=str(STEPS[GRID[m]]*(N-1)))
        print(m,len(dictionary(m)),n/UNIT,max(q for r,q in model.items() if F(r) in dictionary(m))/U)
    return dict(scale=U,unit=UNIT,noise=NOISE,rule=list(map(str,discover(P,64))),
                discarded=[str(r) for r in ratios() if not allowed(r)],grids=delta)


if __name__=="__main__":
    write = mode()
    pins = {f:digest(lock(f)) for f in ("design254.py","transfer252.py","spacing255.py",
                                        "curiosity251.py","peel227.py")}
    pins["thin256.py"] = digest(Path(__file__).read_bytes())
    save("thin256.json",encoded(dict(inputs=pins,**run())),write)
