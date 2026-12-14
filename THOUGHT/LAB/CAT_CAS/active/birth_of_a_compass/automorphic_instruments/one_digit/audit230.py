"""Check wider radial sums, unused Hecke relations and the ideal Dirichlet tail.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import json
from math import ceil

import numpy as np
from flint import arb,ctx

from picard230 import solve,extend,sum_rows,SEEDS
from produce230 import SITES,RADIUS
from angular229 import TICKS
from peel227 import HERE,need,save,encoded,digest,lock,mode

UNIT = 10**15


def high(x):
    return int((x*UNIT).upper().ceil().unique_fmpz())


def tail(R):
    # Bound the convolution of two copies of the positive Gaussian series.
    ctx.prec,ctx.threads = 144,1
    Q = 400
    a,b = np.ogrid[1:Q+1,0:Q+1]
    counts = np.bincount((a*a+b*b).ravel())
    small = [k for k in range(1,R+1) if counts[k]]
    cuts = {0,R,*[R*R//k for k in small]}
    T = {}
    s = arb(1)/(2*Q**4)
    for k in range(len(counts)-1,-1,-1):
        if k in cuts:
            T[k] = s
        if counts[k]:
            s += arb(int(counts[k]))/k**3
    omitted = T[R]**2+2*sum(arb(int(counts[k]))/k**3*T[R*R//k] for k in small)
    relative = omitted*T[0]**2
    logbound = -(1-relative).log()
    stress = arb(95)/10**7
    need(logbound.exp()*(1+stress)-1<arb(1)/100000 and
         1-(-logbound).exp()*(1-stress)<arb(1)/100000,"Tail with stress")
    return dict(radius=R,log=high(logbound),relative=high(relative),absolute=high(omitted))


def hecke(z,values):
    # Test the reconstructed coefficients independently of the summation.
    c = {}
    for key,v in zip(z,values,strict=True):
        for u in (1,-1,1j,-1j):
            c[complex(key*u)] = v
    residuals = []
    for p in (1+1j,2+1j,2-1j,3,3+2j,3-2j,4+1j,4-1j,5+2j,5-2j):
        for x in z:
            if x*p not in c:
                continue
            quotient = x*p.conjugate()/(p.real**2+p.imag**2)
            residuals.append(abs(c[x]*c[p]-c[x*p]-c.get(quotient,0.)))
    return len(residuals),max(residuals)


def examine(seed,j,packet):
    w,err = solve(seed,m=18,q=47,heights=(.497,.598))
    larger = 84
    t = extend(w,larger,q=624,ratios=(1.04,.94,.87))
    x,e,b,z = sum_rows(t,RADIUS,SITES)
    y,_,_,_ = sum_rows(t,larger,SITES)
    prior = np.array(packet)/TICKS-(j-3)*np.log(2.)
    drift = np.max(abs(np.log(abs(x))-prior),axis=1)
    longer = np.max(abs(np.log(abs(y))-prior),axis=1)
    n,peak = hecke(z,e+b)
    nu = x[0]
    odd = x[2]
    need(np.max(abs(x[0]-x[1]-2*odd))<1e-13,"Parity")
    def up(a):
        return int(ceil(float(a)*UNIT))
    return dict(seed=seed,center=format(w.k.r,".12f"),checks=list(map(up,err)),
                same_radius=list(map(up,drift)),extended=list(map(up,longer)),
                hecke_count=n,hecke_peak=up(peak),modes=len(z),even_norm=up(max(abs(e))),
                odd_norm=up(max(abs(b))),log_floor=format(min(abs(nu)),".9f"))


def run(write):
    src = {f:digest(lock(f)) for f in ("picard230.py","picard230.json","produce230.py",
                                       "peel227.py","angular229.py","predict230.json")}
    src["audit230.py"] = digest((HERE/"audit230.py").read_bytes())
    limit = tail(RADIUS)
    rows = []
    print(limit,flush=True)
    for j,(seed,p) in enumerate(zip(SEEDS[1:],json.loads(lock("picard230.json"))["rows"],strict=True),1):
        r = examine(seed,j,p)
        print(seed,r["same_radius"],r["extended"],r["hecke_peak"],flush=True)
        rows.append(r)
    save("audit230.json",encoded(dict(inputs=src,scale=UNIT,tail=limit,rows=rows)),write)


if __name__=="__main__":
    run(mode())
