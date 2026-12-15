"""Check the suppressed log lines directly against the re-rendered odd coefficients after sealing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sector256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
from fractions import Fraction as F
import numpy as np

from design254 import ratios
from thin256 import P,N,allowed,R,STEPS
from render256 import seeds,solve,extend,kernel,log,U
from peel227 import lock,digest,need,save,mode,encoded


def structure():
    # Small direct finite polynomial evaluation through ratio 64.
    rr = ratios()
    index = {x:i for i,x in enumerate(rr)}
    arcs = []
    for i,r in enumerate(rr[1:],1):
        for j,s in enumerate(rr):
            if r*s>64:
                break
            if r*s in index:
                arcs.append((i,j,index[r*s]))
    return rr,arcs


def series(rr,arcs,atoms):
    z = np.array([atoms.get(r,0.) for r in rr])
    need(z[0]==1,"Leading normalization")
    z[0] = 0
    block = np.zeros(len(rr))
    block[0] = 1
    accum = np.zeros(len(rr))
    for k in range(1,7):
        coeff = np.zeros(len(rr))
        for i,j,m in arcs:
            coeff[m] += z[i]*block[j]
        accum += ((-1)**(k+1)/k)*coeff
        block = coeff
    return accum


def run():
    rr,arcs = structure()
    removed = [j for j,r in enumerate(rr) if not allowed(r)]
    a,b,ang,index,_ = kernel(64,4)
    norms = np.unique(a*a+b*b)
    L = np.log(norms)
    M = np.exp(-.5*np.outer(4+1j*np.arange(N)*STEPS["short"],L))
    pilots = [list(map(int,row.split())) for row in lock("short256.txt").splitlines()]
    all_rows = []
    for i,seed in enumerate(seeds()):
        w,err = solve(seed,26,62,256)
        need(max(err)<1e-8,"Numerical fit")
        tab = extend(w,31,q=228)
        c = np.bincount(index,weights=ang*tab[a,b])
        gain = ((i*37)%83-41)*log(2)
        q = np.rint(U*(np.log(abs(M@c))+gain)).astype(np.int64)
        need((q-q[0]).tolist()==pilots[i],"Different archive")
        vals = {F(int(n),5):v/c[0] for n,v in zip(norms,c,strict=True) if n<=320}
        g = series(rr,arcs,vals)
        j = max(removed,key=lambda k:abs(g[k]))
        scaled = sum(abs(g[k])/float(rr[k])**2 for k in removed)
        all_rows.append(dict(id=i,peak=str(rr[j]),max_ticks=round(abs(g[j])*10**15),
            sum_damped_ticks=round(scaled*10**15),nearby_ticks=[round(abs(g[rr.index(r)])*10**15)
                                                            for r in (F(1521,25),F(306,5))],
            line_ticks=[round(g[rr.index(r)]*U) for r in R]))
    print("Worst",max(r["max_ticks"] for r in all_rows),max(r["sum_damped_ticks"] for r in all_rows))
    return dict(rows=all_rows,residual_scale=10**15,line_scale=U,terms=len(removed))


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in ("sealed256.json","atlas256.json","thin256.py",
            "design254.py","render256.py","short256.txt","waves251.py","levels240.py",
            "picard230.py","sample242.py","levels240.json","levels241.json","levels242.json")}
    pins["sector256.py"] = digest(Path(__file__).read_bytes())
    save("sector256.json",encoded(dict(inputs=pins,**run())),write)
