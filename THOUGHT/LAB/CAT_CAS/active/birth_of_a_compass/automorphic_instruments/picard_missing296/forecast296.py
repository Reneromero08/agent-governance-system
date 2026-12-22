"""Recover a missing local pair by spatial Hecke action on a low odd expansion.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh forecast296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

from math import isqrt, sqrt
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"one_digit"))
from levels240 import Scan, solve
from picard230 import Odd, fold
from design282 import pin, check, save

A, P = 2+1j, 30+11j
N = 1021
SITES = np.array([.12+.28j, .33+.11j, .39+.23j, .14+.45j, .21+.07j, .42+.31j])
FITS = [(26,60,256,1.04), (29,66,288,1.19)]


def audit():
    check(P*P.conjugate()==N and all(N%d for d in range(2,isqrt(N)+1)), "prime")
    out = {}
    for m in [25]+[f[0] for f in FITS]:
        check(m*m<N, "radius")
        w = Odd(m,None,None)
        norms = w.u**2+w.v**2
        check(np.all((norms>0)&(norms<N)), "forbidden orbit")
        # Every orbit frequency has nontrivial character on the residue line.
        for u,v in [(w.u,w.v),(w.v,w.u)]:
            for sign in (-1,1):
                check(np.all((30*u+sign*11*v)%N!=0), "nontrivial character")
        out[str(m)] = [len(norms), int(norms.max())]
    return out


def locate():
    scan = Scan(m=25,q=50,angle=1.32,h=.026)
    x = np.linspace(56.195,58.205,403)
    y = list(map(scan.score,x))
    points = []
    for i in range(1,len(y)-1):
        if y[i]<min(y[i-1],y[i+1]):
            m = minimize_scalar(lambda t:scan.score(t)**2,bracket=tuple(x[i-1:i+2]),
                                method="brent",tol=1e-12)
            check(m.success,"Brent")
            if 56.20<=m.x<58.20:
                points.append((format(m.x,".9f"),float(m.fun)))
    return points


def action(w,z,h,p):
    n = int((p*p.conjugate()).real)
    # Integer residues b exhaust Z[i]/p. Translate before folding to limit roundoff.
    b = np.arange(n)/p
    b -= np.rint(b.real)+1j*np.rint(b.imag)
    low = (z[:,None]/p+b).ravel()
    high = w.at(*fold(z*p,h*abs(p)))
    readings = w.at(*fold(low,h/abs(p))).reshape(len(z),n)
    full = (high+readings.sum(axis=1))/abs(p)
    if p==P:
        check(np.all(high==0), "high tail")
        raw = w.at(low,np.full(len(low),h/abs(p))).reshape(len(z),n)
        null = float(np.max(abs(raw.sum(axis=1)/abs(p))))
        check(null<1e-8,"unfolded translation sum")
    else:
        null = None
    return full, full-readings[:,0]/abs(p), null


def forecast(w,h):
    low = {(int(i),int(j)):float(t) for i,j,t in zip(w.u,w.v,w.coef,strict=True)}
    check(low[2,1]==1, "normalization")
    ma = -low[4,3]/2   # a^2 = 3+4i, odd under exchange
    da = sqrt(-low[11,2]+2-3*ma**2)  # a^3 = 2+11i
    check(da>0,"singular anchor")
    z = np.r_[SITES,SITES.conjugate()]
    W = w.at(SITES,np.full(len(SITES),h))
    ta,_,_ = action(w,z,h,A)
    ea = (ta[:6]+ta[6:])/2
    tp,broken,null = action(w,z,h,P)

    def slope(x,y):
        check(float(x@x)>0,"zero regressor")
        b = float((x@y)/(x@x))
        return b,float(max(abs(y-b*x))/max(abs(x)))

    def decode(t):
        m,rm = slope(W,(t[:6]-t[6:])/2)
        ratio,rd = slope(ea,(t[:6]+t[6:])/2)
        d = ratio*da
        values = [m+d,m-d,m,m*ma+d*da,m*ma-d*da]
        check(np.isfinite(values+[rm,rd]).all(),"finite")
        return dict(values=values,residuals=[rm,rd])
    return dict(anchor=[ma,da],full=decode(tp),omit=decode(broken),null=null,
                W=W.tolist(),even_anchor=ea.tolist(),action=tp.tolist(),broken=broken.tolist())


def run():
    paths = ["PLAN296.md","forecast296.py"]+["../one_digit/"+x+".py" for x in
            ("scan239","levels240","picard230","design282","peel227","bound235")]
    basis = audit()
    minima = locate()
    seeds = [s for s,e in minima if e<1e-10]
    check(len(seeds)==len(set(seeds)),"duplicate")
    print("candidates",len(seeds),flush=True)
    rows,centers = [],[]
    for seed in seeds:
        row = dict(seed=seed)
        try:
            ws = [solve(seed,m,q,b) for m,q,b,_ in FITS]
            r,t = [float(w.k.r) for w,_ in ws]
            err = [float(x) for _,es in ws for x in es]+[abs(r-t)]
            row.update(r=r,control=t,errors=err)
            check(56.2<=r<58.2 and max(err)<1e-8,"refinement")
            row["fits"] = [forecast(w,f[-1]) for (w,_),f in zip(ws,FITS,strict=True)]
            centers.append(r)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row["failure"] = str(e)
        rows.append(row)
        print(seed,row.get("failure","predicted"),flush=True)
    save("forecast296.json",dict(inputs={x:pin(x) for x in paths},basis=basis,
         sites=[[float(x.real),float(x.imag)] for x in SITES],minima=minima,rows=rows))
    save("centers296.json",centers)


if __name__=="__main__":
    run()
