"""Search a new band and predict local arithmetic without a cosine solve.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh predict294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
import sys
from pathlib import Path
from itertools import combinations
from math import log
import cmath
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from levels240 import solve,Scan
from design282 import pin,save,check

P = (2+1j,3+2j,4+1j)
SLOTS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
S = (2.,.55,.55+1j)


def locate():
    grid = np.linspace(51.095,54.105,603)
    scan = Scan(m=24,q=48,angle=1.32,h=.026)
    y = []
    for i,t in enumerate(grid):
        y.append(float(scan.score(t)))
        if i%150==0:
            print("sine grid",i,flush=True)
    out = []
    for i in range(1,len(y)-1):
        if y[i]<min(y[i-1],y[i+1]):
            opt = minimize_scalar(lambda r:scan.score(r)**2,bracket=tuple(grid[i-1:i+2]),
                                  method="brent",tol=1e-12)
            check(opt.success,"Brent")
            if 51.1<=opt.x<54.1:
                out.append([format(opt.x,".9f"),float(opt.fun)])
    return out


def chamber(k):
    return ''.join(map(str,sorted(range(6),key=k.__getitem__))) if len(set(k))==6 else None


def factors(mu,k):
    # Paired local denominators at conjugate split primes.
    out = []
    for s in S:
        row = []
        for i,n in enumerate((5,13,17)):
            z = cmath.exp(-s*log(n))
            f = 1/((1-mu[i]*z+z*z)**2-k[i]*z*z)
            row.append([f.real,f.imag])
        out.append(row)
    return out


def odd(w):
    index = {(int(a),int(b)):float(v) for a,b,v in zip(w.u,w.v,w.coef,strict=True)}
    def W(z):
        x,y = int(z.real),int(z.imag)
        a,b = abs(x),abs(y)
        check(x*y*(a-b)!=0,"axis")
        return (1 if x*y*(a-b)>0 else -1)*index[max(a,b),min(a,b)]
    u = [W(p) for p in P]
    v = [W(p*p) for p in P]
    cube = W(P[0]**3)
    check(u[0]==1 and all(u),"odd denominator")
    mu = [b/(2*a) for a,b in zip(u,v)]
    anchor = cube+2-3*mu[0]**2
    check(anchor>0,"anchor")
    k = [anchor*u[i]*u[j] for i,j in SLOTS]
    return dict(prime=u,square=v,cube=cube,mu=mu,k=k,order=chamber(k),factors=factors(mu,k))


def run():
    paths = ["PLAN294.md","predict294.py"]+["../one_digit/"+p+".py" for p in
        ("scan239","levels240","picard230","design282")]
    points = locate()
    seeds = [r for r,v in points if v<1e-10]
    check(len(set(seeds))==len(seeds),"duplicate")
    print("Candidates",seeds,flush=True)
    rows = []
    for r in seeds:
        row = dict(seed=r)
        try:
            w,a = solve(r,25,58,256)
            v,b = solve(r,28,64,288)
            err = [float(x) for x in (*a,*b,abs(w.k.r-v.k.r))]
            row.update(r=float(w.k.r),control_r=float(v.k.r),errors=err)
            check(max(err)<1e-8,"residual")
            row.update(first=odd(w),second=odd(v))
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row["failure"] = str(e)
        rows.append(row)
        print(r,row.get("failure",row.get("first",{}).get("order")),max(row.get("errors",[0])),flush=True)
    save("odd294.json",dict(inputs={p:pin(p) for p in paths},minima=points,rows=rows))


if __name__=="__main__":
    run()
