"""Locate new sine levels. Pass only square-free addresses to a fixed recurrence.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh predict295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
from pathlib import Path
from math import pi,sqrt
import sys
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from levels240 import Scan,solve
from design282 import save,pin,check

A,B,C = 2+1j,3+2j,4+1j
TARGETS = [(j,k) for k in (2,3) for j in range(3)]+[(0,4),(0,5)]


def locate():
    scan = Scan(m=25,q=50,angle=1.32,h=.026)
    x = np.linspace(54.145,56.155,403)
    y = list(map(scan.score,x))
    points = []
    for i in range(1,len(y)-1):
        if y[i]<min(y[i-1],y[i+1]):
            m = minimize_scalar(lambda t:scan.score(t)**2,bracket=tuple(x[i-1:i+2]),
                                method="brent",tol=1e-12)
            check(m.success,"Brent")
            if 54.15<=m.x<56.15:
                points.append((format(m.x,".9f"),float(m.fun)))
    return points


def squarefree(w,q):
    low = {(int(i),int(j)):float(t) for i,j,t in zip(w.u,w.v,w.coef,strict=True)}
    freq = 2*pi*abs(A*B*C)
    h = w.k.r/freq
    hi = w.recover(q,h)/(h*w.k(np.array([w.k.r]))[0])
    def W(z):
        x,y = int(z.real),int(z.imag)
        check(x*y*(abs(x)-abs(y))!=0,"odd axis")
        i,j = sorted((abs(x),abs(y)),reverse=True)
        sign = 1 if x*y*(abs(x)-abs(y))>0 else -1
        if i*i+j*j==1105:
            return sign*float(hi[i-1,j-1])
        return sign*low[i,j]
    return [W(z) for z in (A,B,C,A*B,A*B.conjugate(),A*C,A*C.conjugate(),
            A*B*C,A*B*C.conjugate(),A*B.conjugate()*C,A*B.conjugate()*C.conjugate())]


def tower(x,k):
    a,b = 1.,x
    for _ in range(k):
        a,b = b,x*b-a
    return a


def predict(packet):
    a,b,c,ab,abbar,ac,acbar,pp,pm,mp,mm = packet
    check(a==1 and b*c!=0,"singular anchor")
    mu = [(ab-abbar)/(2*b),(ab+abbar)/2,(ac+acbar)/2]
    anchor = (pp-pm-mp+mm)/(4*b*c)
    check(anchor>0,"nonpositive square")
    gaps = [sqrt(anchor)*u for u in (1,b,c)]
    branches = [[m+d,m-d] for m,d in zip(mu,gaps)]
    pred = [sum(tower(x,k) for x in branches[j])/2 for j,k in TARGETS]
    return dict(input=packet,mu=mu,gaps=gaps,branches=branches,values=pred,
                anchor_mean_check=abs((ac-acbar)/(2*c)-mu[0]))


def run():
    files = ["predict295.py","PLAN295.md"]+["../one_digit/"+p+".py" for p in
            ("scan239","picard230","levels240","design282")]
    points = locate()
    seeds = [s for s,e in points if e<1e-10]
    check(len(set(seeds))==len(seeds),"duplicate")
    print("new candidates",seeds,flush=True)
    rows,centers = [],[]
    for seed in seeds:
        row = dict(seed=seed)
        try:
            w,a = solve(seed,26,60,256)
            v,b = solve(seed,29,66,288)
            errors = list(map(float,(*a,*b,abs(w.k.r-v.k.r))))
            row.update(errors=errors,r=float(w.k.r),control=float(v.k.r))
            check(max(errors)<1e-8,"odd refinement")
            row["fits"] = [predict(squarefree(w,64)),predict(squarefree(v,72))]
            centers.append(row["r"])
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row["failure"] = str(e)
        print(seed,row.get("failure","sealed"),max(row.get("errors",[0])),flush=True)
        rows.append(row)
    save("odd295.json",dict(inputs={f:pin(f) for f in files},minima=points,targets=TARGETS,rows=rows))
    save("centers295.json",centers)


if __name__=="__main__":
    run()
