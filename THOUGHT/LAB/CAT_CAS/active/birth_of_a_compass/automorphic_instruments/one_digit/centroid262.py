"""Bound the mean of an unresolved pair by reweighting the fitted exponential series.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh centroid262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import factorial
from flint import arb,acb,ctx
from frame257 import ball
from posterior260 import NS,lift,Z,PRICE
from prices261 import DEFECT,logs,Budget
from contour260 import Q,high,low,point,nearest
from disk262 import NM,Scaled
from grade254 import load,check
from peel227 import need,lock,digest,mode,save,encoded

SRC = ("centroid262.py","scout262.json","pilot262.json","disk262.py",
       "posterior260.py","contour260.py","grade254.py","frame257.py","prices261.py","PLAN262.md")
K = 12
U = 10**18
S = 10**6


def packed(prices,axis,row):
    # Each error budget is at real part .5. Rank anew for each
    # derivative. The order of the frequencies need not be monotone.
    limits = [(x*row["scale100"]+99)//100 for x in axis]
    left = row["joint"]
    cost = 0
    for weight,cap in sorted(zip(prices,limits,strict=True),reverse=True):
        used = min(left,cap)
        cost += used*weight
        left -= used
        if left==0:
            break
    need(left==0,"Budget coverage")
    return ball(F(cost,U*PRICE))


def try_slope(z,r,coeff,axis,row,slope):
    gamma = point(F(slope[0],S),F(slope[1],S))
    f = [acb(0) for _ in range(K+1)]
    remainder = arb(0)
    costs = [[],[],[]]
    defects = [0,0,0]
    for j,(a,lam) in enumerate(zip(coeff,[arb(0)]+logs(),strict=True)):
        v = gamma-lam
        t = a
        for k in range(1,K+1):
            t = t*v/k
            f[k] += t
        w = abs(v)
        b = w*r
        remainder += abs(a)*w*b**K*b.exp()/factorial(K)
        if j==0:
            continue
        at = ((arb(1)/2-z.real)*lam).exp()
        raw = ((7-z.real)*lam).exp()
        for i,weight in enumerate((w,w*w/2,w*(b.exp()-1-b))):
            costs[i].append(max(0,high(U*weight*at)))
            defects[i] = max(defects[i],high(U*weight*raw))
    errors = [packed(c,axis,row)+ball(DEFECT*d/U) for c,d in zip(costs,defects,strict=True)]
    p1,p2 = abs(f[1]),abs(f[2])
    tail = remainder+sum(k*abs(f[k])*r**(k-1) for k in range(3,K+1))
    def radius(a,b,c):
        # Compare the divided difference at the two roots, or the
        # derivative at a repeated root. Both stay within the same r.
        if not p2>b:
            return None
        return high(NM*(p1+a+tail+c)/(2*(p2-b)))
    return dict(slope=slope,first=high(U*p1),second=low(U*p2),
                tail=high(U*tail),errors=[high(U*x) for x in errors],
                estimate=radius(0,0,0),certified=radius(*errors))


def midpoint(row,g,budget):
    x,y = g["center"]
    z = point(F(x,Q),F(y,Q))
    r = arb(g["inner"])/Q
    coeff = [acb(1)]+[arb(q)/Z*((7-z)*ell).exp()
                      for q,ell in zip(lift(row["x"]),logs(),strict=True)]
    a = sum(t*ell**2 for t,ell in zip(coeff[1:],logs(),strict=True))/2
    b = -sum(t*ell**3 for t,ell in zip(coeff[1:],logs(),strict=True))/6
    slopes = [[0,0]]
    if abs(a)>0:
        u = -b/a
        slopes.append([nearest(S*u.real),nearest(S*u.imag)])
    records = [try_slope(z,r,coeff,budget.upper,row,v) for v in slopes]
    # Log ratio of the true and fitted waves on each chosen circle.
    # Include the fitted Taylor tail in the numerator as well.
    nominal = min(t["estimate"] for t in records if t["estimate"] is not None)
    limits = Scaled(budget,row)
    log_radius = []
    for t in g["profile"]:
        e = limits.limits(x-t["radius"],row["joint"])[2]+1
        gap = t["margin"]
        log_radius.append(nominal+high(arb(500*t["radius"])*(arb(e)/gap).log1p()))
    best = min([g["inner"]*1000,*log_radius]+
               [s["certified"] for s in records if s["certified"] is not None])
    return dict(center=g["center"],inner=g["inner"],slopes=records,log_radius=log_radius,
                midpoint=best,pair=g["inner"]*1000,future=g["future"])


def run():
    ctx.prec,ctx.threads = 224,1
    data,scout = load("pilot262.json"),load("scout262.json")
    check(data["inputs"])
    check(scout["inputs"])
    budget = Budget(data["axis"])
    out = []
    for row,t in zip(data["rows"],scout["rows"],strict=True):
        need(row["input"]==t["input"],"Binding")
        for g in t["groups"]:
            if g["count"]==2:
                out.append(dict(input=row["input"],**midpoint(row,g,budget)))
    for t in out:
        print("Midpoint",t["midpoint"],"log",min(t["log_radius"]),
              "slopes",[q["certified"] for q in t["slopes"]],flush=True)
    return dict(groups=out,units=U,slope=S,position=NM,order=K)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("centroid262.json",encoded(dict(inputs=src,**run())),write)
