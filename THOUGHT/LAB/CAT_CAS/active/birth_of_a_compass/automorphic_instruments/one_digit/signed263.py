"""Transport one bounded real sensor error to the complex plane with exact gain cancellation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh coarse263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from flint import acb,arb,ctx
from grid263 import (NS,COORD,DERIVED,N,X,E,P,L,U,AERR,PRICE,DEFECT,BITS,
                     arithmetic,phases,records,jacobian,limits,transfer,pull)
from prices261 import direct,logs
from major259 import design
from contour260 import series,point,high,low,Q
from search261 import Reader,gap
from frame257 import ball
from posterior260 import nearest
from peel227 import need,digest

ANG = 16
BANDS = (3000,1000)
SRC = ("PLAN263.md","grid263.py","signed263.py","contour260.py","posterior260.py",
       "pilot262.py","disk262.py","scout262.py","search261.py","prices261.py","thin258.py",
       "thin258.json","major259.py","grade254.py","frame257.py","peel227.py")


def angular():
    # Project the same real error vector, including its signed
    # residual, then cover the directions between the sample rays.
    steps = [arb.pi()*i/ANG for i in range(ANG)]
    axis = [(nearest(h.cos()*BITS),nearest(h.sin()*BITS)) for h in steps]
    need(all(max(abs(a),abs(b))<=BITS for a,b in axis),"Angle range")
    return steps,axis,(arb.pi()/(2*ANG)).cos()


def sensor(weights,step,resid,charge,eta,other,axes):
    x,y = weights
    def exact(w):
        # Residual uses precentered integer ticks. The mass test
        # also checks invariance to an arbitrary added constant.
        h = sum(int(i)*int(j) for i,j in zip(w,resid,strict=True))
        need(sum(map(int,w))==0 and h==sum(int(i)*(int(j)+10**18)
             for i,j in zip(w,resid,strict=True)),"Offset")
        return step*h/U
    u,v = exact(x),exact(y)
    rays,table,div = axes
    raw = arb(charge["raw"])/U
    rows = []
    correction = int(np.abs(x).sum()+np.abs(y).sum())
    for h,(a,b) in zip(rays,table,strict=True):
        # Dot products and total absolute sum stay below 2^52.
        length = int(np.abs(a*x+b*y).sum())
        mass = (arb(2*length+correction)*step)/(2*BITS)
        shift = abs(h.cos()*u+h.sin()*v)
        rows.append([(eta+other+raw)*mass, (eta+other+arb(6)/U)*mass+shift])
    return [max(t.upper() for t in costs)/div for costs in zip(*rows,strict=True)]


def reduce_charge(p,center,previous,prices,drift):
    coeff = p.data(tuple(center))
    known = {}
    def inside(r,price):
        if r not in known:
            need(0<r<=previous<gap(tuple(center)),"Nesting")
            h = arb(r)/Q
            v = arb(0)
            for j,t in reversed(list(enumerate(coeff))):
                v = v*h+(t if j==1 else -t)
            variation = drift*((arb(342)/100*h).exp()-1)
            known[r] = low(PRICE*(v-variation))-1
        return known[r]>price
    def search(price):
        # Any successful interior test is sufficient. A failure
        # never discards a previous valid outer disk.
        hi = next((r for r in sorted({previous}|{t for t in BANDS if t<previous})
                   if inside(r,price)),None)
        if hi is None:
            return previous,None
        lo = 0
        while hi>lo+1:
            k = (hi+lo)//2
            if inside(k,price):
                hi = k
            else:
                lo = k
        return hi,known[hi]-price
    return [search(q) for q in prices]


def packet(depth,model,old,charge,resid,poly,v,grid,axes):
    groups = old["groups"]
    need(groups and all(g["count"]==1 for g in groups),"Not a single-root table")
    x = [arb(n)/X for n in model["x"]]
    cap = [ball(F(charge["gamma"])*v[m]) for m in COORD]
    quad,total,nonlinear = limits(x,cap)
    cost = ball(AERR)*total+nonlinear
    eta = ball(E*2**(27-depth)*F(101,100))
    drift = arb(charge["joint"]+direct(0))/PRICE
    mat = jacobian(grid,model["x"])
    values = []
    for g in groups:
        z = point(*(F(q,Q) for q in g["center"]))
        values.append([((7-z)*h).exp() for h in logs()])
    weights,scale,offset,adj = transfer(mat,x,values)
    step = arb(scale)/L
    p = Reader(poly,None,None)
    info = []
    m = len(groups)
    for i,(g,w) in enumerate(zip(groups,values,strict=True)):
        err = [q-acb(arb(int(a)),arb(int(b)))*step/P for q,a,b in
               zip(w,adj[i],adj[i+m],strict=True)]
        a = sum(abs(r)*d for r,d in zip(pull(err,x),cap,strict=True))
        b = sum(abs(err[k])*quad[k] for k in DERIVED)
        d = max(abs(err[k]).upper() for k in DERIVED)*ball(DEFECT)
        controls = sensor((weights[i],weights[i+m]),step,resid,charge,eta,cost,axes)
        prices = [high(PRICE*(z+a+b+d)) for z in controls]
        hits = reduce_charge(p,g["center"],g["inner"],prices,drift)
        info.append(dict(center=g["center"],old=g["inner"],half=hits[0][0],signed=hits[1][0],
                         half_slack=hits[0][1],slack=hits[1][1],price=prices,
                         remainder=[high(PRICE*z) for z in (a,b,d)],
                         sensor=[high(PRICE*z) for z in controls]))
    return dict(input=model["input"],count=old["count"],cases=info,scale=scale,
                derivative=digest(mat.astype("<i4",copy=False).tobytes()),
                weights=digest(weights.astype("<i8",copy=False).tobytes()),
                corrected=int(np.count_nonzero(offset)),peak=int(np.abs(offset).max()),
                log_error=high(nonlinear*10**24),matrix_error=high(total*ball(AERR)*10**24))


def summarize(rows):
    flat = [t for r in rows for t in r["cases"]]
    def stats(k):
        tests = []
        for h in BANDS:
            ids = [j for j,r in enumerate(rows) if r["count"] is not None and
                   sum(t[k]<=h for t in r["cases"])==r["count"]]
            tests.append(dict(h=h,hits=sum(t[k]<=h for t in flat),stop=ids,upgrade=76-len(ids)))
        return tests
    return dict(old=stats("old"),half=stats("half"),signed=stats("signed"),
                cases=len(flat),improved=sum(t["signed"]<t["old"] for t in flat),
                corrected=sum(r["corrected"] for r in rows),max_ticks=max(r["peak"] for r in rows),
                largest=max(t["signed"] for t in flat),fits=len(rows))


def run(depth):
    ctx.threads,ctx.prec = 1,192
    details = arithmetic()
    fits,original,charges,resid,key = records(depth)
    print("Bound charged residuals",depth,key,flush=True)
    _,v = design()
    grid,axes,polys = phases(),angular(),series(fits)
    rows = []
    for j,(model,old,charge,r,poly) in enumerate(zip(fits,original,charges,resid,polys,strict=True)):
        rows.append(packet(depth,model,old,charge,r,poly,v,grid,axes))
        if (j+1)%16==0:
            print(depth,j+1,"packets priced",flush=True)
    result = summarize(rows)
    print("Depth",depth,"signed",[(t["hits"],t["upgrade"]) for t in result["signed"]],
          "changed",result["improved"],"peak",result["largest"],flush=True)
    return dict(summary=result,rows=rows,depth=depth,unit=Q,price=PRICE,axes=ANG,
                integers=details,packet=key,residual=digest(resid.astype("<i8").tobytes()),
                restored=True)
