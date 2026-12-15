"""Price opposite directions separately using the same paid readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tilt263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import ceil
import numpy as np
from flint import acb,arb,ctx
from grid263 import (COORD,DERIVED,N,X,E,P,L,U,AERR,PRICE,DEFECT,GET,TERMS,records,phases,
                     jacobian,limits,pull)
from signed263 import reduce_charge,ANG,Reader,SRC as PRIOR
from contour260 import series,point,high,Q
from prices261 import direct,logs
from major259 import design
from frame257 import ball
from grade254 import load,check
from peel227 import need,lock,digest,save,mode,encoded

SRC = PRIOR+("TILT263.md","tilt263.py","fine263.json","posterior260.json","fine262.json")
STEPS = (0,1,2,4,8,16,32,64)


def affine(J,x,values):
    # A floating proposal is disposable. Only its verified integer
    # pullback can contribute to a directional bound.
    m = J[GET].astype(np.float64)
    for k,i,j,t in TERMS:
        m[i] += float(t)*float(x[j])*J[k]
        m[j] += float(t)*float(x[i])*J[k]
    m /= P
    m -= m.mean(axis=1,keepdims=True)
    c = np.array([[float(t) for t in pull(q,x)] for q in values])
    d = np.linalg.solve(m@m.T,m)
    init = c@d
    def project(t):
        z = t-t.mean(axis=1,keepdims=True)
        return init+z-(z@m.T)@d
    return init,project


def certify(rows,J,resid,e,values,x,cap,quad):
    need(np.all(np.isfinite(rows)),"Prices")
    scale = max(1,ceil(L*abs(rows).sum(axis=1).max()/2**28))
    w = np.rint(rows*(L/scale)).astype(np.int64)
    offset = w.sum(axis=1)
    w[:,0] -= offset
    need(np.all(w.sum(axis=1)==0) and max(abs(w).sum(axis=1))<2**29,"Zero sum")
    adj = (w.astype(np.float64)@J.T).astype(np.int64)
    # The directional right side can be negative. Retain its sign.
    unit = arb(scale)/L
    out = []
    r = resid.tolist()
    for a,row,v in zip(w,adj,values,strict=True):
        q = a.tolist()
        signed = sum(i*j for i,j in zip(q,r,strict=True))
        need(sum(q)==0 and signed==sum(i*(j+10**18) for i,j in zip(q,r,strict=True)),"Gain")
        noise = e*int(abs(a).sum())*unit
        shift = unit*signed/U
        h = [t-int(i)*unit/P for t,i in zip(v,row,strict=True)]
        debt = sum(abs(t)*b for t,b in zip(pull(h,x),cap,strict=True))
        debt += sum(abs(h[k])*quad[k] for k in DERIVED)
        debt += ball(DEFECT)*max(abs(h[k]).upper() for k in DERIVED)
        out.append([high(t*PRICE) for t in (noise+shift+debt,noise,shift,debt)])
    return dict(scale=scale,prices=out,peak=int(abs(offset).max()),
                weights=digest(w.astype("<i8",copy=False).tobytes()))


def fit(item,fit,charge,resid,poly,v,grid):
    x = [arb(n)/X for n in fit["x"]]
    cap = [ball(F(charge["gamma"])*v[m]) for m in COORD]
    quad,total,nonlinear = limits(x,cap)
    e = ball(E*F(101,100))+ball(AERR)*total+nonlinear+arb(6)/U
    drift = arb(charge["joint"]+direct(0))/PRICE
    J = jacobian(grid,fit["x"])
    z = point(*(F(q,Q) for q in item["center"]))
    vals = [((7-z)*h).exp() for h in logs()]
    rays = [acb(0,-arb.pi()*i/ANG).exp() for i in range(2*ANG)]
    values = [[(a*t).real for t in vals] for a in rays]
    init,project = affine(J,x,values)
    step = np.sqrt((init**2).mean(axis=1,keepdims=True))
    norm = (resid-resid.mean())/(U*float(e))
    root = Reader(poly,None,None)
    def charge_bound(history):
        chosen = [min((s["prices"][j][0],s["step"]) for s in history)
                  for j in range(2*ANG)]
        top = max(u for u,_ in chosen)
        need(top>=0,"Inconsistent measurements")
        upper = high(arb(top)/(arb.pi()/(2*ANG)).cos())
        result = reduce_charge(root,item["center"],item["old"],[upper],drift)[0]
        return dict(steps=[k for _,k in chosen],top=top,price=upper,radius=result[0],slack=result[1])
    arms = {}
    for key,tilt in (("unshifted",0),("tilted",1)):
        history = []
        u = w = init.copy()
        for k in range(1+max(STEPS)):
            if k:
                a = u-step*(tilt*norm)
                prox = np.sign(a)*np.maximum(abs(a)-step,0)
                w = project(2*prox-u)
                u += w-prox
            if k in STEPS:
                t = certify(w,J,resid,e,values,x,cap,quad)
                history.append(dict(step=k,**t))
        arms[key] = dict(summary=charge_bound(history),history=history)
    a,b = [v["summary"]["radius"] for v in arms.values()]
    baseline = charge_bound(arms["tilted"]["history"][:1])
    need(arms["unshifted"]["history"][0]==arms["tilted"]["history"][0],"Initial rows")
    summary = dict(old=item["signed"],start=baseline["radius"],unshifted=a,tilted=b,
                   chosen=min(a,b,item["signed"]))
    return dict(input=fit["input"],center=item["center"],summary=summary,start=baseline,**arms)


def run():
    ctx.threads,ctx.prec = 1,192
    fine = load("fine263.json")
    check(fine["inputs"])
    fits,_,charges,resid,key = records(27)
    need(key==fine["packet"],"Changed observations")
    asks = [(i,j,t) for i,r in enumerate(fine["rows"]) for j,t in enumerate(r["cases"]) if t["signed"]>1000]
    grid = phases()
    _,v = design()
    polys = series([fits[i] for i,j,t in asks])
    rows = []
    for (i,j,t),p in zip(asks,polys,strict=True):
        out = fit(t,fits[i],charges[i],resid[i],p,v,grid)
        print("Directional prices",i,j,out["summary"],flush=True)
        rows.append(dict(slot=i,index=j,**out))
    return dict(rows=rows,packet=key,unit=Q,price=PRICE,steps=STEPS)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("tilt263.json",encoded(dict(inputs=src,**run())),write)
