"""Insert a price in the direction of the worst remaining complex corner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh angle264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from itertools import combinations
from math import atan2,pi
from flint import arb
import numpy as np
from grade254 import load,check
from prices264 import (Family,incumbent,AXES,D,UNIT,C,E,CAP,TARGET,SRC as BASE,
                       terms,circle,ball,bounds,fit)
from peel227 import lock,digest,encoded,need,mode,save

SRC = BASE+("ANGLE264.md","angle264.py","refit264.json","thin264.json",
            "gain263.json","opt263.json")
ANGLES = 256


def geometry(lines):
    records = []
    for k,t in sorted(lines.items()):
        a = arb.pi()*k/ANGLES
        records.append((a.cos(),a.sin(),arb(t)/UNIT))
    points = []
    for i,j in combinations(range(len(records)),2):
        u,v,w = records[i]
        a,b,c = records[j]
        det = u*b-v*a
        need(det>0,"Lines")
        for sign in (1,-1):
            x,y = (w*b-v*sign*c)/det,(u*sign*c-w*a)/det
            # Uncertain vertices are kept. This can only enlarge
            # the enclosing circle, regardless of the chosen angle.
            if any(abs(l*x+m*y)>r for h,(l,m,r) in enumerate(records) if h not in (i,j)):
                continue
            points.append(((x*x+y*y).sqrt().upper(),x,y))
    need(len(points)>=2,"Bounded")
    s,x,y = max(points,key=lambda t:t[0])
    k = round(atan2(float(y),float(x))*ANGLES/pi)%ANGLES
    return s,k,len(points)*2


def objective(f,k):
    a = arb.pi()*k/ANGLES
    x,y = a.cos(),a.sin()
    return [x*u+y*v for u,v in zip(f.price(0),f.price(4),strict=True)]


def line(m,ids,w,k):
    need(len(ids)==len(w) and sum(w)==0 and all(type(t)==int for t in w),"Common shift")
    c = objective(m.f,k)
    err = sum(abs(u-sum(m.bank[j][i]*t for j,t in zip(ids,w,strict=True))/D)
              for i,u in enumerate(c))
    return bounds((ball(CAP*F(sum(map(abs,w)),D))+err)*ball(E)*C,UNIT)[1]


def price(m,lines,caps):
    speed,k,n = geometry(lines)
    W = arb(caps[8]**2+caps[9]**2).sqrt()/UNIT
    f = m.f
    _,outer = circle(f.a,f.f,f.u,arb(1)/5,f.a2,f.a3,speed,W)
    q = dict(speed=bounds(speed,UNIT)[1],outer=outer["q"])
    b = bounds(m.mass*UNIT/outer["margin"],UNIT)[1]
    need(b<10**11,"Box")
    V = arb(2*q["speed"])/UNIT
    base = [W/abs(f.a2),V]+m.prior[2:]
    d = [min(h.upper(),(s*W+r*V+e).upper())
         for h,(s,r,e) in zip(base,m.affine,strict=True)]
    cost = terms(q,dict(ratio=b),m.prior,d)
    return dict(upper=cost["ceiling"],next=k,vertices=n,speed=q["speed"],pieces=cost["parts"])


def verify(m,ids,rows,extras):
    initial = m.evaluate(ids,rows)
    caps = initial["widths"]
    lines = {32*k:caps[k] for k in AXES[:3]}
    for k,w in extras:
        need(k not in lines and 0<=k<ANGLES,"Duplicate")
        lines[k] = line(m,ids,w,k)
    return price(m,lines,caps),lines


def propose(m,ids,rows):
    caps,_ = m.strips(ids,rows)
    lines = {32*k:caps[k] for k in AXES[:3]}
    extra,trace = [],[]
    while True:
        record = price(m,lines,caps)
        trace.append(record)
        k = record["next"]
        if record["upper"]<=TARGET or k in lines or len(extra)>=8:
            break
        a = np.stack([m.mat[j] for j in ids])
        c = np.array([float(t) for t in objective(m.f,k)])
        w,attempts = fit(a,c)
        if attempts:
            m.failures.append(dict(ids=ids,angle=k,problems=attempts))
        lines[k] = line(m,ids,w,k)
        extra.append([k,w])
    return dict(ids=ids,rows=rows,extra=extra,trace=trace,upper=record["upper"],
                passed=record["upper"]<=TARGET)


def run():
    old,refit = load("thin264.json"),load("refit264.json")
    for t in (old,refit):
        check(t["inputs"])
    model = Family()
    log,best = [],None
    def assess(tag,ids,rows,choices=None):
        nonlocal best
        r = propose(model,ids,rows)
        log.append(dict(name=tag,sites=len(ids),times=ids,trace=r["trace"],passed=r["passed"],
                        weights=digest(encoded([rows,r["extra"]])),choices=choices))
        print(tag,len(ids),r["trace"][0]["upper"],r["upper"],len(r["extra"]),flush=True)
        if r["passed"]:
            key = len(ids),r["upper"],ids
            if best is None or key<best[0]:
                best = (key,r)
    ids,_ = incumbent()
    for t in refit["trace"]:
        ids = [j for j in ids if j not in t["dropped"]]
        if not t["passed"]:
            break
    need(len(ids)==135,"Refusal")
    assess("old",ids,model.propose(ids))
    init = old["selected"]
    ids,rows = init["ids"],init["rows"]
    assess("sealed",ids,rows)
    need(len(ids)==113 and log[-1]["trace"][0]["upper"]==old["summary"]["upper"],"Anchor")
    replay = ids[:]
    for trial in old["arms"][1]["trace"]:
        if trial["bill"]["sites"]>=113:
            continue
        replay = [j for j in replay if j!=trial["lost"]]
        assess("rejected",replay,model.propose(replay))
        need(log[-1]["trace"][0]["upper"]==trial["bill"]["upper"],"Same design")
    streak = 0
    while len(ids)>80 and streak<3:
        def cost(k):
            return sum(F(a*abs(w[k]),sum(abs(t) for t in w) or 1)
                       for a,w in zip((32,1,32,1,1),rows,strict=True)),-ids[k]
        choices = []
        for k in sorted(range(len(ids)),key=cost)[:6]:
            v = ids[:k]+ids[k+1:]
            u = model.propose(v)
            test = model.evaluate(v,u)
            choices.append((test["upper"],ids[k],v,u))
        _,_,ids,rows = min(choices)
        assess("descend",ids,rows,[[j,q] for q,j,_,_ in choices])
        streak = 0 if log[-1]["passed"] else streak+1
    (n,upper,ids),r = best
    proof,lines = verify(model,ids,r["rows"],r["extra"])
    need(proof==r["trace"][-1],"Envelope")
    summary = dict(sites=n,upper=upper,extra=len(r["extra"]),below=n<113,
                   old_saved=log[0]["passed"],marginal=TARGET-upper,
                   repaired=sum(int(t["passed"]) for t in log if t["name"]=="rejected"),
                   angles=sorted(lines))
    print("Chosen",summary,flush=True)
    return dict(summary=summary,selected=r,record=log,grid=D,unit=UNIT,
                target=TARGET,solver_fallbacks=model.failures)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("angle264.json",encoded(dict(inputs=src,**run())),write)
