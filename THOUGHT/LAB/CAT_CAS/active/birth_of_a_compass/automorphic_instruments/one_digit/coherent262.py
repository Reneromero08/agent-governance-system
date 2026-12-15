"""Price a coordinated prime perturbation and check its exact nonlinear worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh coherent262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import isqrt
from flint import acb,arb,ctx
import numpy as np

from double261 import E,X,Y,H,N,ball,cache,SCALE,bounds
from offer262 import basis,C,D
from grade254 import check,load
from grade260 import census,Q
from grade261 import validate_point,UNIT,RADIUS
from grade262 import center,contains
from worlds261 import series
from peel227 import need,lock,digest,encoded,mode,save

SRC = ("coherent262.py","COHERENT262.md","offer262.json","offer262.py","double261.py",
       "scout262.json","centroid262.json","grade262.json","grade262.py",
       "worlds261.py","grade260.py","grade261.py")
PRICE = 10**12
ERR = 10**24


def distance(a,b):
    return isqrt(sum((i-j)**2 for i,j in zip(a,b,strict=True)))


def sensors(a,f,v,y,tape,z,c):
    # Recompute every entry used in the primal or dual in balls.
    base = {m:t*(-z*f[m]).exp() for m,t in a.items()}
    dual = c.copy()
    worst = [0,0]
    vmax = 0
    for j,tick in enumerate(tape):
        tau = acb(0,-ball(j*H))
        phase = {m:(tau*w).exp() for m,w in f.items()}
        g = sum(t*phase[m] for m,t in base.items())
        need(abs(g)>arb(99)/100,"Vanishing denominator")
        u = sum(t*phase[p] for p,t in v.items())
        r = abs((u/g).real)
        need(r<1,"Infeasible primal")
        vmax = max(vmax,bounds(r,PRICE)[1])
        if j in y:
            for p in v:
                dual[p] -= y[j]*(phase[p]/g).real
        baseline = arb(int(tick)-SCALE)/SCALE
        need(abs(abs(g).log()-baseline)<=arb(1)/(2*SCALE),"Tape center")
        for i,k in enumerate((1,-1)):
            err = abs(abs(g+k*ball(E)*u).log()-baseline)
            need(err<ball(E),"Outside raw sensor error")
            worst[i] = max(worst[i],bounds(err,ERR)[1])
    mag = len(v)*E*100/99
    inflation = (mag**2/(2*(1-mag))+F(1,2*SCALE))/E
    need(mag<1 and inflation<F(8,10**6),"Linear relaxation")
    cost = sum(map(abs,y.values()))
    slack = sum(map(abs,dual.values()))
    val = sum(t*c[p] for p,t in v.items())
    upper = slack+cost
    need(0<val and val<upper,"Dual arithmetic")
    return dict(sites=N,tolerance=bounds(ball(E),ERR),error=worst,max_linear=vmax,
                ratio_99=bool(100*val>99*upper),lower=bounds(val,PRICE)[0],
                upper=bounds(upper,PRICE)[1],mass=bounds(cost,PRICE),
                loose=bounds(upper+cost*8/10**6,PRICE)[1],dual_rows=len(y),
                real_first_order=bounds(val*C*ball(E),UNIT))


def locate(sign,a,delta,f,a2,row,mid):
    wave = {m:t+sign*delta.get(m,0) for m,t in a.items()}
    poly = series(wave,f)
    outer = census(poly)
    need(outer["count"]==row["count"]==row["located"],"Rectangle")
    arcs = circles = 0
    for d in row["groups"]:
        for r in d["profile"]:
            g = census(poly,dict(center=d["center"],radius=r["radius"]))
            need(g["count"]==d["count"],"Inner count")
            circles += 1
            arcs += g["leaves"]
    seed = complex((-sign*sum(delta.values())/a2).sqrt())
    roots = [validate_point(poly,[round(Q*(float(X)+t.real)),round(Q*(float(Y)+t.imag))])
             for t in (seed,-seed)]
    need(all(roots) and distance(*roots)>2*RADIUS,"Unresolved references")
    need(contains(mid,roots,mid["inner"])==[0,1],"Escaped")
    total = [i+j for i,j in zip(*roots,strict=True)]
    upper = distance(total,[2*t for t in center(mid)])//2+1+RADIUS
    need(upper<=mid["midpoint"]*(UNIT//10**9),"Blind midpoint violated")
    return dict(sign=sign,reference=roots,total=total,midpoint_upper=upper,
                outer=outer,arcs=arcs,circles=circles)


def run():
    proposal = load("offer262.json")
    check(proposal["inputs"])
    mid, = load("centroid262.json")["groups"]
    row, = [r for r in load("scout262.json")["rows"] if r["input"]==mid["input"]]
    raw = cache().read_bytes()
    need(len(raw)==N*8 and digest(raw)==mid["input"],"Not the sealed pilot")
    a,f,x,at,ps = basis()
    ctx.prec = 288
    need(len(ps)==139 and proposal["primes"]==ps and proposal["unit"]==D and
         proposal["coefficient"]==C and proposal["fraction"]=="49999/50000","Domain")
    v = {p:ball(F(n,D)*F(proposal["fraction"])) for p,n in
         zip(ps,proposal["primal"],strict=True)}
    y = {j:ball(F(n,D)) for j,n in proposal["dual"]}
    need(len(y)==len(proposal["dual"]) and all(0<=j<N for j in y),"Dual support")
    weight = max(abs(x[p])+abs(ball(E)*v[p]/at[p]) for p in ps)
    need(weight<2 and all(abs(t)<=1 for t in v.values()),"Prime box")
    z = acb(ball(7-X),-ball(Y))
    a2 = sum(t*f[m]**2 for m,t in a.items())/2
    a3 = -sum(t*f[m]**3 for m,t in a.items())/6
    need(abs(a2)>0,"Order")
    u = {p:(z*f[p]).exp() for p in ps}
    c = {p:(u[p]*(f[p]+a3/a2)/(2*a2)).real/C for p in ps}
    delta = {p:ball(E)*t*u[p] for p,t in v.items()}
    prices = sensors(a,f,v,y,np.frombuffer(raw,"<i8"),z,c)
    print("Certified sensor and dual prices",prices,flush=True)
    worlds = [locate(k,a,delta,f,a2,row,mid) for k in (1,-1)]
    left,right = worlds
    cross = min(distance(p,q) for p in left["reference"] for q in right["reference"])
    floor = cross-2*RADIUS
    prior = load("grade262.json")["common"]["cross_lower"]
    gap = distance(left["total"],right["total"])//2-2*RADIUS
    dx = (left["total"][0]-right["total"][0])//2-2*RADIUS
    summary = dict(primes=len(ps),moved=sum(n!=0 for n in proposal["primal"]),
                   weight_upper=bounds(weight,UNIT)[1],cross_lower=floor,
                   midpoint_lower=gap,real_lower=dx,prior_lower=prior,
                   larger=floor>prior+4*RADIUS+2,moved_midpoint=gap>UNIT//10000,
                   near_optimal=prices["ratio_99"])
    print("Nonlinear root check",summary,flush=True)
    return dict(summary=summary,prices=prices,worlds=worlds,input=mid["input"],
                unit=UNIT,price_unit=PRICE,error_unit=ERR,coefficient=C,root_error=RADIUS)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("coherent262.json",encoded(dict(inputs=src,**run())),write)
