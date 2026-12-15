"""Bound every complex midpoint under the same coordinated prime challenge.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fan262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import factorial
from flint import arb,acb,ctx
from double261 import X,Y,E,H,N,ball,bounds,SCALE
from offer262 import basis,C,D
from grade254 import check,load
from peel227 import need,digest,encoded,lock,mode,save

SRC = ("fan262.py","FAN262.md","rays262.json","coherent262.json","offer262.py",
       "double261.py","centroid262.json","grade254.py")
UNIT = 10**12


def speeds(a,f,u,ps,prices,z,a2,a3):
    # Recover the true sensor rows at every used site. The primal
    # checker already bounded the baseline at all N sites.
    axis = [(acb(0,-arb.pi()*j/8)).exp() for j in range(8)]
    values = {p:u[p]*(f[p]+a3/a2)/(2*a2) for p in ps}
    residual = [{p:(v*values[p]).real/C for p in ps} for v in axis]
    residual += [{p:u[p].real/C for p in ps},{p:u[p].imag/C for p in ps}]
    charge = [arb(0) for _ in residual]
    by_site = {}
    for k,t in enumerate(prices):
        for j,num in t["dual"]:
            need(0<=j<N and isinstance(num,int),"Invalid dual")
            by_site.setdefault(j,[]).append((k,arb(num)/D))
    base = {m:t*(-z*f[m]).exp() for m,t in a.items()}
    for j,records in sorted(by_site.items()):
        tau = acb(0,-ball(j*H))
        phi = {m:(tau*w).exp() for m,w in f.items()}
        sensor = sum(t*phi[m] for m,t in base.items())
        need(abs(sensor)>arb(99)/100,"Bad site")
        row = {p:(phi[p]/sensor).real for p in ps}
        for k,y in records:
            charge[k] += abs(y)
            for p in ps:
                residual[k][p] -= y*row[p]
    # Same recorded integer with an admissible log error. Include
    # half a tick of baseline rounding and the whole nonlinear tail.
    t = len(ps)*E*100/99
    mult = 1+(F(1,2*SCALE)+t*t/(2*(1-t)))/E
    need(t<1 and mult<F(1000008,1000000),"Sensor allowance")
    caps = [(cost*ball(mult)+sum(map(abs,r.values())))*C*ball(E)
            for cost,r in zip(charge,residual,strict=True)]
    speed = max(caps[:8])/(arb.pi()/16).cos()
    base_cap = (caps[8]**2+caps[9]**2).sqrt()
    return speed,base_cap,dict(sites=len(by_site),axes=[bounds(t,UNIT)[1] for t in caps],
                               speed=bounds(speed,UNIT)[1],amplitude=bounds(base_cap,UNIT)[1])


def circle(a,f,u,r,a2,a3,speed,base):
    # F0 and perturbation weighted by the same zero-free factor.
    g = {m:arb(33)/10-w for m,w in f.items()}
    tail = sum(abs(sum(t*g[m]**k for m,t in a.items()))*r**k/factorial(k)
               for k in range(3,13))
    tail += sum(abs(t)*(r*abs(g[m]))**13*(r*abs(g[m])).exp()/factorial(13)
                for m,t in a.items())
    margin = abs(a2)*r*r-tail
    gradient = abs(a3/a2+arb(33)/10)*base+2*abs(a2)*speed
    high = ball(E)*sum(abs(t)*(r*g[p])**2*(r*abs(g[p])).exp()/2 for p,t in u.items())
    shift = base+r*gradient+high
    need(0<shift and shift<margin,"No pair enclosure")
    q = shift/margin
    # Sum n>=2 of q^n/n is at most q^2/(2(1-q)).
    excess = r*q*q/(4*(1-q))
    return excess,dict(margin=bounds(margin,UNIT)[0],shift=bounds(shift,UNIT)[1],
                       q=bounds(q,UNIT)[1],excess=bounds(excess,UNIT)[1])


def run():
    data = load("rays262.json")
    check(data["inputs"])
    test = load("coherent262.json")
    check(test["inputs"])
    a,f,x,at,ps = basis()
    ctx.prec = 288
    need(len(ps)==139 and ps==data["primes"] and data["unit"]==D and
         data["sites"]==test["prices"]["sites"]==N and data["coefficient"]==C and
         len(data["quotes"])==10,"Mismatch")
    z = acb(ball(7-X),-ball(Y))
    u = {p:(z*f[p]).exp() for p in ps}
    a2 = sum(t*f[m]**2 for m,t in a.items())/2
    a3 = -sum(t*f[m]**3 for m,t in a.items())/6
    speed,base,dual = speeds(a,f,u,ps,data["quotes"],z,a2,a3)
    g, = load("centroid262.json")["groups"]
    d = sum((F(coord,10**6)-t)**2 for coord,t in zip(g["center"],(X,Y),strict=True))
    need(d<F(1,1000)**2 and 49000<g["inner"]<199000,"Pilot containment")
    _,small = circle(a,f,u,arb(48)/1000,a2,a3,speed,base)
    excess,big = circle(a,f,u,arb(1)/5,a2,a3,speed,base)
    # The two worlds here may be chosen independently. No odd
    # cancellation is assumed in the second-order remainder.
    diameter = bounds(2*(speed+excess),UNIT)[1]
    witness = test["summary"]["midpoint_lower"]
    need(test["unit"]==UNIT and witness<diameter,"Conflicting bounds")
    summary = dict(diameter=diameter,witness=witness,gap=diameter-witness,
                   below=diameter<UNIT//10000,unit=UNIT)
    print("All directions",summary,dual,big,flush=True)
    return dict(dual=dual,inner=small,outer=big,summary=summary)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("fan262.json",encoded(dict(inputs=src,**run())),write)
