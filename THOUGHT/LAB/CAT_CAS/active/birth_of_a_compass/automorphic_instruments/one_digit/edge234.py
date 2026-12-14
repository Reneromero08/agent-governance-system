"""Verify an odd communication cycle and two asymmetric catalogues that can mimic their mirrors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh edge234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from fractions import Fraction as Q
from flint import arb,ctx

from lattice229 import parameters
from panel233 import lattice
from grade233 import local
from peel227 import HERE,mode,need,digest,encoded,lock,save

SRC = ("grade233.json","panel233.json","panel233.py","lattice229.py","grade233.py",
       "peel227.py","panel234.json","blind234.json")
U = 10**18


def ceil(x):
    return -(-x.numerator//x.denominator)


def price(log):
    need(0<log<1,"Log range")
    return ceil(U*log/(1-log))


def cycle():
    # Units of .001. The half-perimeter runs from one corner to
    # its opposite. Negate every second point to get a conflict cycle.
    rows = []
    for i in range(801):
        u,v = (400-2*i,400) if i<=400 else (-400,1200-2*i)
        s = (-1)**i
        x = [-3000+s*u,-1000+s*v,1000+s*v,3000+s*u]
        need(x==sorted(x) and max(map(abs,x))<=4000,"Sorted cube")
        need(max(abs(a+b) for a,b in zip(x,x[::-1]))==800,"Margin")
        rows.append(x)
    peak = []
    for x,y in zip(rows,rows[1:]+rows[:1],strict=True):
        peak.append(max(abs(a+b) for a,b in zip(x,reversed(y),strict=True)))
    need(peak==[2]*800+[0],"Odd cycle")
    r = Q(1,125)
    lip = r/(1-r)**2
    cost = price(lip*Q(max(peak),2000))
    need(cost<U//100000,"Overlap")
    return dict(size=len(rows),step=max(peak),cost=cost,margin=400,
                hash=digest(encoded(rows)),unit=1000)


def twin():
    # Preserve the anonymous readings from the closed catalogue.
    # Change one positive representative, leaving its twin untouched.
    p = json.loads(lock("panel233.json"))
    g = json.loads(lock("grade233.json"))
    _,m,gain = next(parameters(p["seed"]))
    old = g["refs"]["fresh"][0]
    a,b = old["triple"][1]
    direction = 1 if b<=0 else -1
    need((a>0 or b<0) and -2*10**12<=a+direction*10**9<=b+direction*10**9<=2*10**12,
         "Weight box")
    r = Q(1,125)
    log = Q(3,10**7)+Q(1,1000)*r/(1-r)**2
    single = price(log)

    # A second example stays inside the lattice character family.
    # Perturb frequency alone, then independently recompute all 286 sites.
    tau = arb(m)/32+arb(1)/10**6
    g0,g1 = old["gaps"][0],local(580,tau)["gaps"][0]
    diff = [g1[0]-g0[1],g1[1]-g0[0]]
    need(diff[0]*diff[1]>0,"Character did not break closure")
    sites = [(4*i,arb(t)/1000) for t,i in p["alice"]+p["bob"]]
    observed = []
    for j in range(0,len(sites),24):
        observed.extend(lattice([(580,32*tau,gain)],sites[j:j+24])[0])
    move = max(abs(x-y) for x,y in zip(observed,p["fresh"][0],strict=True))
    actual = price(Q(move,p["ticks"])+Q(3,10**7))
    # 1+i separately, then at most 2j factors at coordinate j >= 2.
    # log |p| <= j, sum j^-4 <= 1/16 + integral from 2 to infinity.
    L = (2*Q(1,8)*Q(1,2)+4*(Q(1,16)+Q(1,24)))/Q(7,8)**2
    any_angle = price(Q(3,10**7)+L/10**6)
    need(max(single,actual,any_angle)<U//100000,"Outside noise")
    return dict(free_step=direction*10**9,free_price=single,frequency=[m,32],
                change=diff,scale=10**12,sites=len(observed),price=actual,
                all_angles=any_angle,logs_sha256=digest(encoded(observed)))


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    src["edge234.py"] = digest((HERE/"edge234.py").read_bytes())
    lower,near = cycle(),twin()
    print(lower,near)
    save("edge234.json",encoded(dict(inputs=src,cycle=lower,near=near,unit=U)),write)


if __name__=="__main__":
    run(mode())
