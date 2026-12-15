"""Test the exact disk comparison, its equality cases and its first failure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh law262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from itertools import permutations,product
from flint import ctx,arb,acb
from centroid262 import try_slope,logs
from disk262 import floor_bound,within
from grade254 import load
from peel227 import lock,digest,need,mode,save,encoded

SRC = ("law262.py","disk262.py","centroid262.py","CompassDisk.lean","pilot262.json",
       "grade262.json","centroid262.json","scout262.json","fan262.json","coherent262.json")


def matching(a,b):
    return min(max(abs(x-y) for x,y in zip(a,t,strict=True)) for t in permutations(b))


def directed(a,b):
    return max(min(abs(x-y) for y in b) for x in a)


def sharp():
    # With real center -r the finite Blaschke factor is (z+r)/(1+r*z).
    tests = 0
    for n,j in product((1,2),range(1,100)):
        r = F(j,100)
        v = 2*r/(1+r*r)
        q = v**n
        lifted = [(x-r)/(1-x*r) for x in ([v] if n==1 else [v,-v])]
        need(all(((z+r)/(1+r*z))**n==q and abs(z)<1 for z in lifted),"Lift")
        need(matching([-r]*n,lifted)==2*r,"Equality")
        # The strict rule cannot round a boundary case down.
        need(floor_bound(100,n,q.numerator,q.denominator)==2*j+1,"Tick")
        tests += 1
    for n,e,m in ((3,1,162),(2,0,1),(1,1,1),(1,2,1)):
        try:
            floor_bound(100,n,e,m)
        except ValueError:
            continue
        raise ValueError("Required abstention")
    return tests


def falsifiers():
    pair = [F(0),F(0)]
    other = [F(0),F(1,4)]
    need(directed(pair,other)==0 and matching(pair,other)==F(1,4),"One way")
    # F=(z-a)^2(z+2a). P=(z+a)^2(z-2a). F-P is constant.
    a = F(1,10)
    u,v = [a,a,-2*a],[-a,-a,2*a]
    m,e = (1-a)**2*(1-2*a),4*a**3
    q = e/m
    need(q==F(1,162) and q<(2*a/(1+a*a))**3,"Algebra")
    need(directed(u,v)==directed(v,u)==a and matching(u,v)==2*a,"Cubic")
    links = [[abs(x-y)**3<=q*abs(1-x*y)**3 for y in v] for x in u]
    need(all(map(any,links)) and all(map(any,zip(*links,strict=True))) and
         sum(x or y for x,y in zip(*links[:2],strict=True))==1,"Hall obstruction")
    ctx.prec,ctx.threads = 192,1
    data = load("pilot262.json")
    coeff = [acb(1)]+[acb(0) for _ in logs()]
    t = try_slope(acb(1),arb(1)/20,coeff,data["axis"],data["rows"][-1],[0,0])
    need(t["estimate"] is None and t["certified"] is None,"Zero denominator")
    return dict(one_way="0",pair_cost="1/4",cubic_ratio=str(q),links=links,
                nearest=str(a),bottleneck=str(2*a),denominator_refusal=True)


def run():
    grid = sharp()
    negative = falsifiers()
    priced = 0
    for r in load("scout262.json")["rows"]:
        for g in r["groups"]:
            n = g["count"]
            for p in g["profile"]:
                R,e,m = 1000*p["radius"],p["error"],p["margin"]
                if e>=m:
                    need("radius_nm" not in p,"Unsafe quote")
                    continue
                x = p["radius_nm"]-2
                need(n in (1,2) and 0<x<=2*R and within(x,R,n,e,m) and
                     e*(4*R**2+(x-1)**2)**n>=m*(4*R*(x-1))**n,"Discrete threshold")
                priced += 1
    mid, = load("centroid262.json")["groups"]
    d = load("fan262.json")["summary"]
    prior = load("coherent262.json")["summary"]
    need(d["witness"]==prior["midpoint_lower"] and d["below"] and
         0<d["gap"]*100<3*d["witness"] and not prior["moved_midpoint"],"Failed bet")
    need(mid["slopes"][1]["certified"]==mid["midpoint"]<10**6 and
         mid["slopes"][0]["certified"]>9*10**6,"Tilt control")
    print("Sharp cases",grid,"priced circles",priced,"controls",negative,flush=True)
    return dict(sharp=grid,priced=priced,negative=negative)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("law262.json",encoded(dict(inputs=src,**run())),write)
