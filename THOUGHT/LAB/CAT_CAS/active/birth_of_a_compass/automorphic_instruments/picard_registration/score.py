"""Check unpaired transfer, spatial orientation, missing ideals and complex gas.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_twist").resolve()))
from grade import *
from math import prod
from functools import reduce
import cmath

def test(key,r,q,x,d,h,v,l,g):
    key=list(map(tuple,key))
    z=reduce(mul,key,(1,0))
    n=norm(z)
    w=complex(*z).conjugate()**8/n**4
    errors=[max(abs(a-b) for a,b in zip(t,v,strict=True))/h["peak"] for t in h["pred"]]
    add=lambda p:prod(measure(a,p) for a in key)
    # Also check missing factors outside the finite Euler calculation.
    zeros=[p for p in map(tuple,addresses(n)) if not add(p)]
    need(zeros==sorted(key,key=norm),"independent erased ideals")
    target=acb(1)
    for p in map(tuple,addresses(484)):
        t=add(p)*(acb(-7,-3)*arb(norm(p)).log()/2).exp()
        target/=1-base()(p)*t+t*t
    e=arb(0,(abs(target)*missed()).upper())
    target+=acb(e,e)
    hit=lambda y:target.overlaps(unrect(y))
    return dict(n=n,factors=zeros,shape=r["map"]==[-1,-1,2,n,n],
                angular=abs(cmath.exp(4j*r["offset"][1])-w),correct=d["which"]==1,
                gap=q["gap"],fixed=q["fixed"],challenge=abs(x-q["pred"][1]),
                margin=d["margin"],error=errors[h["which"]],other=errors[1-h["which"]],
                passed=errors[h["which"]]<.01,wrong_pass=errors[1-h["which"]]<.01,
                label=bool(l and list(map(tuple,l["factors"]))==zeros),
                gas=rect(target),match=bool(g and hit(g["full"])),mirror=bool(g and hit(g["mirror"])),
                singles=[hit(v) for v in g["singles"]] if g else [])

if __name__=="__main__":
    inputs=["key","fit","ask","reply","sense","held","test","labels"]
    out=[test(*args) for args in zip(*map(get,inputs),get("forecast")["rows"],strict=True)]
    for k in ("shape","correct","passed","wrong_pass","label","match","mirror"):
        print(k,sum(v[k] for v in out))
    for k in ("gap","fixed","margin","challenge","error","other","angular"):
        print(k,min(v[k] for v in out),max(v[k] for v in out))
    print("single",Counter(v for x in out for v in x["singles"]))
    record("score",json.loads(json.dumps(out)))
