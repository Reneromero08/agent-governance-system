"""Independent Euler evaluation on the opposite side of the gamma ratio.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

from euler import coeff,prime,missed
from math import prod

def at_seven(order):
    C,W=coeff("fourth"),coeff("odd")
    d=(C[2,1]**2-C[5,0]).sqrt()
    L=acb(1)
    count=0
    for a in range(1,23):
        for b in range(a+1):
            q=a*a+b*b
            if q>484 or not (prime(q) or (b==0 and prime(a) and a%4==3)):
                continue
            for sign in ([1,-1] if 0<b<a else [1]):
                c=C[a,b]+sign*d*W.get((a,b),arb(0))
                z=acb(-7*arb(q).log()/2,sign*order*(arb(b)/a).atan()).exp()
                L/=1-c*z+z*z
                count+=1
    need(count==93,"Euler coverage")
    return L.real+arb(0,(abs(L)*missed()).upper())

if __name__=="__main__":
    fit=get("orders")["compatible"]
    n=get("../picard_raw/secret")["n"]
    need(fit==[n],"instrument not identified")
    r=arb(get("fourth")["center"])+arb(0,arb("1e-10").upper())
    seven=at_seven(n)
    factors=[((n+j)**2+r*r)/(2*arb.pi())**2 for j in range(-5,6,2)]
    full=seven*prod(factors)
    lo,hi=get("left")
    obs=arb(lo).union(arb(hi))
    need(obs.overlaps(full),"opposite real value")
    removed=[not obs.overlaps(full/f) for f in factors]
    need(all(removed),"missing gamma shift not rejected")
    # A phase-only false candidate, without a claim of fitting all tapes.
    trace=unpack(get("phase")["matches"][0]["trace"])
    x,y=1,0
    q=1
    alias=None
    for j in range(1,50001):
        x,y=-7*x+24*y,-24*x-7*y
        q*=25
        if 4*j>get("orders")["first_excluded_and_up"] and trace.contains(arb(2*x)/q):
            alias=4*j
            break
    out=dict(right=box(seven),continued=box(full),mutants=removed,trace_alias=alias)
    record("cross",out)
    print(out)
