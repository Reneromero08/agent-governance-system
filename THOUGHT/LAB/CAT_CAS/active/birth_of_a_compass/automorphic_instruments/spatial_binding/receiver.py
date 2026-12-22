"""Spatial source emulator. Return one threshold bit per endpoint per design.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import read,save,need,guard
from flint import ctx,arb,acb
from itertools import product
ctx.prec=192
check=sys.argv[1:]==["--check"]
need(check or not sys.argv[1:],"args")

from math import isqrt
from functools import lru_cache


@lru_cache(None)
def mode(d,r,n):
    # Direct integral-basis enumeration. No factorization identities here.
    total=acb(0)
    b=d%2
    w=acb(b,arb(d).sqrt())/2
    for j in range(1+isqrt(4*n//d)):
        radius=isqrt(n)+j+1
        for i in range(-radius,radius+1):
            if not j and i<=0:
                continue
            if i*i+b*i*j+((d+b*b)//4)*j*j==n:
                total+=(i+j*w)**(2*r)/n**r
    need(total.imag.contains(0),"real shell")
    return total.real


def coeff(src,n):
    d,r,u,v,w=src
    return sum(t*arb(k).sqrt()*mode(d,r,n//k)
               for t,k in zip((1,u,v,w),(1,3,5,15)) if n%k==0)


def weights(probe,k):
    ell,u,v,s,t=probe
    a,b=arb(s)/10**6,arb(t)/10**6
    # The four columns multiply m,3m,5m,15m.
    return [(1,k*(a*b-u*v)-a-b-u-v),(3,(1-k*b)/arb(3).sqrt()),
            (5,(1-k*a)/arb(5).sqrt()),(15,k/arb(15).sqrt())]


@lru_cache(None)
def reading(src,probe,k,turn,single=False):
    ell=probe[0]
    total=acb(0)
    norm=arb(0)
    for m in ((ell,) if single else (ell,ell**2)):
        phase=acb(0,2*arb.pi()*m*turn/(4*(ell**2-ell))).exp()
        for j,c in weights(probe,k):
            if not k and j==15:
                continue
            n=m*j
            need(n not in (1,3,5,15),"excluded mode")
            total+=phase*c*coeff(src,n)
            norm+=abs(c)
    return abs(total),norm


def alarm(src,probe,k,turn):
    amp,cost=reading(tuple(src),tuple(probe),k,turn)
    # Complex disks of radius 1/100, no stochastic assumption.
    if amp+cost/100<arb("0.5"):
        return 0
    need(amp-cost/100>arb("0.5"),"undecided")
    return 1


if __name__=="__main__":
    guard(["truth","filters"]+(["bits"] if check else []),"bits")
    f=read("filters")
    banks=[]
    for (left,right),table in zip(read("truth"),f["banks"],strict=True):
        def entry(i,j,z):
            return None if z is None else [
                [alarm(src,z,h,f["quarter"]) for src in (left[i],right[j])]
                for h in (0,f["radix"])]
        banks.append([[entry(i,j,z) for j,z in enumerate(row)] for i,row in enumerate(table)])
    save("bits",banks,check)
    print("six and eight modes, both endpoints. Thresholds robust.")
