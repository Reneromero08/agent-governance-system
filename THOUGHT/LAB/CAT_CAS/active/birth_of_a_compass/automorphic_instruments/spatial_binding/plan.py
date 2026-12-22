"""Choose a shared null measurement using only critical-line gas packets.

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

import observe,factor
from math import isqrt
from functools import lru_cache


def design():
    differences=range(-2,3)
    # d is a single-coordinate error. h is an independent joint error.
    for k in range(4):
        if all(d+k*h for d,h in product(differences,repeat=2) if d or h):
            break
    else:
        raise ValueError("no robust integer probe")
    # Worst-case signed split anchor a = +/- 1/sqrt(2) rules out
    # nonorthogonal phases. Pick the first maximizer of the upper bound.
    bounds=[3-abs(c)*2*arb(2).sqrt() for c in (1,0,-1,0)]
    return k,next(i for i,v in enumerate(bounds) if v==3)


@lru_cache(None)
def challenge(laws,left,right):
    if not laws:
        return None
    fit=factor.decide(laws,{3:left,5:right})
    if "sign" not in fit:
        raise ValueError("unresolved "+str(fit))
    r,d=fit["r"],fit["d"]
    ell=next(i for i in range(2,1000) if (15*d)%i and
             all(i%j for j in range(2,isqrt(i)+1)))
    traces=[]
    for p,(_,c,_) in zip((3,5),fit["factors"],strict=True):
        a=-arb(c[0]).union(arb(c[1]))/(arb(p).sqrt()*factor.U)
        z=int((10**6*a.mid()+arb("0.5")).floor().unique_fmpz())
        need(abs(a-arb(z)/10**6)<arb("1e-5"),"accuracy")
        traces.append(z)
    return [ell,*fit["copy"],*traces]


def panel(arms):
    def observe_arm(p,raw):
        return [(observe.observe(p,row[:3])["both"],tuple(map(tuple,row[:1]+row[3:])))
                for row in raw]
    left,right=[observe_arm(p,raw) for p,raw in zip((3,5),arms,strict=True)]
    return [[challenge(tuple(observe.intersect(a,b)),x,y) for b,y in right] for a,x in left]


if __name__=="__main__":
    k,turn=design()
    guard(["packets"]+(["filters"] if check else []),"filters")
    data=[panel(arms) for arms in read("packets")]
    save("filters",dict(radix=k,quarter=turn,banks=data),check)
    print("mixed gain",k,"quarter",turn,"challenges",
          [sum(x is not None for row in v for x in row) for v in data])
