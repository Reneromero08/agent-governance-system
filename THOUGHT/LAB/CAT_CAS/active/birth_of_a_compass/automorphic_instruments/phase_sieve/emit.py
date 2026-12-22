"""Custodian only. Evaluate L-functions on the critical line before measuring phases.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from units import *
from flint import dirichlet_char
from secrets import SystemRandom
from functools import lru_cache
systems=[(3,5),(7,13),(11,17),(19,29)]
def cases():
    out=[]
    for a,b in systems:
        good=[p for p in (2,3,5,7,11,13,17,19,23,29,31) if p!=a and p!=b]
        for ids in [(),(0,8),(1,3,6),(0,2,5,8),(2,4,6,7)]:
            out.append([a,b,[good[j] for j in ids]])
    return out
@lru_cache(None)
def char(m):
    c=dirichlet_char(m,m-1)
    need(c.is_primitive() and c.order()==2 and c.parity()==int(m%4==3),"character")
    return c
@lru_cache(None)
def L(m,j):
    return char(m).l(acb(arb(1)/2,arb(j)/32))
@lru_cache(None)
def power(p,j):
    return acb(p)**acb(-arb(1)/2,-arb(j)/32)
def value(case,j):
    a,b,E=case
    z=L(a,j)*L(b,j)
    for p in E:
        w=power(p,j)
        z*=(1-char(a)(p)*w)*(1-char(b)(p)*w)
    return measure(z,arb(j)/32)
if __name__=="__main__":
    if sys.argv[1]=="base":
        perm=cases()
        if "--check" in sys.argv:
            perm=get("key")
            need(sorted(perm)==sorted(cases()),"permutation")
        else:
            SystemRandom().shuffle(perm)
        record("key",perm)
        result=[]
        for case in perm:
            result.append([value(case,j) for j in ticks])
        record("angles",result)
        print("slots",len(result)*len(ticks),"blank",sum(t.count(None) for t in result))
    else:
        record("answers",[[value(case,(129*8+j)*4) for j in [0,f["ask"]]]
                          for case,f in zip(get("key"),get("sealed"),strict=True)])
