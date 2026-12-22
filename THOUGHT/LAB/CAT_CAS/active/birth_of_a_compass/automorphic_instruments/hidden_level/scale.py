"""Search real and imaginary directions for each completion, with no coefficient access.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
"""
from units import *
from functools import lru_cache
@lru_cache(None)
def factor(k,b,j):
    w=timed(times[j])-1
    return (arb(b).sqrt()/(2*pi))**w*(w+k//2).gamma()
def prime(n):
    return n>1 and all(n%j for j in range(2,isqrt(n)+1))
def infer(g):
    vals=[readball(t) for t in g]
    need(all(abs(x)>0 for x in vals),"no phase")
    choices=[]
    for k in range(2,13,2):
        for b in range(1,1601):
            z=factor(k,b,0)*vals[0]
            if not (z.real.contains(0) or z.imag.contains(0)):
                continue
            w=factor(k,b,1)*vals[1]
            for sign in (-1,1):
                if all((x-sign*x.conjugate()).contains(0) for x in (z,w)):
                    choices.append((k,b,sign))
    need(len(choices)==1,"ambiguous phase")
    k,b,e=choices[0]
    pairs=[(b//p**2,p) for p in range(2,isqrt(b)+1)
           if prime(p) and b%p**2==0 and prime(b//p**2) and b%p**3]
    need(len(pairs)==1,"outside conductor grammar")
    n,p=pairs[0]
    return dict(k=k,B=b,eps=e,N=n,p=p)
if __name__=="__main__":
    protect(["gas"],"scales")
    result={}
    output=[]
    for row in get("gas"):
        tag=str(row)
        if tag not in result:
            result[tag]=infer(row)
        output.append(result[tag])
    record("scales",output)
    print("packets",len(result),"weights",sorted({r["k"] for r in output}))
