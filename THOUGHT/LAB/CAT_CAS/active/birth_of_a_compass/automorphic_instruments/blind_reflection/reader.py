"""Clock-only inference. Candidate laws decide where a mask must be trustworthy.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
import sys,json
from pathlib import Path
from functools import cache
from math import isqrt
from flint import arb,acb,ctx,fmpz_poly
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import signal,read,save,need,height,phasor,gamma
ctx.prec=208

from observe import guard
from collections import Counter
from itertools import combinations
from math import prod
MASKS=(2,3,5,7,11,13,17)
B=512
LAWS=[(k,d) for k in range(12,35,2) for d in range(1,B+1)]


@cache
def orbits(p):
    return {d:acb(0,2*arb.pi()*arb(d).log()/arb(p).log()).exp()
            for d in range(1,B+1) if d%p}


@cache
def label(p,ticks):
    x=list(map(signal,ticks))
    if not all(abs(a)>0 for a in x):
        return None
    poss=[]
    for k in range(12,35,2):
        r=arb(k-1)/2
        a,b,c=[phasor(z*gamma(p,r,j)) for j,z in enumerate(x)]
        first,repeat=a/b,b/c
        if first.overlaps(repeat):
            poss.extend((k,d) for d,v in orbits(p).items() if v.overlaps(first) and v.overlaps(repeat))
    if len(poss)>1:
        return None
    return poss[0] if poss else (0,0)


def decide(tape):
    alive=LAWS
    history=[]
    for p,packet in tape:
        result=label(p,tuple(map(tuple,packet)))
        if result is not None:
            alive=[z for z in alive if z[1]%p==0 or result==z]
        history.append((p,result,len(alive)))
    unused=[p for p in MASKS if all(q!=p for q,_ in tape)]
    need(alive,"no compatible law")
    clean=[p for p,z,_ in history if len(alive)==1 and z==alive[0]]
    if clean:
        return dict(history=history,law=alive[0],clean=clean[0])
    if unused:
        next_p=next((p for p in unused if all(d%p for k,d in alive)),unused[0])
        return dict(history=history,ask=next_p)
    return dict(history=history,unresolved=True)


def abstract():
    # Two rival laws can have the same scale but different weight.
    def collision(ps):
        for size in range(len(ps)+1):
            for block in combinations(ps,size):
                a=prod(block)
                b=prod(ps)//a
                if max(a,b)<=B:
                    return (a,b)
        return None
    out={}
    for i in range(1,len(MASKS)+1):
        good=[ps for ps in combinations(MASKS,i) if not collision(ps)]
        out[str(i)]=dict(count=len(good),example=list(good[0]) if good else None)
    return out


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        tape=read("transcript")
        final=[decide(x) for x in tape["clocks"]]
        need(json.loads(json.dumps(final))==tape["laws"],"law drift")
        print(abstract())
    else:
        guard([], "unused")
        data=json.load(sys.stdin)
        print(json.dumps([decide(t) for t in data]))
