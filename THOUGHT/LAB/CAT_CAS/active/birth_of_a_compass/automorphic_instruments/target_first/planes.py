"""Retrospective test of simultaneous local and global recovery by two masks.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
from flint import arb,acb
import sys
from collections import Counter
from itertools import combinations
from check import base,lines,oracle
from observe import signal,need,read,save


def geometry(pair):
    rows=[]
    for p,ticks in pair:
        u=acb(p)**acb(-arb(1)/2,-arb(2)/5)
        w=signal(ticks)/u
        v=u+1/u
        rows.append((w.imag,w.real,v.imag,w,v))
    (a,b,c,_,_),(d,e,f,_,_)=rows
    det=a*e-b*d
    if det.contains(0):
        return None
    z=acb((c*e-b*f)/det,(a*f-c*d)/det)
    if not abs(z)>0:
        return None
    return 1/z,[(v-w*z).real for _,_,_,w,v in rows],abs(det)


def verify():
    counts=Counter()
    worst=[0.,0.]
    smallest=1e99
    for key,tape,state in zip(read("keys"),read("gas"),read("laws"),strict=True):
        scale=state["law"][1]
        clean=[(p,z[0]) for p,z in tape if scale%p]
        counts["clean_"+str(len(clean))]+=1
        if len(clean)<2:
            continue
        k,line,d,q,s=key
        a=oracle.twist(k,q,line)
        truth=base(k,lines(k).index(line),q,17,0)*sum(
                c*acb(h)**acb(0,-arb(2)/5) for h,c in oracle.weights(key).items())
        solved=0
        for pair in combinations(clean,2):
            result=geometry(pair)
            if result is None:
                counts["singular"]+=1
                continue
            L,traces,det=result
            need(L.contains(truth),"L")
            need(all(x.contains(a[p]) for x,(p,_) in zip(traces,pair,strict=True)),"traces")
            worst[0]=max(worst[0],float(2*L.rad()))
            worst[1]=max(worst[1],max(float(2*x.rad()) for x in traces))
            smallest=min(smallest,float(det.lower()))
            solved+=1
        counts["solved_rows"]+=int(solved>0)
        counts["clean_pairs"]+=solved
    return dict(counts=dict(counts),max_diameters=worst,min_det=smallest)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"args")
    result=verify()
    print(result)
    save("planes",result,len(sys.argv)==2)
