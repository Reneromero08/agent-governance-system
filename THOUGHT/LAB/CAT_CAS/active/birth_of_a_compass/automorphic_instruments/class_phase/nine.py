"""Uniformly cover the missing zero index by the central coefficient.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from common import *
def middle(angles):
    a=[arb(1)]
    for theta in angles:
        z=-2*theta.cos()
        a=[(a[j] if j<len(a) else arb(0))+
           (a[j-1]*z if 0<j<=len(a) else arb(0))+
           (a[j-2] if j>=2 else arb(0)) for j in range(len(a)+2)]
    return a[9]
def run():
    loss=[]
    count=0
    for p,q in product(primes,repeat=2):
        base=[(a*arb(p).log()-b*arb(q).log())/4 for a,b in product(range(3),repeat=2)]
        # d = log(D/D')/8. Interval subdivision only resolves ball arithmetic.
        def cover(lo,hi):
            t=arb(lo).union(arb(hi))
            y=middle([t+u for u in base])
            if y<0:
                return [int((-y.upper()*10**6).lower().floor().unique_fmpz())]
            need(hi-lo>arb("1e-6"),"central term")
            mid=(lo+hi)/2
            return cover(lo,mid)+cover(mid,hi)
        vals=cover(arb(-5)/8,arb(5)/8)
        loss.append(min(vals))
        count+=len(vals)
    need(min(loss)>0,"nonzero")
    return dict(boxes=count,ordered_pairs=len(loss),minimum_e6=min(loss))
if __name__=="__main__":
    result=run()
    print(result)
    record("nine",result)
