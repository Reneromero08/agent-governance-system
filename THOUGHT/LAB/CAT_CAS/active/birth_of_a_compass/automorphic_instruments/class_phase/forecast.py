"""Recover unmasked values via ideal powers and a split incomplete gamma sum.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from classes import *
targets=[acb(".5","3.7"),acb(6,3)]
N=160
@lru_cache(None)
def coeff(d,l,n):
    if n==1:
        return arb(1)
    p=next(j for j in range(2,n+1) if n%j==0)
    a,b=local(d,l,p)
    return a*coeff(d,l,n//p)-(b*coeff(d,l,n//(p*p)) if n%(p*p)==0 else 0)
@lru_cache(None)
def weight(d,j,n):
    s=targets[j]
    x=2*pi*n/arb(d).sqrt()
    def integ(v):
        return (-v*x.log()).exp()*acb(x).gamma_upper(v)
    return (integ(s)+integ(1-s))*(s*(2*pi/arb(d).sqrt()).log()).exp()/s.gamma()
def predict(d,l,j):
    s=targets[j]
    y=sum(coeff(d,l,n)*weight(d,j,n) for n in range(1,N+1))
    return enc(y,10**16)
def run():
    protect(["choice"],"forecast")
    return {str([d,l]):[predict(d,l,j) for j in (0,1)]
            for d,l in sorted(set((d,l) for d,l,p in get("choice")))}
if __name__=="__main__":
    record("forecast",run())
