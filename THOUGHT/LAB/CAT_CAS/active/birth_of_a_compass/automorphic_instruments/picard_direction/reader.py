"""Feasible real coefficients using projected lines and no absolute amplitudes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
from itertools import product
from fractions import Fraction as F
T=10**22
@lru_cache(None)
def basis(i,j):
    a=ideals[i]
    n=norm(a)
    q=phase(a)*acb(0,-arb(n).log()*j/8).exp()/arb(n).sqrt()
    return (1+q*q).conjugate(),q.conjugate()
def union(parts):
    out=[]
    for l,r in sorted(parts):
        if r<l:
            continue
        if out and l<=out[-1][1]:
            out[-1][1]=max(out[-1][1],r)
        else:
            out.append([l,r])
    return out
def half(parts,offsets):
    # Keep a where at least one of the lower affine bounds is <= 0.
    result=[]
    for l,r in parts:
        for a,b in offsets:
            if not b:
                if a<=0:
                    result.append([l,r])
            elif b>0:
                result.append([l,min(r,F(-a,b))])
            else:
                result.append([max(l,F(-a,b)),r])
    return union(result)
def match(row,i,positive=False):
    rho=arb(norm(ideals[i])).sqrt()
    cap=F(ceil((rho+1/rho)*T),T)
    parts=[[-cap,cap]]
    for j,v in zip(ticks,row,strict=True):
        if v is None or (positive and j<0):
            continue
        A,B=basis(i,j)
        corners=[acb(x,y)/Z for x,y in product(*v)]
        for s in [-1,1]:
            lower=[]
            for z in corners:
                u=(s*z*A).imag
                w=(-s*z*B).imag
                # The slope enclosure costs cap times the uncertainty.
                slope=ceil(w*T)
                lower.append((-ceil(-u*T)-6*ceil(abs(w*T-slope)),slope))
            parts=half(parts,lower)
            if not parts:
                return []
    return [[(l*Z).__floor__(),(r*Z).__ceil__()] for l,r in parts]
def fit(row,pos):
    return [[i,ans] for i in range(8) if (ans:=match(row,i,pos))]
if __name__=="__main__":
    mode=sys.argv[1]
    src="head" if mode=="control" else "values"
    protect([src],mode)
    choices=[fit(row,mode=="positive") for row in get(src)]
    record(mode,choices)
    from collections import Counter
    print(mode,Counter(map(len,choices)))
