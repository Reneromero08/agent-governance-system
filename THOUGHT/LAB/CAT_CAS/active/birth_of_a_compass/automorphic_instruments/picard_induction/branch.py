"""Recombine only after spatial reconstruction. No local square formula.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from common import *
from itertools import combinations
def access(data,p):
    x,y=p
    a=max(abs(x),abs(y)),min(abs(x),abs(y))
    s=x*y*(abs(x)-abs(y))
    return data[0][a],data[1][a]*(1 if s>0 else -1) if s else arb(0)
def mul(p,q):
    x,y=p
    u,v=q
    return (x*u-y*v,x*v+y*u)
def measure(i,n):
    d=loadmask(n,i)
    opts=[]
    for u,v in combinations([(2,1),(3,2),(4,1),(5,2),(6,1),(5,4),(7,2),(6,5),(8,3)],2):
        t=mul(u,v)
        if norm(t)>484 or norm(t)%n==0:
            continue
        a,b=access(d,u)
        c,e=access(d,v)
        if abs(b*e)>0:
            opts.append((float(abs(b*e).lower()),u,v,(access(d,t)[0]-a*c)/(b*e)))
    _,u,v,r=max(opts)
    need(r>0,"coprime anchor")
    z=get(f"free{i}_{n}")
    free=[{(x,y):unpack([l,h]) for x,y,l,h in rows} for rows in z]
    result=[]
    for p in ideals:
        if norm(p)!=n:
            continue
        a,b=access(free,p)
        c,e=access(free,mul(p,p))
        result.append(dict(center=i,p=list(p),n=n,anchors=[list(u),list(v)],scale2=box(r),
                           C=box(a),W=box(b),C2=box(c),W2=box(e),
                           first=box(a+r.sqrt()*b),second=box(c+r.sqrt()*e)))
    return result
if __name__=="__main__":
    n=int(sys.argv[1])
    train=sys.argv[2]=="train"
    indices=range(3) if train else range(3,7)
    out=sys.argv[2]+str(n)
    protect(["mask"+str(n)]+[f"free{i}_{n}" for i in indices],out)
    record(out,[x for i in indices for x in measure(i,n)])
