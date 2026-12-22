"""Post-panel exact-direction distinguishability. No measurements or labels.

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
from itertools import combinations
from flint import arb_mat
@lru_cache(None)
def q(i,j):
    a=ideals[i]
    n=norm(a)
    return phase(a)*acb(0,-arb(n).log()*j/8).exp()/arb(n).sqrt()
def bound(i):
    x=arb(norm(ideals[i])).sqrt()
    return x+1/x
@lru_cache(None)
def equation(i,k,j):
    a,b=q(i,j),q(k,j)
    return [(x*y.conjugate()).imag for x in (1+a*a,-a) for y in (1+b*b,-b)]
def witness(i,k,x,y):
    # Rows [1,b,a,ab]. Find an actual interior two-time collision.
    u,v,w,z=equation(i,k,x)
    l,m,n,h=equation(i,k,y)
    c=u*m-v*l
    d=u*h+w*m-v*n-z*l
    e=w*h-z*n
    r=d*d-4*c*e
    if not r>0 or e.contains(0):
        return None
    for sign in [1,-1]:
        a=(-d+sign*r.sqrt())/(2*e)
        if (v+z*a).contains(0):
            continue
        b=-(u+w*a)/(v+z*a)
        if abs(a)<bound(i) and abs(b)<bound(k):
            need((l+b*m+a*n+h*a*b).contains(0),"second constraint")
            return [i,k,box(a),box(b)]
def triple(i,k,ts):
    rows=[equation(i,k,t) for t in ts]
    v=[(-1)**j*arb_mat([r[:j]+r[j+1:] for r in rows]).det() for j in range(4)]
    return abs(v[0]*v[3]-v[1]*v[2])
def run():
    pairs=list(combinations(range(8),2))
    tests=[]
    for x,y in combinations(ticks,2):
        for i,k in pairs:
            ans=witness(i,k,x,y)
            if ans:
                tests.append([x,y,ans])
                break
        else:
            tests.append([x,y,None])
    ts=[1,2,3]
    vals=[triple(i,k,ts) for i,k in pairs]
    good=sum(v>0 for v in vals)
    lower=min(int((abs(q(i,1).imag)*10**9).lower().floor().unique_fmpz()) for i in range(8))
    return dict(two=tests,three=ts,excluded=good,min_imag_e9=lower,
                determinant_lower_e30=min(int((v*10**30).lower().floor().unique_fmpz()) for v in vals))
if __name__=="__main__":
    v=run()
    print("missing",sum(r[2] is None for r in v["two"]),v["excluded"],v["min_imag_e9"],v["determinant_lower_e30"])
    record("geometry",v)
