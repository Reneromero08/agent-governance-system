"""Find all compatible scale, sign and mask labels using directions only.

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
T=10**21
def enclose(x):
    return [-ceil(-x*T),ceil(x*T)]
def fit(r,z):
    eq=[]
    for a,b in zip(r,z):
        q=[1-a,b-a*b.conjugate(),b*b-a*(b*b).conjugate()]
        eq.extend([[v.real for v in q],[v.imag for v in q]])
    # In the first two times choose the most stable real minors.
    pairs=[]
    for u in eq[:2]:
        for v in eq[2:4]:
            det=u[1]*v[2]-u[2]*v[1]
            pairs.append((float(abs(det).mid()),det,u,v))
    _,det,u,v=max(pairs,key=lambda b:b[0])
    if det.contains(0):
        return "unresolved"
    B=(v[0]*u[2]-u[0]*v[2])/det
    C=(u[0]*v[1]-v[0]*u[1])/det
    if any(not (w[0]+w[1]*B+w[2]*C).contains(0) for w in eq):
        return None
    return [enclose(B),enclose(C)]
def run():
    protect(["phases"],"fits")
    factors={d:[unit(arb(j)*arb(d).log()/4) for j in ticks] for d in range(1,101)}
    points={p:[unit(-arb(j)*arb(p).log()/4) for j in ticks] for p in primes}
    @lru_cache(None)
    def solve(row):
        q=[dec(v) for v in row]
        keep=[]
        for d,f in factors.items():
            for eps in [-1,1]:
                r=[a*b*eps for a,b in zip(q,f)]
                for p,z in points.items():
                    candidate=fit(r,z)
                    if candidate:
                        keep.append([d,eps,p,candidate])
        return keep
    ans=[solve(tuple(map(tuple,row))) for row in get("phases")]
    record("fits",ans)
    from collections import Counter
    print("survivors",Counter(map(len,ans)),"singular",sum(r[3]=="unresolved" for a in ans for r in a))
if __name__=="__main__":
    run()
