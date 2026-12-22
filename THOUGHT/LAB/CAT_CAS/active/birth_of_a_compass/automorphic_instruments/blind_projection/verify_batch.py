"""Second proof using ternary assignments and point-to-segment distances.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
import json
from itertools import combinations,product
from pathlib import Path


def verify(row,claim,Q):
    P = row["centers"]
    n = len(P)
    R = row["radius"]
    b = row["prices"]["active"]["sufficient"]
    if (claim["weight"],claim["N"],claim["bits"])!=(row["weight"],row["N"],b):
        raise ValueError("order")
    # Necessary only. If any positive point is near a segment between
    # negatives, that assignment cannot separate under any projection.
    den = 2**b
    lim = 4*(Q-den*R)**2
    if Q<=den*R:
        raise ValueError("slack")
    def near(i,j,k):
        x,y = (a-c for a,c in zip(P[i],P[j]))
        u,v = (a-c for a,c in zip(P[k],P[j]))
        norm = u*u+v*v
        t = max(0,min(norm,x*u+y*v))
        if norm==0:
            return (x*x+y*y)*den**2<=lim
        return ((x*norm-u*t)**2+(y*norm-v*t)**2)*den**2<=lim*norm**2
    pairs = list(combinations(range(n),2))
    full = (1<<len(pairs))-1
    bad = [(i,j,k) for i in range(n) for j in range(n) for k in range(j,n)
           if i not in (j,k) and near(i,j,k)]
    # Intersecting segments are also inseparable, even if all four
    # endpoints are far from the other segment.
    def orient(i,j,k):
        x,y = P[i]
        return (P[j][0]-x)*(P[k][1]-y)-(P[j][1]-y)*(P[k][0]-x)
    cross = [(i,j,k,l) for (i,j),(k,l) in combinations(pairs,2)
             if orient(i,j,k)*orient(i,j,l)<0 and orient(k,l,i)*orient(k,l,j)<0]
    allowed = set()
    for v in product((-1,0,1),repeat=n):
        if 1 not in v or -1 not in v or v.index(1)>v.index(-1):
            continue
        if any(v[i]*v[j]==-1 and v[j]==v[k] for i,j,k in bad):
            continue
        if any(v[i]==v[j] and v[i]*v[k]==-1 and v[k]==v[l] for i,j,k,l in cross):
            continue
        allowed.add(sum(1<<s for s,(i,j) in enumerate(pairs) if v[i]*v[j]==-1))
    masks = [m for m in allowed if not any((t|m)==t and m!=t for t in allowed)]
    if len(claim["questions"])!=claim["lower"] or claim["upper"]!=claim["lower"]:
        raise ValueError("inconclusive")
    for group in combinations(masks,claim["lower"]-1):
        covered = 0
        for m in group:
            covered |= m
        if covered==full:
            raise ValueError("shorter batch not excluded")
    served = 0
    for x,y,t,_,_ in claim["questions"]:
        h = 4*(Q+den*R)**2*(x*x+y*y)
        vals = [den*(2*(x*u+y*v)-t) for u,v in P]
        served |= sum(1<<a for a,(i,j) in enumerate(pairs)
                      if vals[i]*vals[j]<0 and min(vals[i]**2,vals[j]**2)>h)
    if served!=full or len(masks)<claim["lower"]:
        raise ValueError("batch coverage")
    return claim["lower"]>(n-1).bit_length()


if __name__=="__main__":
    file = json.loads(Path("trees.json").read_bytes())
    claims = json.loads(Path("batch.json").read_bytes())
    total = sum(verify(p,c,file["scale"]) for p,c in zip(file["panels"],claims,strict=True))
    print(total,"of",len(claims),"require more questions without feedback")
