"""Post-test rational audit on disjoint coefficient classes using only stored disks.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json
import sys


def need(t,s):
    if not t:
        raise ValueError(s)


def old_polynomial(k,p):
    # Compute the T_p characteristic polynomial in a different basis.
    n = k//12
    end = p*n

    def multiply(a,b):
        return [sum(a[j]*b[h-j] for j in range(h+1)) for h in range(end+1)]

    D = [0,1]+[0]*(end-1)
    E = [1]+[0]*end
    for j in range(1,end+1):
        for h in range(j,end+1,j):
            E[h] += 240*j**3
        for _ in range(24):
            for h in range(end,j-1,-1):
                D[h] -= D[h-j]
    if n==1:
        char = lambda x:x-D[p]
    else:
        need(n==2,"degree")
        a = multiply(D,multiply(E,multiply(E,E)))
        b = multiply(D,D)
        # The coefficients at q and q^2 are triangular coordinates.
        t,u = a[p],b[p]
        v,w = a[2*p]-t*a[2],b[2*p]-u*a[2]
        char = lambda x:(x-t)*(x-w)-u*v

    return lambda y:char(y*p**(1+k//2)/(1-p))


def audit(data):
    S = data["scale"]
    counts = Counter()
    census = {}
    radii = {}
    for rec in data["records"]:
        p,k = rec["p"],rec["weight"]
        eps = (-1)**((p-1)//2)
        c = F(p*p-1,p*p)
        label = k,p
        roots = sorted(rec["candidates"],key=lambda x:x["exponent"])
        left,right = roots
        need(right["exponent"]-left["exponent"]==(p-1)//2,"relative phase")

        def combine(name,s):
            a,b = left[name],right[name]
            need(a[1]==b[1]==0,"real centers")
            return F(a[0]+s*b[0],S),F(a[2]+b[2],S)

        unit,du = combine("unit",1)
        need(abs(unit-1/F(p)-eps)<=du,"square unit")
        v,dv = combine("unit",-1)
        signs = [s for s in (-1,1) if abs(v-s*(1/F(p)-eps))<=dv]
        need(len(signs)==1,"nonsquare orientation")
        orient = signs[0]
        recovered = roots[int(orient<0)]["exponent"]
        tag = {5:{1:"0+iI-",3:"0+Ii-"},7:{0:"0++++++",3:"0++-+--"}}
        need(tag[p][recovered]==rec["mask"],"orientation")
        poly = old_polynomial(k,p)
        for side in (1,-1):
            center,r = combine("returned",side)
            if side<0:
                center *= orient
            radii[label] = max(radii.get(label,0),int(r*S))
            need(r<F(1,512),"precision")
            candidates = [w for w in (-1,1) if abs(center-c*w)<=r]
            if poly(center-r)*poly(center+r)<0:
                candidates.append(0)
            need(candidates==[rec["sign"]],"independent spectrum")
            counts[side,rec["sign"]] += 1
            if side==1:
                panel = census.setdefault(label,{})
                ident = rec["source_index"]
                panel.setdefault(ident,[]).append((rec["sign"],center,r))
    summary = []
    for (k,p),panel in sorted(census.items()):
        old = []
        signs = Counter()
        for tests in panel.values():
            (w,x,r),(v,y,t) = tests
            need(w==v and abs(x-y)<=r+t,"repeated source")
            signs[w] += 1
            if not w:
                need(all(abs(x-u)>r+e for u,e in old),"duplicate root")
                old.append((x,r))
        # W exchanges j and n-j, leaving one central basis vector with
        # eigenvalue +1. Every level-one degeneracy pair has trace zero.
        need(signs[0]==k//12 and signs[1]-signs[-1]==1,"sector trace")
        need(len(panel)==p*(k//12)-1,"dimension")
        summary.append(dict(k=k,p=p,old=signs[0],plus=signs[1],minus=signs[-1],
                            worst_ticks=radii[k,p]))
    expected = Counter({(s,w):n for s in (1,-1) for w,n in ((0,10),(1,26),(-1,20))})
    need(counts==expected,"coverage")
    return dict(checked=sum(counts.values()),scale=S,spaces=summary)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    result = audit(json.loads(Path("score.json").read_bytes()))
    path = Path("split.json")
    if sys.argv[1:]:
        need(result==json.loads(path.read_bytes()),"split drift")
    else:
        with path.open("x") as file:
            print(json.dumps(result,indent=1),file=file)
    print(result)
