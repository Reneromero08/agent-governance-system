"""Check robust trees and cover the full projective line with integer bounds.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys


def require(test,reason):
    if not test:
        raise ValueError(reason)


def blind_arcs(points,Q,R,b):
    # To rule out b-1 for any fixed sensor, cover (1,t),(t,1),
    # -1<=t<=1. Each rational arc names an inseparable pair.
    limit = 2*(Fraction(Q,2**(b-1))-R)
    require(limit>0,"precision")
    a,c = limit.numerator,limit.denominator
    arcs = []
    def cover(chart,j,n):
        # [j/n,(j+1)/n], denominator sqrt(n^2+u^2).
        m = n*n+min(j*j,(j+1)**2)
        for s,t in combinations(range(len(points)),2):
            x,y = [v-w for v,w in zip(points[s],points[t])]
            if chart:
                x,y = y,x
            high = max(abs(n*x+y*u) for u in (j,j+1))
            if high*high*c*c<=a*a*m:
                arcs.append([chart,j,n,s,t])
                return
        require(n<2**24,"uncovered angle")
        cover(chart,2*j,2*n)
        cover(chart,2*j+1,2*n)

    for chart in (0,1):
        # Use the closest pair alone if possible.
        pair = next(((i,j) for i,j in combinations(range(len(points)),2)
                     if sum((x-y)**2 for x,y in zip(points[i],points[j]))<=limit**2),None)
        if pair:
            return dict(pair=list(pair))
        cover(chart,-1,1)
        cover(chart,0,1)
    return dict(arcs=arcs)


def verify(p,Q):
    C,R = p["centers"],p["radius"]
    n = len(C)
    h = (n-1).bit_length()
    require(12*n==p["weight"] and 2**(h-1)<n<=2**h,"capacity")
    b,f,z = (p["prices"][j]["sufficient"] for j in ("active","fixed","complex"))
    require(b==z and b<=f,"pair lower bound should close")
    safety = 2*(Fraction(Q,2**b)+R)
    def read(point,node):
        code = ""
        while isinstance(node,list):
            a,c,t,left,right = node
            u = 2*(a*point[0]+c*point[1])-t
            require(a*a+c*c>0 and u*u>safety*safety*(a*a+c*c),"adaptive gap")
            code += "1" if u>0 else "0"
            node = right if u>0 else left
        require(len(code)<=h,"adaptive depth")
        return node,code
    codes = []
    for j,point in enumerate(C):
        i,path = read(point,p["policy"])
        require(j==i,"leaf")
        codes.append(path)
    # No other branch may pass the same complete transcript.
    require(len(set(codes))==n and sum(2**(h-len(c)) for c in codes)==2**h,"prefix")
    require(all(codes[j]!=codes[(j+1)%n] for j in range(n)),"shifted labels")
    x,y = p["axis"]
    ordered = sorted(x*u+y*v for u,v in C)
    smallest = min(v-u for u,v in zip(ordered,ordered[1:]))
    require(smallest**2>(2*(Fraction(Q,2**f)+R))**2*(x*x+y*y),"fixed gap")
    # A single response inside the intersection of two full noise
    # disks can be projected by any future policy, even adaptively.
    dist,i,j = min((sum((u-v)**2 for u,v in zip(C[i],C[j])),i,j)
                   for i,j in combinations(range(n),2))
    threshold = 2*(Fraction(Q,2**(b-1))-R)
    require(threshold>0 and dist<=threshold**2,"full-vector lower bound")
    # At one coarser bit, all fixed axes must fail, even with unlimited questions.
    cover = blind_arcs(C,Q,R,f)
    return dict(weight=12*n,N=p["N"],fixed=f,adaptive=b,collision=[i,j],
                forbidden=cover,codes=codes)


def proof():
    data = json.loads(Path("trees.json").read_bytes())
    require(data["scale"]==10**15,"scale")
    out = [verify(p,data["scale"]) for p in data["panels"]]
    require([(p["weight"],p["N"]) for p in out]==
            [(k,n) for k in range(36,97,12) for n in (1,16)],"panel coverage")
    results = json.loads(Path("results.json").read_bytes())
    for p,r in zip(out,results["panels"],strict=True):
        require((p["weight"],p["N"])==(r["k"],r["N"]),"grade alignment")
        require(sorted((q["label"],q["bits"]) for q in r["results"])==
                list(enumerate(p["codes"])),"replay")
    return out


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = proof()
    if sys.argv[1:]:
        require(data==json.loads(Path("proof.json").read_bytes()),"proof drift")
        print("Uniform sufficiency and lower bounds verified")
    else:
        with Path("proof.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
