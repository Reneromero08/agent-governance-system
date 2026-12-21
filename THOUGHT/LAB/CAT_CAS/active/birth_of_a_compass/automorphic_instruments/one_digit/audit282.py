"""Check the frozen contrast certificates and signed-area law independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit282.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a causal intervention from anonymous calibration responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with two phase switches
"""
from itertools import combinations
from fractions import Fraction as Q
import json
from design282 import check, pin, save, Path


def verify(d,arm,k,drop,affine):
    plan = d[arm]
    pilots = [d["pilot"][i] for i in plan["sequence"]]
    tag = [x[k] for x in pilots]
    other = [x[1-k] for x in pilots]
    name = ("source","local")[k]
    want = Q(plan[name+"_margin"])
    for i,j in combinations(range(len(pilots)),2):
        usable = False
        for z in plan[name]:
            if z[i] or z[j]:
                continue
            check(sum(z)==sum(t*a for t,a in enumerate(z))==sum(a*b for a,b in zip(z,other))==0,"nuisance")
            usable |= abs(sum(a*b for a,b in zip(z,tag)))>=want*sum(map(abs,z))>0
        check(usable,"missing witness")
    # Explicit nuisance fit on the worst deletion. No linear contrast can
    # exceed this distance at bounded componentwise error.
    a,b,c,r = affine
    err = [Q(x)-Q(a+t*b+c*other[t],r) for t,x in enumerate(tag) if t not in drop]
    check(max(map(abs,err))==want,"upper bound")
    return str(want)


def wedge():
    # Independent rank-one responses. Check the ratio from just one area.
    A = ((2,4),(3,6))
    B = ((5,-1),(10,-2))
    def det(h):
        return h[0][0]*h[1][1]-h[0][1]*h[1][0]
    def area(q):
        return det([[a+q*(b-a) for a,b in zip(x,y)] for x,y in zip(A,B)])
    check(det(A)==det(B)==0,"pure")
    out = []
    for w in [Q(1,100),Q(1,4),Q(1,2),Q(3,4)]:
        p,m = area(w),area(-w)
        estimate = (p+m)/(m-p)
        check(p*m<0 and estimate==w,"phase ratio")
        out.append(list(map(str,(w,p,m,estimate))))
    return out


def audit():
    pilots = json.loads(Path("frozen282.json").read_bytes())
    check(pilots["pilot"]==[[1,1],[-1,-1],[-1,1],[1,-1]],"switch order")
    bounds = [verify(pilots,"local",1,(1,5),(5,-2,0,3)),
              verify(pilots,"joint",0,(1,2),(8,-2,1,5)),
              verify(pilots,"joint",1,(2,3),(10,-2,-1,5))]
    report = json.loads(Path("score282.json").read_bytes())
    # Gap test in the original coefficient units, from the pinned raw bank.
    bank = {}
    from verify281 import RAW
    for j in range(3):
        d = json.loads(Path(f"partner280_{j}.json").read_bytes())
        for row in d["rows"]:
            data = dict(zip(map(tuple,d["targets"]),row["coeff"],strict=True))
            data[1,0] = [d["scale"]]*2
            bank[row["id"]] = [tuple(Q(x,d["scale"]) for x in data[k]) for k in RAW]
    floor = Q(10)
    for (i,j),row in zip(combinations(range(76),2),report["rows"],strict=True):
        check([i,j]==row["pair"],"pair")
        gaps = []
        for (a,b),(c,d) in zip(bank[i],bank[j],strict=True):
            gaps.append(max(Q(0),(abs(a+b-c-d)-(b-a)-(d-c))/2))
        gap = sorted(gaps)[-3]
        check(Q(row["threshold"])==Q(3,10000)/gap,"pair threshold")
        check(sum(g>Q(3,100) for g in gaps)==row["flags"][2],"one percent")
        floor = min(floor,gap)
    return dict(inputs={f:pin(f) for f in ("audit282.py","score282.json","frozen282.json")},
                margins=bounds,floor=str(floor),areas=wedge())


if __name__=="__main__":
    out = audit()
    print(out)
    save("audit282.json",out)
