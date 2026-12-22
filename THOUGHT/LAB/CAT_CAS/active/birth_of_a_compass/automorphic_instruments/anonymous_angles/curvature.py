"""No field, other wave data, maximum index, absolute phase or common scale.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
guard(["directions"],"curves")
data=load("directions")
S=data["scale"]
ts=[R(1)/4,R(1)/2]
@lru_cache(None)
def bet(j,l):
    t=ts[l]
    x=t/(j+R(".5"))
    return 2*x.atan()-(2*x).atan()
def limits(target):
    B=1
    while B<=4096 and not ts[0]**3/B**2<target[0]:
        B+=1
    if B>4096:
        return dict(censored=True)
    hits=[]
    pending=[]
    checked=0
    for b in range(1,B):
        total=[R(0)]*len(target)
        for a in range(b+1,b+4097):
            checked+=1
            for l in range(len(total)):
                total[l]+=bet(a-1,l)
            if all(x.overlaps(y) for x,y in zip(total,target)):
                hits.append([a,b])
            if any(x>y or x+ts[l]**3/a**2<y for l,(x,y) in enumerate(zip(total,target))):
                break
        else:
            pending.append(b)
    return dict(last_start=B-1,pairs=hits,tails=pending,checked=checked,censored=False)
def solve(row):
    z=[box(C(a,b)/S,R(1)/S) for a,b in row]
    curvature=[(x*x/y).arg()/2 for x,y in zip(z,z[1:])]
    need(all(0<v<1 for v in curvature),"phase sign")
    return dict(values=list(map(put,curvature)),one=limits(curvature[:1]),both=limits(curvature))
out=[solve(row) for row in data["values"]]
save("curves",out)
for name in ("one","both"):
    r=[z[name] for z in out]
    print(name,"identified",sum(not u["censored"] and len(u["pairs"])==1 and not u["tails"] for u in r),
          "censored",sum(u["censored"] or bool(u["tails"]) for u in r),"tested",sum(u.get("checked",0) for u in r))
