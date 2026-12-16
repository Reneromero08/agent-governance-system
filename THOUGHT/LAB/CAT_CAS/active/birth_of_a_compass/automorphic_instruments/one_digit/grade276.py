"""Grade independently by deleting faults and intersecting real shift intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from itertools import combinations
from collections import Counter
import json
from flint import arb,ctx
from grade275 import E, T, ETA, S, read, add, interval, need, lock, mode, encoded, save

FAULTS = 1


def load(name):
    return json.loads(lock(name+"276.json"))


def direct(u,v,r):
    a,b = abs(u),abs(v)
    need(min(a,b)>r,"zero input")
    x = (arb(a-r)/(b+r)).log()*T
    y = (arb(a+r)/(b-r)).log()*T
    lo,hi = int(x.lower().floor().unique_fmpz()),int(y.upper().ceil().unique_fmpz())
    need(x-lo<2 and hi-y<2,"rounding")
    return lo,hi,min(a,b)-r


def box(row,p,inner):
    kind,i,j = p
    radius = ETA-2 if inner else ETA+2
    f = interval if kind=="mix" else direct
    bounds = f(row[i],row[j],radius)
    need(bounds is not None,"dark setting")
    a,b,m = bounds
    adjust = E-2 if inner else E
    return a-adjust,b+adjust,m


def overlaps(mixed,single,bank):
    fixed,free = [],[]
    for p,(x,y,_),(a,b,_) in zip(bank,mixed,single,strict=True):
        z = x-b,y-a
        if p[0]=="cross":
            free.append(z)
        else:
            fixed.append(z)
    return sum(not x<=0<=y for x,y in fixed),free


def minimum(fixed,free,clip=None):
    # Brute-force subsets of the few shared-gain comparisons. No
    # discretization of the gain. Closed intervals include equality.
    for skip in range(len(free)+1):
        feasible = []
        for keep in combinations(free,len(free)-skip):
            lower = [x for x,_ in keep]
            upper = [y for _,y in keep]
            if clip is not None:
                lower.append(-clip)
                upper.append(clip)
            if not lower:
                return fixed+skip,0
            lo,hi = max(lower),min(upper)
            if lo<=hi:
                feasible.append(min(max(0,lo),hi))
        if feasible:
            return fixed+skip,min(feasible,key=abs)
    raise ValueError("no shift")


def frontier(fixed,free):
    # Nearest shift allowing two unconstrained exceptions. Quantifies
    # drift between the calibration and the science part of the trial.
    if fixed>2*FAULTS:
        return None
    count = max(0,len(free)-(2*FAULTS-fixed))
    hits = []
    for keep in combinations(free,count):
        if not keep:
            return 0
        lo,hi = max(x for x,_ in keep),min(y for _,y in keep)
        if lo<=hi:
            hits.append(min(max(0,lo),hi))
    return min(hits,key=abs) if hits else None


def check_wiring(data,design):
    bank,pilots = design["bank"],design["pilots"]
    ids = [k for _,i,j in bank for k in (i,j)]+[t for _,t in pilots]
    need(len(ids)==len(set(ids)),"repeated error source")
    for i in ids:
        h,a,b,j = data["taps"][i]
        need(h in (7,8) and a==3 and abs(b)==2 and j>=0,"new instrument")
    for op,i,j in bank:
        a,b = (data["taps"][k][0] for k in (i,j))
        need((op=="cross" and a==7 and b==8) or (op in ("raw","mix") and a==b),
             "gain sensitivity")
    return bank,[t for _,t in pilots]


def run():
    ctx.prec,ctx.threads = 192,1
    data,design = read("taps"),load("design")
    bank,pilots = check_wiring(data,design)
    raw = data["single"]
    n = len(raw)
    ns = len(pilots)
    need(len(bank)>0 and n==76 and ns>0,"design")
    def profile(row):
        return [box(row,p,False) for p in bank]
    singles = list(map(profile,raw))
    def margin(row,obs):
        return min([abs(row[k])-ETA-2 for k in pilots]+[z for _,_,z in obs])
    floor = min(margin(r,o) for r,o in zip(raw,singles))
    hist = [Counter() for _ in range(ns+1)]
    sums = [Counter() for _ in range(ns+1)]
    weakness = []
    min_cal = None
    for i,j in combinations(range(n),2):
        m = add(raw[i],raw[j])
        out = profile(m)
        floor = min(floor,margin(m,out))
        worst = [len(bank)+ns]*(ns+1)
        for s,obs in enumerate(singles):
            fixed,free = overlaps(out,obs,bank)
            d,where = minimum(fixed,free)
            dc,z = minimum(fixed,free,2*E)
            for c in range(ns+1):
                score = min(dc,d+c)
                hist[c][score] += 1
                worst[c] = min(worst[c],score)
            if min_cal is None or dc<min_cal[0]:
                min_cal = [dc,i,j,s,z]
            if d<=2*FAULTS:
                # Verify existence as well as non-exclusion, on strictly
                # attainable inner ranges even after archive rounding.
                f,g = overlaps([box(m,p,True) for p in bank],
                               [box(raw[s],p,True) for p in bank],bank)
                u,v = minimum(f,g)
                need(u==d and minimum(f,g,2*E)[0]==dc,"inward gap")
                lower,upper = frontier(fixed,free),frontier(f,g)
                need(abs(lower)<=abs(upper),"drift")
                weakness.append(dict(pair=[i,j],single=s,distance=d,attainable_shift=v,
                                     clipped=dc,near_outer=lower,near_inner=upper,
                                     fixed_misses=f,inner_windows=g))
        for k,v in enumerate(worst):
            sums[k][v] += 1
    need(floor>0 and weakness,"margins")
    stages = []
    for c,(cases,edges) in enumerate(zip(sums,hist)):
        stages.append(dict(calibrations=c,pairs={str(k):v for k,v in cases.items()},
                           clean=sum(cases.values())-cases[0],robust=sum(
                               v for k,v in cases.items() if k>2*FAULTS),
                           weak=sum(edges[k] for k in range(2*FAULTS+1)),
                           distances={str(k):v for k,v in edges.items()}))
    near = min(weakness,key=lambda v:abs(v["near_outer"]))
    limit = [min(abs(v["near_"+kind]) for v in weakness)-2*E for kind in ("outer","inner")]
    print([(r["calibrations"],r["clean"],r["robust"],r["weak"]) for r in stages])
    print("closest shift",near,"twice allowed drift ticks",limit)
    print("min calibrated distance",min_cal,"min amplitude margin",floor/S)
    return dict(archive=n,ticks=T,log_error=E//2,minimum_amplitude_ticks=floor,
                stages=stages,critical=weakness,min_calibrated=min_cal,
                twice_drift_ticks=limit,nearest=[*near["pair"],near["single"]])


if __name__=="__main__":
    create = mode()
    save("grade276.json",encoded(run()),create)
