"""Find small disclosure sets by scanning the allowed interval of one free prime weight.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh geometry220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import pairwise

from band220 import check, committed, finish, options, pins, require
from gas_boxes208 import units
from budget214 import sqrt_up
from radius220 import bank
from reach218 import BOX, T, inputs, polynomial, prefixes, predict, roots, sign
from stress_score220 import SRC as BASE

DATA = ("stress","paired","weights","direct")
SRC = ("geometry220.py","TwoReadings.lean","paired220.py","stress_score220.py","budget214.py",
       *(k+".json" for k in DATA),*BASE)


def curvature(aff,w,r):
    # Enlarge each complex disk to a containing rational rectangle.
    # This promises only convexity, not the locations of the roots.
    bounds = []
    for z,p,b in zip(aff[1:],w,r,strict=True):
        d = sqrt_up(sum(Q(u)**2 for u in p))*b
        rect = tuple(units(Q(u)-d,Q(u)+d) for u in p)
        bounds.append(polynomial(aff[0],z,rect,T)[0][0])
    return bounds


def overlap(direct,small):
    # Each gap between consecutive enclosed endpoints has fixed
    # membership in every inner interval. Test its rational midpoint.
    def safe(test):
        kind,_,r = roots(*test)
        if kind!="roots" or r is None:
            return None
        return max(BOX[0],r[0]),min(BOX[1],r[1])
    spans = [safe(z) for z in direct]
    if None in spans:
        return None
    lo,hi = max(a for a,b in spans),min(b for a,b in spans)
    if lo>=hi:
        return None
    boundaries = {lo,hi}
    for v in map(safe,small):
        if v:
            boundaries.update(z for z in v if lo<z<hi)
    candidates = []
    for l,h in pairwise(sorted(boundaries)):
        x = (l+h)/2
        require(all(sign(q,x)[1]<0 for q in direct),"Outside a recorded interval")
        mask = sum(1<<j for j,q in enumerate(small) if sign(q,x)[1]>=0)
        candidates.append((mask.bit_count(),mask,x))
    cost,mask,x = min(candidates)
    return dict(cost=cost,mask=mask,value=str(x),trials=len(candidates))


def conflict(direct,big,x):
    # A negative instance has a one- or two-site obstruction.
    # Try no questions and each singleton first, then use a direct conflict.
    result = predict(direct,direct,x)
    require(result["status"]=="fail","No obstruction")
    outer = result["outer"]
    sites = outer["sites"]
    edge = ([sites[0]] if outer["reason"]=="single" else [a[0] for a in sites])
    candidates = [0,*(1<<j for j in range(7)),sum({1<<(j%7) for j in edge})]
    for count,mask in enumerate(candidates,1):
        test = [q if mask&(1<<(j%7)) else big[j%7] for j,q in enumerate(direct)]
        if predict(test,test,x)["status"]=="fail":
            return dict(cost=mask.bit_count(),mask=mask,trials=count)
    return None


def run(write):
    committed(*DATA)
    src = pins(*SRC)
    records = check("stress.json")["rows"]
    known = {a["index"]:a["ratios"] for a in check("direct.json")["forms"]}
    weights = check("weights.json")["rows"]
    values = bank()
    rows = []
    for rec in records if write else reversed(records):
        if not (rec["valid"] and rec["eligible"]):
            continue
        i,k = rec["packet"],rec["p"]
        s,pol = values[i]
        x,aff = next((v,q) for p,v,q in prefixes(s["fit"]["weights"]) if p==k)
        rr = [rec["level"]*Q(b) for b in pol["disks"]["radii"]]
        w = s["forecasts"]["primary"]
        direct = inputs(aff,known[weights[i]["index"]],[T]*7)
        small,big = [inputs(aff,[w],[T+d*(1+T)*r for r in rr]) for d in (-1,1)]
        lower = curvature(aff,w,rr)
        yes = rec["actual"]["status"]=="pass"
        result = overlap(direct,small) if yes else conflict(direct,big,x)
        if result:
            mask = result["mask"]
            require(rec["answers"][mask]=="decided","New sufficient subset missing from full table")
            result.update(optimal=rec["price"]["exact"] and result["cost"]==rec["price"]["lower"])
        rows.append(dict(packet=i,p=k,level=rec["level"],curvature=lower,yes=yes,result=result))
    if not write:
        rows.reverse()
    stats = dict(curvature=sum(all(a>0 for a in row["curvature"]) for row in rows),
                 verdict=dict(Counter("yes" if r["yes"] else "no" for r in rows)),
                 optimal=sum(bool(r["result"] and r["result"]["optimal"]) for r in rows),
                 trials=sum(r["result"]["trials"] for r in rows if r["result"]))
    print("Disclosure geometry",len(rows),stats)
    finish("geometry.json",src,write,rows=rows,summary=stats,
           scope="Retrospective. The smaller and larger tolerances give sufficient conditions. "
                 "Only independently checked opposite completions give minimum cost.")


if __name__=="__main__":
    run(options(__doc__).write)
