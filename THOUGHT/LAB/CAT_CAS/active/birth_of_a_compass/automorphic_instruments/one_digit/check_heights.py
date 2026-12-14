"""Audit all site pairs and weight labels, plus the conditional one-site result.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check_heights.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import subprocess

from digitbase import HERE, check, finish, options, pins, require
from cross216 import PRIMES, TOL, powers, real
from cross218 import polynomials, vector, loss, ACC, TAU
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary

SRC = ("check_heights.py","AccuracyWitness.lean","two_heights.py","cross218.py","cross216.py",
       "order212.py","theory194.py","verify188.py")
KEYS = ("nearest","common","single","restrict")
BOTH = (3,6)
PAIRS = list(combinations(range(7),2))


def roots(q):
    a,b,c = q
    require(a>0,"Curvature")
    d = b*b-a*c
    if d<0:
        return None
    require(d>0,"Double root or undecided sign")
    span = TOL.sqrt(d)
    return (-b-span)/a,(-b+span)/a


def classify(boxes):
    if None in boxes:
        return None
    lows,highs = zip(*boxes,strict=True)
    # Bound both extrema of the intersection, including the design range.
    lower = TOL.mpf([max(x.a for x in lows),max(x.b for x in lows)])
    upper = TOL.mpf([min(x.a for x in highs),min(x.b for x in highs)])
    require(lower<upper or lower>upper,"Indistinguishable endpoints")
    return (lower,upper) if lower<upper else None


def verify(row,qs,values):
    lo = max(Q(-2),max(values)-ACC)
    hi = min(Q(2),min(values)+ACC)
    require([str(lo),str(hi)]==row["accurate"] and lo<hi,"Reference box")
    bounds = [(real(Q(-2)),real(Q(2)))]
    exact = [(real(lo),real(hi))]
    sites = [classify(bounds+[roots(q) for q in qs[j::7]]) for j in range(7)]
    singles = [j for j,v in enumerate(sites) if v is None]
    pairs = [k for k,(i,j) in enumerate(PAIRS) if classify([sites[i],sites[j]]) is None]
    require(singles==row["single"] and pairs==row["rejected"],"Direct site classification")
    require(row["gap"]==(PAIRS.index(BOTH) in pairs and all(j not in singles for j in BOTH)),
            "Spurious contradiction")
    for tag,idx in (("two",BOTH),("full",range(7))):
        rec = row[tag]
        span = classify([sites[j] for j in idx])
        if span is None:
            require(rec["kind"]=="empty","Missed obstruction")
            continue
        ok = classify([span,*exact])
        left,right = span
        if ok is None:
            label = "wrong_only"
        elif left>real(lo) and right<real(hi):
            label = "accurate_only"
        else:
            require(left<real(lo) or right>real(hi),"Ambiguous containment")
            label = "both"
        require(label==rec["kind"],"Wrong label")
        for key in ("good","wrong"):
            if key in rec:
                x = Q(rec[key])
                require(-2<=x<=2 and (lo<=x<=hi)==(key=="good") and
                        all(loss(q,x)<0 for j in idx for q in qs[j::7]),"Witness")
    if row["full"]["kind"]=="empty":
        return None
    # Intersect one additional interval with each reading separately.
    blockers = [j for j,v in enumerate(sites) if classify([v,*exact]) is None]
    require(bool(blockers)==(row["full"]["kind"]=="wrong_only"),"Single-site equivalence")
    if blockers:
        return blockers
    # One clamp works across all fourteen constraints.
    x = Q(row["full"].get("wrong",row["full"]["good"]))
    y = min(hi,max(lo,x))
    require(all(loss(q,y)<0 for q in qs),"Projected witness")
    return []

def run(args):
    name = f"two_heights_{args.stage}.json"
    out = f"check_heights_{args.stage}.json"
    require(not args.write or not (HERE/out).exists(),"Existing check")
    src = pins(*SRC,name)
    env = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Use the pinned Lean version")
    laws = proof("AccuracyWitness",KEYS)
    print(laws["status"],version,flush=True)
    data = check(name)
    require(data["pairs"]==[list(t) for t in PAIRS] and data["selected"]==list(BOTH),"Pair identity")
    indexed = {(v["band"],v["packet"],v["prime"]):v for v in data["rows"]}
    require(len(indexed)==len(data["rows"]),"Duplicate endpoint")
    TOL.dps = 75
    z = powers()
    blocks,verified,skipped = [],set(),[]
    bands = [218,220,222] if args.stage=="history" else [224]
    for b in bands if args.write else reversed(bands):
        def get(k):
            f = f"t{b}_{k}.json"
            require(f in data["sources"],"Missing source")
            return check(f)
        waves = {v["index"]:vector(v["ratios"]) for v in get("direct")["forms"]}
        sparse = {i:v for i,v in enumerate(get("sparse")["rows"])}
        for layer in (get("queue"),get("strategy")["arms"]["midpoint"]):
            for v in layer["additions"]:
                require(sparse[v["packet"]]["abstained"],"Invalid replacement")
                sparse[v["packet"]] = v["sparse"]
        records = list(enumerate(get("weights")["rows"]))
        require(len(records)==len(sparse),"Wrong packet count")
        for i,ref in records if args.write else reversed(records):
            s = sparse[i]
            require(s["packet"]==i,"Wrong order")
            if s["abstained"]:
                skipped.append([b,i])
                continue
            targets = waves[ref["index"]]
            bank = [TOL.mpc(1) for _ in range(8)]
            fits = map(Q,s["fit"]["weights"][:len(PRIMES)])
            earlier = True
            for p,x,u in zip(PRIMES,fits,z,strict=True):
                if p>31:
                    refs = list(map(Q,ref["values"][str(p)]))
                if p>=109:
                    id_ = b,i,p
                    row = indexed[id_]
                    require(row["earlier"]==earlier,"Prior weight fault")
                    qs = polynomials(bank,u,targets,[TAU]*7)
                    bad = verify(row,qs,refs)
                    if bad:
                        blocks.append([b,i,p,bad])
                    verified.add(id_)
                if p>31:
                    earlier = earlier and all(abs(x-v)<=ACC for v in refs)
                bank = [d*(1-real(x)*t+t*t) for t,d in zip(u,bank,strict=True)]
        print("Checked through band",b,"rows",len(verified),flush=True)
    require(verified==set(indexed) and env==engine(),"Inventory or engine changed")
    hist = dict(Counter(len(row[-1]) for row in blocks))
    print("Wrong-only cases by number of independent site exclusions",hist)
    finish(out,src,args.write,rows=len(verified),pairs=len(PAIRS)*len(verified),blocked=sorted(blocks),
           skipped=sorted(skipped),engine=env,version=version,laws=laws,
           scope="Independent 75-decimal interval roots on the same numerical references. "
                 "Lean checks the conditional interval theorem over rationals. "
                 "Python checks the enumeration, curvature, witnesses and resulting labels.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
