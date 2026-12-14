"""Can two gas readings distinguish a consistent last weight from an accurate one?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh two_heights.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations

from digitbase import HERE, check, finish, options, pins, require
from queue216 import merge
from reach218 import BOX, PROBES, SITES, T, inputs, prefixes, predict, sign

ACC = Q(3,100)
HISTORY = (218,220,222)
FILES = ("sparse","selection","queue","strategy","evaluation","weights","direct")
SRC = ("two_heights.py","reach218.py","gas_boxes208.py","shift212.py","verify_shift212.py",
       "queue216.py","evaluate218.py")
NAMES = ("3.5","4.5","1","5","20","50","100")
PAIR = (3,6)
ALL = tuple(range(7))
PAIRS = list(combinations(ALL,2))


def select(qs,idx):
    return [qs[7*k+j] for k in (0,1) for j in idx]


def solve(qs,x,box=BOX):
    result = predict(qs,qs,x,box)
    require(result["status"]!="open","Unresolved enclosure")
    return result


def describe(qs,x,lo,hi):
    # Classify the entire range of passing last weights. Strict inequalities
    # concern the gas. The .03 tolerance on the reference is inclusive.
    answer = solve(qs,x)
    outer = answer["outer"]
    if answer["status"]=="fail":
        return dict(kind="empty",reason=outer["reason"],sites=outer["sites"],gap=outer.get("bounds"))
    accurate = solve(qs,x,(lo,hi))
    left,right = map(Q,outer["bounds"])
    a,b = map(Q,answer["inner"]["bounds"])
    rec = dict(outer=outer["bounds"])
    if accurate["status"]=="fail":
        rec.update(kind="wrong_only",wrong=answer["value"])
    elif lo<=left<=right<=hi:
        rec.update(kind="accurate_only",good=accurate["value"])
    else:
        require(a<lo or b>hi,"Unresolved outer boundary")
        wrong = (a+min(b,lo))/2 if a<lo else (b+max(a,hi))/2
        rec.update(kind="both",good=accurate["value"],wrong=str(wrong))
    for key in ("wrong","good"):
        if key in rec:
            z = Q(rec[key])
            require(BOX[0]<=z<=BOX[1] and (lo<=z<=hi)==(key=="good") and
                    all(sign(q,z)[1]<0 for q in qs),"Invalid classification witness")
    return rec


def evaluate(i,p,x,qs,refs,v):
    lo,hi = max(BOX[0],max(refs)-ACC),min(BOX[1],min(refs)+ACC)
    require(lo<hi and len(qs)==14 and all(q[0][0]>0 for q in qs),"Design or convexity")
    single = [j for j in ALL if solve(select(qs,[j]),x)["status"]=="fail"]
    rejected = [k for k,pair in enumerate(PAIRS) if solve(select(qs,pair),x)["status"]=="fail"]
    two = describe(select(qs,PAIR),x,lo,hi)
    full = describe(qs,x,lo,hi)
    missing = full["kind"]=="empty"
    require(missing==bool(rejected) and (two["kind"]=="empty")==(PAIRS.index(PAIR) in rejected),
            "Two-site certificate")
    old = v["menu"][str(p)]
    require(old["status"]==("fail" if missing else "pass"),"Historical verdict")
    earlier = v["joint"][str(p)].get("reason")!="earlier"
    if earlier:
        require((v["joint"][str(p)]["status"]=="pass")==
                (full["kind"] in ("both","accurate_only")),"Historical accuracy")
    if not missing:
        require(two["kind"] in ("both",full["kind"]),"Adding constraints enlarged the possible set")
    changed = v["chosen"]==p
    rec = dict(packet=i,prime=p,earlier=earlier,eligible=v["eligible"],valid=v["valid"],
               accurate=list(map(str,(lo,hi))),single=single,rejected=rejected,
               gap=two["kind"]=="empty" and not set(PAIR).intersection(single),
               two=two,full=full,submitted=changed)
    if changed:
        rec["passed"]=v["intervention"]["passes"]
        rec["last_ok"]=Q(v["intervention"]["weight_error"])<=ACC
        require(not rec["passed"] or (not missing and two["kind"]!="empty"),"Passing proposal lost")
    return rec


def summary(rows):
    counts = Counter(r["two"]["kind"]+" / "+r["full"]["kind"] for r in rows)
    by_pair = [sum(k in r["rejected"] for r in rows) for k in range(len(PAIRS))]
    proposals = [r for r in rows if r["submitted"] and r["passed"]]
    return dict(total=len(rows),counts=dict(counts),rejections=by_pair,
                single5=sum(PAIR[0] in r["single"] for r in rows),
                single100=sum(PAIR[1] in r["single"] for r in rows),
                gaps=sum(r["gap"] for r in rows),
                essential=sum(bool(r["rejected"]) and not r["single"] for r in rows),
                single=sum(bool(r["single"]) for r in rows),
                submitted=sum(r["submitted"] for r in rows),passing=len(proposals),
                inaccurate=sum(not r["last_ok"] for r in proposals))


def run(args):
    bands = HISTORY if args.stage=="history" else (224,)
    out = "two_heights_"+args.stage+".json"
    require(not args.write or not (HERE/out).exists(),"Existing record")
    require(T==Q(1,100000) and tuple(SITES[1:])==((7,0),(9,0),(5,1),(5,5),(5,20),(5,50),(5,100)),
            "Sites or tolerance changed")
    src = pins(*SRC,*(f"t{b}_{k}.json" for b in bands for k in FILES))
    records = []
    for b in bands if args.write else reversed(bands):
        data = {k:check(f"t{b}_{k}.json") for k in FILES}
        sparse,choices = data["sparse"]["rows"],data["selection"]["rows"]
        for item in (data["queue"],data["strategy"]["arms"]["midpoint"]):
            sparse,choices = merge(item,sparse,choices)
        waves = {v["index"]:v["ratios"] for v in data["direct"]["forms"]}
        cases = list(enumerate(zip(sparse,data["weights"]["rows"],data["evaluation"]["rows"],strict=True)))
        skipped = []
        for i,(s,w,v) in cases if args.write else reversed(cases):
            require(i==s["packet"]==v["packet"] and s["abstained"]==v["abstained"],"Packet alignment")
            if s["abstained"]:
                skipped.append(i)
                continue
            require(w["index"]==v["index"] and len(waves[w["index"]])==2,"Reference alignment")
            for p,x,aff in prefixes(s["fit"]["weights"]):
                qs = inputs(aff,waves[w["index"]],[T]*7)
                refs = list(map(Q,w["values"][str(p)]))
                records.append(dict(band=b,**evaluate(i,p,x,qs,refs,v)))
        n = (len(cases)-len(skipped))*len(PROBES)
        require(n==sum(r["band"]==b for r in records),"Missing endpoints")
        print("Band",b,"admissions",len(cases),"abstentions",sorted(skipped),"endpoints",n,flush=True)
    records.sort(key=lambda r:(r["band"],r["packet"],r["prime"]))
    groups = {"all":records,"eligible":[r for r in records if r["eligible"]],
              "eligible_and_valid":[r for r in records if r["eligible"] and r["valid"]]}
    stats = {name:summary(items) for name,items in groups.items()}
    print(stats["all"],flush=True)
    finish(out,src,args.write,rows=records,summary=stats,sites=NAMES,pairs=PAIRS,selected=PAIR,
           scope="Midpoint emissions. Earlier weights fixed, vary the last one in [-2,2]. "
                 "Both meshes at each site. Strict 10 ppm. Accuracy within .03 of every "
                 "reference at the last prime only. Grid locations are direct comparison "
                 "data, not a blind test of spectral discovery. Cases share states.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
