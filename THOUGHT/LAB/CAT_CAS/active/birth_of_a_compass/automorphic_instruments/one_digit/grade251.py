"""Grade sealed predictions using only outward archived even-sector intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from collections import Counter
from decimal import Decimal
import json

from peel227 import digest,encoded,lock,mode,need,save
from sample242 import seeds

U = 10**12
LIMIT = 3*U//100
BOXES = ("low_cosine239.json","high_cosine239.json","companion240.json",
         "companion241.json","companion242.json")


def ticks(x):
    z = Decimal(x)*U
    need(z==int(z),"Resolution")
    return int(z)


def targets(r):
    d,m,c,_,_ = r["coefficients"]
    lo,hi = r["gaps"][0]
    need(0<lo<=hi,"Unresolved gap")
    a = [m[0]-((hi+1)//2),m[1]-(lo//2)]
    b = [m[0]+lo//2,m[1]+(hi+1)//2]
    return dict(weights=[d,a,b],moments=[d,[2*x for x in m],[2*(U+x) for x in c]],gap=[lo,hi])


def errors(row,boxes):
    out = []
    for p,(l,h) in zip(row,boxes,strict=True):
        need(l<=h,"Bad box")
        x = ticks(p)
        out.append([max(0,l-x,x-h),max(abs(x-l),abs(x-h))])
    return out


def verdict(row,ref):
    if row is None:
        return dict(pair="abstain",all="abstain",d="abstain")
    err = errors(row,ref["weights"])
    def state(e):
        return ("pass" if max(h for l,h in e)<=LIMIT else
                "miss" if max(l for l,h in e)>LIMIT else "open")
    return dict(pair=state(err[1:]),all=state(err),d=state(err[:1]),error=err)


def accepted(v):
    return v["prediction"] if v["radius"] is not None and ticks(v["radius"])<=LIMIT else None


def grade(j,r,p,other,sign):
    ref = targets(r)
    scores = dict(eight=verdict(p["old"],ref),
                  shifted=verdict(accepted(other["arms"]["clean"]["history"][-1]),ref))
    for tag,a in p["arms"].items():
        h = a["history"]
        scores[tag]=dict(verdict(accepted(h[-1]),ref),paid=a["paid"])
        scores[tag+"_first"]=verdict(h[0]["raw"],ref)
        scores[tag+"_last"]=verdict(h[-1]["raw"],ref)
        if tag=="clean":
            for i,v in enumerate(h):
                scores[tag]["reserve"+str(i)] = errors(v["moments"],ref["moments"])
    # The quadrature bit test concerns the order alone. Score it on both
    # copies even if the magnitude reader has abstained on this level.
    need(sign in (-1,1),"Quadrature sign")
    tags = [p["bit_map"][(1+sign*side)//2]==side for side in (-1,1)]
    return dict(level=j,ref=ref,scores=scores,sign=tags)


def summarize(rows):
    result = {}
    for key in rows[0]["scores"]:
        scores = [r["scores"][key] for r in rows]
        s = {z:dict(Counter(x[z] for x in scores)) for z in ("pair","all","d")}
        s["worst"] = max((max(h for l,h in x["error"][1:]) for x in scores if "error" in x),
                         default=None)
        s["failures"] = [r["level"] for r in rows if r["scores"][key]["all"]!="pass"]
        if "paid" in scores[0]:
            s["prices"] = dict(sorted(Counter(str(x["paid"]) for x in scores).items()))
        result[key] = s
    return result


def run(write):
    forecast = lock("observe251.json")
    bank = lock("waves251.json")
    data = json.loads(forecast)
    need(data["input"]==digest(bank),"Forecast binding")
    inputs = {p:digest(lock(p)) for p in BOXES+("even230.py","grade230.py","cosine239.py",
              "companion240.py","companion241.py","companion242.py")}
    refs = []
    for name in BOXES:
        archive = json.loads(lock(name))
        need(archive.get("target",archive.get("targets"))[:3]==[[1,1],[2,1],[4,3]],"Target axes")
        refs.extend(archive["rows"])
    need([r["seed"] for r in refs]==seeds(),"Level binding")
    rows = []
    predictions = data["rows"]
    for j,(r,p,t) in enumerate(zip(refs,predictions,json.loads(bank)["rows"],strict=True)):
        rows.append(grade(j,r,p,predictions[(j+1)%76],t["sign"]))
    summary = {k:summarize(g) for k,g in (("all",rows),("first",rows[:43]),("later",rows[43:]))}
    excess = {}
    for i in range(2):
        label = "reserve"+str(i)
        active = [(r["level"],r["scores"]["clean"][label]) for r in rows if label in r["scores"]["clean"]]
        excess[label] = {key:[j for j,e in active if max(z[k] for z in e)>U//2000]
                         for k,key in enumerate(("certain","possible"))}
    out = dict(inputs=inputs,forecast=digest(forecast),unit=U,rows=rows,summary=summary,
               excess=excess,order=sum(sum(r["sign"]) for r in rows),
               forced=sum(r["ref"]["gap"][0]>2*LIMIT for r in rows))
    save("grade251.json",encoded(out),write)
    for k,v in summary["all"].items():
        print(k,v["pair"],v["all"],v["worst"],v.get("prices",""))
    print("Reserve",excess,"order",out["order"],"forced",out["forced"])


if __name__=="__main__":
    run(mode())
