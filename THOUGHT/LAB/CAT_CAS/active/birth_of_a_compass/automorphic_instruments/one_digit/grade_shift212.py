"""Grade every frozen placement and compare two forecasts of reliability.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median

import numpy as np

from band212 import check, committed, finish, options, pins, require
from audit_reflect212 import score, summary
from gas_gap208 import references, align, numbers, ratios, POINTS, pairs
from shift212 import P, ARMS, ENDPOINTS, NEW, PROBES, turning

INPUT = ("shift","shift_refs","reach","reflection","reflection_grade","catalogue","eleven",
         "base","high","next","direct","judge","checked")
SRC = ("grade_shift212.py","SHIFT212.md","shift212.py","compare_shift212.py","gas_gap208.py",
       "audit_reflect212.py","score198.py","gas196.py",*(n+".json" for n in INPUT))
CUTS = (113,131,139,151,163)
TARGETS = tuple(p for p in P if p<=163)
NAMES = tuple(map(str,ENDPOINTS))
STANDARD = Q(3,100)


def product(values):
    z = np.exp(-np.outer(POINTS,np.log(P[:len(values)])))
    v = np.prod(1/(1-np.array(values)*z+z*z),axis=1)
    return pairs(v[1:]/v[0])


def gas(values,truth):
    return {str(p):ratios(product(values[:P.index(p)+1]),truth) for p in CUTS if P.index(p)<len(values)}


def call(d,p,entry):
    parts = entry["box"][str(p)]
    return dict(turn=p<=turning(d),box=sum(map(Q,parts))<=STANDARD)


def confusion(rows,probes,policy):
    counts = dict(success=0,miss=0,false_alarm=0,false_confidence=0)
    wrong = {}
    for d in ENDPOINTS:
        k = str(d)
        for p in probes:
            key = k+"_"+str(p)
            for r in rows:
                item = r["fits"][k]
                prediction = item["calls"][str(p)][policy]
                ok = "standard" in item["scores"][str(p)]["within"] and not item["fault"]
                if ok!=prediction:
                    wrong.setdefault(key,[]).append(r["packet"])
                flag = ("success" if ok else "false_confidence") if prediction else ("false_alarm" if ok else "miss")
                counts[flag] += 1
    return dict(**counts,errors=sum(map(len,wrong.values())),wrong=wrong)


def prefix(tbl,cut,n):
    last = 31
    for p in TARGETS[11:]:
        if str(p) not in tbl or tbl[str(p)]["passed"][cut]!=n:
            break
        last = p
    return last


def summarize(rows,k):
    data = [dict(packet=r["packet"],**r["fits"][k]) for r in rows]
    by_p = {p:summary(data,p) for p in data[0]["scores"]}
    return dict(by_prime=by_p,prefix={t:prefix(by_p,t,len(data)) for t in ("tight","standard","loose")},
                failed_fits=[q["packet"] for q in data if q["fault"]])


def grating(rows,k):
    out = {}
    for p in rows[0]["gas"][k]:
        values = [r["gas"][k][p]["maximum"] for r in rows]
        lost = [r["packet"] for r,x in zip(rows,values,strict=True)
                if x>=1e-5 or (r["fault"] if k=="center" else r["fits"][k]["fault"])]
        out[p] = dict(maximum=max(values),median=median(values),passed=len(rows)-len(lost),missed=lost)
    return out


def grade(data):
    bank = data["shift"]
    require(tuple(bank["primes"])==P and set(bank["designs"])==set(ARMS),"Designs")
    forms = align(data["catalogue"]["forms"],data["eleven"]["packets"],11)
    ids = {f["index"] for f in forms}
    sets = {k:{r["index"]:r for r in data[k]["forms" if k=="direct" else "rows"]}
            for k in ("base","high","next","direct")}
    require(all(set(v)==ids for v in sets.values()) and len(ids)==35 and len(TARGETS)==38,"Panel")
    faulty = {i for k in ("reach","shift_refs","reflection_grade","judge","checked") for i in data[k]["faults"]}
    require(data["direct"]["points"]==pairs(POINTS[1:]),"Gas sites")
    out = []
    for i,(f,z,old,a,b) in enumerate(zip(forms,bank["rows"],data["reflection"]["rows"],
                                      data["reach"]["rows"],data["shift_refs"]["rows"],strict=True)):
        idx = f["index"]
        require(i==a["packet"]==b["packet"] and idx==a["index"]==b["index"],"State ordering")
        require(z["receipt"]==old["receipt"] and old["answers"]["61"]["weights"]==z["answers"]["original"]["weights"],
                "Baseline drift")
        actual = {p:references(p,f,*(sets[k][idx] for k in ("base","high","next"))) for p in TARGETS if p<=107}
        for r,ps in ((a,PROBES[:4]),(b,NEW)):
            ref = r["reference"]
            require(tuple(sorted(map(int,ref["values"])))==ps and (not ref["faults"] or idx in faulty),"Missing grid")
            actual.update({p:ref["values"][str(p)] for p in ps})
        require(tuple(actual)==TARGETS and all(len(v)>=2 for v in actual.values()),"Incomplete weights")
        center = [float((max(map(Q,v))+min(map(Q,v)))/2) for v in actual.values()]
        truth = [numbers(row) for row in sets["direct"][idx]["ratios"]]
        require(len(truth)==2,"Both meshes")
        fits = {}
        products = {"center":gas(center,truth)}
        for k,(d,n,_) in ARMS.items():
            v = z["answers"][k]
            w = v["weights"]
            require(len(w)==sum(p<=n for p in P),"Model width")
            fits[k] = dict(scores={str(p):score(w[j],actual[p]) for j,p in enumerate(TARGETS) if p<=n},
                           calls={str(p):call(d,p,v) for p in PROBES if p<=n},
                           fault=bool(v["faults"] or idx in faulty))
            products[k] = gas(w,truth)
        deltas = {}
        for k in ("92","short","free"):
            x,y = (z["answers"][name]["weights"][:P.index(131)+1] for name in ("primary",k))
            deltas[k] = float(max(abs(Q(v)-Q(u)) for v,u in zip(x,y,strict=True)))
        out.append(dict(packet=i,index=idx,fits=fits,gas=products,fault=idx in faulty,deltas=deltas))
    return out


def report(rows):
    n = len(rows)
    groups = {k:summarize(rows,k) for k in ARMS}
    gas_stats = {k:grating(rows,k) for k in ("center",*ARMS)}
    decisions = {group:{rule:confusion(rows,ps,rule) for rule in ("turn","box")}
                 for group,ps in (("new",NEW),("all",PROBES))}
    first = {}
    for p in PROBES:
        k = next((str(d) for d in ENDPOINTS if p<=turning(d)),None)
        first[str(p)] = None if k is None else dict(arm=k,score=groups[k]["by_prime"][str(p)])
    gaps = {k:max(r["deltas"][k] for r in rows) for k in ("92","short","free")}

    def count(k,p,cut="standard"):
        return groups[k]["by_prime"][str(p)]["passed"][cut]

    fresh = decisions["new"]
    valid = not any(r["fault"] for r in rows) and not any(g["failed_fits"] for g in groups.values())
    tests = dict(earlier=all(count("primary",p,"tight")==n for p in TARGETS if p<=113),
                 recover=all(count("primary",p)==n for p in (127,131)),
                 control=count("75",131)<n,convergence=gaps["92"]<=.001,
                 next_two=all(count("primary",p)==n for p in (137,139)),
                 later=all(count("primary",p)<n for p in (149,151)),
                 last=any(count("primary",p)<n for p in (157,163)),
                 turning=decisions["all"]["turn"]["false_confidence"]==0,
                 sensitivity=fresh["box"]["errors"]<fresh["turn"]["errors"],
                 truncation=gas_stats["center"]["163"]["passed"]<n)
    return dict(summary=groups,gas=gas_stats,decisions=decisions,first=first,deltas=gaps,
                tests={k:v and valid for k,v in tests.items()},valid=valid)


def run(write):
    committed("shift","shift_refs","reach","reflection","direct")
    src = pins(*SRC)
    rows = grade({k:check(k+".json") for k in INPUT})
    info = report(rows)
    for k,item in info["summary"].items():
        print(k,item["prefix"],[v["passed"]["standard"] for p,v in item["by_prime"].items() if int(p)>=109])
    print("New targets",[(k,v["errors"]) for k,v in info["decisions"]["new"].items()])
    print("Valid",info["valid"],"failed predictions",[k for k,v in info["tests"].items() if not v])
    finish("shift_grade.json",src,write,rows=rows,**info,
           scope="All comparisons retained. Six new weights on the same states. No additional spectral band.")


if __name__=="__main__":
    run(options(__doc__).write)
