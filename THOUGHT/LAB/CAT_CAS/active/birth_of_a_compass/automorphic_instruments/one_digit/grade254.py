"""Grade every frozen purchase against both filters and check all bounded pilots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
import json
from pathlib import Path
from cube254 import attack_basis,certify,lookup,ARM
from grade252 import score
from observer254 import N,P,METHODS,POLICIES,Instrument,point,quote,TIERS,NOISE,U,F
from collect254 import PATTERNS
from sample242 import seeds
from peel227 import lock,need,save,encoded,digest,mode
from coverage253 import lower_transport
from envelope253 import limits,BUDGET

REFS = ("cosine254_0.json","cosine254_1.json")
FILES = ("cosine254.py","cube254.py","observer254.py","collect254.py","grade252.py",
         "envelope253.py","coverage253.py","sealed254.json","prices254.json",
         "cosine253_0.json","cosine253_1.json","dense251.txt")+REFS
BASE = "local.switch.full"


def load(f):
    return json.loads(lock(f))


def check(z):
    for k,v in z.items():
        need(digest(lock(k))==v,"Changed source "+k)


def references():
    old = {r["id"]:r for i in (0,1) for r in load(f"cosine253_{i}.json")["rows"]}
    table = {}
    for name in REFS:
        batch = load(name)
        check(batch["inputs"])
        check(batch["seals"])
        need(batch["modes"]==[[2,1],[4,3],[5,4],[13,6],[14,3]],"Directions")
        for r in batch["rows"]:
            i = r["id"]
            need(i not in table and old[i]["seed"]==r["seed"],"Different level")
            for k in ("coefficients","anchor"):
                def values(z):
                    return z[k][:2] if k=="coefficients" else [z[k]]
                for (a,b),(c,d) in zip(values(old[i]),values(r),strict=True):
                    need(max(a,c)<=min(b,d),"Anchor changed")
            for boxes in r["inputs_to_intersection"]:
                for (u,v),(x,y) in zip(r["weights"],boxes,strict=True):
                    need(x<=u<=v<=y,"Lost reference")
            table[i] = r
    need(len(table)==76 and [table[i]["seed"] for i in range(76)]==seeds(),"Scope")
    return [table[i]["weights"] for i in range(76)]


def prices(r):
    a = limits(r)
    floor = next(b for b in TIERS if (z:=lower_transport(r,b)) is not None and z<=BUDGET)
    need(a["transport_max"] is not None,"Unbounded purchase")
    out = {k:a[k] for k in ("raw","primary")}
    lo,hi = floor,a["transport_max"]
    out["transport"] = [lo,hi]
    out["switch"] = [0 if a["raw"][0]==0 else lo,0 if a["raw"][1]==0 else hi]
    return out


def zero_attack(x,r,table,ref):
    # At depth zero the pilot and final input coincide. Reprice the
    # actual failing packet before calling this an online counterexample.
    if lookup(table,0)!="miss":
        return None
    w = table["tiers"][0]["witness"]
    v = attack_basis(r)[ARM.index(w["direction"])]
    y = [t+NOISE*w["sign"]*d for t,d in zip(x,v,strict=True)]
    y = [z-y[0] for z in y]
    pair = point(y,P,r.method)
    need(pair==w["pair"] and score(pair,ref)["state"]=="miss","Attack replay")
    return dict(tape=digest(encoded(y)),prices={m:quote(y,P,m) for m in METHODS})


def panel():
    data = load("sealed254.json")
    check(data["inputs"])
    book = load("prices254.json")["rows"]
    refs = references()
    tapes = [list(map(int,row.split())) for row in lock("dense251.txt").splitlines()]
    need(len(book)==len(data["rows"])==380,"Trial count")
    out,points = [],[]
    for i,(x,ref) in enumerate(zip(tapes,refs,strict=True)):
        receipts = data["rows"][5*i:5*i+5]
        rows = {m:Instrument(x,P,m) for m in METHODS}
        bounds = {m:prices(r) for m,r in rows.items()}
        costs,clean,attacks = {},{},{}
        for m,r in rows.items():
            y = point(x,P,m)
            need(y==receipts[0]["clean"]["pairs"][m],"Clean check")
            costs[m] = certify(x,ref,r)
            clean[m] = score(y,ref)
            attacks[m] = zero_attack(x,r,costs[m],ref)
        trials = {}
        for j,(pattern,t) in enumerate(zip(PATTERNS,receipts,strict=True)):
            b = book[i*5+j]
            need((t["id"],t["pattern"],t["pilot"])==(i,pattern,b["tape"]),"Order")
            row = {}
            for m in METHODS:
                for k in POLICIES:
                    d = b[m][k]
                    lo,hi = bounds[m][k]
                    need(lo<=d<=hi,"Price outside certified band or unexpected abstention")
                    ticket = t["trial"][str(d)]
                    need(ticket["extra"]==N*d and ticket["readings"]==N*(1+int(d>0)),"Cost")
                    for read in METHODS:
                        label = ".".join((m,k,read))
                        pair = ticket["pairs"][read]
                        test = score(pair,ref)
                        proof = lookup(costs[read],d)
                        need(proof!="pass" or test["state"]=="pass","Violation")
                        row[label] = [d,test["state"],proof]
                        if j==0 and label==BASE:
                            points.append(pair)
            trials[pattern] = row
        safety = {}
        for label in trials["random"]:
            m,k,read = label.split(".")
            lo,hi = bounds[m][k]
            # A positive-depth attack may follow any pilot that buys it.
            purchased = [b[label] for b in trials.values()]
            bad = any(actual=="miss" or (d>0 and proof=="miss") for d,actual,proof in purchased)
            attack = attacks[read]
            if attack and attack["prices"][m][k]==0:
                bad = True
            good = lookup(costs[read],lo)=="pass"
            need(not (bad and good),"Inconsistent witness")
            safety[label] = "pass" if good else "miss" if bad else "open"
        out.append(dict(id=i,ref=ref,prices=bounds,clean=clean,costs=costs,zero=attacks,
                        trials=trials,safety=safety))
    need(len(points)==len(out)==76,"Missing primary")
    for i,w in enumerate(out):
        w["reverse"] = score(points[i][::-1],w["ref"])
        w["shift"] = score(points[(i+1)%76],w["ref"])
    return out


def summary(rows):
    modes = {}
    for m in METHODS:
        costs = [r["costs"][m] for r in rows]
        modes[m] = dict(clean=Counter(r["clean"][m]["state"] for r in rows),
                        worst=max(r["clean"][m]["worst"] for r in rows),
                        fixed=[Counter(lookup(x,b) for x in costs) for b in TIERS],
                        reserve_breaks=[r["id"] for r in rows if r["clean"][m]["worst"]>12000000000],
                        floor=sum(x["lower"] for x in costs),
                        ceiling=sum(x["upper"] for x in costs) if all(
                            x["upper"] is not None for x in costs) else None)
    trials = {}
    for pat in PATTERNS:
        trials[pat] = {}
        for label in rows[0]["trials"][pat]:
            values = [w["trials"][pat][label] for w in rows]
            arms = Counter(d for d,_,_ in values)
            trials[pat][label] = dict(actual=Counter(s for _,s,_ in values),
                                     robust=Counter(s for _,_,s in values),
                                     depth=arms,bits=sum(d*N for d,_,_ in values),
                                     readings=N*(2*len(values)-arms[0]))
    all_pilots = {k:Counter(w["safety"][k] for w in rows) for k in rows[0]["safety"]}
    return dict(modes=modes,trials=trials,all_pilots=all_pilots,
                reverse=Counter(w["reverse"]["state"] for w in rows),
                shift=Counter(w["shift"]["state"] for w in rows))


if __name__=="__main__":
    write = mode()
    z = {f:digest(lock(f)) for f in FILES}
    z["grade254.py"] = digest(Path(__file__).read_bytes())
    rows = panel()
    totals = summary(rows)
    print(totals["trials"]["random"][BASE],totals["all_pilots"][BASE])
    for m,r in totals["modes"].items():
        print(m,r["clean"],r["worst"],r["floor"],r["ceiling"])
    save("grades254.json",encoded(dict(inputs=z,rows=rows,summary=totals,
        earlier=summary(rows[:43]),later=summary(rows[43:]))),write)
