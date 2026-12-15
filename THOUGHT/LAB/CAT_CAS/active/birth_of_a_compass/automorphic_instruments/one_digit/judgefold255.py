"""Test reflected-frequency cancellation without changing any original edge tickets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judgefold255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from grade255 import load,check,references,score,packets,signs,disturb
from fold255 import apply,STEPS
from observer255 import Instrument,P,U,NOISE,TIERS,decide
from peel227 import lock,encoded,digest,save,mode,need
from cube254 import attack_basis

STAGES = (0,1,STEPS)


def attack(x,masks,ref,b):
    worst = None
    for j,vec in enumerate(masks):
        for sign in (-1,1):
            w = [z+sign*F(NOISE,2**b)*s for z,s in zip(x,vec,strict=True)]
            w = [z-w[0] for z in w]
            pair = apply(w)
            report = score(pair,ref)
            if pair is None:
                return dict(direction=j,sign=sign,pair=pair,**report)
            if not worst or worst["best"]<report["best"]:
                worst = dict(direction=j,sign=sign,pair=pair,**report)
    return worst


def table(x,ref):
    out = []
    masks = attack_basis(Instrument(x,P,"edge"))
    for b in TIERS:
        box = apply(x,b)
        bound = score(box,ref,True)
        if bound["state"]=="pass":
            out.append(dict(state="pass",upper=bound["worst"]))
            break
        witness = attack(x,masks,ref,b)
        out.append(dict(state="miss" if witness["state"]=="miss" else "open",
                        outer=bound,witness=witness))
    return out


def run():
    book = load("prices255.json")["rows"]
    frozen = load("sealed255.json")
    check(frozen["inputs"])
    refs = references()
    results = []
    for (m,i,pat,x,first),order,t in zip(packets(),book,frozen["rows"],strict=True):
        if m!="edge":
            continue
        ref = refs[i]
        if pat=="random":
            clean = {str(n):score(apply(x,steps=n),ref) for n in STAGES}
            results.append(dict(id=i,clean=clean,tiers=table(x,ref),trials={}))
        d = order["margin"]
        need(t["pilot"]==digest(encoded(first))==order["tape"],"Changed pilot")
        need(d is not None and d>0,"Edge margin should buy fresh")
        paid = disturb(x,signs("final/"+str(i)+"/"+pat),d)
        ticket = t["trial"][str(d)]
        need(digest(encoded(paid))==ticket["restored"],"Changed readings")
        before = digest(encoded(paid))
        pairs = {str(n):apply(paid,steps=n) for n in STAGES}
        need(pairs["0"]==ticket["pair"],"Changed baseline")
        try:
            for j in range(len(paid)):
                paid[j] += 17*U
            need(pairs["6"]==apply(paid),"Gain")
        finally:
            for j in range(len(paid)):
                paid[j] -= 17*U
        need(before==digest(encoded(paid)),"Unrestored")
        tiers = results[-1]["tiers"]
        robust = tiers[min(d,len(tiers)-1)]["state"]
        actual = {n:score(pair,ref)["state"] for n,pair in pairs.items()}
        need(robust!="pass" or actual["6"]=="pass","False guarantee")
        results[-1]["trials"][pat] = dict(paid=before,depth=d,robust=robust,actual=actual,pairs=pairs)
    return results


def summary(rows):
    tests = {}
    for k in map(str,STAGES):
        trials = {pat:Counter(r["trials"][pat]["actual"][k] for r in rows)
                  for pat in rows[0]["trials"]}
        clean = [r["clean"][k] for r in rows]
        tests[k] = dict(trials=trials,clean=Counter(a["state"] for a in clean),
                        worst=max(a.get("worst",0) for a in clean))
    counts = {pat:Counter(r["trials"][pat]["robust"] for r in rows)
              for pat in rows[0]["trials"]}
    return dict(tests=tests,bounds=counts)


if __name__=="__main__":
    write = mode()
    rows = run()
    total = summary(rows)
    print(total)
    pins = {k:digest(lock(k)) for k in ("FOLD_PLAN255.md","fold255.py","fold255.json",
           "prices255.json","sealed255.json","grade255.py","cosine255_0.json","cosine255_1.json")}
    pins["judgefold255.py"] = digest(Path(__file__).read_bytes())
    save("judgefold255.json",encoded(dict(inputs=pins,rows=rows,summary=total)),write)
