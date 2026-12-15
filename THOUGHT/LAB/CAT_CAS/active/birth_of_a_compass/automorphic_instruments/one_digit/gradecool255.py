"""Check the switched measurements under all allowed pilots and final disturbances.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gradecool255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from grade255 import (load,check,references,score,Instrument,attack_basis,cost_grade,
                      lookup,ARM,TIERS,NOISE,N,P,PATTERNS,point,signs,disturb)
from cool255 import instrument
from route255 import route,EXTRAS
from peel227 import need,lock,encoded,save,mode,digest


def cube(x,ref):
    r = Instrument(x,P,"cool")
    masks = attack_basis(r)
    tests = []
    for b in TIERS:
        if r.bound(b) is None:
            tests.append(dict(state="open"))
            continue
        v = cost_grade(r,masks,b,ref)
        w = v["witness"]
        delta = w["sign"]*F(NOISE,2**b)
        t = masks[ARM.index(w["direction"])]
        tape = [a+delta*u for a,u in zip(x,t,strict=True)]
        y = [u-tape[0] for u in tape]
        need(point(y,P,"cool")==w["pair"],"Attack mismatch")
        tests.append(v)
        if v["state"]=="pass":
            break
    return dict(clean=score(point(x,P,"cool"),ref),
                lower=max([0]+[i+1 for i,v in enumerate(tests) if v["state"]=="miss"]),
                upper=len(tests)-1 if tests[-1]["state"]=="pass" else None,tiers=tests)


def panel():
    ref = references()
    book = load("tickets255.json")["tickets"]
    output,prior = load("cool255.json"),load("grades255.json")
    check(output["inputs"])
    check(prior["inputs"])
    saved = prior["rows"][:76]
    clean = {int(i):x for i,x in output["clean"].items()}
    rows = []
    with instrument():
        for i,w in enumerate(saved):
            need(w["id"]==i and w["ref"]==ref[i] and w["method"]=="selected","Prior")
            lo,hi = w["prices"]["margin"]
            need(1<=lo<=hi<=8 and (hi>1)==(i in clean),"Unhandled branch")
            costs = {4:w["cost"]}
            if i in clean:
                costs[5] = cube(clean[i],ref[i])
            results = {}
            for e in EXTRAS:
                r = str(e)
                reachable = {b:route(b,e) for b in range(lo,hi+1)}
                proofs = {b:lookup(costs[s],d) for b,(s,d) in reachable.items()}
                seen = {}
                for j,pat in enumerate(PATTERNS):
                    previous = w["trials"][pat]["margin"]
                    b = previous["depth"]
                    s,d = reachable[b]
                    t = output["rows"][5*i+j]
                    ticket = t["trial"][r]
                    need(book[5*i+j]["routes"][r]==[s,d] and (t["id"],t["pattern"])==(i,pat),
                         "Route drift")
                    need(ticket["extra"]==N*d and ticket["readings"]==2*N,"Uncharged")
                    if s==5:
                        y = disturb(clean[i],signs("final/"+str(i)+"/"+pat),d)
                        need(ticket["restored"]==digest(encoded(y)) and
                             ticket["pair"]==point(y,P,"cool"),"Different packet")
                    else:
                        need(ticket["pair"]==previous["pair"],"Reuse")
                    actual = score(ticket["pair"],ref[i])
                    need(proofs[b]!="pass" or actual["state"]=="pass","False success")
                    seen[pat] = dict(s=s,depth=d,actual=actual["state"],robust=proofs[b])
                # A positive-depth falsifier may follow any recorded
                # pilot quoting that depth. Bounds alone do not prove reach.
                broken = any(v["robust"]=="miss" or v["actual"]=="miss" for v in seen.values())
                safe = all(t=="pass" for t in proofs.values())
                need(not(safe and broken),"Inconsistent")
                results[r] = dict(all_pilots="pass" if safe else "miss" if broken else "open",
                                  prices=proofs,trials=seen)
            rows.append(dict(id=i,cool=costs.get(5),original=w["cost"]["upper"],results=results))
    return rows


def summary(rows):
    out = {}
    for e in map(str,EXTRAS):
        results = [r["results"][e] for r in rows]
        trials = {}
        for k in PATTERNS:
            a = [r["trials"][k] for r in results]
            trials[k] = dict(actual=Counter(r["actual"] for r in a),
                              robust=Counter(r["robust"] for r in a),
                              bits=N*sum(r["depth"] for r in a),readings=2*N*len(a))
        out[e] = dict(trials=trials,all_pilots=Counter(r["all_pilots"] for r in results))
    return out


if __name__=="__main__":
    write = mode()
    rows = panel()
    totals = summary(rows)
    for k,v in totals.items():
        print(k,v["trials"]["random"],v["all_pilots"])
    for r in rows:
        if r["cool"]:
            c = r["cool"]
            print(r["id"],c["clean"],c["lower"],c["upper"])
    pins = {k:digest(lock(k)) for k in ("cool255.py","cool255.json","route255.py",
            "tickets255.json","grades255.json","grade255.py","cube254.py")}
    pins["gradecool255.py"] = digest(Path(__file__).read_bytes())
    save("gradecool255.json",encoded(dict(inputs=pins,rows=rows,summary=totals)),write)
