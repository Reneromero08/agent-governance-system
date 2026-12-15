"""Apply the frozen synthetic guard to the original tickets, including the controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import observer254
from grade254 import BASE,load,check,score,prices,zero_attack,lookup,certify
from collect254 import P,PATTERNS,POLICIES,METHODS,packets,signs,disturb
from observer254 import Instrument,point
from peel227 import digest,encoded,lock,mode,need,save


@contextmanager
def guard():
    original = observer254.projection
    frozen = load("guard254.json")
    check(frozen["inputs"])
    weights = tuple(frozen["weights"])
    need(digest(encoded(weights))==frozen["chosen"]["hash"],"Design")
    def choose(p):
        need(p==P,"Unregistered prime")
        return weights
    observer254.rows.cache_clear()
    try:
        observer254.projection = choose
        yield
    finally:
        observer254.projection = original
        observer254.rows.cache_clear()


def trial():
    old = load("grades254.json")
    check(old["inputs"])
    orders = load("prices254.json")["rows"]
    sealed = load("sealed254.json")["rows"]
    results,primary = [],[]
    for pos,(i,pat,x,pilot) in enumerate(packets()):
        b,t = orders[pos],sealed[pos]
        need((t["id"],t["pattern"])==(i,pat) and
             digest(encoded(pilot))==b["tape"]==t["pilot"],"Order")
        old_row = old["rows"][i]
        ref = old_row["ref"]
        if pat=="random":
            clean = point(x,P,"full")
            before = t["clean"]["pairs"]["full"]
            need(abs(clean[0]-clean[1]-before[0]+before[1])<=2,"Contrast change")
            r = Instrument(x,P,"full")
            table = certify(x,ref,r)
            # An end-to-end miss with pilot reuse must trigger the same
            # price. Only the unchanged local prices enter this test.
            attack = zero_attack(x,r,table,ref)
            results.append(dict(id=i,clean=score(clean,ref),point=clean,cost=table,
                                zero=attack,prices=old_row["prices"],trials={}))
        row = results[-1]
        noise = signs("final/"+str(i)+"/"+pat)
        forecasts = {}
        for depth,ticket in t["trial"].items():
            n = int(depth)
            y = pilot if n==0 else disturb(x,noise,n)
            need(digest(encoded(y))==ticket["restored"],"Different samples")
            pair = point(y,P,"full")
            forecasts[n] = pair
        tests = {}
        for m in METHODS:
            for key in POLICIES:
                label = ".".join((m,key,"full"))
                d = b[m][key]
                need(d==old_row["trials"][pat][label][0],"Price drift")
                pair = forecasts[d]
                grade = score(pair,ref)
                status = lookup(row["cost"],d)
                need(status!="pass" or grade["state"]=="pass","Violation")
                tests[label] = [d,grade["state"],status]
                if pat=="random" and label==BASE:
                    primary.append(pair)
        row["trials"][pat] = tests
    for i,z in enumerate(results):
        ref = old["rows"][i]["ref"]
        z["reverse"] = score(primary[i][::-1],ref)
        z["shift"] = score(primary[(i+1)%len(results)],ref)
        z["safe"] = {}
        for key in POLICIES:
            label = "local."+key+".full"
            yes = lookup(z["cost"],z["prices"]["local"][key][0])=="pass"
            bad = any(a=="miss" or (d>0 and g=="miss") for d,a,g in
                      (trial[label] for trial in z["trials"].values()))
            if z["zero"] and z["zero"]["prices"]["local"][key]==0:
                bad = True
            need(not (bad and yes),"Contradiction")
            z["safe"][key] = "pass" if yes else "miss" if bad else "open"
    return results


def summarize(rows):
    trials = {}
    for pat in PATTERNS:
        trials[pat] = {}
        for label in rows[0]["trials"][pat]:
            case = [r["trials"][pat][label] for r in rows]
            trials[pat][label] = dict(actual=Counter(t[1] for t in case),
                                      robust=Counter(t[2] for t in case))
    guarantees = {k:Counter(z["safe"][k] for z in rows) for k in POLICIES}
    return dict(trials=trials,all_local=guarantees,
                fixed=[Counter(lookup(z["cost"],i) for z in rows) for i in range(12)],
                worst=max(z["clean"]["worst"] for z in rows),
                clean=Counter(z["clean"]["state"] for z in rows),
                reverse=Counter(z["reverse"]["state"] for z in rows),
                shift=Counter(z["shift"]["state"] for z in rows))


if __name__=="__main__":
    wr = mode()
    src = {n:digest(lock(n)) for n in ("guard254.json","guard254.py","grades254.json",
        "grade254.py","sealed254.json","prices254.json","observer254.py","collect254.py")}
    src["replay254.py"] = digest(Path(__file__).read_bytes())
    with guard():
        rows = trial()
    summary = summarize(rows)
    print(summary["trials"]["random"][BASE],summary["all_local"])
    print(summary["clean"],summary["worst"],summary["fixed"][:5])
    save("replay254.json",encoded(dict(inputs=src,rows=rows,summary=summary)),wr)
