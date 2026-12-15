"""Compare the blinded rules with analytic pilot bounds, fresh attacks and independently inverted coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from pathlib import Path
from cube254 import attack_basis, cost_grade, lookup, ARM
from grade252 import score
from grade254 import check, load
from grade255 import limits
from collect256 import PATTERNS, packets, borrow, signs, disturb
from observer256 import (N,P,GRID,POLICIES,Instrument,point,decide,TIERS,
                         NOISE,U,F,ticket)
from sample242 import seeds
from peel227 import lock,need,save,encoded,digest,mode

REFS = ("cosine256_0.json","cosine256_1.json")
FILES = ("cosine256.py","cube254.py","observer256.py","collect256.py","grade252.py",
         "grade254.py","grade255.py","sealed256.json","prices256.json","precision252.py",
         "cosine255_0.json","cosine255_1.json","short256.txt","long256.txt",*REFS)


def references():
    old = {r["id"]:r for i in (0,1) for r in load(f"cosine255_{i}.json")["rows"]}
    table = {}
    for name in REFS:
        batch = load(name)
        check(batch["inputs"])
        check(batch["seals"])
        need(batch["modes"]==[[2,1],[4,3],[6,5],[16,7],[17,4]],"Directions")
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


def certify(x,ref,r):
    vec = attack_basis(r)
    tests = []
    for b in TIERS:
        if r.bound(b) is None:
            tests.append(dict(state="open"))
            continue
        v = cost_grade(r,vec,b,ref)
        w = v["witness"]
        delta = w["sign"]*F(NOISE,2**b)
        t = vec[ARM.index(w["direction"])]
        tape = [u+delta*s for u,s in zip(x,t,strict=True)]
        y = [u-tape[0] for u in tape]
        need(point(y,P,r.method)==w["pair"],"Attack mismatch")
        if r.method[1]==4 and b==0 and v["state"]=="miss":
            need(all(t.denominator==1 for t in y),"Nonintegral depth-zero witness")
            v["reprice"] = decide(list(map(int,y)),r.method[0])
        tests.append(v)
        if v["state"]=="pass":
            break
    low = max([0]+[i+1 for i,v in enumerate(tests) if v["state"]=="miss"])
    high = len(tests)-1 if tests[-1]["state"]=="pass" else None
    return dict(lower=low,upper=high,tiers=tests)


def evaluate(tape,ref,m,sigma):
    method = (m,sigma)
    center = point(tape,P,method)
    need(center is not None,"Undefined at zero noise")
    r = Instrument(tape,P,method)
    cost = certify(tape,ref,r)
    cost["clean"] = score(center,ref)
    if sigma==4:
        box = limits(r)
        cost["pilot"] = {k:box[k] for k in ("raw","margin","gap")}
    return cost


def choices(box,k):
    # All quotations in the continuous pilot enclosure, including a
    # possible refusal whenever the upper bound is unavailable.
    def depths(key):
        a,b = box[key]
        if a is None:
            return [None]
        if b is None:
            return [*range(a,12),None]
        return range(a,b+1)
    lo,hi = box["gap"]
    flags = ([False] if 3*hi>=U else [])+([True] if 3*lo<U else [])
    return {ticket(k,i,j,b) for i in depths("raw") for j in depths("margin") for b in flags}


def judge(record,k):
    warm,cold = record["warm"],record["cold"]
    possible = choices(warm["pilot"],k)
    def state(entry):
        if entry is None:
            return "abstain"
        s,d = entry
        z = warm if s==4 else cold
        return "open" if z is None else lookup(z,d)
    selected = set()
    for t in record["trials"].values():
        a = t[k]
        c = tuple(a["action"]) if a["action"] is not None else None
        need(c in possible,"Price outside enclosure")
        need(state(c)!="pass" or a["state"]=="pass","False guarantee")
        selected.add(c)
    # An attack on a fresh packet can follow any realized quote of that
    # price. An attack on the pilot itself must produce its own quote.
    miss = any(t[k]["state"]=="miss" for t in record["trials"].values())
    miss |= any(a and a[1]>0 and state(a)=="miss" for a in selected)
    at0 = warm["tiers"][0]
    if "reprice" in at0:
        z = at0["reprice"]["choice"][k]
        need(z in possible,"Unenclosed attacked quote")
        miss |= z==(4,0)
    safe = all(state(a)=="pass" for a in possible)
    refusal = None in selected
    need(not safe or not (miss or refusal),"Contradiction")
    name = "pass" if safe else "miss" if miss else "abstain" if refusal else "open"
    return dict(state=name,prices=sorted([str(a) for a in possible]),
                bits_low=N*min(a[1] if a else 0 for a in possible),
                bits_high=N*max(a[1] if a else 0 for a in possible),
                switched=all(a is not None and a[0]==5 for a in possible),
                kept=all(a is not None and a[0]==4 for a in possible))


def panel():
    book = load("prices256.json")
    data = load("sealed256.json")
    check(data["inputs"])
    ref = references()
    rows = {}
    for item,order,t in zip(packets(),book["rows"],data["rows"],strict=True):
        m,i,key,x,y = item
        need((m,i,key)==(t["method"],t["id"],t["pattern"]),"Binding")
        need(order["method"]==m and order["tape"]==digest(encoded(y))==t["pilot"],"Seal")
        z = data["cold"][GRID[m]].get(str(i))
        if (m,i) not in rows:
            warm = evaluate(x,ref[i],m,4)
            cold = evaluate(z,ref[i],m,5) if z is not None else None
            rows[m,i] = dict(method=m,id=i,ref=ref[i],warm=warm,cold=cold,trials={})
        values = rows[m,i]["trials"]
        need(key not in values,"Duplicate")
        trials = values[key] = {}
        for label,ordered in t["trial"].items():
            s,d = map(int,label.split("."))
            v = y if d==0 else disturb(x if s==4 else z,signs("final/"+str(i)+"/"+key),d)
            need(ordered==dict(readings=N*(1+int(d>0)),extra=N*d,
                               **borrow(v,(m,s))),"Different packet")
        for k in POLICIES:
            entry = order["choice"][k]
            pair,bits,n = None,0,N
            if entry:
                sigma,b = entry
                trial = t["trial"][str(sigma)+"."+str(b)]
                pair,bits,n = trial["pair"],trial["extra"],trial["readings"]
            trials[k] = dict(action=entry,point=pair,bits=bits,readings=n,**score(pair,ref[i]))
    out = [rows[m,i] for m in GRID for i in range(76)]
    for rec in out:
        need(set(rec["trials"])==set(PATTERNS),"Pilot classes")
        rec["safety"] = {k:judge(rec,k) for k in POLICIES}
    return out


def summary(items):
    totals = {}
    for m in GRID:
        sub = [w for w in items if w["method"]==m]
        totals[m] = dict(clean=Counter(r["warm"]["clean"]["state"] for r in sub),
                         bad=[r["id"] for r in sub if r["warm"]["clean"]["state"]=="miss"],
                         prices=Counter(str(r["warm"]["pilot"]["raw"]) for r in sub))
        for k in POLICIES:
            stats = [r["safety"][k] for r in sub]
            v = totals[m][k] = dict(safety=Counter(t["state"] for t in stats),
                charge=[sum(r[b] for r in stats) for b in ("bits_low","bits_high")],
                switches=[w["id"] for w in sub if w["safety"][k]["switched"]],
                uncertain=[w["id"] for w in sub if not (w["safety"][k]["switched"]
                                                       or w["safety"][k]["kept"])])
            for key in PATTERNS:
                a = [r["trials"][key][k] for r in sub]
                def count(f):
                    return Counter(score(f(i),r["ref"])["state"] for i,r in enumerate(sub))
                v[key] = dict(states=Counter(r["state"] for r in a),
                              actions=Counter(str(r["action"]) for r in a),
                              bits=sum(r["bits"] for r in a),readings=sum(r["readings"] for r in a),
                              reverse=count(lambda i:a[i]["point"] and a[i]["point"][::-1]),
                              shifted=count(lambda i:a[(i+1)%76]["point"]))
    return totals


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in FILES}
    src["grade256.py"] = digest(Path(__file__).read_bytes())
    results = panel()
    totals = summary(results)
    for m,x in totals.items():
        print(m,x["clean"],x["bad"])
        for k in POLICIES:
            v = x[k]
            print(k,v["safety"],v["random"]["states"],v["random"]["bits"],v["charge"])
    save("grades256.json",encoded(dict(inputs=src,rows=results,totals=totals)),write)
