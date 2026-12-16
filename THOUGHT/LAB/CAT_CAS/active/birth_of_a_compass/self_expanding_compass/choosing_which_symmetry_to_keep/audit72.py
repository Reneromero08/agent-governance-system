"""Recompute scores and physical separation from the frozen transcripts.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
from worlds72 import cases,panel,LARGE

HERE = Path(__file__).resolve().parent
PRICES = 1,8,64


def records():
    chain = []
    previous = None
    for name in ("learner72","probes72","plans72","results72"):
        raw = (HERE/(name+".holo")).read_bytes()
        digest = sha256(raw).hexdigest()
        assert (HERE/(name+".sha256")).read_text().strip()==digest
        data = json.loads(raw)["geometry"]["coordinates"]
        if previous:
            assert data["parent"]==previous
        previous = digest
        chain.append(data)
    for file,digest in chain[0]["inputs"]["here"].items():
        assert sha256((HERE/file).read_bytes()).hexdigest()==digest
    return chain


def distance(task,device,f,actions):
    # A pair differing in <=2 places agrees on at least one of three
    # disjoint blocks. This check never constructs a substituted word.
    u,g = device
    q = len(u)
    assert len({tuple(sorted(a[1:])) for a in actions})==len(actions)<=6
    buckets = [defaultdict(list) for _ in range(3)]
    for a in task["x"]:
        ts = [(flag,task["t"][q*q*a[i]+q*a[j]+a[k]]) for flag,i,j,k in actions]
        for d in range(q):
            tail = [((f[t]+u[t]+g[t]*(t+d)) if flag else (t+d))%q for flag,t in ts]
            w = bytes([(x+d)%q for x in a]+tail)
            for k,store in enumerate(buckets):
                rivals = store[w[k::3]]
                for v in rivals:
                    errors = 0
                    for x,y in zip(w,v,strict=True):
                        errors += x!=y
                        if errors==3:
                            break
                    if errors<3:
                        return 0
                rivals.append(w)
    return 1


def transcript(v,score,dev,p,e):
    q = p**e
    u,g = dev
    t = v["reader"]
    n = t["paid"]//2
    assert 0<n<=q and n*2==t["paid"]==score["paid"]
    cols = [[u[i],(u[i]+g[i])%q] for i in range(n)]
    assert sha256(json.dumps(cols,separators=(",",":")).encode()).hexdigest()==v["transcript"]
    if not score["possible"]:
        assert t["kind"]=="blocked" and t["required"]>q
        return
    assert n==q and t["kind"]=="build"
    z = [(x+y)%q for x,y in zip(t["program"],u,strict=True)]
    # Increasing precision by one slope digit must preserve the
    # equivalence classes of intercepts. Check directly by inversion.
    inverse = [None]*q
    for a,b in zip(z,g,strict=True):
        assert inverse[a] is None
        inverse[a] = b
    for j in range(e):
        h = p**j
        assert all((inverse[k]-inverse[k%h])%(h*p)==0 for k in range(h,q))


def audit():
    learner,probes,plans,scores = records()
    print("fit",learner["study"],"policy",learner["training"],"prior",learner["prior_jump"])
    print("register",probes["charges"])
    cost = defaultdict(Counter)
    for name,family in (("full",cases()),("large",cases(LARGE,1))):
        report = defaultdict(Counter)
        for i,((key,dev),v,s) in enumerate(zip(family,probes[name],scores[name],strict=True)):
            p,e,k,idx = key
            q = p**e
            transcript(v,s,dev,p,e)
            n = report[q]
            n.update(trials=1,possible=s["possible"],cal=s["paid"],full=2*q,
                     early=int(s["paid"]<2*q))
            if name=="large":
                continue
            entry = plans["rows"][i]
            assert all(entry[a]==b for a,b in v.items())
            if not s["possible"]:
                assert entry==v
                continue
            book = entry["catalog"]
            n["tried"] += book["slopes"]
            task = panel(key)
            for arm,path in book["book"].items():
                f = v["reader"]["program"] if arm=="free" else [book["step"]*t%q for t in range(q)]
                r = s["arms"][arm]
                m = len(path["actions"])
                ok = distance(task,dev,f,path["actions"])
                assert ok==r["ok"]==path["ok"] and r["contacts"]==m
                assert r["events"]==4*q*q*(1+(8+m)*(q-1))
                n.update(plans=1,passed=ok,events=r["events"])
                if not ok:
                    print("failed",key,arm,path["debt"])
            n.update(covered=max(w["ok"] for w in s["arms"].values()),
                     nonlinear=int(not s["slopes"] and s["arms"]["free"]["ok"]))
            for j,price in enumerate(PRICES):
                for policy,(chosen,orders) in entry["choices"][j].items():
                    first = "free" if policy in ("direct","both") or not s["slopes"] else "step"
                    cut = 3 if policy=="both" else (6 if policy=="learned" and price>1 else 7)
                    options = [first]
                    a = s["arms"][first]
                    if s["slopes"] and (not a["ok"] or a["contacts"]>=cut):
                        options.append("step" if first=="free" else "free")
                    assert orders==options and chosen==min(options,key=lambda b:(
                        -s["arms"][b]["ok"],s["arms"][b]["contacts"]))
                    w = s["arms"][chosen]
                    cost[price,policy].update(calls=len(orders),contacts=w["contacts"],
                                              success=w["ok"],step=int(chosen=="step"))
        totals = sum(report.values(),Counter())
        for q in sorted(report):
            print(name,q,dict(report[q]))
        print(name,"total",dict(totals))
        if name=="full":
            charge = totals["cal"]
            for (price,policy),c in sorted(cost.items()):
                total = charge+2*c["calls"]+price*c["contacts"]
                print(price,policy,dict(c),total,"without stopping",total+totals["full"]-charge)


if __name__=="__main__":
    audit()
