"""Counterfactual test. Construct replacement triples from necessary distinctions.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from random import Random
import json
import sys
from panel74 import HERE,SEED,Panel
from audit74 import packets
from obstructions74 import collect
from audit73 import absolute,compare
from grade72 import histories
import numpy as np

ARMS = ("blind","screen","first","core")


def obligation(P,f,slot):
    # The unchanged five contacts determine exactly at which phases
    # the new contact must separate this pair.
    q = P.q
    a,d,b,e = P.u.absolute(f*q)
    task = P.u.world["task"]
    A,B = task["x"][a],task["x"][b]
    changed = [i for i in range(8) if (A[i]+d-B[i]-e)%q]
    phases = []
    for r in range(q):
        need = 3-len(changed)-sum((m>>(f*q+r))&1 for k,m in enumerate(P.u.orig) if k!=slot)
        if need>1:
            return None
        if need==1:
            phases.append(r)
    forced = changed if phases and d==e and len(changed)==1 else []
    return forced,(A,d,B,e,phases)


def detects(P,action,tests):
    q = P.q
    flag,i,j,k = action
    t = P.u.world["task"]["t"]
    for a,d,b,e,phases in tests:
        x = t[(a[i]*q+a[j])*q+a[k]]
        y = t[(b[i]*q+b[j])*q+b[k]]
        for r in phases:
            u = P.z[x]+P.g[x]*(x+d+r) if flag else x+d+r
            v = P.z[y]+P.g[y]*(y+e+r) if flag else y+e+r
            if (u-v)%q==0:
                return False
    return True


def generate(P,families,arm,slot):
    rng = Random(740057+P.u.world["salt"]+slot)
    flag = P.u.bank[P.u.first[slot]][0]
    used = {tuple(sorted(row[1:])) for row in P.u.bank}
    pool = [abc for abc in combinations(range(8),3) if abc not in used]
    rng.shuffle(pool)
    ordered = [[flag,*rng.sample(t,3)] for t in pool]
    if arm=="blind":
        return ordered[0],0
    needed = set()
    tests = []
    for f in families:
        goal = obligation(P,f,slot)
        if goal is None:
            return None,0
        forced,example = goal
        if arm!="screen":
            needed.update(forced)
        tests.append(example)
    eligible = [v for v in ordered if needed.issubset(v[1:])]
    for j,trial in enumerate(eligible[:6]):
        if detects(P,trial,tests):
            return trial,j+1
    return None,min(6,len(eligible))


def grade(P,slot,trial):
    new = dict(P.u.world)
    bank = list(new["bank"])
    bank[P.u.first[slot]] = trial
    new["bank"] = bank
    words = list(absolute(new,P.u.id,P.u.first))
    lost = compare(words)
    good,n = histories(np.asarray([list(w) for w in words],dtype=np.int64),P.q)
    assert good==int(not lost)
    return dict(bad=len(lost),events=n)


def construct():
    data = json.loads((HERE/"obstructions74.json").read_bytes())
    frozen = {tuple(r["key"]):r["expanded"]["proof"] for r in data["rows"]
              if r["ref"]=="shared" and "proof" in r["expanded"]}
    assert len(frozen)==12
    _,choices,_ = packets()
    decisions = []
    for x in choices["rows"]:
        key = tuple(x["key"])
        if key not in frozen:
            continue
        P = Panel(key,SEED,[1,-1,1,2,2],9)
        assert collect(P,[],"shared",False)["proof"]==frozen[key]
        core = [r["family"] for r in frozen[key]]
        first = []
        loss = P.u.failed
        while loss and len(first)<len(core):
            f = ((loss&-loss).bit_length()-1)//P.q
            first.append(f)
            loss &= ~(((1<<P.q)-1)<<(f*P.q))
        assert len(first)==len(core)
        arms = {name:[generate(P,first if name=="first" else core,name,k) for k in range(6)]
                for name in ARMS}
        decisions.append(dict(key=list(key),core=core,first=first,arms=arms))
        P.close()
    return decisions


def seal(mode,name,record):
    out = HERE/name
    blob = json.dumps(record,sort_keys=True,separators=(",",":")).encode()+b"\n"
    if mode=="record" and not out.exists():
        with out.open("xb") as fp:
            fp.write(blob)
    assert out.read_bytes()==blob
    return json.loads(blob),sha256(blob).hexdigest()


def run(mode):
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
            ("generate74.py","probe.md","obstructions74.json","obstructions74.py","scores74.holo")}
    picks,h = seal(mode,"triples74.json",dict(pins=pins,rows=construct()))
    totals = {a:Counter() for a in ARMS}
    rows = []
    for r in picks["rows"]:
        P = Panel(tuple(r["key"]),SEED,[1,-1,1,2,2],9)
        cache = {}
        ans = {}
        for arm in ARMS:
            detail = []
            stats = totals[arm]
            for k,(new,probes) in enumerate(r["arms"][arm]):
                stats["previews"] += probes
                if not new:
                    continue
                id = (k,tuple(new))
                if id not in cache:
                    cache[id] = grade(P,k,new)
                result = cache[id]
                stats["full"] += 1
                stats["valid"] += int(result["bad"]==0)
                detail.append(dict(slot=k,**result))
            stats["repaired"] += int(any(not d["bad"] for d in detail))
            ans[arm] = detail
        rows.append(dict(key=r["key"],initial=P.u.failed.bit_count(),arms=ans,
                         events=sum(v["events"] for v in cache.values()),distinct=len(cache)))
        P.close()
    _,digest = seal(mode,"edits74.json",dict(parent=h,rows=rows))
    for k,v in totals.items():
        print(k,dict(v))
    print("unique",sum(r["distinct"] for r in rows),"events",sum(r["events"] for r in rows))
    print(h,digest)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
