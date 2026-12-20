"""Independent projection checks on pre-query fits and one-bit witnesses.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from functools import reduce
from hashlib import sha256
import json
from operator import or_
from pathlib import Path
import sys
from random import Random
import direct79
import reader79 as r
from reader80 import experiment

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/003.plan.json"
ARMS = ("local","flip","plain","coverage","ambiguity","random")


def check(ok):
    if not ok:
        raise ValueError("audit failed")


def scene(seed):
    rng = Random(seed)
    world = [[] for _ in range(256)]
    for _ in range(6):
        if seed>=793000:
            for v in world:
                v.append(rng.randrange(2))
            continue
        parity = seed>=792000
        cols = rng.sample(range(8),rng.randint(2 if parity else 1,4))
        rule = [rng.randrange(2) for _ in range(1 if parity else 2**len(cols))]
        for x,row in enumerate(world):
            key = 0
            for b in reversed(cols):
                key = key*2+((x>>b)&1)
            row.append((rule[0]+key.bit_count())%2 if parity else rule[key])
    order = list(range(256))
    rng.shuffle(order)
    return world,order


def audit(world,order,log,arm,c):
    seen = {x:world[x] for x in order[:16]}
    final = dict(seen)
    check(len(log)==4)
    for e in log:
        x = e["x"]
        check(x in order[16:192] and x not in final and e["reply"]==world[x])
        final[x] = world[x]
    learned = r.learn(list(final.items()))
    certified = set()
    for t,e in enumerate(log):
        x = e["x"]
        c["midpoints"]+=int("midpoint" in e)
        broken = []
        for j,d,a,y,u in e["claims"]:
            masks = [m for m,_ in direct79.project(list(seen.items()),j)]
            check(reduce(or_,masks)==u and a in seen and seen[a][j]==y)
            check((x^a)&u==0 and (x^a).bit_count()==d and d<=2**(3-t))
            c["predictions"]+=1
            if world[x][j]!=y:
                c["contradictions"]+=1
                c["unique"]+=len(masks)==1
                broken.append((j,d,a,u))
        if broken:
            c["events"]+=1
        if arm=="local" and broken:
            j,d,a,u = broken[0]
            lamp,p,q = e["witness"]
            bit = p^q
            check(lamp==j and p in final and q in final and final[p][j]!=final[q][j])
            check(bit.bit_count()==1 and not u&bit and bit&(x^a))
            check(all(m&bit for m in learned[j]))
            check(not any(z^bit in seen and seen[z][j]!=seen[z^bit][j] for z in seen))
            check((j,bit) not in certified)
            certified.add((j,bit))
            c["certified"]+=1
            c["multi"]+=d>1
            c["paid_search"]+=int(max([i for i,v in enumerate(log)
                                        if v["x"] in (p,q)]+[t])>t)
        else:
            check("witness" not in e)
        seen[x]=world[x]
    return list(final.items())


def outcome(rows,order,world,c):
    pairs = list(zip(order[192::2],order[193::2],strict=True))
    chosen = r.choose(r.predictions(rows,r.learn(rows)),pairs)
    scores = []
    for p,(a,b) in zip(chosen,pairs,strict=True):
        if p is None:
            s = 0
        else:
            j,y = p
            s = 1 if (world[a][j],world[b][j])==(y,1-y) else -1
        c[("skip","correct","failed")[s]]+=1
        c["net"]+=s
        scores.append(s)
    return scores


def null():
    world = [[(x>>j)&1 for j in range(6)] for x in range(256)]
    order = sorted(range(256),key=lambda x:(x.bit_count()>1,x))
    log = experiment([(x,world[x]) for x in order[:16]],order[16:192],world.__getitem__,"local")
    c = Counter()
    audit(world,order,log,"local",c)
    check(c["predictions"] and not c["contradictions"])
    return dict(c)


def main(mode):
    trials = json.loads((HERE/"traces80.json").read_text())
    caps = json.loads(PLAN.read_bytes())["caps"]
    evidence = dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),trials=["reader80"],rows={})
    summary = dict(null=null())
    for name,start in zip(("arbitrary80","interaction80","dense80"),(791100,792100,793100)):
        totals = {k:Counter() for k in (*ARMS,"erase")}
        c = totals["local"]
        for seed,trial in zip(range(start,start+32),trials[name],strict=True):
            check(seed==trial["seed"])
            world,order = scene(seed)
            init = [(x,world[x]) for x in order[:16]]
            before = outcome(init,order,world,totals["erase"])
            old = c["certified"]
            for arm in ARMS:
                rows = audit(world,order,trial["logs"][arm],arm,totals[arm])
                after = outcome(rows,order,world,totals[arm])
                if arm=="local":
                    found = c["certified"]>old
                    c["scenes_with_witness"]+=found
                    c["gain_when_found" if found else "gain_other"]+=sum(after)-sum(before)
                    c["errors_repaired"]+=sum(a==-1 and b==1 for a,b in zip(before,after))
                    c["errors_introduced"]+=sum(a==1 and b==-1 for a,b in zip(before,after))
        for row in totals.values():
            check(row["correct"]+row["failed"]+row["skip"]==1024)
        baseline = max(totals[k]["net"] for k in ARMS[1:])
        if name!="dense80":
            evidence["rows"][name]=dict(candidate=dict(value=c["net"],costs=caps),
                baseline=dict(value=baseline,costs=caps),valid=c["certified"]>0,
                uncertainty=0,signal=max(0,c["net"]-totals["erase"]["net"]),
                noise=summary["null"].get("contradictions",0))
        print(name,dict(c),{k:t["net"] for k,t in totals.items()})
        summary[name]=totals
    for filename,obj in [("counts80.json",summary),("pairs80.json",evidence)]:
        path = HERE/filename
        raw = json.dumps(obj,sort_keys=True,indent=2)+"\n"
        if mode=="record" and not path.exists():
            with path.open("x") as f:
                f.write(raw)
        check(path.read_text()==raw)


if __name__=="__main__":
    main(sys.argv[1])
