"""Independent absolute-word audit. Includes all missed pairs and shared observations.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from math import comb
import json
from worlds73 import draw,SEED,keys,TEST

HERE = Path(__file__).resolve().parent
PARENT = [1,-1,1,2,2]


def records():
    chain = []
    parent = None
    for name in ("learning73","choices73","scores73"):
        raw = (HERE/(name+".holo")).read_bytes()
        data = json.loads(raw)["geometry"]["coordinates"]
        if parent:
            assert data["parent"]==parent
        parent = sha256(raw).hexdigest()
        assert (HERE/(name+".sha256")).read_text().strip()==parent
        chain.append(data)
    for f,h in chain[0]["inputs"]["here"].items():
        assert sha256((HERE/f).read_bytes()).hexdigest()==h
    return chain


def absolute(world,pi,wires):
    task = world["task"]
    q = task["q"]
    bank = world["bank"]+(world["fallback"] or [])
    assert sorted(pi)==list(range(q))
    assert len(wires)==len({tuple(sorted(bank[i][1:])) for i in wires})==6
    u,g,z = world["device"]
    for row in task["x"]:
        local = []
        for k in wires:
            flag,a,b,c = bank[k]
            t = task["t"][q*(q*row[a]+row[b])+row[c]]
            local.append((flag,t))
        for d in range(q):
            word = [(x+d)%q for x in row]
            for flag,t in local:
                word.append(((z[pi[t]]+g[t]*(t+d)) if flag else t+d)%q)
            yield bytes(word)


def compare(words):
    # Every pair at distance <=2 agrees in a whole block. Use a
    # set to count a pair once even if it agrees on multiple blocks.
    failed = set()
    for block in range(3):
        temp = defaultdict(list)
        for i,w in enumerate(words):
            rivals = temp[w[block::3]]
            for j in rivals:
                v = words[j]
                n = 0
                for x,y in zip(w,v):
                    n += x!=y
                    if n==3:
                        break
                if n<3:
                    failed.add((j,i))
            rivals.append(i)
    return failed


def verify(world,x,y):
    q = world["task"]["q"]
    base = tuple(range(q))
    mapping = {y["initial"]:(base,tuple(y["first"]))}
    if "adapter" in y:
        mapping[y["adapter"]] = base,tuple(range(12,18))
    for op,ids in y["solved"].items():
        for tag,(_,pair) in zip(ids,x["picks"][op],strict=True):
            v = tuple(map(tuple,pair))
            assert mapping.setdefault(tag,v)==v
    assert mapping.keys()==y["checks"].keys()
    old = None
    for tag,(pi,w) in mapping.items():
        words = list(absolute(world,pi,w))
        failed = compare(words)
        if old is None:
            old = failed
        r = y["checks"][tag]
        assert r["ok"]==int(not failed) and len(failed)==r["lost"]
        assert r["new"]==len(failed-old) and r["old"]==len(failed&old)
        if failed:
            a,d,b,e,v = r["witness"]
            i,j = a*q+d,b*q+e
            assert (min(i,j),max(i,j)) in failed
            assert all(sum(t!=u for t,u in zip(words[k],v,strict=True))<=1 for k in (i,j))
    assert len(mapping)==y["verified"] and len(old)==y["start"]==x["lost"]
    assert y["events"]==len(mapping)*len(words)*(1+14*(q-1))


def report(check=True):
    a,b,c = records()
    print(a["fit"],a["policy"],b["charges"])
    stats,types,fees = [defaultdict(Counter) for _ in range(3)]
    total,paired,menus = Counter(),defaultdict(Counter),defaultdict(Counter)
    for key,x,r in zip(keys(TEST,16,SEED),b["rows"],c["rows"],strict=True):
        assert list(key)==x["key"]
        if check:
            verify(draw(*key,SEED,PARENT),x,r)
        total.update(panels=1,checked=r["verified"],events=r["events"],history=int(r["history"]==0))
        groups = [types[z] for z in key[:2]]
        for group in groups:
            group.update(n=1,healthy=int(not r["start"]))
        if not r["start"]:
            continue
        total.update(broken=1,fixed=int(not r["best_frozen"]),historic=int(not r["history"]),
                     adapter=int("adapter" in r),prior_pairs=r["start"])
        for mode,charge in x["charges"].items():
            fees[mode].update(charge)
            m = r["menus"][mode]
            menus[mode].update(solved=int(bool(m["solutions"])),tie=int(m["disjoint"] is not None))
        outcomes = {}
        for op,tags in r["solved"].items():
            metrics = stats[op]
            hit = False
            for i,t in enumerate(tags):
                w = r["checks"][t]
                metrics.update(tries=1)
                if not i:
                    metrics.update(new=w["new"],old=w["old"],damaged=int(w["new"]>0))
                if w["ok"]:
                    hit = True
                    metrics.update(wins=1,first=int(i==0),forced=int(bool(r["best_frozen"])),
                                   edits=w["changed"])
                    metrics["both" if w["table"] and w["wires"] else
                            "table" if w["table"] else "wire"] += 1
                    break
            outcomes[op] = hit
        for mode,v in outcomes.items():
            paired[mode][int(outcomes["learned"])-int(v)] += 1
        won = outcomes["learned"]
        total.update(missed_frozen=int(not won and not r["best_frozen"]),
                     first_changed=int(r["checks"][r["solved"]["learned"][0]]["table"]),
                     won_historic=int(won and not r["history"]))
        for group in groups:
            group.update(learned=int(won),fixed=int(not r["best_frozen"]),
                         forced=int(won and bool(r["best_frozen"])))
    print("total",dict(total))
    for name,v in stats.items():
        plus,minus = paired[name][1],paired[name][-1]
        n = plus+minus
        tail = min(1,2*sum(comb(n,j) for j in range(min(plus,minus)+1))/2**n)
        print(name,dict(v),"paired wins losses",plus,minus,"two-sided",round(tail,6))
    for d in (fees,menus,types):
        for name,v in d.items():
            print(name,dict(v))


if __name__=="__main__":
    report()
