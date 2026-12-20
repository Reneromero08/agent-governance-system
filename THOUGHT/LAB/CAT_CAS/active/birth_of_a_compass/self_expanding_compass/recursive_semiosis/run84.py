"""Reveal disjoint goals only after acquisition and score terminal actions.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from random import Random
import sys
from reader84 import policy
from source84 import source,BANKS,HERE,scene,check,save

ARMS = ("bit","full","binary","erase","repeat","rule")
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/007.plan.json"


def panel(start,distance,records):
    c, trace = Counter(), []
    for seed in range(start,start+256):
        w,order = scene(seed)
        x = order[0]
        rows = source(w,order)
        # Distance >= 3 ensures every source neighbor misses the new ball.
        z = next(y for y in order if (x^y).bit_count()==distance and
                 all((y^r).bit_count()>1 for r,_ in rows))
        decide = policy(rows,z,w[z])
        for t,g in permutations(range(6),2):
            a,h = next(records)
            c["sources"] += 1
            if h==2:
                continue
            options = [i for i in range(6) if i not in (t,g)]
            Random(100*seed+6*t+g).shuffle(options)
            k,j = options[:2]
            compressed,full,binary,erase,exclude,null,control = decide(t,g,a,k,j)
            actions = [compressed[h%2],full[h],binary,erase,a,a if h%2 else exclude]
            outcomes = []
            for arm,b in zip(ARMS,actions,strict=True):
                y = w[z^(1<<b)]
                win = int(y[g]!=w[z][g] and y[k]==w[z][k])
                outcomes.append(win)
                c[arm] += win
                c["changed_"+arm] += int(actions[0]!=b)
                c["gain_"+arm] += int(outcomes[0]>win)
                c["harm_"+arm] += int(outcomes[0]<win)
            c.update(failures=1,null_changes=int(null!=control[h]),
                     different=int(actions[0]!=a),
                     different_win=int(actions[0]!=a and outcomes[0]),
                     transfer=int(outcomes[0] and not any(outcomes[2:])),
                     moved=int(h%2))
            trace.append([seed,t,g,a,h,z,k,j,actions,outcomes,null,control[h]])
    return c,trace


def ledger(v,arm):
    return dict(value=v[arm],costs={"visible rows":7,"source flips":v["sources"],
                "terminal flips":v["failures"],"feedback bits per failure":{"full":2,"bit":1,"rule":1}.get(arm,0)})


if __name__=="__main__":
    mode = sys.argv[1]
    records = iter(json.loads((HERE/"source84.json").read_text()))
    results, logs, pairs = {},{},{}
    for (name,start),d in zip(BANKS.items(),(3,5),strict=True):
        v,logs[name] = panel(start,d,records)
        check(v["sources"]==7680)
        results[name] = v
        rival = max(ARMS[2:],key=v.get)
        pairs[name] = dict(candidate=ledger(v,"bit"),baseline=ledger(v,rival),
                           signal=max(0,v["bit"]-v["erase"]),
                           noise=v["null_changes"]+v["changed_full"],valid=True,uncertainty=0)
        print(name,dict(v),flush=True)
    check(next(records,None) is None)
    save(mode,"traces84.json",logs)
    save(mode,"counts84.json",results)
    save(mode,"pairs84.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen84"],rows=pairs))
