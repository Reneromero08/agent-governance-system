"""Reveal a new task only after the fitted maps and bit streams have been sealed.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
from random import Random
import json
import sys
from reader85 import decoder,select
from source85 import HERE,TEST,COLS,environment,scene,source,check,save

ARMS = ("learned","nearest","cooccur","target","guard","middle","failure","reference","full")
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/008.plan.json"


def panel(blocks,start,distance):
    c,logs = Counter(),[]
    for b in range(start,start+32):
        block = blocks[b]
        fits = block["fits"]
        _,truth,role = environment(b)
        c.update(unique=int(block["unique"]),drift=int(block["drift"]))
        for name,(p,r) in zip(ARMS[:3],fits):
            c["map_"+name] += int(p==truth)
            c["role_"+name] += int(r==role)
            c["columns_"+name] += sum(i==j for i,j in zip(p,truth))
        records = iter(block["records"])
        index = 0
        for seed in range(786004+12*b,786012+12*b):
            w,order = scene(seed)
            x = order[0]
            rows = source(w,order)
            z = next(y for y in order if (x^y).bit_count()==distance and
                     all((y^r).bit_count()>1 for r,_ in rows))
            named = [w[z][i] for i in truth]
            decoders = [decoder(rows,z,named,p) for p,_ in fits+[[truth,role]]]
            for t,g in TEST:
                a,h = next(records)
                c["sources"] += 1
                if h==2:
                    continue
                rng = Random(100*seed+6*t+g)
                future = role ^ int(rng.randrange(8)==0)
                target = (t,g)[future]
                guard = rng.choice([i for i in COLS if i not in (t,g)])
                T,G = truth.index(target),truth.index(guard)
                scores = [fn(t,g,a,T,G) for fn in decoders]
                bits = [int(stream[index]) for stream in block["streams"]]
                actions = [select(scores[k],fits[k][1],bits[k]) for k in range(3)]
                actions += [select(scores[0],j,bits[3+j]) for j in range(3)]
                actions += [select(scores[0],3,0),select(scores[3],role,bits[6]),
                            select(scores[0],4,h)]
                wins = []
                for arm,i in zip(ARMS,actions,strict=True):
                    y = w[z^(1<<i)]
                    win = int(y[target]!=w[z][target] and y[guard]==w[z][guard])
                    wins.append(win)
                    c[arm]+=win
                    c["gain_"+arm]+=int(wins[0]>win)
                    c["harm_"+arm]+=int(wins[0]<win)
                    c["changed_"+arm]+=int(i!=actions[0])
                c.update(failures=1,forecast=int(fits[0][1]==future),
                         mapped_target=int(fits[0][0][T]==target),
                         hit=int(fits[0][1]==future and fits[0][0][T]==target))
                logs.append([seed,t,g,z,T,G,actions,wins])
                index+=1
        check(next(records,None) is None and all(len(s)==index for s in block["streams"]))
    return c,logs


def ledger(c,arm):
    return dict(value=c[arm],costs={"history rows":2048,"history goals":256,
                "visible rows":7,"source flips":c["sources"],"terminal flips":c["failures"],
                "extra bits":int(arm!="failure")})


if __name__=="__main__":
    mode = sys.argv[1]
    blocks = json.loads((HERE/"source85.json").read_text())
    results, logs, pairs = {},{},{}
    for name,start,d in (("near85",0,3),("far85",32,5)):
        c,logs[name] = panel(blocks,start,d)
        results[name] = c
        check(c["sources"]==6144)
        rival = max(ARMS[1:7],key=c.get)
        pairs[name] = dict(candidate=ledger(c,"learned"),baseline=ledger(c,rival),
                           signal=max(0,c["learned"]-c["nearest"]),
                           noise=c["drift"],valid=c["columns_learned"]>32,uncertainty=0)
        print(name,dict(c),flush=True)
    save(mode,"traces85.json",logs)
    save(mode,"counts85.json",results)
    save(mode,"pairs85.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen85"],rows=pairs))
