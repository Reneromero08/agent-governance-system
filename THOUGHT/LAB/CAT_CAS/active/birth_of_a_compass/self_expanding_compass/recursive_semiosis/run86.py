"""Rebuild each code from shared context, then reveal the destination.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
from random import Random
import json
import sys
from reader85 import decoder,select
from reader86 import planner,encode
from source85 import HERE,TEST,COLS,environment,scene,source,check,save

ARMS = ("cost","bound","entropy","forecast","target","guard","middle","worst","failure","full")
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/009.plan.json"


def rebuild(rows,role,switches):
    compute = planner(rows,role)
    return [compute(t,g,a) for (t,g),a in zip(TEST,switches,strict=True)]


def panel(blocks,ledger,start,distance):
    c,logs = Counter(),[]
    for b in range(start,start+32):
        block = blocks[b-64]
        mapping,role = block["mapping"],block["role"]
        _,truth,preferred = environment(b)
        c["correct_map"] += int(mapping==truth)
        c["preferred"] += int(role==preferred)
        index = 0
        for j in range(8):
            seed = 786004+12*b+j
            w,order = scene(seed)
            x = order[0]
            rows = source(w,order)
            records = block["records"][24*j:24*(j+1)]
            plans = rebuild(rows,role,[a for a,_ in records])
            z = next(y for y in order if (x^y).bit_count()==distance and
                     all((y^r).bit_count()>1 for r,_ in rows))
            score = decoder(rows,z,[w[z][i] for i in truth],mapping)
            for (t,g),(a,h),plan in zip(TEST,records,plans,strict=True):
                codes,losses,worst = plan
                c["sources"]+=1
                c["drift"]+=int(list(plan)!=next(ledger))
                check(c["drift"]==0)
                if h==2:
                    continue
                keys = codes+[role,0,1,2,worst,3,4]
                bits = [int(s[index]) for s in block["streams"]]+[0,h]
                check(bits==[encode(k,h) for k in keys])
                rng = Random(100*seed+6*t+g)
                target = (t,g)[preferred^int(rng.randrange(8)==0)]
                guard = rng.choice([i for i in COLS if i not in (t,g)])
                T,G = truth.index(target),truth.index(guard)
                masses = score(t,g,a,T,G)
                actions = [select(masses,k,v) for k,v in zip(keys,bits,strict=True)]
                wins = []
                for arm,i,k in zip(ARMS,actions,keys,strict=True):
                    y = w[z^(1<<i)]
                    win = int(y[target]!=w[z][target] and y[guard]==w[z][guard])
                    wins.append(win)
                    c[arm]+=win
                    c["gain_"+arm]+=int(wins[0]>win)
                    c["harm_"+arm]+=int(wins[0]<win)
                    c["changed_"+arm]+=int(i!=actions[0])
                    if k<3:
                        c["expected_loss_"+arm]+=losses[k]
                c["chose_"+str(keys[0])]+=1
                c["avoid_"+str(worst)]+=1
                c["flat"]+=int(max(losses)==0)
                c["failures"]+=1
                logs.append([seed,t,g,z,T,G,actions,wins])
                index+=1
        check(all(len(s)==index for s in block["streams"]))
        if b%8==7:
            print("decoded",b-start+1,flush=True)
    return c,logs


def record(c,arm):
    return dict(value=c[arm],costs={"history rows":2048,"history goals":256,
                "visible rows":7,"source flips":c["sources"],"terminal flips":c["failures"],
                "extra bits":int(arm!="failure"),"hypothetical states":4 if arm=="cost" else 0})


if __name__=="__main__":
    mode = sys.argv[1]
    blocks = json.loads((HERE/"source86.json").read_text())
    ledger = iter(json.loads((HERE/"predictions86.json").read_text()))
    results, logs, pairs = {},{},{}
    for name,start,d in (("near86",64,3),("far86",96,5)):
        c,logs[name] = panel(blocks,ledger,start,d)
        results[name] = c
        check(c["sources"]==6144)
        rival = max(ARMS[1:7]+("failure",),key=c.get)
        pairs[name] = dict(candidate=record(c,"cost"),baseline=record(c,rival),
                           signal=max(0,c["cost"]-c["forecast"]),
                           noise=c["drift"],valid=True,uncertainty=0)
        print(name,dict(c),flush=True)
    check(next(ledger,None) is None)
    save(mode,"traces86.json",logs)
    save(mode,"counts86.json",results)
    save(mode,"pairs86.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen86"],rows=pairs))
