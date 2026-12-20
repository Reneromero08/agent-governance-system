"""Decode from context before revealing any destination, then charge real misses.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
import json
from math import lcm,prod
from itertools import product
from functools import lru_cache
from random import Random
import sys
from allocate87 import ARMS,schedule,decode,stakes
from source85 import HERE,scene,source,environment,TEST,COLS,check,save
from risk87 import planner
from reader85 import decoder,select

PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/010.plan.json"


@lru_cache(None)
def feasible(n):
    return [(prod(r),r) for r in product((1,2,3),repeat=n) if prod(r)<=2**n]


def exhaustive(items,weights):
    # Integer scale for exact comparisons even when posterior denominators differ.
    D = lcm(*(v.denominator for q in items for v in q[1:3]))
    rows = [(int(q[1]*D)*w,int(q[2]*D)*w,0)
            for q,w in zip(items,weights,strict=True)]
    return min((sum(row[k-1] for row,k in zip(rows,r)),size,r)
               for size,r in feasible(len(items)))[2]


def reopen(b,block):
    planners = []
    for j in range(8):
        w,order = scene(786004+12*b+j)
        planners.append(planner(source(w,order),block["role"]))
    offset = 0
    for (t,g),ctx in zip(TEST,block["contexts"],strict=True):
        n = len(ctx)
        items = [planners[j](t,g,a) for j,a in ctx]
        weights = [stakes(b,t,g)[j] for j,a in ctx]
        codes = {}
        for arm in ARMS:
            layout = schedule(items,weights,arm)
            if arm=="pool":
                check(tuple(r for r,_ in layout)==exhaustive(items,weights))
            factor = 2 if arm=="full" else 1
            bits = block["streams"][arm][offset*factor:(offset+n)*factor]
            check(len(bits)==n*factor)
            codes[arm] = decode(layout,int(bits or "0",2))
        offset+=n
        yield t,g,ctx,weights,items,codes
    for arm in ARMS:
        check(len(block["streams"][arm])==offset*(2 if arm=="full" else 1))


def panel(blocks,start,d):
    c,logs = Counter(),[]
    for b in range(start,start+32):
        block = blocks[b-128]
        tasks = list(reopen(b,block))
        mapping,role = block["mapping"],block["role"]
        _,truth,preferred = environment(b)
        c.update(correct_map=int(mapping==truth),preferred=int(role==preferred))
        machines = []
        for j in range(8):
            seed = 786004+12*b+j
            w,order = scene(seed)
            rows = source(w,order)
            z = next(y for y in order if (order[0]^y).bit_count()==d and
                     all((y^r).bit_count()>1 for r,_ in rows))
            machines.append((seed,w,z,decoder(rows,z,[w[z][i] for i in truth],mapping)))
        for t,g,ctx,weights,items,codes in tasks:
            c.update(groups=1,eligible=len(ctx))
            for pos,((j,a),weight,item) in enumerate(zip(ctx,weights,items,strict=True)):
                seed,w,z,score = machines[j]
                rng = Random(100*seed+6*t+g)
                target = (t,g)[preferred^int(rng.randrange(8)==0)]
                guard = rng.choice([i for i in COLS if i not in (t,g)])
                T,G = truth.index(target),truth.index(guard)
                M = score(t,g,a,T,G)
                tier = "high" if weight==32 else "ordinary"
                c[tier]+=1
                actions,wins,widths = [],[],[]
                for arm in ARMS:
                    code,bit = codes[arm][pos]
                    width = 0 if code==3 else 2 if code==4 else 1
                    i = select(M,code,bit)
                    y = w[z^(1<<i)]
                    win = int(y[target]!=w[z][target] and y[guard]==w[z][guard])
                    c[arm]+=weight*win
                    c[arm+"_"+tier]+=win
                    c[arm+"_"+tier+str(width)]+=1
                    c[arm+"_gain_"+tier]+=int(wins and wins[0]>win) if wins else 0
                    c[arm+"_harm_"+tier]+=int(wins and wins[0]<win) if wins else 0
                    if arm in ("pool","uniform","unweighted","slots"):
                        c[arm+"_loss"]+=float(weight*(item[1],item[2],0)[width])
                    widths.append(width)
                    actions.append(i)
                    wins.append(win)
                logs.append([seed,t,g,z,T,G,weight,widths,actions,wins])
        if b%8==7:
            print("reopened",b-start+1,flush=True)
    return c,logs


def charge(c,arm):
    return dict(value=c[arm],costs={"history rows":2048,"history goals":256,
        "visible rows":7,"source flips":6144,"terminal flips":c["eligible"],
        "budget bits":c["eligible"]*(2 if arm=="full" else 1),"hypothetical states":4 if arm in
        ("pool","uniform","unweighted","slots") else 0})


if __name__=="__main__":
    mode = sys.argv[1]
    blocks = json.loads((HERE/"source87.json").read_text())
    counts,logs,gate = {},{},{}
    for name,start,d in (("near87",128,3),("far87",160,5)):
        c,logs[name] = panel(blocks,start,d)
        counts[name] = c
        rival = max(ARMS[1:7],key=c.get)
        gate[name] = dict(candidate=charge(c,"pool"),baseline=charge(c,rival),
                          signal=max(0,c["pool"]-c["uniform"]),noise=0,
                          valid=c["groups"]==768,uncertainty=0)
        print(name,{k:c[k] for k in ARMS},flush=True)
    save(mode,"traces87.json",logs)
    save(mode,"counts87.json",counts)
    save(mode,"pairs87.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen87"],rows=gate))
