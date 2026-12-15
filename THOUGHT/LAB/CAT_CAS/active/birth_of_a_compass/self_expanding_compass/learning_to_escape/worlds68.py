"""Anonymous word families for calibration, evolution and independent evaluation.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from random import Random
from source68 import require
from worlds67 import signature
import cases64 as cases


def draw(name,i):
    seed = dict(fit=68100000,test=68200000,dense=68300000,pairs=68400000,sparse=68500000,
                large=68600000,atlas=68700000,linked=68800000)[name]+i
    rng = Random(seed)
    k = 6
    if name=="sparse":
        n = 20+i%3
        _,W,D,_,cost,_ = cases.sparse(cases.topology(),n,11,6,seed,seed+10000)
    elif name=="atlas":
        n,k = 16,8
        W,D,cost = cases.present(cases.atlas(4),n,seed)
    elif name=="linked":
        n,k = 15,7
        W,D,cost = cases.present([x for x in cases.grouping() if x],n,seed)
    else:
        n,target = 12+i%3,64+(i//3)%5
        if name=="pairs":
            n,target = 12,38+i%5
        elif name=="dense":
            n,target = 14+i%4,70+(i//4)%6
        elif name=="large":
            n,target,k = 19+i%4,231+(i//4)%6*5,7
        W = []
        count = 0
        while len(W)<target:
            count += 1
            x = sum(1<<j for j in rng.sample(range(n),2)) if name=="pairs" else rng.randrange(1,1<<n)
            if x not in W:
                W.append(x)
        D,draws = cases.design(n,set(),seed+10000)
        cost = dict(word_draws=count,draws=draws)
    a = Random(seed+20000).randrange(len(D))
    require(len(W)==len(set(W)) and len(D)==4*n,"family")
    return W,D,k,a,dict(cost)


def tables():
    # Randomize row order. No sign, label or pairing goes to the student.
    rng = Random(6842231)
    out = []
    for n in (5,6,7):
        W = rng.sample(range(1,1<<n),n)
        D = [rng.sample(range(n),3) for _ in range(7)]
        matrix = []
        for w in W:
            u = [sum(((w>>j)&1)*p for j,p in zip(d,(1,1,2))) for d in D]
            for h in (1,-1):
                matrix.append([h*(v-u[0])%4 for v in u])
        rng.shuffle(matrix)
        out.append(matrix)
    return out


def panel():
    for stream,num in (("test",120),("pairs",72),("sparse",90),("dense",96),("large",32),
                       ("atlas",8),("linked",12)):
        for i in range(num):
            yield stream,i,draw(stream,i)
