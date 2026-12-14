"""Collect paired practice outcomes. No generator or label is called by the controller.

FRAME: calibration
CONSTRUCTION INPUTS: public job streams, queries paid under each arm
VERIFICATION INPUTS: independent grades and disjoint validation blocks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
from trust40 import require
from sessions39 import session, measure

TRAIN = 4001000
VALID = 4005000


def paired(jobs,code,rule):
    # Keep original method addresses. Unpurchased arms are not populated.
    small,_,_ = measure(jobs,code,rule,(16,17))
    return [(n,ok,(None,)*16+c,(None,)*16+s) for n,ok,c,s in small]


def bag(seed,half=16,lo=7,hi=11):
    return list(session("front",seed,half,lo,hi))+list(session("back",seed+1,half,lo,hi))


def blocks(k,start,n=32):
    return [(i//k+start)%2 for i in range(n)]


def changes(rng,n):
    sides = []
    while len(sides)<n:
        size = rng.choice((8,12,16))
        if rng.randrange(5):
            sides += blocks(rng.choice((1,2,4,8,16)),rng.randrange(2),size)
        else:
            sides += [rng.randrange(2) for _ in range(size)]
    return sides[:n]


def arranged(source,sides):
    indices = [0,len(source)//2]
    out = []
    for a in sides:
        j = indices[a]
        require(j<(a+1)*len(source)//2,"source exhausted")
        out.append(source[j])
        indices[a] += 1
    return out


def books(code,rule,base,count):
    records = []
    paid = unique = 0
    for i in range(count):
        seed = base+i*10
        rng = Random(seed+2)
        # Buy each individual job under each method once. Reuse practice
        # outcomes offline in different orders. The whole bag stays in one fold.
        cases = paired(bag(seed,64),code,rule)
        old = paired(session(("mixed","noise","clock","scattered")[i%4],
                             seed+3,32,7,11),code,rule)
        paid += sum(sum(row[2][16:]) for row in cases+old)
        unique += len(cases)+len(old)
        for k in (1,2,4,8,16):
            records.append(arranged(cases,blocks(k,rng.randrange(2))))
        sides = [0,1]*16
        rng.shuffle(sides)
        records += [arranged(cases,sides),arranged(cases,changes(rng,64)),old]
    return records,dict(bags=count,jobs=unique,stream_rows=sum(map(len,records)),work=paid)
