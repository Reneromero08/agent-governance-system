"""Blind books and competitors for a purchased-feedback experiment.

FRAME: calibration
CONSTRUCTION INPUTS: two exact search routines from Reader 41, mirrored practice and held-out rows
VERIFICATION INPUTS: evaluator-only schedules, counterfactual outcomes and independent truth
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"learning_when_to_trust"
sys.path.insert(1,str(PREV))
from trust40 import require, port, solve, vote
from sessions39 import session, reference
from practice40 import paired
from lag40 import serve

# Carry each bag through all schedules. Never send schedules, seed, time to go,
# labels, row size or alternative outcomes to the revision code.
LENGTH = 768
BAGS = 64
TRAIN = 4212000
TEST = 4220000
PRIMARY = ("extended", "changes")
STRESS = ("familiar", "jitter", "random", "steady")
GUARD = "ee3b0dd1c1910192a650b1bd16df5497614f4179fcfdd4f67402394ab8f635c3"


def orders(seed):
    r = Random(seed+1)
    start = r.randrange(2)
    a,b,c = r.sample(range(11,22),3)
    short = r.randint(3,9)
    def square(width,count,phase):
        return [(i//width+phase)%2 for i in range(count)]
    yield "extended",square(a,LENGTH,start)
    split = r.randint(298,470)
    yield "changes",square(b,split,start)+square(c,LENGTH-split,r.randrange(2))
    yield "familiar",square(short,LENGTH,start)
    blocks = []
    phase = start
    while len(blocks)<LENGTH:
        blocks.extend([phase]*(a+r.randint(-3,3)))
        phase ^= 1
    yield "jitter",blocks[:LENGTH]
    yield "random",[r.randrange(2) for _ in range(LENGTH)]
    yield "steady",[start]*LENGTH


def books(seed,code,rule,practice=False):
    raw = list(session("front",seed,LENGTH,7,11))
    for family,sides in orders(seed):
        if practice and family not in PRIMARY:
            continue
        jobs = [(v[::-1] if x else v,q,k) for (v,q,k),x in zip(raw,sides,strict=True)]
        yield family,jobs,paired(jobs,code,rule)


def live(row,arm,code,rule):
    a,q,seed = row
    x,op = port(a,q,seed)
    ans,bill,_,_,_,_,site = solve(code,rule,arm,x,op)
    require(ans==reference(a,q) and bill[2]==op.calls,"answer or call count")
    return sum(bill),site


def bill(book,arms):
    return (sum(row[2][a] for row,a in zip(book,arms,strict=True))
            +sum(a!=b for a,b in zip(arms,arms[1:]))+len(arms)-1)


def rivals(book,policy,params,guard,peer):
    n = len(book)-1
    base = {str(a):sum(row[2][a] for row in book) for a in (16,17)}
    arms = [17]
    for row in book[:-1]:
        a = arms[-1]
        arms.append(33-a if row[3][a]==3 else a)
    base["join"] = bill(book,arms)
    base["Q8"] = peer(book,17,16)["total"]
    priced = dict(base)
    for key,p in (("parent",params),("guard",guard),("wide",(24,)+params[1:])):
        base[key] = serve(book,policy,p)[0]
        priced[key] = base[key]+(p[0]-1)*n
    return base,priced


def interval(rows,controls,target="learn"):
    # Resample independent base bags, preserving order variants inside a bag.
    # Reselect the cheapest aggregate comparator on every replicate.
    def ratio(indices):
        v = sum(rows[i][target] for i in indices)
        other,key = min((sum(rows[i][k] for i in indices),k) for k in controls)
        return round(1e6*(1-v/other)),key
    n = len(rows)
    ppm,best = ratio(range(n))
    rng = Random(4220999)
    runs = sorted(ratio(rng.choices(range(n),k=n))[0] for _ in range(2000))
    return dict(ppm=ppm,lo=runs[49],hi=runs[1949],leader=best,
                wins=sum(r[target]<r[best] for r in rows),bags=n)
