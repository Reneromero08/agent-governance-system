"""Fit one change of coordinates, then a ranking over blinded attempts.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from itertools import product
import json
import sys

# Forward rank, reverse rank, hardest next split, peak, scarcity.
POLICIES = (
    (1,0,0,0,0), (0,1,0,0,0), (0,0,1,0,0), (0,0,0,1,0), (0,0,0,0,1),
    (1,1,0,0,0), (1,2,0,0,0), (2,1,0,0,0), (1,0,1,0,0), (1,0,0,1,0),
    (1,0,0,0,1), (0,1,1,0,0), (0,1,0,1,0), (0,1,0,0,1), (0,0,1,1,0),
    (0,0,1,0,1), (0,0,0,1,1), (1,1,1,0,0), (1,1,0,1,0), (1,1,0,0,1),
    (1,0,1,1,1), (0,1,1,1,1), (1,1,1,1,1), (1,2,1,1,1))
# Signed triangular involutions. t is the first reply, v any later one.
MAPS = [(c,a,b) for c,a,b in product((-1,1),(-1,1),(-1,0,1)) if not b*(c+a)]
CODES = {i+(i>=124):(j,h) for i,(j,h) in enumerate(product(range(len(MAPS)),range(len(POLICIES))))}


def transform(p,q,t,v):
    c,a,b = p
    return c*t%q,(a*v+b*t)%q


def observe(q):
    for x,y,z in product(range(q),repeat=3):
        yield (x-y)%q,(z-y)%q,(y-x)%q,(z-x)%q


def induction():
    # Calibrate on two odd sizes, without compiling any game tree.
    errors = [sum(transform(p,q,t,v)!=(s,w) for q in (3,5)
                  for t,v,s,w in observe(q)) for p in MAPS]
    j, = [j for j,e in enumerate(errors) if e==0]
    return dict(index=j,errors=errors,measurements=3**3+5**3)


def learn(rows):
    if not rows or not all(len(x)==len(POLICIES) for x in rows):
        raise ValueError("empty or ragged calibration")
    stats = []
    for h,col in enumerate(zip(*rows,strict=True)):
        ok,cost,work = map(sum,zip(*col,strict=True))
        stats.append([ok,cost,work])
    def quality(h):
        ok,cost,work = stats[h]
        return -ok,cost,work,h
    pick = min(range(len(stats)),key=quality)
    no_reverse = min((i for i,p in enumerate(POLICIES) if not p[1]),key=quality)
    no_children = min((i for i,p in enumerate(POLICIES) if not any(p[2:])),key=quality)
    return dict(arm=pick,weights=POLICIES[pick],stats=stats,count=len(rows),
                no_reverse=no_reverse,no_children=no_children)


if __name__=="__main__":
    data = json.load(sys.stdin)
    fit = induction()
    if data:
        arms = {k:learn(v) for k,v in data.items()}
        op, = [i for i,p in CODES.items() if p==(fit["index"],arms["mirror"]["arm"])]
        fit.update(arms=arms,opcode=op)
    print(json.dumps(fit))
