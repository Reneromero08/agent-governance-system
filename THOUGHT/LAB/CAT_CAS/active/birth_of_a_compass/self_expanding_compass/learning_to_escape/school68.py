"""Evolve a ranking weight and depth-dependent move limits from paired scores.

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
from itertools import product
from random import Random
import json
import sys

# Signed weights for experience and the alternative gain, then
# early width, late width and the depth at which the width switches.
GRID = ((-8,0,2,48),(-8,0,2,48),(1,3),(3,9,27,81),(2,3))
CODES = dict(enumerate(product(*GRID)))
del CODES[25]  # occupied by Reader 67
INVERSE = {p:i for i,p in CODES.items()}
ROUNDS = 6


def quality(row):
    # Three steps of discovery have the same maximum value as
    # one ordinary recovery. Lower work breaks ties.
    return (-3*row["solves"]-row["novel"],-row["solves"],row["work"],row["labels"],row["id"])


def propose(history):
    r = Random(68041223+len(history))
    champions = [min(batch,key=quality)["id"] for batch in history]
    if len(history)==ROUNDS:
        return list(dict.fromkeys(champions))
    if not history:
        baseline = INVERSE[0,0,3,3,2]
        return [baseline]+r.sample([i for i in CODES if i!=baseline],8)
    parents = [row["id"] for row in sorted(history[-1],key=quality)[:2]]
    pool = parents[:]
    while len(pool)<9:
        a,b = [CODES[r.choice(parents)] for _ in range(2)]
        child = [r.choice([x,y]) for x,y in zip(a,b)]
        for j in r.sample(range(len(GRID)),r.choice([1,1,2,3])):
            child[j] = r.choice(GRID[j])
        i = INVERSE.get(tuple(child))
        if i is not None and i not in pool:
            pool.append(i)
    return pool


def choose(history):
    for i,batch in enumerate(history):
        if [x["id"] for x in batch]!=propose(history[:i]):
            raise ValueError("unrequested trial")
    if len(history)<=ROUNDS:
        return dict(request=propose(history))
    if len(history)!=ROUNDS+1:
        raise ValueError("invalid epoch")
    best = min(history[-1],key=quality)
    return dict(opcode=best["id"],weights=CODES[best["id"]])


if __name__=="__main__":
    print(json.dumps(choose(json.load(sys.stdin))))
