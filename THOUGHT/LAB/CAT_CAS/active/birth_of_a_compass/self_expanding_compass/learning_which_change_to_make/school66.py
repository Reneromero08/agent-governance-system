"""Induce a separation test and intervention rule by playing both sides.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from functools import lru_cache
from itertools import product
from collections import Counter
import json
import sys


def programs():
    return list(product(range(7),range(-1,2),range(4),range(2)))


def need(p,x,y):
    return p[0]+p[1]*(x+y)


def count(p,columns):
    # An entry describes which settings would split these explanations.
    ops = (sum,min,max,lambda x:x[0])
    return sum(ops[p[2]](entry) for entry in columns)


def choose(p,shortfall):
    return bool(shortfall>0)^bool(p[3])


def school(T):
    costs = Counter()

    @lru_cache(None)
    def traces(q,state,word):
        accepted = set()
        for reply in product(range(q),repeat=len(word)):
            s = state
            for a,b in zip(reply,word):
                s = T[s][a!=b]
                costs["transitions"] += 1
            costs["transcripts"] += 1
            if s:
                accepted.add(reply)
        return accepted

    @lru_cache(None)
    def price(q,x,y,settings):
        # Resolve by changing settings freely or by purchasing new
        # separating slots. Neither the grammar nor the reward knows
        # the number of distinguishing symbols needed.
        for paid in range(5):
            for word in product(*settings):
                ref = (0,)*(len(word)+paid)
                other = tuple((i%(q-1)+1)*v for i,v in enumerate(word))+(1,)*paid
                costs["plans"] += 1
                if traces(q,x,ref).isdisjoint(traces(q,y,other)):
                    return paid
        raise ValueError("curriculum exhausted")

    errors = [Counter() for _ in programs()]
    samples = Counter()
    candidates = programs()
    for q in (2,3):
        for t in range(1,4):
            for x,y in product((1,2),repeat=2):
                for columns in product(tuple(product((0,1),repeat=2)),repeat=t):
                    paid = price(q,x,y,columns)
                    samples[paid] += 1
                    for p,c in zip(candidates,errors):
                        missing = max(0,need(p,x,y)-count(p,columns))
                        c["cost"] += abs(missing-paid)
                        c["wrong_action"] += int(choose(p,missing)!=bool(paid))
                        c["games"] += 1
    top = [i for i,c in enumerate(errors) if not c["cost"] and not c["wrong_action"]]
    if len(top)!=1:
        raise ValueError(("ambiguous",top))
    i, = top
    runner = min((c["wrong_action"],c["cost"],j) for j,c in enumerate(errors) if i!=j)
    return dict(machine=T,opcode=i,program=candidates[i],tested=len(candidates),samples=samples,
                costs=costs,games=errors[i]["games"],runner=runner,score=errors[i])


if __name__=="__main__":
    print(json.dumps(school(json.load(sys.stdin))))
