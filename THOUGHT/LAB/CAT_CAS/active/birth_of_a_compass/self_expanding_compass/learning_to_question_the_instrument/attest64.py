"""Falsify the learned continuation law before using it to discard a branch.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from functools import lru_cache
from itertools import product
from source64 import require
from planner64 import capacity


@lru_cache(None)
def possible(k,pair,count,both):
    # Exhaustive tiny game. Allocate count worlds arbitrarily among
    # outcomes. A paired world using the odd replies appears once on
    # each side, while an even one retains both versions in one child.
    if not k:
        return count<=1 and (not both or not pair or count==0)
    if count>4**k:
        return False
    for i in range(count+1):
        if not possible(k-1,pair,i,both):
            continue
        for j in range(count-i+1):
            if not possible(k-1,pair,j,both):
                continue
            rest = count-i-j
            if pair:
                if possible(k-1,False,rest,both):
                    return True
            elif any(possible(k-1,False,x,both) and possible(k-1,False,rest-x,both)
                     for x in range(rest+1)):
                return True
    return False


def check(code):
    seq = capacity(code,9)
    small = []
    for k in range(4):
        small.append([sum(possible(k,p,i,b) for i in range(1,4**k+1))
                      for p,b in ((True,False),(True,True),(False,False))])
    require(small==seq[:4],"tiny decision trees")
    counts = []
    for k,row in enumerate(seq):
        either = joint = total = 0
        for s in product(range(4),repeat=k):
            opposite = tuple((-x)%4 for x in s)
            either += s<=opposite
            joint += s<opposite
            total += 1
        counts.append([either,joint,total])
        require(counts[-1]==row,"orbit count")
        if k:
            a,b,c = seq[k-1]
            require(row==[2*a+c,2*b+c,4*c],"continuation")
    require(code["flip"]==[0,3,2,1] and code["symbols"]=={"1":0,"3":1,"7":2,"5":3},
            "instrument")
    # A one-unit change to either coefficient cannot pass the audit.
    for key in (0,1):
        for change in (-1,1):
            rule = list(code["rule"])
            rule[key] += change
            require(capacity(dict(code,rule=rule),9)!=counts,"mutant")
    return dict(rows=counts,tiny=small,words=sum(x[-1] for x in counts),mutants=4)
