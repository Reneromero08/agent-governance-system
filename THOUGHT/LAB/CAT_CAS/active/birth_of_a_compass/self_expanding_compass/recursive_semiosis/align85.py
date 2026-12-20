"""Infer identities from anonymous history only.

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
from itertools import permutations
from math import comb,prod
from reader82 import MASKS

COLS = range(6)
PERMS = tuple(permutations(COLS))


def likelihood(xs,ys):
    score = 0
    for m in MASKS:
        cells = {}
        for x,v in zip(xs,ys):
            if cells.setdefault(x&m,v)!=v:
                break
        else:
            score += (280//comb(8,m.bit_count())) << (16-len(cells))
    return score


def learn(history, goals):
    evidence = [[1]*6 for _ in COLS]
    nearest = [[0]*6 for _ in COLS]
    for before,after in history:
        xs = [x for x,_ in before+after]
        refs = [min(before,key=lambda pair:(pair[0]^x).bit_count())[1] for x,_ in after]
        for j in COLS:
            for i in COLS:
                ys = [row[i] for _,row in before]+[row[j] for _,row in after]
                evidence[j][i] *= likelihood(xs,ys)
                nearest[j][i] += sum(r[i]==v[j] for r,(_,v) in zip(refs,after))
    def weight(p):
        return prod(evidence[j][i] for j,i in enumerate(p))
    best = max(PERMS,key=weight)
    top = weight(best)
    unique = sum(weight(p)==top for p in PERMS)==1
    close = max(PERMS,key=lambda p:sum(nearest[j][i] for j,i in enumerate(p)))
    freq = max(PERMS,key=lambda p:sum(p[j] in pair for pair,j in goals))
    def fit(p):
        votes = [sum(p[j]==pair[r] for pair,j in goals) for r in (0,1)]
        return [list(p),int(votes[1]>votes[0])]
    return [fit(p) for p in (best,close,freq)],unique
