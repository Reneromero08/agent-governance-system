"""Independent ordinary anchor and menu streams. No selection for expected outcomes.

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
from random import Random
from source67 import digest,require
import cases64 as f


def signature(W,D,k):
    return digest([sorted(W),sorted(map(tuple,D)),k])


def world(stream,i):
    key = {"source":67100000,"ordinary":67200000,"new":67300000,"pairs":67400000,
           "sparse":67500000,"ports":67600000}[stream]+i
    rng = Random(key)
    if stream=="sparse":
        n = 20+i%3
        _,W,D,_,cost,_ = f.sparse(f.topology(),n,11,6,key,key+10000)
        k = 6
    elif stream=="ports":
        n,k = 16,8
        W,D,cost = f.present(f.atlas(4),n,key)
    else:
        n,k = 12+i%3,6
        target = 64+(i//3)%5
        pairs = stream=="pairs"
        if pairs:
            n,target = 12,38+i%5
        W = []
        draws = 0
        while len(W)<target:
            draws += 1
            x = sum(1<<b for b in rng.sample(range(n),2)) if pairs else rng.randrange(1,1<<n)
            if x not in W:
                W.append(x)
        D,d = f.design(n,set(),key+10000)
        cost = dict(word_draws=draws,deck_draws=d)
    a = Random(key+20000).randrange(len(D))
    require(len(W)==len(set(W)) and len(D)==4*n and 6<=k<=8,"menu")
    return W,D,k,a,cost


def panel():
    for name,num in (("new",180),("pairs",96),("sparse",180),("ports",24)):
        for i in range(num):
            yield name,i,world(name,i)
