"""Verify the physical kernel and all action outcomes without consuming the inverse table as truth.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from functools import lru_cache,reduce
from itertools import combinations
from math import comb
from operator import xor

import numpy as np

from apparatus import check,ORDERS,order


def image(columns,mask):
    return reduce(xor,(columns[j] for j in range(len(columns)) if (mask>>j)&1),0)


def kernel(columns):
    # Independent low pivot elimination. Retain the full kernel
    # (at most 64 elements on these fixtures) and all its weights.
    pivots = {}
    silent = [0]
    for i,v in enumerate(columns):
        w = 1<<i
        while v:
            p = v&-v
            if p not in pivots:
                pivots[p] = v,w
                break
            u,z = pivots[p]
            v,w = v^u,w^z
        if not v:
            silent += [s^w for s in silent]
    check(len(set(silent))==len(silent)==1<<(len(columns)-len(pivots))
          and len(silent)>1 and all(not image(columns,t) and t.bit_count()>10
                                    for t in silent[1:]),"Failed minimum distance")
    return silent


@lru_cache(None)
def streams(m):
    i,j = 3*comb(m,2)//5,comb(m,3)//7
    rows = []
    for k,n,key in ((2,i,0),(3,j,0x7f4a7c15)):
        modes = []
        for choice in range(9):
            table = set(order(m,k,choice,n,key))
            check(len(table)==n and all(len(set(t))==k and tuple(sorted(t))==t
                        and 0<=t[0]<=t[-1]<m for t in table),"Damaged order")
            modes.append(table)
        rows.append(modes)
    return rows


def physical(fixture):
    bank = fixture["bank"]
    m = len(bank)
    silent = kernel(bank)
    L,R = streams(m)
    # Check every possible five-tap target, including those absent
    # from the realized draws. Any hit must be its unique decomposition
    # as a set of five taps, though many different splits can find it.
    atoms = sorted(set().union(*fixture["pools"]))
    outcomes = {}
    for target in atoms:
        positions = tuple(j for j in range(m) if target>>j&1)
        check(len(positions)==5 and all((z^target).bit_count()>5 for z in silent[1:]),
              "Non-unique minimum")
        splits = [(pair,tuple(v for v in positions if v not in pair))
                  for pair in combinations(positions,2)]
        matches = [int(any(pair in L[a] and triple in R[b] for pair,triple in splits))
                   for a,b in ORDERS]
        outcomes[target] = sum(v<<i for i,v in enumerate(matches))
    check(outcomes==fixture["mapping"],"Different five-tap outcomes")
    # Real physical lookups on one deterministically chosen member per
    # order, without using the witness to narrow either input stream.
    pairs = [{bank[i]^bank[j] for i,j in table} for table in L]
    triples = [[bank[i]^bank[j]^bank[k] for i,j,k in table] for table in R]
    for h,(a,b) in enumerate(ORDERS):
        target = atoms[(17*h+fixture["seed"])%len(atoms)]
        t = image(bank,target)
        answers = [(t^v) in pairs[a] for v in triples[b]]
        check(any(answers)==bool(outcomes[target]>>h&1),"Physical mismatch")
    counts = np.array([[sum(outcomes[t]>>j&1 for t in pool) for j in range(65)]
                       for pool in fixture["pools"]])
    rates = counts/np.array([len(p) for p in fixture["pools"]])[:,None]
    check([outcomes[x] for x in fixture["placements"]]==fixture["rows"] and
          all(x in fixture["pools"][s] for x,s in
              zip(fixture["placements"],fixture["state"],strict=True)),"Altered exposure")
    return rates,dict(atoms=len(atoms),minimum_distance=min(v.bit_count() for v in silent[1:]),
                      silent=len(silent),orders=len(ORDERS),records=len(L[0]),probes=len(R[0]))
