"""Independently compute whether a single three-input question could settle the disagreement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations

import numpy as np

from revision import check,groups
from panels_inquiry import ODD


def possibilities(w,chosen):
    # Recover bits from the two physical deck types without calling the
    # compiler. Test each essential table on all triples independently.
    negative = set(ODD[1:])
    raw = np.array([[x in negative for x in col] for col in w.decks],dtype=np.uint8)
    g = {f:i for i,v in enumerate(groups()) for f in v}
    tables = [f for f in range(128) if all(any((f>>x&1)!=(f>>(x^bit)&1)
              for x in range(8)) for bit in (1,2,4))]
    check(set(g)==set(tables),"Missing truth table")
    maps = np.array([[t>>j&1 for j in range(8)] for t in tables],dtype=np.uint8)
    order,columns = [],[]
    for triple in combinations(range(len(raw)),3):
        values = np.array([1,2,4])@raw[list(triple)]
        columns.append(maps[:,values])
        order.extend((g[t],t,*triple) for t in tables)
    bits = np.vstack(columns)
    valid = np.flatnonzero((bits!=bits[:,:1]).any(axis=1))
    mask = np.isin(np.array([g[t] for t in tables]*len(columns)),chosen)
    # The first choice maximizes separated pairs with the same
    # context and different required answers. Waiting breaks ties by
    # order. The constructed question is first in this experiment.
    i,j = np.array([(a,b) for a,b in combinations(range(len(w.roles)),2)
                    if w.roles[a][0]==w.roles[b][0] and w.roles[a]!=w.roles[b]]).T
    source = raw[:,i]!=raw[:,j]
    check(any(np.all(x|y) for x,y in combinations(source,2)),"No fixed solution")
    base = int(source.sum(axis=1).argmax())
    old = source[base]
    splits = bits[:,i]!=bits[:,j]
    lead = splits.sum(axis=1)>=old.sum()
    tied = np.flatnonzero(lead)
    success = np.ones(len(order),dtype=bool)
    for v in (0,1):
        # The new column may be chosen second even where it loses
        # the first turn. Check each reply separately.
        pending = ~old & (raw[base,i]==v)
        if not source[:,pending].all(axis=1).any():
            success[~lead] &= splits[~lead][:,pending].all(axis=1)
        residual = (~splits[tied]) & (bits[tied][:,i]==v)
        resolved = np.zeros(len(tied),dtype=bool)
        for q in source:
            resolved |= ~residual[:,~q].any(axis=1)
        success[tied] &= resolved
    possible = ~success[valid]
    relevant = mask[valid]
    return {order[a]:int(not success[a]) for a in valid},dict(
           all=len(valid),learned=int(relevant.sum()),best=int(possible.sum()),
           within=int((possible & relevant).sum()))
