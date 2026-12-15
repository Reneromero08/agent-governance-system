"""Build new contacts against *all* remaining pair and phase explanations.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from collections import Counter
from itertools import permutations
import numpy as np


def unresolved(R,shift,need,bill):
    # An explanation of an ambiguous pair includes a relative offset.
    # A difference from that offset buys one unit of separation.
    i,j = np.triu_indices(len(R),1)
    out = []
    for k in range(4 if shift else 1):
        d = need-np.sum((R[i]-R[j])%4!=k,axis=1)
        bill["base"] += len(i)*R.shape[1]
        ix = np.flatnonzero(d>0)
        out.append(np.column_stack((i[ix],j[ix],np.full(len(ix),k),d[ix])))
    return np.concatenate(out)


def design(task,prediction,control=False):
    X = np.asarray(task["sites"],dtype=np.int16)
    start = np.asarray(task["base"],dtype=np.int16)
    n,a = X.shape[1],task["arity"]
    bill = Counter()
    pairs = unresolved(start,task["rotate"],task["distance"],bill)
    first = pairs[:1].tolist()
    deficits = [int(pairs[:,3].sum())]
    actions = []
    if len(pairs) and prediction is not None:
        # Generate all ordered connections. A physical support can only
        # be used once. Score how much each decreases the *total* debt.
        wires = np.array(list(permutations(range(n),a)),dtype=int)
        supports = np.sort(wires,axis=1)
        v = np.zeros((len(X),len(wires)),dtype=np.int16)
        for column in wires.T:
            v = 4*v+X[:,column]
        vals = np.asarray(prediction,dtype=np.int16)[v]
        bill["contacts"] = len(wires)
        bill["wire_slots"] = int(v.size*a)
        bill["predictions"] = int(v.size)
        for _ in range(task["limit"]):
            if not len(pairs) or not len(wires):
                break
            i,j,k,d = pairs.T
            split = ((vals[i]-vals[j])%4)!=k[:,None]
            bill["tests"] += split.size
            best = 0 if control else int(np.argmax(split.sum(axis=0)))
            if not control and not split[:,best].any():
                break
            d -= split[:,best]
            pairs = pairs[d>0]
            deficits.append(int(pairs[:,3].sum()))
            actions.append(wires[best].tolist())
            left = np.any(supports!=supports[best],axis=1)
            supports,wires,vals = supports[left],wires[left],vals[:,left]
    return dict(witness=first,debt=deficits,actions=actions,cost=dict(bill),ok=int(not len(pairs)))
