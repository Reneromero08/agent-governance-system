"""Find a symbol permutation that acts on the public rows and all fault offsets.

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
from collections import defaultdict
from itertools import permutations
import json
import sys


def match(rows,p):
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[tuple(row)].append(i)
    mates = []
    for i,row in enumerate(rows):
        left = groups[tuple(row)]
        right = groups.get(tuple(p[c] for c in row))
        if right is None or len(left)!=len(right):
            return None
        mates.append(right[left.index(i)])
    if not all(mates[mates[i]]==i for i in range(len(rows))):
        raise ValueError("mate")
    return mates


def induce(tables):
    tried = []
    for p in permutations(range(4)):
        # The image of a constant fault must be constant for all clean
        # readings, and a nonzero substitution must stay nonzero.
        action = [{(p[(c+d)%4]-p[c])%4 for c in range(4)} for d in range(4)]
        if not all(len(v)==1 for v in action) or any(p[p[c]]!=c for c in p):
            continue
        offsets = [next(iter(v)) for v in action]
        if sorted(offsets)!=list(range(4)) or offsets[0]!=0:
            raise ValueError("offset")
        mates = [match(rows,p) for rows in tables]
        if None in mates:
            continue
        moved = sum(i!=j for group in mates for i,j in enumerate(group))
        tried.append((moved,p,offsets))
    order = sorted(tried,reverse=True)
    if not order or order[0][0]==0 or len(order)>1 and order[1][0]==order[0][0]:
        raise ValueError("no unique symmetry")
    return dict(replies=order[0][1],offsets=order[0][2],counts=[k[0] for k in order],
                rows=sum(map(len,tables)),symbols=sum(len(v) for table in tables for v in table))


if __name__=="__main__":
    print(json.dumps(induce(json.load(sys.stdin))))
