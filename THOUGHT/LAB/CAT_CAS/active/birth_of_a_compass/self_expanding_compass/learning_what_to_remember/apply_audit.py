"""Conditional inference under the learned requirements for individual edges.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from collections import deque
from itertools import product
from random import Random
from evidence import check,ident
from guards import apply_guards
from inference import derive


def acquire(n,cap,ask,seed,prior,edit,style='learned'):
    allow,flags = apply_guards(n,prior,edit[:-1],cap,ask,style)
    raw = tuple(prior[:8])
    schedule = list(product(range(n),repeat=2))
    Random(seed+1111).shuffle(schedule)
    if edit[-1]:
        schedule.sort(key=lambda q:(int(q[0]==q[1]) if edit[-1]==1 else
                                    int(q[0]!=q[1]) if edit[-1]==2 else q[0]))
    values,paid,parent = {},[],{}
    considered = withheld = 0
    for i,j in schedule:
        if len(paid)+len(flags)>=cap:
            break
        if (i,j) in values:
            continue
        outcome = ask(i,j)
        paid.append((i,j,outcome))
        values[i,j] = outcome
        more = deque([(i,j,outcome)])
        while more:
            x,y,value = more.popleft()
            for a,b,z in derive(raw,n,x,y,value):
                if (x,y)==(a,b):
                    continue
                check(z==value,'Unsupported implication')
                considered += 1
                if not allow(x,y,value,a,b):
                    withheld += 1
                    continue
                if (a,b) in values:
                    check(values[a,b]==z,'A guarded implication failed')
                else:
                    values[a,b] = z
                    parent[a,b] = (x,y)
                    more.append((a,b,z))
    known,win,direct = [0]*n,[0]*n,[0]*n
    for (i,j),value in values.items():
        known[i] |= 1<<j
        win[i] |= value<<j
    for i,j,_ in paid:
        direct[i] |= 1<<j
    return dict(known=known,positive=win,measured=direct,proofs=ident(sorted(parent.items())),
                sensor=[list(k)+[v] for k,v in sorted(flags.items())],withheld=withheld,
                attempted=considered,paid=len(paid)+len(flags),derived=len(parent),
                unread=n*n-len(values),trace=ident(paid))
