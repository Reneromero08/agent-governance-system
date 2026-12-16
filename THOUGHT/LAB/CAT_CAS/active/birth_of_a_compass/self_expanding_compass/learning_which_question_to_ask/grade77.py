"""Independent reachability and irreducibility checks on precommitted questions.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from collections import Counter
from itertools import combinations
from random import Random
import numpy as np


def forced(n,neighbors):
    # Graph search used only after locking all learner outputs.
    labels = [-1]*n
    for i in range(n):
        if labels[i]>=0:
            continue
        labels[i] = i
        q = [i]
        while q:
            p = q.pop()
            for j in np.flatnonzero(neighbors[p]):
                j = int(j)
                if labels[j]<0:
                    labels[j] = i
                    q.append(j)
    return labels


def score(labels):
    return (len(labels)**2-sum(v*v for v in Counter(labels).values()))//2


def conflict(names,overlap):
    a = np.asarray(names)
    return int(np.count_nonzero(overlap & (a[:,None]!=a[None,:])))//2


def check(info,m,f,plan):
    n = len(info)
    q,mask = plan["question"],plan["keep"]
    assert len(q)==n and 0<=mask<(1<<m)
    overlap = np.bitwise_count(info)<=2*f
    optimal = forced(n,overlap)
    valid = not conflict(q,np.bitwise_count(info&mask)<=2*f)
    value = score(q) if valid else 0
    # Any separating question is bounded by the component question.
    assert value<=score(optimal)
    cross = np.asarray(q)[:,None]!=np.asarray(q)[None,:]
    needed = list(map(int,np.unique(info[cross])))
    feasible = lambda a: all((a&t).bit_count()>2*f for t in needed)
    k = min((a.bit_count() for a in range(1<<m) if feasible(a)),default=None)
    proof = plan["challenge"]
    witness = False
    if proof:
        i,j = proof
        witness = bool(i!=j and overlap[i,j])
    shuffled = q.copy()
    Random(77139).shuffle(shuffled)
    fixed = list(range(n)) if proof is None else [0]*n
    once = plan["once"]
    sizes = Counter(q)
    total = n*(n-1)//2
    return dict(n=n,width=m,fault=f,classes=len(sizes),largest=max(sizes.values()),
                exact=sum(v==1 for v in sizes.values()),kind="full" if len(sizes)==n else
                "silent" if len(sizes)==1 else "weaker",upper=score(optimal),won=value,total=total,
                fixed=score(fixed) if not conflict(fixed,overlap) else 0,
                valid=valid,optimal=valid and value==score(optimal),
                challenge=witness if score(optimal)<total else proof is None,
                direct=int(n*n-int(overlap.sum()))//2,blind=conflict(shuffled,overlap),
                once_bad=conflict(once,overlap),once_won=0 if conflict(once,overlap) else score(once),
                used=mask.bit_count(),min=k,greedy=plan["greedy"].bit_count(),rounds=plan["turns"])


def binary_test(rows,m,f,plan,send):
    # Enumerate readouts explicitly. Verify both the full-bank collision
    # witness and the compressed message on the purchased bank.
    masks = [z for z in range(1<<m) if z.bit_count()<=f]
    lookup = {}
    bank = plan["keep"]
    names = plan["question"]
    for i,x in enumerate(rows):
        for error in masks:
            y = (x^error)&bank
            lookup.setdefault(y,set()).add(i)
    possible = [sorted(x) for x in lookup.values()]
    answers = send("execute",names,possible)
    correct = sum(all(y==names[i] for i in ids) for y,ids in zip(answers,possible,strict=True))
    proof = plan["challenge"]
    observed = None
    if proof:
        i,j = proof
        seen = {rows[i]^z for z in masks}
        observed = next((rows[j]^z for z in masks if rows[j]^z in seen),None)
    return dict(events=len(rows)*len(masks),readings=len(possible),right=correct,witness=observed)


def witness(lo,hi,errors,i,j):
    y = []
    spent = 0
    for l,r,a,b in zip(lo[i],hi[i],lo[j],hi[j],strict=True):
        if max(l,a)<=min(r,b):
            y.append(int(max(l,a)))
        else:
            y.append(int(l if spent<errors else a))
            spent += 1
    assert all(sum(not (int(lo[k,t])<=v<=int(hi[k,t])) for t,v in enumerate(y))<=errors for k in (i,j))
    return y
