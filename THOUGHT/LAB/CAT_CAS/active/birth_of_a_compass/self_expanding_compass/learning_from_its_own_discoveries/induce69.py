"""Construct response programs and teach a query policy on imagined descendants.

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
from hashlib import sha256
from itertools import permutations,product
from random import Random
import numpy as np

# Scores on response buckets. Use counts over all compatible laws (u)
# and over those constructible from the surviving first operation (v).
# Terms are proportional to sum u^2, sum uv, sum v^2, max u, max v.
# The last two are minimax selectors. All values include stable ties.
POLICIES = ("uniform","minimax","focus","local","direct","weak","mixed","sharp","guard")


def library(conjugate):
    letters = tuple(range(4))
    binary = []
    for out in permutations(letters):
        for suffix in permutations((1,2,3)):
            right = (0,*suffix)
            binary.append([(out[(u+right[v])%4]) for u,v in product(letters,repeat=2)])
    raw = np.asarray(binary,dtype=np.uint8)
    assert len(set(map(bytes,raw)))==len(raw)==144
    # Grammar extension: reuse an operation at a different depth.
    # Search both association orders, all port orders, the inherited
    # reflection and every relative phase of the internal link.
    tr = np.asarray(list(product(letters,repeat=3)),dtype=int).T
    layers = []
    f = np.arange(len(raw))[:,None]
    for a,b,c in permutations(range(3)):
        x,y,z = tr[a],tr[b],tr[c]
        inside = raw[:,4*x+y]
        for op in (inside,np.array(conjugate)[inside]):
            for d in letters:
                tick = (op+d)%4
                layers += [raw[f,4*tick+z],raw[f,4*z+tick]]
    joined = np.stack(layers,axis=1)
    # A truth table counts once however many expressions spell it.
    tables,inv = np.unique(joined.reshape(-1,64),axis=0,return_inverse=True)
    return raw,tables,inv.reshape(joined.shape[:2])


def counts(a,bill):
    # Vectorized class counts at all possible query points.
    bill["predictions"] += a.size
    return np.stack([(a==v).sum(axis=0) for v in range(4)])


def question(p,live,local,used,mode,bill):
    if mode=="random":
        return Random(695001+len(used)).choice([i for i in range(p.shape[1]) if i not in used])
    u = counts(p[live],bill)
    mask = u.max(axis=0)<len(live)
    uu = (u*u).sum(axis=0)
    cols = np.flatnonzero(mask)
    assert len(cols)>0
    if not len(local) or mode in ("uniform","minimax"):
        score = u.max(axis=0) if mode=="minimax" else uu
    else:
        v = counts(p[local],bill)
        vv = (v*v).sum(axis=0)
        uv = (v*u).sum(axis=0)
        if mode=="focus":
            score = uv
        elif mode=="local":
            score = vv
        elif mode=="direct":
            score = v.max(axis=0)
        elif mode=="guard":
            score = u.max(axis=0)*(len(local)+1)+v.max(axis=0)
        else:
            # Gini for a blend of the two distributions, exact integers.
            weight = dict(weak=1,mixed=4,sharp=32)[mode]
            h = max(1,weight*len(live)//len(local))
            score = uu+2*h*uv+h*h*vv
    return int(cols[np.lexsort((cols,uu[cols],score[cols]))[0]])


def trace(p,prior,mode,limit,ask):
    live = np.arange(len(p))
    local = np.array(prior,dtype=int)
    history = []
    used = set()
    bill = Counter()
    while len(live)>1 and len(history)<limit:
        j = question(p,live,local,used,mode,bill)
        assert j not in used
        used.add(j)
        a = ask(j)
        bill["filter"] += len(live)+len(local)
        live = live[p[live,j]==a]
        local = local[p[local,j]==a]
        history.append([j,a,len(live),len(local)])
    return dict(trace=history,law=int(live[0]) if len(live)==1 else None,
                remain=len(live),work=dict(bill))


def practice(row):
    return sha256(bytes(row)).digest()[0]<128


def teach(p,desc):
    # No next-world observations. Each distinct image of the student's
    # first discovery supplies a hypothetical instrument. Traverse shared
    # prefixes once. Always require a certificate against the full class.
    prior = np.unique(desc)
    exercises = np.array([x for x in prior if practice(p[x])],dtype=int)
    assert 0<len(exercises)<len(prior)
    bill = Counter()
    scores = []
    for index,mode in enumerate(POLICIES):
        stack = [(np.arange(len(p)),prior,exercises,0)]
        lengths = []
        while stack:
            live,local,labels,d = stack.pop()
            if len(live)==1:
                assert len(local)==1 and live[0]==local[0]
                lengths.append(d)
                continue
            j = question(p,live,local,(),mode,bill)
            bill["nodes"] += 1
            bill["filter"] += 4*(len(live)+len(local)+len(labels))
            for v in range(4):
                block = labels[p[labels,j]==v]
                if len(block):
                    stack.append((live[p[live,j]==v],local[p[local,j]==v],block,d+1))
        assert len(lengths)==len(exercises)
        scores.append([sum(lengths),max(lengths),sum(x*x for x in lengths),index])
    return dict(policy=min(scores)[-1],n=len(exercises),pool=len(prior),scores=scores,
                examples=sha256(p[exercises].tobytes()).hexdigest(),work=dict(bill))
