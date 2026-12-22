"""Propose compound experiments directly from remaining rival assignments.

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_spool.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
"""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from random import Random
import numpy as np


def linear(c, r):
    return sum(a*b for a,b in zip(c,r,strict=True))


def project(rows):
    ids = [i for i,col in enumerate(zip(*rows)) if min(col)<max(col)]
    return tuple(tuple(r[i] for i in ids) for r in rows),ids


def rng(rows):
    return Random(sha256(json.dumps(rows,separators=(',',':')).encode()).digest())


def candidates(rows):
    k = len(rows[0])
    if k<=4:
        pool = product(range(-2,3),repeat=k)
    else:
        r = rng(rows)
        pool = [tuple(int(i==t)+2*int(j==t) for t in range(k))
                for i in range(k) for j in range(-1,k) if i!=j]
        pool.extend(tuple(r.randint(-2,2) for _ in range(k)) for _ in range(96))
    canon = set()
    for word in pool:
        first = next((x for x in word if x),0)
        if first:
            canon.add(word if first>0 else tuple(-x for x in word))
    return sorted(canon)


def bins(y):
    delta = y-y.min(axis=1,keepdims=True)
    width = int(delta.max())+1
    flat = delta + width*np.arange(len(y))[:,None]
    return np.bincount(flat.ravel(),minlength=width*len(y)).reshape(len(y),width)


@lru_cache(maxsize=128)
def alternatives(rows):
    options = candidates(rows)
    y = np.array(options,dtype=int) @ np.array(rows,dtype=int).T
    good = np.flatnonzero(np.ptp(y,axis=1))
    y = y[good]
    counts = bins(y)
    score = (counts**2).sum(1)
    return [options[i] for i in good], y, counts, score


@lru_cache(maxsize=8192)
def look(rows):
    options,y,counts,score = alternatives(rows)
    effort = len(options)
    choices = []
    for i in np.argsort(score,kind='stable')[:8]:
        total = 0
        for v in np.unique(y[i]):
            group = tuple(rows[j] for j in np.flatnonzero(y[i]==v))
            if len(group)==1:
                total += 1
            else:
                menu,_,_,s = alternatives(project(group)[0])
                total += int(s.min())
                effort += len(menu)
        choices.append((total,-int((counts[i]==1).sum()),int(score[i]),options[i]))
    return min(choices)[-1],effort


def strategy(states, mode):
    rows, ids = project(states)
    k = len(ids)

    def expand(c):
        full = [0]*len(states[0])
        for j,v in zip(ids,c,strict=True):
            full[j] = v
        return full

    if mode in ('single','pack'):
        c = [1]+[0]*(k-1)
        col = {r[0] for r in rows}
        if mode=='pack' and k>1 and max(col)-min(col)==1:
            c[1] = 2
        return [expand(c)],1
    if mode=='live':
        word, effort = look(rows)
        return [expand(word)],effort
    options,y,counts,score = alternatives(rows)
    if mode=='static':
        code = []
        labels = np.zeros(len(rows),dtype=int)
        while len(set(labels))<len(rows):
            cost = sum((bins(y[:,labels==v])**2).sum(1) for v in sorted(set(labels)))
            j = int(cost.argmin())
            assert cost[j]<sum(int((labels==v).sum())**2 for v in set(labels))
            code.append(expand(options[j]))
            _,labels = np.unique(np.stack([labels,y[j]],axis=1),axis=0,return_inverse=True)
        return code,len(options)*len(code)
    if mode=='random':
        # Shuffle the full menu before rejecting constants.
        menus = candidates(rows)
        rng(rows).shuffle(menus)
        legal = set(options)
        return [expand(next(c for c in menus if c in legal))],len(options)
    if mode=='entropy':
        score = np.round((counts*np.log2(np.maximum(1,counts))).sum(1),10)
    else:
        assert mode=='collision'
    return [expand(options[int(score.argmin())])],len(options)
