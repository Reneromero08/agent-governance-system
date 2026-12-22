"""Compiler interface. Only a four-bit address histogram can enter a revision.

FRAME: readout
OFF-FRAME: prediction from distributed aggregate measurements of archived bits
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_latticework.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use the consequences of an invented measurement to construct another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with anonymous data sources
"""
from fractions import Fraction

import numpy as np

MODES = ('live','pooled','tree','shared','suffix','constant')
DEPTH = dict(zip(MODES,(8,8,4,8,4,0),strict=True))


def rate(p,n):
    return np.divide(p,n,out=np.zeros_like(p,dtype=float),where=n>0)


def intervals(children):
    # Sort by exact rate. At a fixed order every candidate interval is
    # represented by the difference of two cumulative sums.
    children.sort()
    m = len(children)
    if m<=16:
        return list(enumerate(c[1] for c in children))
    hist = np.array([[0,0]]+[list(c[2:]) for c in children]).cumsum(0)
    n,p = (hist[None,:,:]-hist[:,None,:]).transpose(2,0,1)
    costs = np.where(n>0,p-rate(p*p,n),np.inf)
    risk = np.full(m+1,np.inf)
    risk[0] = 0
    cuts = []
    for _ in range(16):
        trials = risk[:,None]+costs
        best = np.round(trials,10).argmin(0)
        risk = trials[best,np.arange(m+1)]
        cuts.append(best)
    groups = []
    for index in reversed(range(16)):
        start = cuts[index][m]
        assert start<m
        groups.extend((index,c[1]) for c in children[start:m])
        m = start
    assert m==0
    return groups


def compile_layer(table,mode,t):
    if mode=='suffix':
        return [[12+t,2*s,2*s+1] if s<2**t else [0,0,0] for s in range(16)]
    n,p = table.sum(-1),table[...,1]
    # Compare the same candidate predictive law on two distinct sources.
    nn,pp = n.sum(0),p.sum(0)
    parent = rate(pp.sum(2),nn.sum(2))[:,:,None]
    child = rate(pp,nn)
    gains = ((parent-child)*(n*(parent+child)-2*p)).sum(-1)
    pooled = mode!='live'
    score = gains.sum(0) if pooled else gains.min(0)
    eligible = np.all(nn>0,axis=2)
    score = np.where(eligible,score,0.)
    if mode=='shared':
        j = int(np.round(score.sum(0),10).argmax())
        bits = np.full(16,j)
        split = eligible[:,j]
    else:
        rounded = np.round(score,10)
        bits = rounded.argmax(1)
        split = rounded.max(1)>0
    children = []
    layer = [[0,0,0] for _ in range(16)]
    for s,j in enumerate(bits):
        layer[s][0] = int(j) if split[s] else 0
        for b in range(2 if split[s] else 1):
            size = int(nn[s,j,b] if split[s] else nn[s,j].sum())
            yes = int(pp[s,j,b] if split[s] else pp[s,j].sum())
            if size:
                children.append((Fraction(yes,size),(s,b),size,yes))
    for idx,(s,b) in intervals(children):
        layer[s][1+b] = idx
        if not split[s]:
            layer[s][2] = idx
    return layer


def terminal(table):
    sums = table[:,:,0].sum((0,2))
    return [round(Fraction(4096*(int(y)+1),int(x+y)+2)) for x,y in sums]


def learn(mode,measure):
    layers = []
    for t in range(DEPTH[mode]+1):
        table = measure(layers[-1] if layers else None)
        if t==DEPTH[mode]:
            return dict(layers=layers,forecast=terminal(table))
        layers.append(compile_layer(table,mode,t))
    raise AssertionError(mode)
