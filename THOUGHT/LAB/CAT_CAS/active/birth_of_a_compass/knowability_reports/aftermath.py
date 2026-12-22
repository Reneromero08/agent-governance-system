"""Induce a continuation cost expression from a sealed observer history.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from fractions import Fraction
from functools import lru_cache
from math import fsum
import numpy as np

from active_reads import Observer,bits

FITS = ('live','erased','size','shuffled')


def features(z):
    n = len(z)
    # Run lengths of equal readings per column, with explicit column boundaries.
    a = np.sort(z,axis=0).T
    starts = np.ones(a.shape,dtype=bool)
    starts[:,1:] = a[:,1:]!=a[:,:-1]
    ix = np.flatnonzero(starts)
    sizes = np.diff(ix,append=a.size)
    counts = starts.sum(axis=1)
    off = np.cumsum(counts)-counts
    singles = np.add.reduceat((sizes==1).astype(np.int64),off)
    pairs = np.add.reduceat(sizes*(sizes-1),off)
    return [n]+[int(v) for c in (counts,singles,pairs) for v in (c.min(),c.sum(),c.max())]


def history(trials,m):
    rows = []
    for k in sorted(trials):
        for r in trials[k]:
            trace = r['live']['trace']
            missed = r['live']['answer'] is None
            z = m
            for depth,(q,y,n) in enumerate(trace,1):
                z = z[z[:,q]==y]
                assert len(z)==n
                if n>1 and depth<8:
                    rows.append((features(z),(9 if missed else len(trace))-depth,missed))
            assert (len(z)>1)==missed
    return rows


def expr(x,y,depth=0):
    n,b = len(y),sum(y)
    gain = Fraction(0)
    if depth<4 and n>=12:
        for j,col in enumerate(zip(*x)):
            ids = sorted(range(n),key=col.__getitem__)
            left = 0
            for r,i in enumerate(ids,1):
                left += y[i]
                if r<6 or n-r<6 or col[i]==col[ids[r]]:
                    continue
                d = Fraction((left*n-b*r)**2,n*r*(n-r))
                if d>gain:
                    gain = d
                    cut = (j,col[i],ids[:r],ids[r:])
    if not gain:
        return [b,n]
    j,t,l,r = cut
    def child(ids):
        return expr([x[i] for i in ids],[y[i] for i in ids],depth+1)
    return [j,t,child(l),child(r)]


def fit(rows):
    rules = {}
    for a in FITS:
        x,y,_ = zip(*(r for r in rows if a!='erased' or not r[2]))
        y = list(y)
        if a=='size':
            x = [t[:1] for t in x]
        if a=='shuffled':
            rng = np.random.default_rng(130240)
            bins = [t[0].bit_length()-1 for t in x]
            for k in sorted(set(bins)):
                ids = [i for i,v in enumerate(bins) if v==k]
                for i,label in zip(ids,rng.permutation([y[i] for i in ids])):
                    y[i] = int(label)
        rules[a] = expr(x,y)
    return rules


def value(tree,f):
    while len(tree)>2:
        j,t,l,r = tree
        tree = l if f[j]<=t else r
    return tree[0]/tree[1]


def nodes(tree):
    return 1 if len(tree)==2 else 1+nodes(tree[2])+nodes(tree[3])


def structural(tree):
    return len(tree)>2 and (tree[0]>0 or structural(tree[2]) or structural(tree[3]))


class Pupil(Observer):
    def __init__(self,m,rules):
        super().__init__(m)
        self.rules = rules

        @lru_cache(maxsize=65536)
        def describe(raw):
            return features(m[np.frombuffer(raw,dtype=np.int32)])
        self.describe = describe

    def choose(self,ids,used,rule):
        if rule in ('parent','collision','minimax','entropy'):
            return super().choose(ids,used,'live' if rule=='parent' else rule)
        key = ('induced',rule,ids.tobytes(),tuple(sorted(used)))
        if key in self.cache:
            return self.cache[key]
        z = self.m[ids]
        def score(q):
            col = z[:,q]
            counts = np.bincount(col)
            h = bits(len(ids),counts)
            if rule=='single':
                return int((counts==1).sum()),h
            ordered = ids[col.argsort(kind='stable')].astype(np.int32)
            loss = []
            pos = 0
            for n in counts[counts>0].tolist():
                if n>1:
                    if rule=='size':
                        f = [n]
                    else:
                        f = self.describe(ordered[pos:pos+n].tobytes())
                    loss.append(f[7] if rule=='project' else n*value(self.rules[rule],f))
                pos += n
            assert pos==len(ids)
            return -round(fsum(loss),8),h
        q = max((i for i in range(z.shape[1]) if i not in used),key=score)
        self.cache[key] = q
        return q
