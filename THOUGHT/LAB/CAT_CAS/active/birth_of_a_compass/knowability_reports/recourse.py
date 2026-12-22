"""Induce substitutions by challenging only the current policy. No grader access.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_recourse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover and reuse certified substitutions of the observer's own experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from hashlib import sha256
import numpy as np

from active_reads import bits
from aftermath import Pupil

LITS = [(i,j,op) for i,j in combinations(range(5),2) for op in '=<>']


def holds(rule,x):
    for lit in rule:
        i,j,op = LITS[lit]
        if not (x[i]==x[j] if op=='=' else x[i]<x[j] if op=='<' else x[i]>x[j]):
            return False
    return True


def strict(u,v):
    # Each new answer must replay the old one, and not vice versa.
    back,forward = {},{}
    adds = False
    for a,b in zip(u,v):
        if back.setdefault(b,a)!=a:
            return False
        if forward.setdefault(a,b)!=b:
            adds = True
    return adds


def parts(n):
    if n==1:
        yield (0,)
        return
    for p in parts(n-1):
        for i in range(max(p)+2):
            yield p+(i,)


@lru_cache(None)
def lab():
    tally = Counter()
    for n in range(1,7):
        for a,b in product(parts(n),repeat=2):
            x = (1,n,len(set(a)),len(set(b)),len(set(zip(a,b))))
            tally[x,strict(a,b)] += 1
    return sorted(tally.items())


@lru_cache(None)
def mask(rule):
    return sum(1<<i for i,((x,_),_) in enumerate(lab()) if holds(rule,x))


@lru_cache(None)
def invent(x):
    choices = []
    for size in (1,2):
        for t in combinations(range(len(LITS)),size):
            if not holds(t,x):
                continue
            positive = 0
            for (f,safe),weight in lab():
                if holds(t,f):
                    if not safe:
                        break
                    positive += weight
            else:
                if positive:
                    cost = size+sum(LITS[i][1]==4 for i in t)
                    choices.append((cost,-positive,t))
    return min(choices)[2] if choices else ()


class Space:
    def __init__(self,m,tree):
        self.m = m
        self.parent = Pupil(m,{'live':tree})

        @lru_cache(maxsize=4096)
        def alternatives(raw,q):
            z = m[np.frombuffer(raw,dtype=np.int64)]
            u = z[:,q].astype(np.int32)
            a = len(np.unique(u))
            out = []
            for i,v in enumerate(z.T):
                counts = np.bincount(v)
                b = int(np.count_nonzero(counts))
                f = (1,len(z),a,b,len(np.unique(256*u+v)))
                out.append((i,f,bits(len(z),counts)))
            return sorted(out,key=lambda r:(-r[2],r[0]))
        self.alternatives = alternatives


class Researcher:
    def __init__(self,space,book,training=False,block=(),mode='live'):
        self.space,self.book = space,book
        self.training,self.block,self.mode = training,block,mode
        self.steps = []

    def revise(self,ids,used,q):
        raw = ids.tobytes()
        options = [r for r in self.space.alternatives(raw,q) if r[0] not in used]
        matched = False
        if self.mode=='live':
            for i,t in enumerate(self.book):
                match = next((r for r in options if holds(t,r[1])),None)
                if match is not None:
                    matched = True
                    if self.block!='all' and mask(t) not in self.block:
                        return match,i
        if self.mode=='direct' or (self.training and not matched and len(self.book)<12):
            u = self.space.m[ids,q].tolist()
            for r in options:
                if strict(u,self.space.m[ids,r[0]].tolist()):
                    if self.mode=='direct':
                        return r,-1
                    rule = invent(r[1])
                    if not rule:
                        return None
                    assert mask(rule) not in [mask(t) for t in self.book]
                    self.book.append(rule)
                    if self.block!='all' and mask(rule) not in self.block:
                        return r,len(self.book)-1
                    return None
        return None

    def learn(self,read,rule):
        m = self.space.m
        ids = np.arange(len(m),dtype=np.int64)
        trace,used = [],set()
        for _ in range(8):
            if len(ids)==1:
                break
            policy = self.mode if self.mode in ('entropy','collision') else 'live'
            q = self.space.parent.choose(ids,used,policy)
            original = q
            moves = []
            count = len(self.book)
            if self.mode=='filter' and np.ptp(m[ids,q])==0:
                q = self.space.parent.choose(ids,used,'entropy')
            if self.mode in ('live','direct'):
                while True:
                    result = self.revise(ids,used,q)
                    if result is None:
                        break
                    (r,f,_),which = result
                    assert strict(m[ids,q].tolist(),m[ids,r].tolist()) and r!=q
                    moves.append([which,q,r,list(f)])
                    q = r
            assert q not in used
            used.add(q)
            y = read(q)
            ids = ids[m[ids,q]==y]
            assert len(ids)
            trace.append([q,y,len(ids)])
            self.steps.append([original,moves,count,len(self.book),sha256(ids.tobytes()).hexdigest()])
        return dict(trace=trace,answer=int(ids[0]) if len(ids)==1 else None,steps=self.steps)
