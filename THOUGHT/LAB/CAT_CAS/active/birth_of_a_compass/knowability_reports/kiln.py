"""Generate and materialize experiments supported by earlier observations.

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
"""
from functools import lru_cache
from itertools import combinations


@lru_cache(None)
def library(d):
    # Each function occurs once, indexed by its essential support and table.
    rules = [(0,0,0,0),(0,0,0,15)]
    for i in range(2*d):
        rules.extend((1<<i,i,i,t) for t in (1,8))
    for i,j in combinations(range(2*d),2):
        rules.extend(((1<<i)|(1<<j),i,j,t) for t in range(16)
                     if t not in (0,15,3,12,5,10))
    rows = []
    for x in range(1<<(2*d)):
        mask = 0
        for k,(_,i,j,t) in enumerate(rules):
            if (t >> (((x>>i)&1)+2*((x>>j)&1))) & 1:
                mask |= 1<<k
        rows.append(mask)
    return tuple(s for s,*_ in rules),tuple(rows)


class Belief:
    def __init__(self,d,prior):
        self.d = d
        self.ids,self.rows = library(d)
        self.active = [(1<<len(self.ids))-1]*d
        self.extra = [sum(1<<i for i,s in enumerate(self.ids) if s in old)
                      for old in (prior if len(prior)==d else [[]]*d)]
        self.exceptions = {}

    def inspect(self,a,b):
        if (a,b) in self.exceptions:
            return self.exceptions[a,b],0
        yes = self.rows[a | b<<self.d]
        y = score = 0
        for i,v in enumerate(self.active):
            left = yes & v
            if left==v:
                y |= 1<<i
            elif left:
                right = v ^ left
                boost = self.extra[i]
                score += min(left.bit_count()+7*(left & boost).bit_count(),
                             right.bit_count()+7*(right & boost).bit_count())
        return y if not score else None,score

    def observe(self,a,b,y,local):
        if local:
            self.exceptions[a,b] = y
            return
        mask = self.rows[a | b<<self.d]
        for i in range(self.d):
            self.active[i] &= mask if y>>i & 1 else ~mask
            if not self.active[i]:
                raise ValueError('contradiction')

    def export(self):
        return [sorted({s for i,s in enumerate(self.ids) if v>>i & 1})
                for v in self.active]


def plan(held,belief,mode):
    order = list(held)
    known = set(order)
    parents = {}
    checked = {}
    best = 0
    challenge = None
    while True:
        start = len(order)
        for a in order[:start]:
            for b in order[:start]:
                if (a,b) in checked:
                    continue
                y,s = belief.inspect(a,b)
                checked[a,b] = y
                if y is None:
                    if s>best and (mode!='first' or not best):
                        best = s
                        challenge = a,b
                elif y not in known:
                    parents[y] = (a,b)
                    known.add(y)
                    order.append(y)
        if mode=='local' or len(order)==start:
            return challenge,parents,checked


def learn(d,stock,mix,mode,prior,erase=-1):
    belief = Belief(d,[] if mode=='cold' else prior)
    held = {v:i for i,v in enumerate(stock)}
    route = {}
    log = []
    scans = reads = 0

    def produce(a,b,y=None):
        nonlocal reads
        handle,reply = mix(held[a],held[b],y is None)
        if y is None:
            y = reply
            belief.observe(a,b,y,reads==erase)
            reads += 1
            read = 1
        else:
            assert reply is None
            read = 0
        log.append([a,b,y,read])
        if y not in held:
            route[y] = [a,b,y]
            held[y] = handle

    def acquire(v):
        if v not in held:
            a,b = parents[v]
            acquire(a)
            acquire(b)
            produce(a,b,v)

    while True:
        pair,parents,chart = plan(held,belief,mode)
        scans += len(chart)
        if pair is None:
            if mode=='local' and parents:
                acquire(next(iter(parents)))
                continue
            for v,(a,b) in parents.items():
                route[v] = [a,b,v]
            break
        a,b = pair
        acquire(a)
        acquire(b)
        produce(a,b)
    order = list(stock)+list(route)
    sheet = [[chart[a,b] for b in order] for a in order]
    return dict(trace=log,program=list(route.values()),sheet=sheet,scans=scans,
                survivors=[u.bit_count() for u in belief.active]),belief.export()
