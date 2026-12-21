"""A persistent observer that programs contacts and synthesizes its own local deductions.

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B audit_shoal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from functools import cache


def masks(s):
    t = s
    while t:
        yield t
        t = (t-1)&s


@cache
def order(m):
    return sorted(range(1,1<<m),key=lambda s:(s.bit_count(),s))


@cache
def inside(s):
    return tuple(masks(s))


def coords(s):
    return [i for i in range(s.bit_length()) if s>>i&1]


def combine(a,b):
    assert a and b and not a&b
    return a|b


class Observer:
    def __init__(self,state=None):
        self.state = state if state is not None else dict(join={},rules={},models={})
        self.cost = Counter()

    def install(self,s):
        if s.bit_count()==1 or str(s) in self.state['join']:
            return
        best = []
        for a in inside(s)[1:]:
            b = s^a
            if a>=b:
                continue
            self.cost['proposals'] += 1
            if all(t.bit_count()==1 or str(t) in self.state['join'] for t in (a,b)):
                best.append((max(a.bit_count(),b.bit_count()),a,b))
        if not best:
            # A sparse objective may skip all its proper subexpressions.
            a = s&-s
            self.install(s^a)
            return self.install(s)
        _,a,b = min(best)
        assert combine(a,b)==s
        self.state['join'][str(s)] = [a,b]
        self.cost['inventions'] += 1

    def fit(self,m,target):
        # Hypothetical single-endpoint challenges. Each installed join is
        # active iff the endpoint belongs to every leaf in the expression.
        weights = {}
        for s in order(m):
            predicted = sum(weights.get(t,0) for t in inside(s)[1:])
            self.cost['challenges'] += 1
            residual = target(s)-predicted
            if residual:
                self.install(s)
                weights[s] = residual
            assert sum(weights.get(t,0) for t in inside(s))==target(s)
        return [list(x) for x in weights.items()]

    def goal(self,m,name,target):
        key = str(m)+'/'+name
        if key not in self.state['models']:
            self.state['models'][key] = self.fit(m,target)
        return self.state['models'][key]

    def project(self,s,known,d):
        k = s.bit_count()
        if str(k) not in self.state['rules']:
            self.state['rules'][str(k)] = [
                self.fit(k,lambda t:int(t==x)) for x in range(1,1<<k)]
            self.cost['new_projectors'] += 1
        rows = self.state['rules'][str(k)]
        parts = coords(s)
        values = [0]+[known[sum(1<<parts[i] for i in coords(t))]
                      for t in range(1,(1<<k)-1)]+[0]
        lo,hi = 0,d
        for row in rows:
            self.cost['constraints'] += 1
            const = sum(values[t]*w for t,w in row)
            assert row[-1][0]==(1<<k)-1 and abs(row[-1][1])==1
            if row[-1][1]>0:
                lo = max(lo,-const)
            else:
                hi = min(hi,const)
        assert lo<=hi
        return lo,hi

    def leaves(self,s):
        if s.bit_count()==1:
            return coords(s)
        a,b = self.state['join'][str(s)]
        return self.leaves(a)+self.leaves(b)

    def decide(self,m,d,name,target,read,reverse=False,cap=None):
        model = self.goal(m,name,target)
        known = {1<<i:d for i in range(m)}
        requested = {s for s,_ in model}
        unasked = {t for s in requested for t in inside(s)}-known.keys()
        ready = {}
        log = []
        while unasked:
            for s in sorted(unasked,key=lambda t:(t.bit_count(),t)):
                if s in ready or not all((s^(1<<i)) in known for i in coords(s)):
                    continue
                lo,hi = self.project(s,known,d)
                if lo==hi:
                    known[s] = lo
                    unasked.remove(s)
                    log.append([s,lo,hi,lo,0])
                else:
                    ready[s] = (lo,hi)
            if not unasked:
                break
            choices = [s for s in ready if cap is None or s.bit_count()<=cap]
            if not choices:
                assert cap is not None
                return None,log,sorted(unasked)
            def priority(s):
                dependencies = sum((s&t)==s for t in requested-known.keys())
                return Fraction(dependencies,d**s.bit_count()),-s
            s = (min if reverse else max)(choices,key=priority)
            lo,hi = ready.pop(s)
            leaves = self.leaves(s)
            assert sorted(leaves)==coords(s)
            y = read(s,leaves)
            assert lo<=y<=hi
            log.append([s,lo,hi,y,len(choices)])
            known[s] = y
            unasked.remove(s)
        return sum(known[s]*w for s,w in model),log,[]
