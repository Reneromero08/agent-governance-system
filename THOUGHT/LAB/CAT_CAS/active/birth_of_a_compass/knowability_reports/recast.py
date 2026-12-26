"""Induce conditional precision experiments from failed substitution on a live batch.

FRAME: readout
OFF-FRAME: exact repair of an observed batch after local CatOS precision export
CARRIER: catalytic_tape
REPRO: bash recast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a false equivalence between failed repairs into a reusable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical software regression, known inputs, no installed edits
"""
from collections import Counter
import numpy as np
import faultline

ARMS = ('learn','cold','shuffle','remove','first','full','linear',
        'halves','halves_rev','ddmin','ddmin_rev','divide','divide_rev')
KNOCK = ARMS[1:5]
LIMIT = 128


def mask(ids):
    return sum(1<<int(i) for i in ids)


def bits(x):
    while x:
        low = x & -x
        yield low.bit_length()-1
        x -= low


class Exhausted(Exception):
    pass


class Search:
    def __init__(self,arm,seed,k,marks,query,rule):
        self.name,self.seed,self.k,self.marks,self.query = arm,seed,k,marks,query
        self.rule = rule
        self.all = (1<<k)-1
        self.best = self.all
        self.paid = {}
        self.events = []

    def ask(self,x):
        assert 0<=x<=self.all
        if x not in self.paid:
            if len(self.paid)>=LIMIT:
                raise Exhausted
            self.paid[x] = self.query(x)
            if not self.paid[x] and x.bit_count()<self.best.bit_count():
                self.best = x
        return self.paid[x]

    def order(self,choices,base):
        failures = self.ask(base)
        priority = Counter()
        if self.name!='cold':
            for r,p in enumerate(self.marks):
                if p is not None and failures & (1<<r):
                    if self.name=='shuffle':
                        p = (p+self.k//2)%self.k
                    priority[p] += 1
        return sorted((i for i in self.permutation if choices & (1<<i)),
                      key=lambda i:-priority[i])

    def induce(self,domain,iteration):
        base,parent = 0,None
        while domain and self.ask(base):
            order = self.order(domain,base)
            lo,hi = 0,len(order)
            assert not base & domain and not self.ask(base|domain)
            while hi-lo>1:
                mid = (lo+hi)//2
                ok = int(not self.ask(base|mask(order[:mid])))
                if faultline.branch(self.rule,[[0],[ok],[1]]):
                    lo = mid
                else:
                    hi = mid
            e = order[lo]
            context = mask(order[:lo])
            pivot = 1<<e
            assert self.ask(base|context) and not self.ask(base|context|pivot)
            alone = self.ask(base|pivot)
            conflict = bool(alone)
            promoted = conflict and self.name!='remove'
            self.events.append(dict(restart=iteration,parent=parent,base=hex(base),domain=hex(domain),
                    context=hex(context),entry=e,conflict=conflict,promoted=promoted,paid=len(self.paid)))
            if not promoted:
                return
            parent = len(self.events)-1
            base |= pivot
            assert context.bit_count()<domain.bit_count()
            domain = context

    def halves(self,current,items):
        if not items:
            return current
        reduced = current ^ mask(items)
        if not self.ask(reduced):
            return reduced
        if len(items)==1:
            return current
        h = len(items)//2
        return self.halves(self.halves(current,items[:h]),items[h:])

    def ddmin(self,items):
        gran = 2
        while len(items)>1:
            n = len(items)
            chunks = [items[i*n//gran:(i+1)*n//gran] for i in range(gran)]
            candidates = chunks+[items[:i*n//gran]+items[(i+1)*n//gran:] for i in range(gran)]
            for smaller in candidates:
                if not self.ask(mask(smaller)):
                    items = smaller
                    gran = 2
                    break
            else:
                if gran==n:
                    return
                gran = min(n,2*gran)

    def divide(self,base,items):
        if not self.ask(base):
            return 0
        if len(items)==1:
            return mask(items)
        half = len(items)//2
        a,b = items[:half],items[half:]
        left = self.divide(base|mask(b),a)
        right = self.divide(base|left,b)
        result = left|right
        assert not self.ask(base|result)
        return result

    def loop(self):
        assert not self.ask(self.all)
        if not self.ask(0) or self.name=='full':
            return
        for turn in range(LIMIT):
            self.permutation = np.random.default_rng([102,self.seed,turn]).permutation(self.k).tolist()
            choice = self.best
            if choice.bit_count()<=1:
                break
            if self.name in ('learn',*KNOCK):
                self.induce(choice,turn)
                if self.name=='first':
                    break
                continue
            ids = self.order(choice,0)
            if self.name.endswith('_rev'):
                ids.reverse()
            if self.name=='linear':
                prefix = 0
                for i in ids:
                    prefix |= 1<<i
                    if not self.ask(prefix):
                        return
            elif self.name.startswith('halves'):
                self.halves(choice,ids)
            elif self.name.startswith('ddmin'):
                self.ddmin(ids)
            else:
                assert self.name.startswith('divide')
                self.divide(0,ids)

    def run(self):
        try:
            self.loop()
        except Exhausted:
            pass
        assert self.paid[self.best]==0
        return dict(solution=hex(self.best),paid=[hex(x) for x in self.paid],events=self.events)


def retained(result):
    chosen = int(result['solution'],16)
    for idx,node in enumerate(result['events']):
        prev = node['parent']
        if prev is None or not node['promoted']:
            continue
        parent = result['events'][prev]
        assert prev<idx and parent['promoted']
        assert int(node['base'],16)==int(parent['base'],16)|(1<<parent['entry'])
        if all(chosen & (1<<entry['entry']) for entry in (parent,node)):
            return [prev,idx]
    return []
