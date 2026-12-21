"""Generate experiments by closing two learned algebras together.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dispute.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from incompatible past worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
import heapq
from itertools import product
from access import run
from growth import mix,readout
from roles import Session

STOCKS = 'abc'


def separate(a,b):
    # Every constituent of a shortest term must itself be cheapest.
    queue = [(0,q,x,y) for q,x,y in zip(STOCKS,a['stocks'],b['stocks'])]
    heapq.heapify(queue)
    done = {}
    work = 0
    while queue:
        n,q,i,j = heapq.heappop(queue)
        if (i,j) in done:
            continue
        if a['lamp'][i]!=b['lamp'][j]:
            return q,work
        done[i,j] = n,q
        for (x,y),(m,r) in done.items():
            size = m+n+1
            if size>128:
                continue
            directions = [(i,j,x,y,q,r)]
            if (i,j)!=(x,y):
                directions.append((x,y,i,j,r,q))
            for h,k,u,v,s,t in directions:
                work += 2
                dest = a['table'][h][u],b['table'][k][v]
                if dest not in done:
                    heapq.heappush(queue,(size,mix(s,t),*dest))
    return None,work


def predict(m,q):
    stack = []
    for c in reversed(q):
        if c=='+':
            i,j = stack.pop(),stack.pop()
            stack.append(m['table'][i][j])
        else:
            stack.append(m['stocks'][STOCKS.index(c)])
    assert len(stack)==1
    return m['lamp'][stack[0]]


def proof(r):
    m = r['model']
    names = [s['probe'] for s in r['steps']]
    tests = {}

    def require(i,x,bit):
        c,p = names[i]
        key = c,readout(p,x)
        assert tests.setdefault(key,bit)==bit

    for i,x in enumerate(m['samples']):
        for j in range(i+1):
            require(j,x,int(i==j))
        for j,y in enumerate(m['samples']):
            require(m['table'][i][j],mix(x,y),1)
    for c,i in zip(STOCKS,m['stocks']):
        require(i,c,1)
    return sorted(tests.items(),key=lambda item:(item[0][0]!='a',len(item[0][1]),item[0]))


def relabel(m):
    n = len(m['stocks'])
    f = lambda i: len(m['table'])-1-i
    assert n==len(STOCKS)
    return dict(stocks=list(map(f,m['stocks'])),lamp=m['lamp'][::-1],
                table=[list(map(f,row[::-1])) for row in m['table'][::-1]])


class Meter(Session):
    def __init__(self,lab):
        super().__init__(lab)
        self.active = ['a']

    def buy(self,c):
        if c not in self.active:
            super().buy(c)
            self.active.append(c)

    def cost(self):
        return len(self.queries)+self.ops+512*(len(self.active)-1)


class Archive:
    def __init__(self,law,mode='live',reverse=False):
        self.law,self.mode,self.reverse = law,mode,reverse
        self.order = []
        self.entries = {}
        self.cached = {}
        self.tick = 0

    def enter(self,lab):
        self.tick += 1
        live = Meter(lab)
        trace = dict(splits=[],attempts=[],compile=0,evaluate=0,hits=0)
        candidates = self.order.copy()
        if self.mode=='shallow':
            for x,y in product(STOCKS,repeat=2):
                live.read('a',mix(x,y))
        if self.mode=='live':
            while len(candidates)>1:
                pair = tuple(sorted(candidates[:2]))
                if pair not in self.cached:
                    q,cost = separate(*(self.entries[i][0] for i in pair))
                    self.cached[pair] = q
                    trace['compile'] += cost
                else:
                    q = self.cached[pair]
                    trace['hits'] += 1
                if q is None:
                    trace['stalled'] = pair
                    break
                votes = [predict(self.entries[i][0],q) for i in candidates]
                trace['evaluate'] += len(votes)*q.count('+')
                assert votes[0]!=votes[1]
                bit = live.read('a',q)
                trace['splits'].append((q,bit,candidates,votes))
                candidates = [i for i,b in zip(candidates,votes) if bit==b]
        trace['before'] = live.cost()
        for i in candidates:
            _,checks,r = self.entries[i]
            start = live.cost()
            for (c,q),expected in checks:
                live.buy(c)
                if live.read(c,q)!=expected:
                    trace['attempts'].append((i,live.cost()-start,False))
                    break
            else:
                trace['attempts'].append((i,live.cost()-start,True))
                self.order.remove(i)
                break
        else:
            r = run(live,STOCKS,self.law)
            assert r['status']=='certified'
            i = self.tick
            m = r['model']
            self.entries[i] = (relabel(m) if self.reverse else m,proof(r),r)
        self.order.insert(0,i)
        if len(self.order)>8:
            old = self.order.pop()
            del self.entries[old]
            self.cached = {k:v for k,v in self.cached.items() if old not in k}
        trace.update(selected=i,models=len(self.order),reused=live.reused)
        assert trace['compile']+trace['evaluate']<=2000000
        return dict(r,activated=live.active,reads=len(live.queries),operations=live.ops,
                    query_bytes=sum(len(q)+1 for _,q in live.queries),
                    steps=[dict(s) for s in r['steps']]),trace
