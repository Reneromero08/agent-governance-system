"""Infer sufficient tests on opaque channels and retain partial certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_trace.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering sufficient observations under overlapping interference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible shared lanes and anonymous tokens, no hardware claim
"""
from collections import Counter
from itertools import product

from orbit import recipe_program

LIMIT = 17
REF = (-1,-2)


class Ambiguous(Exception):
    pass


def reference(n):
    return tuple(REF[i%2] for i in range(n))


def imaginary(word,endpoint):
    # A hypothetical clique 0..endpoint. Everything else is independent.
    stacks = {}
    for x in word:
        s = stacks.setdefault(0 if x<=endpoint else x,[])
        if s and s[-1]==x:
            s.pop()
        else:
            s.append(x)
    return sum(map(len,stacks.values()))


class Templates:
    def __init__(self,code,base):
        self.code,self.base = code,base
        self.work = Counter()
        self.pool = []
        for k in range(1,LIMIT+1):
            for kind in product(range(2),repeat=3):
                w = self.emit(kind,0,tuple(range(1,k+1)))
                if len(w)>LIMIT:
                    continue
                outcomes = tuple(imaginary(w,j) for j in range(k+1))
                self.work['worlds'] += k+1
                self.work['simulated'] += len(w)*(k+1)
                for p in range(LIMIT+1-len(w)):
                    self.pool.append((k,kind,p,len(w)+p,tuple(h+p for h in outcomes)))
        assert len(self.pool)<=2000

    def emit(self,kind,a,items):
        nested,l,r = kind
        core = recipe_program(self.code,self.base,a,items) if nested else items
        return (a,)*l+core+(a,)*r


class Channel:
    def __init__(self,templates,read,mode='live'):
        self.templates = templates
        self.work = Counter()
        self.answers = {}
        self.plans = [(0,0,())]
        tokens = [read(reference(i)) for i in range(LIMIT+1)]
        for k,kind,p,size,heights in templates.pool:
            if mode=='old' and (kind!=(1,0,0) or p):
                continue
            if mode=='plain' and kind[0]:
                continue
            if mode=='unpadded' and p:
                continue
            if mode in ('pair','full') and k!=1:
                continue
            self.work['templates'] += 1
            token = tokens[heights[0]]
            if any(tokens[h]==token for h in heights[1:]):
                self.work['aliases'] += 1
                continue
            candidate = (size,kind,p)
            if k not in self.answers or candidate < self.answers[k][0]:
                self.answers[k] = candidate,token

    def plan(self,n):
        while len(self.plans)<=n:
            m = len(self.plans)
            options = []
            for k in self.answers:
                if k<=m and self.plans[m-k] is not None:
                    c,r,t = self.plans[m-k]
                    size = self.answers[k][0][0]
                    options.append((c+size,r+1,(-k,)+t))
            self.plans.append(min(options) if options else None)
        if self.plans[n] is None:
            raise Ambiguous(n)
        return self.plans[n][2]

    def probe(self,a,items,read):
        (size,kind,p),expected = self.answers[len(items)]
        word = reference(p)+self.templates.emit(kind,a,items)
        assert len(word)==size
        self.work['nested' if kind[0] else 'raw'] += 1
        self.work['padding'] += p
        return read(word)==expected

    def summary(self):
        return dict(tests=sorted((k,v[0]) for k,v in self.answers.items()),work=self.work)


class Compiler:
    def __init__(self,n,channel,read):
        self.channel = channel
        self.read = read
        self.free = [set() for _ in range(n)]
        self.clauses = [set() for _ in range(n)]
        self.work = Counter()

    def record(self,a,items,ok):
        if ok:
            for b in items:
                self.free[a].add(b)
                self.free[b].add(a)
            for x in (a,*items):
                self.clauses[x] = {c.difference(self.free[x]) for c in self.clauses[x]}
                assert frozenset() not in self.clauses[x]
        else:
            c = frozenset(items)
            self.clauses[a] = {d for d in self.clauses[a] if not c<=d}
            self.clauses[a].add(c)
            if len(c)==1:
                self.clauses[items[0]].add(frozenset([a]))

    def independent(self,a,support):
        remaining = support-self.free[a]
        self.work['known'] += len(support)-len(remaining)
        if not remaining:
            return True
        for c in self.clauses[a]:
            self.work['checks'] += 1
            if c<=remaining:
                self.work['inferred'] += 1
                return False
        seq = tuple(sorted(remaining))
        i = 0
        for part in self.channel.plan(len(seq)):
            group = seq[i:i-part]
            ok = self.channel.probe(a,group,self.read)
            self.record(a,group,ok)
            if not ok:
                return False
            i -= part
        assert i==len(seq)
        return True

    def compile(self,w):
        out = []
        for a in w:
            support = set()
            for i in range(len(out)-1,-1,-1):
                self.work['scan'] += 1
                if out[i]==a:
                    if self.independent(a,support):
                        out.pop(i)
                    else:
                        out.append(a)
                    break
                support.add(out[i])
            else:
                out.append(a)
        assert self.work['scan']+self.work['checks']<=20_000_000
        return tuple(out)

    def inventory(self):
        return dict(free=sum(map(len,self.free))//2,clauses=sum(map(len,self.clauses)),
                    entries=sum(len(c) for row in self.clauses for c in row))
