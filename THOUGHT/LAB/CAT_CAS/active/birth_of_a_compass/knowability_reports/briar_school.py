"""Fit local programs against the complete small version spaces.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_briar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from functools import cache,reduce
from itertools import permutations,product
from operator import and_,or_
from briar import apply,probe,rank,regions,update,predict


def members(bits):
    while bits:
        b = bits&-bits
        yield b.bit_length()-1
        bits ^= b


def models(n):
    u = (1<<n)-1
    options = [[y for y in range(u+1) if not x&~y] for x in range(u+1)]
    edges = [(x,x|(1<<i)) for i in range(n) for x in range(u+1) if not x>>i&1]
    return [f for f in product(*options) if all(not f[a]&~f[b] for a,b in edges)]


def intervals(rows,indices):
    return [(reduce(and_,col),reduce(or_,col))
            for col in zip(*(rows[j] for j in members(indices)))]


class School:
    def __init__(self,n):
        self.u = u = (1<<n)-1
        self.fs = fs = models(n)
        self.full = (1<<len(fs))-1
        self.obs = [{} for _ in range(u+1)]
        for j,f in enumerate(fs):
            for q,y in enumerate(f):
                self.obs[q][y] = self.obs[q].get(y,0)|(1<<j)
        self.logs = {self.full:[]}
        for q,by_reply in enumerate(self.obs):
            for state,history in list(self.logs.items()):
                for y,bits in by_reply.items():
                    t = state&bits
                    if t and t not in self.logs:
                        self.logs[t] = history+[(q,y)]
        def terminal(f,x):
            for _ in range(n):
                x = f[x]
            return x
        goals = [[terminal(f,x) for x in range(u+1)] for f in fs]
        self.step = {s:intervals(fs,s) for s in self.logs}
        self.end = {s:intervals(goals,s) for s in self.logs}

    def optimal(self):
        @cache
        def solve(state):
            a,b = self.end[state][0]
            if a==b:
                return 0
            return 1+min(max(solve(state&t) for t in row.values() if state&t)
                         for row in self.obs if all(state&t!=state for t in row.values()))
        return solve(self.full)


def conditional(schools,side):
    # For each predicate retain the smallest consistent truth table on each arm.
    for i,j in permutations(range(3),2):
        on,off = [0,0],[0,0]
        for school in schools:
            for a,row in enumerate(school.obs):
                for b,state in row.items():
                    for x,vals in enumerate(school.step[state]):
                        cols = x,a,b
                        k = int(not cols[i]&~cols[j])
                        for bit in range(school.u.bit_length()):
                            index = sum((c>>bit&1)<<p for c,p in zip(cols,(2,1,0)))
                            bucket = on if vals[side]>>bit&1 else off
                            bucket[k] |= 1<<index
        if not any(y&n for y,n in zip(on,off)):
            return [i,j,*on]
    raise AssertionError('no conditional')


def combine(schools,side):
    candidates = list(range(16))
    for school in schools:
        singles = sorted({t for row in school.obs for t in row.values()})
        for a,b in product(singles,repeat=2):
            if not a&b:
                continue
            for r,s,t in zip(school.step[a],school.step[b],school.step[a&b]):
                candidates = [v for v in candidates
                              if apply(school.u,v,r[side],s[side])==t[side]]
    assert len(candidates)==1
    return candidates[0]


def train():
    schools = [School(n) for n in (1,2,3)]
    code = {key:conditional(schools,i)+[combine(schools,i),1]
            for i,key in enumerate(('low','high'))}
    rolls = [set(range(3)),set(range(3))]
    false_stop = None
    summary = []
    for school in schools:
        u = school.u
        for t,history in school.logs.items():
            for x,(low,high) in enumerate(school.step[t]):
                if history:
                    assert update(u,history,x,code['low'])==low
                    assert update(u,history,x,code['high'])==high
                end = school.end[t][x]
                if low==high and end[0]!=end[1] and false_stop is None:
                    js = list(members(t))
                    pair = [next(school.fs[j] for j in js
                                 if iterate(school.fs[j],x)==v) for v in end]
                    false_stop = dict(seed=x,log=history,worlds=pair,possible=end)
                for i,value in enumerate((low,high)):
                    z = x
                    for _ in range(u.bit_length()):
                        z = school.step[t][z][i]
                    rolls[i] &= {r for r,y in enumerate((x,value,z)) if y==end[i]}
        summary.append([u.bit_length(),len(school.fs),len(school.logs),school.optimal()])
    for key,candidates in zip(('low','high'),rolls):
        assert len(candidates)==1
        code[key][-1] = candidates.pop()
    policies = list(product(range(16),product((-1,0,1),repeat=4)))
    edges = 0
    forced = 0
    for school in schools:
        u = school.u
        for t,history in school.logs.items():
            for x,(l,h) in enumerate(school.end[t]):
                assert predict(u,history,x,code)==(l,h)
                parts = regions(u,x,l,h)
                policies = [(q,w) for q,w in policies
                            if (rank(parts,w)==0 if l==h else rank(parts,w)>0)]
                if l==h:
                    continue
                forced += 1
                for q in sorted({q for q,_ in policies}):
                    for match in school.obs[probe(parts,q)].values():
                        if not t&match:
                            continue
                        post = regions(u,x,*school.end[t&match][x])
                        policies = [(p,w) for p,w in policies
                                    if p!=q or rank(post,w)<rank(parts,w)]
    assert policies
    code['policy'] = policies[0]
    # Audit all reply edges of each survivor, including those visited before pruning.
    for school in schools:
        for t,ends in school.end.items():
            for x,(l,h) in enumerate(ends):
                if l==h:
                    continue
                parts = regions(school.u,x,l,h)
                for q,w in policies:
                    for m in school.obs[probe(parts,q)].values():
                        if t&m:
                            post = regions(school.u,x,*school.end[t&m][x])
                            assert 0<=rank(post,w)<rank(parts,w)
                            edges += 1
    return code,dict(small=summary,unsettled=forced,edges=edges,
                     survivors=policies,wrong= false_stop)


def iterate(f,x):
    while x!=f[x]:
        x = f[x]
    return x
