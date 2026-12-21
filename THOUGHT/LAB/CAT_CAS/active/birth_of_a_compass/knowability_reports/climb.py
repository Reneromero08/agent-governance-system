"""Generate predecessor challenges and pull back lower-bound certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import deque
from random import Random
from outlook import ROOT, reopen, describe, embed

PIN = 'f02a79c2411cf8d97da68affb46b1b5df9305064e3275d74d8b00f92bd1bdeda'


def swap(s,i,j):
    z=list(s)
    z[i],z[j]=z[j],z[i]
    return tuple(z)


def calibrate(goal,call):
    n=len(goal)
    candidates=set(goal)
    first=[call(goal,a) for a in range(4)]
    for y in first:
        if y!=goal:
            candidates.intersection_update(x for x,z in zip(goal,y) if x!=z)
    if len(candidates)!=1:
        raise ValueError('ambiguous pivot')
    token=candidates.pop()
    p=goal.index(token)
    todo=deque([goal])
    seen={p}
    edges=[None]*n
    while todo:
        s=todo.popleft()
        b=s.index(token)
        row=[]
        for a,y in enumerate(first if s==goal else [call(s,a) for a in range(4)]):
            c=y.index(token)
            assert y==swap(s,b,c)
            if c!=b:
                row.append((a,c))
            if c not in seen:
                seen.add(c)
                todo.append(y)
        edges[b]=tuple(row)
    assert len(seen)==n and all(any(d==b for _,d in edges[c])
                                for b,row in enumerate(edges) for _,c in row)
    return Graph(p,tuple(edges))


class Graph:
    def __init__(self,p,edges):
        self.p=p
        self.edges=edges
        self.n=n=len(edges)
        self.goal=tuple(range(n))
        self.dist=[]
        for i in range(n):
            d=[n]*n
            d[i]=0
            todo=[i]
            for x in todo:
                for _,y in edges[x]:
                    if d[y]==n:
                        d[y]=d[x]+1
                        todo.append(y)
            self.dist.append(d)
        self.slack={(b,c):[1+self.dist[b][t]-self.dist[c][t] for t in self.goal]
                    for b,row in enumerate(edges) for _,c in row}
        assert min(min(s) for s in self.slack.values())>=0

    def base(self,s):
        return sum(self.dist[i][t] for i,t in enumerate(s) if t!=self.p)


def matches(masks,s):
    return all((mask>>t)&1 for mask,t in zip(masks,s))


class Bank:
    def __init__(self,g,rules=()):
        self.g=g
        self.rules=[]
        self.probes=0
        self.cells=0
        self.by=[[] for _ in g.goal]
        for rule in rules:
            self.add(rule)

    def add(self,rule):
        b=rule['state'].index(self.g.p)
        self.by[b].append(len(self.rules))
        self.rules.append(rule)

    def value(self,s,skip=None):
        self.probes+=1
        score,i=0,None
        for j in self.by[s.index(self.g.p)]:
            r=self.rules[j]
            if j!=skip and r['gain']>score and matches(r['mask'],s):
                score,i=r['gain'],j
        return score,i

    def compile(self,s,source,front,k):
        g=self.g
        b=s.index(g.p)
        m=[(1<<g.n)-1]*g.n
        m[b]=1<<g.p
        parents=[]
        for c,_,slack,prior,j in front:
            dep=None
            if slack<k:
                assert j is not None
                req=self.rules[j]
                for i,v in enumerate(swap(req['mask'],b,c)):
                    m[i]&=v
                dep=j
            else:
                prior=0
            m[c]&=sum(1<<t for t,v in enumerate(g.slack[b,c]) if v+prior>=k)
            parents.append(dep)
        if matches(m,g.goal):
            q=next(i for i,t in enumerate(s) if i!=t)
            m[q]&=~(1<<q)
        assert matches(m,s) and not matches(m,g.goal)
        return dict(state=s,mask=tuple(m),parents=parents,source=source,gain=k)


class Student:
    def __init__(self):
        self.old=reopen((ROOT/'outlook.holo').read_bytes(),PIN)
        self.banks={}

    def practice(self,g):
        key=(g.p,g.edges)
        assert key not in self.banks
        bank=self.banks[key]=Bank(g)
        rng=Random(937100+g.n)
        starts=[]
        moves=0
        for _ in range(192):
            s=g.goal
            b,prev=g.p,None
            for _ in range(rng.randint(6,36)):
                adj=[c for _,c in g.edges[b]]
                c=rng.choice([x for x in adj if x!=prev] or adj)
                s=swap(s,b,c)
                prev,b=b,c
                moves+=1
            starts.append(s)
        def render(s):
            return ''.join(chr(65+t) for t in s)
        views=[describe(render(s),render(g.goal))[1] for s in starts]
        priority=(embed(views,False)@self.old.weights()).round(9).tolist()
        todo=deque((starts[i],None) for i in sorted(range(len(starts)),
                                                  key=lambda i:-priority[i]))
        seen=set()
        log=[]
        while todo and len(log)<2048 and len(bank.rules)<512:
            s,source=todo.popleft()
            if s==g.goal or (s,len(bank.rules)) in seen:
                continue
            seen.add((s,len(bank.rules)))
            b=s.index(g.p)
            old,_=bank.value(s)
            front=[]
            for _,c in g.edges[b]:
                t=swap(s,b,c)
                prior,j=bank.value(t)
                front.append((c,t,g.slack[b,c][s[c]],prior,j))
                moves+=1
            k=min(a+r for _,_,a,r,_ in front)
            log.append((s,source,len(bank.rules),old,k))
            if k>old:
                rule=bank.compile(s,source,front,k)
                parent=len(bank.rules)
                bank.add(rule)
                for _,t,_,_,_ in reversed(front):
                    todo.appendleft((t,parent))
            else:
                # Descend only on strict estimated improvement.
                _,t,a,r,_=min(front,key=lambda f:f[2]+f[3])
                if a+r-1<old:
                    todo.appendleft((t,None))
        return bank,dict(moves=moves,inspected=len(log),lookups=bank.probes,
                         starts=starts,priority=priority,log=log,rules=bank.rules)
