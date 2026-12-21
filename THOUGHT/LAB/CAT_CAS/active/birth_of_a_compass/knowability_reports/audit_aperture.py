"""Independently check hidden assignments, full transport and block predictions.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on synthetic sliding boards
CARRIER: catalytic_tape
REPRO: python3 -B audit_aperture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing active observation with reversible moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import Counter
from itertools import permutations
from random import Random
from time import perf_counter
import sys
from aperture import Reader, supported
from climb import calibrate, Graph, swap
from outlook import ROOT, digest, pack, open_record

PIN = 'a1e346584e1563cdf46b77acbd9db852c7bef77d0f0491f7d3cb20247e54dbf7'
OUT = ROOT/'aperture_stream.jsonl'


def fresh(seed, size, hole=False):
    rng = Random(seed)
    if not size:
        cells = list(range(5))
        links = [(0,1),(1,2),(2,0),(0,3),(3,4),(4,0)]
    else:
        h,w = size
        cells = [(r,c) for r in range(h) for c in range(w)
                 if not hole or (r,c)!=(2,2)]
        links = [(x,y) for x in cells for y in cells
                 if x<y and abs(x[0]-y[0])+abs(x[1]-y[1])==1]
    rng.shuffle(cells)
    n = len(cells)
    # A degree-one goal cannot calibrate the pivot by intersection.
    p = rng.choice([i for i,x in enumerate(cells) if sum(x in e for e in links)>=2])
    adj = []
    for i,x in enumerate(cells):
        row = [cells.index(y) for y in cells if (x,y) in links or (y,x) in links]
        row += [i]*(4-len(row))
        rng.shuffle(row)
        adj.append(row)

    def call(s,a):
        b = s.index(p)
        return swap(s,b,adj[b][a])
    g = calibrate(tuple(range(n)),call)
    assert g.p==p and all(dict(g.edges[b])=={a:c for a,c in enumerate(row) if b!=c}
                          for b,row in enumerate(adj))
    return g,rng


def forecast(g,meter,b,prior,s):
    # Independent of routes. Delete each possible separating vertex.
    def component(source,skip):
        todo = [source]
        for x in todo:
            for _,c in g.edges[x]:
                if c!=skip and c not in todo:
                    todo.append(c)
        return set(todo)

    result = {}
    for x,ts in prior.items():
        block = component(b,x)
        for z in g.goal:
            if z!=x:
                block &= component(x,z) | {z}
        result[x] = {t for t in ts if all(
            meter[y][t]-meter[x][t]==meter[y][s[x]]-meter[x][s[x]] for y in block)}
    return supported(result)


def union(states,b):
    return {i:{s[i] for s in states} for i in range(len(states[0])) if i!=b}


class Oracle:
    def __init__(self,g,s,worlds):
        self.g = g
        self.worlds = worlds
        self.b0 = s.index(g.p)
        self.calls = self.steps = 0

    def check(self,b,origin,rows,word):
        self.calls += 1
        assert rows==union(self.worlds,self.b0)
        if len(self.worlds)==1:
            assert word is None
            return
        # BFS over full permutations, recomputing aggregate readings.
        g = self.g
        queue = [(tuple(origin),0)]
        seen = {tuple(origin)}
        shortest = None
        for order,k in queue:
            v = order.index(self.b0)
            self.steps += 1
            for _,c in g.edges[v]:
                after = swap(order,v,c)
                answers = set()
                for w in self.worlds:
                    before_h = g.base(tuple(w[j] for j in order))
                    answers.add(g.base(tuple(w[j] for j in after))-before_h)
                    if len(answers)>1:
                        break
                if len(answers)>1:
                    shortest = k+1
                    break
                if after not in seen:
                    seen.add(after)
                    queue.append((after,k+1))
            if shortest is not None:
                break
        assert shortest==(len(word) if word else None)

    def observe(self,a,y):
        kept = []
        for w,now in self.current:
            b = now.index(self.g.p)
            nxt = swap(now,b,dict(self.g.edges[b])[a])
            if self.g.base(nxt)-self.g.base(now)==y:
                kept.append((w,nxt))
        self.current = kept
        self.worlds = [w for w,_ in kept]


def episode(reader,g,meter,s,prior,oracle):
    tape = bytearray(s)
    before = digest(tape)
    calls = 0
    if oracle:
        oracle.current = [(w,w) for w in oracle.worlds]

    def score():
        return sum(meter[i][t] for i,t in enumerate(tape) if t!=g.p)

    def pulse(a):
        nonlocal calls
        old = score()
        b = tape.index(g.p)
        c = dict(g.edges[b])[a]
        tape[b],tape[c] = tape[c],tape[b]
        calls += 1
        y = score()-old
        if oracle:
            oracle.observe(a,y)
        return y

    end,trace = reader.read(s.index(g.p),prior,pulse,
                            oracle.check if oracle else lambda *_: None)
    assert before==digest(tape) and bytes(tape)==bytes(s)
    assert calls==2*sum(len(w) for w,_ in trace)
    assert all(s[i] in ts for i,ts in end.items())
    return end,trace,calls//2


def study(label,g,starts,pair=False,flat=False):
    meter = [[0]*g.n for _ in g.goal] if flat else g.dist
    arms = {a:Reader(g,meter,a) for a in ('live','fixed','local')}
    summary = Counter()
    cases = []
    run_time = Counter()
    for s in starts:
        b = s.index(g.p)
        worlds = starts if pair else [w for w in starts if w[b]==g.p] if label in ('six','line') else None
        prior = union(starts,b) if pair else {i:set(g.goal)-{g.p} for i in g.goal if i!=b}
        predicted = forecast(g,meter,b,prior,s)
        oracle = Oracle(g,s,worlds) if worlds else None
        outputs = {}
        counts = {}
        for arm,reader in arms.items():
            start = perf_counter()
            end,trace,cost = episode(reader,g,meter,s,prior,oracle if arm=='live' else None)
            run_time[arm] += perf_counter()-start
            assert end==predicted
            if flat:
                assert end==prior and not trace
            counts[arm] = cost
            summary[arm] += cost
            outputs[arm] = trace
        if oracle:
            summary['decisions'] += oracle.calls
            summary['oracle_nodes'] += oracle.steps
            assert end==union(oracle.worlds,b)
        for arm in ('fixed','local'):
            summary[arm+'_saved'] += counts[arm]>counts['live']
            summary[arm+'_lost'] += counts[arm]<counts['live']
        certain = all(len(ts)==1 for ts in end.values())
        if not flat and label not in ('line','joint'):
            assert certain
        summary['exact'] += certain
        summary['cases'] += 1
        summary['max_forward'] = max(summary['max_forward'],*counts.values())
        summary['max_splits'] = max(summary['max_splits'],len(outputs['live']))
        cases.append(dict(start=s,programs=outputs,end={str(i):sorted(ts) for i,ts in end.items()}))
    if label=='line':
        assert summary['exact']<len(starts)
    work = {a:dict(r.work) for a,r in arms.items()}
    print(label,dict(summary),work,'seconds incl live oracle',dict(run_time),flush=True)
    return dict(label=label,edges=g.edges,pivot=g.p,flat=flat,summary=dict(summary),work=work,cases=cases)


def run(record):
    saved = open_record((ROOT/'climb.holo').read_bytes(),PIN,'compass.climb.v1')['0']
    old = Graph(saved['pivot'],saved['edges'])
    pair = [(4,1,2,5,0,7,6,3,8),(4,1,2,5,0,8,6,7,3)]
    assert old.p==4 and all(old.base(s)==5 for s in pair)
    rows = [study('pair',old,pair,pair=True)]
    for name,shape in [('six',(2,3)),('line',(1,6))]:
        g,_ = fresh(941600,shape)
        rows.append(study(name,g,list(permutations(g.goal))))
    for k,(name,shape) in enumerate([('four',(4,4)),('five',(5,5)),('hole',(5,5)),('joint',None)]):
        g,rng = fresh(941601+k,shape,name=='hole')
        starts = [tuple(rng.sample(g.goal,g.n)) for _ in range(16)]
        rows.append(study(name+'-flat',g,starts[:1],flat=True))
        rows.append(study(name,g,starts))
    raw = b''.join(pack(row)+b'\n' for row in rows)
    if record:
        with OUT.open('xb') as f:
            f.write(raw)
    assert raw==OUT.read_bytes()
    print(digest(raw),len(raw))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
