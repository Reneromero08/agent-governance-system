"""One uninterrupted search stream with matched adaptive policy interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lineage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing causal transfer of generated search rules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic planning in three finite domains, no hardware claim
"""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter,process_time

from lineage import Memory,ROOT,search,update,contains,CAP


def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True).encode()


def key(obj):
    return sha256(encode(obj)).hexdigest()


class World:
    def __init__(self,domain,rep):
        rng = Random(194400+100*domain+rep)
        self.domain = domain
        if domain==0:
            self.caps = tuple(rng.sample(range(5,19),4))
            self.start = (0,)*4
            actions = [(-1,b) for b in range(4)]+[(a,-1) for a in range(4)]
            actions += list(permutations(range(4),2))
        elif domain==1:
            self.start = tuple(rng.sample(range(7),7))
            actions = list(range(2,8))
        else:
            self.start = (6,6)
            actions = [(0,1),(1,0),(-1,0),(0,-1)]
            self.cells = {(x,y) for x in range(13) for y in range(13) if rng.random()>=0.22}
            self.cells.update({(6+x,6+y) for x,y in actions+[(0,0)]})
        rng.shuffle(actions)
        self.actions = tuple(actions)
        prev,s = None,self.start
        for _ in range((12,9,36)[domain]):
            moves = [self.ref(s,a) for a in actions]
            candidates = [v for v in moves if v!=s and v!=prev] or [v for v in moves if v!=s]
            prev,s = s,rng.choice(candidates)
        self.goal = s if s!=self.start else next(self.ref(s,a) for a in actions if self.ref(s,a)!=s)

    def ref(self,s,a):
        if self.domain==1:
            return tuple(reversed(s[:a]))+s[a:]
        x,y = a
        if self.domain==2:
            new = s[0]+x,s[1]+y
            return new if new in self.cells else s
        t = list(s)
        if x<0:
            t[y] = self.caps[y]
        elif y<0:
            t[x] = 0
        else:
            while t[x] and t[y]<self.caps[y]:
                t[x] -= 1
                t[y] += 1
        return tuple(t)

    def execute(self,memory,sign=1,learn=True,primitive=False):
        work = Counter()
        pad = [0]*len(self.start)
        reachable = {self.start}
        audit = []
        def query(s,j):
            assert s in reachable and work['calls']<CAP
            a = self.actions[j]
            pad[:] = s
            original = tuple(pad)
            if self.domain==0:
                x,y = a
                amount = min(pad[x] if x>=0 else 100,self.caps[y]-pad[y] if y>=0 else 100)
                if x>=0:
                    pad[x] -= amount
                if y>=0:
                    pad[y] += amount
            elif self.domain==1:
                pad[:a] = pad[:a][::-1]
            else:
                nxt = tuple(u+v for u,v in zip(s,a,strict=True))
                if nxt in self.cells:
                    pad[:] = nxt
            v = tuple(pad)
            pad[:] = original
            assert tuple(pad)==s and v==self.ref(s,a)
            work['calls'] += 1
            work['restore_cells'] += len(s)
            reachable.add(v)
            audit.append((s,j,v))
            return v

        trace = search(self.start,self.goal,len(self.actions),query,memory.active,sign)
        assert trace.work['queries']==work['calls']
        reached = self.start
        for a in trace.path:
            reached = self.ref(reached,self.actions[a])
        assert bool(trace.path)==(reached==self.goal)
        updated,cost = update(memory,trace.facts,primitive) if learn else (memory,{})
        result = dict(solved=bool(trace.path),path=trace.path,queries=work['calls'],
                      bill=work['calls']+len(trace.path) if trace.path else CAP,
                      restore_cells=work['restore_cells'],decisions=key(trace.expansions),
                      observations=key(audit),before=memory.active,after=updated.active,
                      retained=len(memory.facts),added=trace.facts,search=trace.work,revision=cost)
        return result,updated


def diverged(u,v):
    return u['decisions']!=v['decisions']


def beats(u,v):
    return u['solved'] and diverged(u,v) and u['bill']<v['bill']


FIXED = {'breadth':('fifo',),'distance':ROOT,'wrong':('wrong',),
         'largest':('peak',),'depth_distance':('+',('depth',),ROOT)}


def stream():
    ids = [(d,r) for d in range(3) for r in range(18)]
    Random(194320).shuffle(ids)
    worlds = [World(*pair) for pair in ids]
    mem,small = Memory(),Memory()
    prior = None
    branches = []
    for i,w in enumerate(worlds):
        begin = mem
        live,mem = w.execute(begin)
        simple,small = w.execute(small,primitive=True)
        fixed = {name:w.execute(Memory(active=p),learn=False)[0] for name,p in FIXED.items()}
        alternatives = {}
        carried = {}
        for label,state in branches:
            carried[label] = w.execute(state,learn=False)[0]
        branches = []
        if prior is not None and prior!=begin.active:
            rollback = replace(begin,active=prior)
            assert rollback.facts is begin.facts and rollback.library is begin.library
            for name,state,sign in [('revert',rollback,1),('reverse',begin,-1)]:
                arm,new = w.execute(state,sign)
                alternatives[name] = arm
                if i+1<len(worlds):
                    branches.append((name,new))
        prior = begin.active
        yield dict(index=i,identity=ids[i],live=live,primitives=simple,fixed=fixed,
                   interventions=alternatives,carried=carried,
                   archive=key([begin.facts,begin.library]),library=begin.library)


def assess(rows):
    assert len(rows)==54
    for name in ['live','primitives',*FIXED]:
        runs = [r[name] if name in r else r['fixed'][name] for r in rows]
        print(name,sum(x['solved'] for x in runs),sum(x['bill'] for x in runs),
              sum(x['queries'] for x in runs),
              sum(x['search']['score_nodes'] for x in runs),
              sum(x['revision'].get('comparisons',0) for x in runs))
    events = Counter()
    for i,r in enumerate(rows):
        a = r['live']
        if a['after']==a['before']:
            continue
        events['edits'] += 1
        if i+1>=len(rows):
            continue
        s = rows[i+1]
        b,alt = s['live'],s['interventions']
        assert b['before']==a['after'] and alt['revert']['before']==a['before']
        events['next'] += 1
        events['changed'] += int(diverged(b,alt['revert']))
        events['cheaper'] += int(beats(b,alt['revert']))
        events['costlier'] += int(beats(alt['revert'],b))
        if i+2>=len(rows) or b['after']==b['before']:
            continue
        t = rows[i+2]
        c = t['live']
        events['successive'] += 1
        if not contains(b['after'],a['after']) or b['after'] in s['library']:
            continue
        events['nested'] += 1
        if len({q['identity'][0] for q in (r,s,t)})!=3:
            continue
        events['distinct'] += 1
        if not all(beats(b,x) and x['after']!=b['after'] for x in alt.values()):
            continue
        events['first'] += 1
        controls = [*t['interventions'].values(),*t['carried'].values()]
        assert len(controls)==4
        if all(beats(c,x) for x in controls):
            print('witness',i)
            events['witness'] += 1
    print('events',dict(events))


def main(mode):
    assert mode in ('record','check') and __debug__
    start,cpu = perf_counter(),process_time()
    path = Path(__file__).with_name('lineage_stream.jsonl')
    old = path.read_bytes().splitlines(True) if path.exists() else []
    rows = []
    for i,row in enumerate(stream()):
        data = encode(row)+b'\n'
        if i<len(old):
            assert old[i]==data
        else:
            assert mode=='record'
            with path.open('ab') as f:
                f.write(data)
        rows.append(row)
        if i%10==0:
            print(i,len(row['library']),flush=True)
    assert len(old)<=len(rows)
    assess(rows)
    print(mode,'wall',perf_counter()-start,'cpu',process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
