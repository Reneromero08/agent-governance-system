"""Frozen lamp challenge and independent full-start grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lantern.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating restored experiments from impossible joint actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time,perf_counter

from audit_kindling import plant
from grain_proof import disjoint,induce
from lantern import Compass,calibrate
from lantern_reference import Reference,probe,check_conflict,direct,deletion

HERE = Path(__file__).resolve().parent


def cubes():
    odd = [k for k in range(16) if k.bit_count()%2]
    for t in product(odd,repeat=3):
        base = plant([1,2,4],[(i,[j for j in range(3) if j!=i],t[i]) for i in range(3)])
        if disjoint(base):
            yield base


def lamp_at(n,sites):
    return bytes(int(i in sites) for i in range(n))


def stream():
    old = list(map(json.loads,(HERE/'grain_stream.jsonl').read_text().splitlines()))
    for i in (2,7):
        r = old[i]
        t = plant(r['basis'],r['gates'])
        v, = [a for a in r['live']['views'] if not a['issued']]
        c = v['classes']
        base = [induce(c,t[p]) for p in v['keep']]
        goals = [induce(c,[x ^ r['dirs'][p] for x in range(len(c))]) for p in v['targets']]
        yield 'history',base,1,[],bytes(x%2 for x in range(8)),goals
    rng = Random(921291)
    bank = list(cubes())
    assert len(bank) == 8
    for base in bank:
        lamp = lamp_at(8,rng.sample(range(8),4))
        goals = [[x ^ d for x in range(8)] for d in rng.sample(range(1,8),2)]
        yield 'cube',base,1,[],lamp,goals+[rng.sample(range(8),8)]
    for n in (8,16,32,64):
        base = [list(range(n)) for _ in range(2)]
        for i in range(n-1):
            a = base[i%2]
            a[i],a[i+1] = i+1,i
        for label,sites in [('end',[0]),('ends',[0,n-1]),('balanced',rng.sample(range(n),n//2))]:
            swap = list(range(n))
            i = rng.randrange(n-1)
            swap[i],swap[i+1] = i+1,i
            yield label,base,1,[],lamp_at(n,sites),[swap,rng.sample(range(n),n),rng.choice(base)]
    for k in (2,4,8):
        block = [[(d-b)%k for b in range(k)] for d in (0,1)]
        n = k*8
        for label,sites in [('point',[0]),('block',range(8)),('half',rng.sample(range(8),4))]:
            base = rng.choice(bank)
            shifts = [rng.randrange(1,8) for _ in range(k)]
            goals = [[x ^ shifts[x//8] for x in range(n)],rng.sample(range(n),n)]
            goals.append(rng.choice(expand(base,k,block)))
            yield label,base,k,block,lamp_at(n,sites),goals


def expand(base,k,block):
    n = len(base[0])
    return [list(a)+list(range(n,n*k)) for a in base]+[
        [n*a[x//n]+x%n for x in range(n*k)] for a in block]


class Device:
    def __init__(self,cols,lamp):
        self.width,self.cols,self.lamp = len(cols),cols,lamp
        self.x = 0
        self.bill = Counter()

    def read(self):
        self.bill['lamp'] += 1
        return self.lamp[self.x]

    def address(self):
        self.bill['address'] += 1
        return self.x

    def move(self,p):
        self.bill['moves'] += 1
        assert self.bill['moves'] <= 100000
        self.x = self.cols[p][self.x]


def grade(ref,cols,lamp,goal,tree,certify):
    nodes = []
    def inspect(v,states):
        if 'act' in v:
            assert len(v['act'])<=4096
            return len(v['act'])
        w = v['ask']
        assert len(w)<=4096
        val = probe(cols,lamp,w)
        nodes.append((w,len(v.get('conflict',[]))))
        if certify:
            s = v['conflict']
            assert set(s)<=set(states) and len({val[x] for x in s}) == 2
            check_conflict(ref,cols,lamp,s,len(w))
        groups = [tuple(x for x in states if val[x]==b) for b in (0,1)]
        assert all(groups)
        return len(w)+sum(inspect(t,g) for t,g in zip(v['children'],groups,strict=True))
    symbols = inspect(tree,range(len(goal)))
    bills = []
    for x in range(len(goal)):
        s,v = x,tree
        r,m = 0,0
        while 'ask' in v:
            for p in v['ask']:
                s = cols[p][s]
            bit = lamp[s]
            for p in reversed(v['ask']):
                s = cols[p][s]
            assert x == s
            r += 1
            m += 2*len(v['ask'])
            v = v['children'][bit]
        for p in v['act']:
            s = cols[p][s]
        assert s == goal[x]
        bills.append((r,m,len(v['act'])))
    worst = max(m+a for r,m,a in bills)
    reads = max(r for r,m,a in bills)
    return dict(radius=max((len(w) for w,k in nodes),default=-1),
                size=symbols,branches=len(nodes),max_reads=reads,max_moves=worst,
                cap=worst>100000 or reads>64,all_reads=sum(t[0] for t in bills),
                all_probing=sum(t[1] for t in bills),all_act=sum(t[2] for t in bills),
                arities=sorted(Counter(k for w,k in nodes).items())),nodes


def challenge(ref,cols,lamp,goal,machine,clocks):
    ref.task(goal)
    row = dict(goal=list(goal))
    for mode in ('live','cold','sham'):
        bulb = bytes(len(lamp)) if mode=='sham' else lamp
        learner = machine if mode=='live' else Compass(cols,bulb)
        now = process_time()
        a = learner.solve(goal)
        clocks[mode] += process_time()-now
        row[mode] = a
        for w,(x,y) in a['new']:
            v = probe(cols,bulb,w)
            assert v[x]!=v[y]
        if a['status']=='wall':
            check_conflict(ref,cols,bulb,a['witness'],None)
        if a['status']=='ok':
            a['cost'],nodes = grade(ref,cols,bulb,goal,a['tree'],True)
            if mode=='live' and nodes:
                w = max((w for w,k in nodes),key=len)
                a['remove'] = deletion(ref,cols,lamp,w)
    now = process_time()
    for mode in ('direct','identify'):
        d,tree,size = direct(ref,cols,lamp,mode=='identify')
        row[mode] = dict(radius=d,probes=size)
        if tree:
            cost,_ = grade(ref,cols,lamp,goal,tree,False)
            assert cost['radius']==d
            row[mode].update(tree=tree,cost=cost)
    clocks['direct_and_grading'] += process_time()-now
    d = row['direct']['radius']
    for mode in ('live','cold','sham'):
        a = row[mode]
        if a['status']!='cap':
            expected = d if mode!='sham' or d == -1 else None
            assert a.get('cost',{}).get('radius') == expected
    row['reference_fits'] = ref.tests
    return row


def board(i,case,clocks):
    kind,base,k,block,bulb,goals = case
    layout = expand(base,k,block)
    n = len(bulb)
    rng = Random(921291+i)
    labels = rng.sample(range(n),n)
    order = rng.sample(range(len(layout)),len(layout))
    def relabel(col):
        v = bytearray(n)
        for x,y in enumerate(col):
            v[labels[x]] = labels[y]
        return bytes(v)
    cols = tuple(relabel(layout[j]) for j in order)
    lamp = bytes(bulb[labels.index(x)] for x in range(n))
    for col in cols:
        assert all(col[col[x]]==x for x in range(n))
    device = Device(cols,lamp)
    now = process_time()
    model,light = calibrate(device)
    clocks['calibration'] += process_time()-now
    assert device.x==0 and (model,light)==(cols,lamp)
    machine = Compass(model,light)
    ref = Reference(base,k,block,labels,order)
    tasks = []
    for g in goals:
        tasks.append(challenge(ref,cols,lamp,relabel(g),machine,clocks))
    return dict(i=i,kind=kind,n=n,k=k,order=order,labels=labels,model=list(map(list,cols)),
                lamp=list(lamp),group=ref.size,paid=dict(device.bill),tasks=tasks)


def main(write):
    path = HERE/'lantern_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    clocks = Counter()
    with path.open('a' if write else 'r') as f:
        for i,case in enumerate(stream()):
            r = board(i,case,clocks)
            line = json.dumps(r,sort_keys=True,separators=(',',':'))+'\n'
            if i < len(old):
                assert old[i]==line,i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i,r['kind'],r['n'],[a['live'].get('cost',{}).get('radius',
                  a['live']['status']) for a in r['tasks']],flush=True)
        assert i==30 and len(old)<=31
    print(perf_counter()-start,process_time()-cpu,getrusage(RUSAGE_SELF).ru_maxrss,dict(clocks))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
