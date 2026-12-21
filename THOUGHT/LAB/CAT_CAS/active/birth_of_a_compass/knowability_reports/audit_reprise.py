"""Calibrate through substring queries, then check every possible diagnosis.

FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter, deque
from itertools import combinations
from random import Random
from time import process_time
import json
import sys

from audit_vantage import ROOT, pack, digest, transition, envelope, open_record
from reprise import (Cap, calibrate, traces, splitmask, generate, adaptive, static,
                     identify, pair_bank, maximal)

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/010.plan.json'
KIND = 'compass.reprise.v1'
PIN = 'f89869e4d6af3ad80e34110e28ed7811578c474f38055e208f3617688c21648a'
GROUPS = [(992101,8,2,1),(992201,9,2,4),(992301,9,3,2)]


def canon(items):
    pos = {}
    return tuple(pos.setdefault(x,len(pos)) for x in items)


def fixture(seed,n,k,l):
    rng = Random(seed)
    for draw in range(1,100001):
        edges = [[rng.randrange(n) for _ in range(k)] for _ in range(n)]
        lit = set(rng.sample(range(n),l))
        reach = [0]
        for i in reach:
            for j in edges[i]:
                if j not in reach:
                    reach.append(j)
        if len(reach)!=n:
            continue
        lamp = ''.join(str(int(i in lit)) for i in range(n))
        ids = canon(lamp)
        for _ in range(n):
            nxt = canon((ids[i],tuple(ids[j] for j in row)) for i,row in enumerate(edges))
            if nxt==ids:
                break
            ids = nxt
        if len(set(ids))==n:
            return dict(lamp=lamp,edges=edges),draw
    raise Cap('rejection')


class Device:
    def __init__(self,world):
        self.world = world
        self.tape = bytearray([91,201])
        self.pin = digest(self.tape)
        self.calls = self.actions = self.bytes = 0

    def record(self,i,w):
        out = self.world['lamp'][i]
        self.actions += len(w)
        for a in w:
            old = i
            i = self.world['edges'][i][int(a)]
            self.tape[0] ^= old ^ i
            out += self.world['lamp'][i]
        # Restore from the first and last indices via the accumulated delta.
        return i,out

    def start(self,i,w):
        last,out = self.record(i,w)
        self.tape[0] ^= i ^ last
        assert digest(self.tape)==self.pin
        def read(q):
            self.calls += 1
            self.bytes += len(q)
            old = self.tape[1]
            self.tape[1] ^= int(q in out)
            answer = old ^ self.tape[1]
            self.tape[1] ^= int(q in out)
            assert digest(self.tape)==self.pin
            return answer
        return read


def training(world,prior,rule):
    dev = Device(world)
    paid = []
    def call(w,q):
        if dev.calls>=12000:
            raise Cap('calibration')
        y = dev.start(0,w)(q)
        paid.append([w,q,y])
        return y
    actions = ''.join(map(str,range(len(world['edges'][0]))))
    try:
        model = calibrate(call,len(world['lamp']),actions,prior,rule)
    except Cap:
        model = None
    return model,dict(calls=dev.calls,commands=dev.actions,inputs=dev.bytes,
                      trace=digest(pack(paid))),paid


def certify(model,world,paid):
    # Check evidence independently from the learner. Binary full-length
    # failures determine the final bit only with a certified prefix.
    bits = {}
    for w,q,y in paid:
        if not w:
            if q=='1':
                bits[''] = str(y)
            else:
                assert len(q)>1 and not y
        else:
            assert len(q)==len(w)+1 and q[-1]=='1'
            assert q[:-1]==''.join(bits[w[:j]] for j in range(len(w)))
            bits[w] = str(y)
    reps = model['reps']
    def row(p):
        return tuple(bits[p+t] for t in model['tests'])
    table = {row(p):i for i,p in enumerate(reps)}
    assert len(table)==len(reps)==len(world['lamp'])
    for i,p in enumerate(reps):
        assert bits[p]==model['lamp'][i]
        for a,j in enumerate(model['edges'][i]):
            assert table[row(p+str(a))]==j
    for _,t,_,p,q in model['changes']:
        assert bits[p+t]!=bits[q+t]
    # Separate physical isomorphism check for all future action strings.
    def follow(w):
        i = 0
        for a in w:
            i = world['edges'][i][int(a)]
        return i
    actual = list(map(follow,reps))
    assert sorted(actual)==list(range(len(reps))) and actual[0]==0
    for i,j in enumerate(actual):
        assert model['lamp'][i]==world['lamp'][j]
        assert [actual[v] for v in model['edges'][i]]==world['edges'][j]
    return actual


def all_words(m,ban=None):
    # Independent unpruned construction on canonical class labels.
    lamps = m['lamp']
    todo = deque([(canon(lamps),'')])
    seen = set()
    result = {}
    while todo:
        c,w = todo.popleft()
        if c in seen:
            continue
        seen.add(c)
        p = splitmask(c)
        if p==ban:
            continue
        if len(seen)>30000:
            raise Cap('partitions')
        assert canon(traces(m,w))==c
        result[p] = w
        for a in range(len(m['edges'][0])):
            child = canon((v,c[row[a]]) for v,row in zip(lamps,m['edges']))
            todo.append((child,str(a)+w))
    return result


def damage(model,complete,w,best):
    results = []
    for j in range(1,len(w)+1):
        suffix = w[-j:]
        p = splitmask(traces(model,suffix))
        alt = {m:v for m,v in complete.items() if m!=p}
        a = adaptive(model,maximal(alt))[0]
        b = adaptive(model,maximal(all_words(model,p)))[0]
        assert best<=a<=b
        results.append([suffix,a,b])
    return results


def deploy(m,world,mapping,policy,fixed=False):
    logs = []
    for i in range(len(mapping)):
        dev = Device(world)
        answer,path = identify(m,policy,lambda w:dev.start(i,w),fixed)
        j = 0
        for a in answer:
            j = world['edges'][j][int(a)]
        assert j==i
        logs.append(dict(actions=dev.actions,reads=dev.calls,bytes=dev.bytes,answer=answer,path=path))
    return dict(copies=max(len(t['path']) for t in logs),
                total=sum(len(t['path']) for t in logs),
                actions=max(t['actions'] for t in logs),reads=max(t['reads'] for t in logs),
                inputs=sum(t['bytes'] for t in logs),presses=sum(t['actions'] for t in logs),
                calls=sum(t['reads'] for t in logs),outputs=sum(len(t['answer']) for t in logs),
                records=logs)


def one(seed,n,k,l,prior,rule,cpu):
    t = process_time()
    world,draw = fixture(seed,n,k,l)
    m,charges,paid = training(world,prior,rule)
    cpu['fixtures_learning'] += process_time()-t
    if not m:
        return dict(seed=seed,draw=draw,error='refusal',charges=charges,paid=paid),prior
    t = process_time()
    mapping = certify(m,world,paid)
    cpu['verification'] += process_time()-t
    t = process_time()
    menu,stats = generate(m)
    best,policy = adaptive(m,menu)
    cpu['compile'] += process_time()-t
    t = process_time()
    batch = static(m,menu)
    short = pair_bank(m)
    restricted,simple = adaptive(m,short)
    cpu['alternatives'] += process_time()-t
    t = process_time()
    arms = {name:deploy(m,world,mapping,opt,name=='batch') for name,opt in
            [('live',policy),('batch',batch),('pair',simple)]}
    assert [arms[a]['copies'] for a in arms]==[best,len(batch),restricted]
    assert best<=min(len(batch),restricted)
    cpu['deploy_all'] += process_time()-t
    t = process_time()
    complete = all_words(m)
    assert set(maximal(complete))==set(menu)
    for p,w in menu.items():
        assert splitmask(traces(m,w))==p
    longest = max((w for r in arms['live']['records'] for _,w,_ in r['path']),
                  key=lambda w:(len(w),w))
    cuts = damage(m,complete,longest,best)
    cpu['closure_and_cuts'] += process_time()-t
    t = process_time()
    cold,cost,_ = training(world,[],rule)
    neg = dict(world,lamp=world['lamp'].translate(str.maketrans('01','10')))
    flipped,_,extra = training(neg,prior,rule)
    assert flipped
    certify(flipped,neg,extra)
    control = adaptive(flipped,generate(flipped)[0])[0]
    cpu['controls'] += process_time()-t
    learned = list(dict.fromkeys([t for _,t,_,_,_ in m['changes']]+[w for w in menu.values() if w]+prior))[:16]
    return dict(seed=seed,draw=draw,model=m,charges=charges,paid=paid,menu=list(menu.values()),
                stats=stats,full=len(complete),longest=longest,cuts=cuts,
                cold=cost,cold_ok=bool(cold),complement=control,arms=arms),learned


def summarize(group):
    rows = [r for r in group if 'error' not in r]
    def value(r,a):
        return r['arms'][a]['copies']
    def bill(candidate):
        metrics = {}
        choices = [r['arms']['live' if candidate else min(('pair','batch'),key=lambda a:value(r,a))]
                   for r in rows]
        for key in ('actions','reads','copies'):
            metrics[key] = max((w[key] for w in choices),default=0)
        metrics['partitions'] = max((r['full'] for r in rows),default=0)
        metrics['calibration_calls'] = max((r['charges']['calls'] for r in group),default=0)
        return dict(value=sum(w['copies'] for w in choices),costs=metrics)
    return dict(candidate=bill(True),baseline=bill(False),uncertainty=0,
                valid=len(rows)==len(group)==24,
                signal=sum(value(r,'batch')-value(r,'live') for r in rows),
                noise=sum(r['complement']!=value(r,'live') for r in rows))


def save(name,data,mode):
    p = ROOT/name
    if mode=='record':
        with p.open('xb') as f:
            f.write(data)
    assert p.read_bytes()==data
    print(name,len(data),digest(data))


def main(mode):
    assert __debug__ and mode in ('record','check')
    tick = process_time()
    rule, = open_record((ROOT/'afterword.holo').read_bytes(),PIN,'compass.afterword.v1')
    events,history,prior,cpu,rows = [],[],[],Counter(),{}
    raw = PLAN.read_bytes()
    for key,(start,n,k,l) in zip(json.loads(raw)['holdouts'],GROUPS):
        group = []
        for seed in range(start,start+24):
            try:
                result,new = one(seed,n,k,l,prior,rule,cpu)
            except Cap as e:
                result,new = dict(seed=seed,error=str(e),charges=dict(calls=12000)),prior
            history.append(transition(prior,new,'inherit separating words',len(history)))
            packet = envelope(KIND,new,history,'suggest questions only')
            prior = open_record(packet,digest(packet),KIND)
            group.append(result)
        rows[key] = summarize(group)
        events.extend(group)
        print(key,rows[key],flush=True)
    ctrl,bill,_ = training(dict(edges=[[0,0]]*8,lamp='0'*8),prior,rule)
    events.append(dict(constant=bill,withheld=ctrl is None))
    save('reprise_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),mode)
    save('reprise.holo',packet,mode)
    save('reprise_pairs.json',pack(dict(plan_sha256=digest(raw),trials=['one-persistent-stream'],rows=rows))+b'\n',mode)
    print('process seconds',process_time()-tick,dict(cpu))
    assert ctrl is None


if __name__=='__main__':
    main(sys.argv[1])
