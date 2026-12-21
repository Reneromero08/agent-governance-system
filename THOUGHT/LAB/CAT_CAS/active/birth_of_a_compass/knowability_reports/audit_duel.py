"""Frozen stream of anonymous sequential services with sparse interaction caps.

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B audit_duel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
"""
from collections import Counter
from itertools import permutations,product
from math import comb
from random import Random
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from duel import learn,predict,legal
from duel_check import recipient,shadow,exhaustive

KIND = 'compass.duel.v1'


def worlds():
    rng = Random(1007101)
    def gate(q,fn):
        return [fn(a,b) if a*b else a+b for a,b in product(range(q),repeat=2)]
    def scramble(q,tables):
        ids = list(range(1+len(tables)))
        rng.shuffle(ids)
        single = []
        for _ in ids:
            symbols = list(range(1,q))
            rng.shuffle(symbols)
            single.append([0]+symbols)
        names = list(range(q))
        rng.shuffle(names)
        return dict(names=names,single=single,steps=list(zip(ids,[list(range(q))*q]+tables)))
    for cells in product(range(3),repeat=4):
        t = gate(3,lambda a,b:cells[2*(a-1)+b-1])
        yield scramble(3,[t]*4)
    for n,q in [(6,3),(17,4),(39,3),(96,3)]:
        for fn in [lambda a,b:int(a==b==2),lambda a,b:(a+b)%q,lambda a,b:rng.randrange(q)]:
            yield scramble(q,[gate(q,fn)]*(n-1))
        yield scramble(q,[gate(q,lambda a,b:rng.randrange(q)) for _ in range(n-1)])
    perms = list(permutations(range(3)))
    t = gate(6,lambda a,b:perms.index(tuple(perms[a][j] for j in perms[b])))
    for n in (6,21):
        yield scramble(6,[t]*(n-1))


def reader(w):
    tape = bytearray([123])
    q = len(w['names'])
    def read(point):
        x = dict(point)
        z = 0
        for i,t in w['steps']:
            z = t[z*q+w['single'][i][x.get(i,0)]]
        value = w['names'][z]
        tape[0] ^= value
        answer = tape[0]^123
        tape[0] ^= value
        assert tape[0]==123
        return answer
    return read


def broken():
    # Identical wiring, only one unobservable answer changes.
    def service(point,spike):
        x = dict(point)
        return (sum(x.values())+int(spike and all(x.get(i)==1 for i in range(4))))%3
    a,b = [learn(4,3,lambda p:service(p,flag),None) for flag in (False,True)]
    assert a==b
    wrong = [list(x) for x in product(range(3),repeat=4)
             if predict(b['program'],x)!=service(tuple(enumerate(x)),True)]
    assert wrong==[[1,1,1,1]]
    print('broken promise, same transcript',len(a['paid']),'wrong',wrong)
    return dict(transcript=a,wrong=wrong)


def run(record):
    rng = Random(1007201)
    rows,history,bank = [],[],{}
    cpu = Counter()
    for idx,w in enumerate(worlds()):
        n,q = len(w['steps']),len(w['names'])
        row = dict(idx=idx,n=n,q=q,grid=sum(comb(n,k)*(q-1)**k for k in range(4)))
        start = process_time()
        updated = bank.copy()
        live = row['live'] = learn(n,q,reader(w),updated)
        assert live['program'] is not None
        cpu['live'] += process_time()-start
        start = process_time()
        history.append(transition(bank,updated,'compile_rivals',idx))
        packet = envelope(KIND,updated,history,'test candidate last actions')
        row.update(size=len(packet),pin=digest(packet))
        bank = open_record(packet,row['pin'],KIND)
        cpu['holo'] += process_time()-start
        start = process_time()
        cold = learn(n,q,reader(w),None)
        assert all(live[k]==cold[k] for k in ('trace','paid','program'))
        row['cold'] = cold['work']
        cpu['cold'] += process_time()-start
        start = process_time()
        sham = learn(n,q,reader(w),None,True)
        row['sham'] = dict(work=sham['work'],finished=sham['program'] is not None,
                           decisions=len(sham['trace']))
        cpu['fixed'] += process_time()-start
        start = process_time()
        row['fixed'] = recipient(n,q,live)
        cpu['recipient'] += process_time()-start
        start = process_time()
        active = set(range(n))
        row['shadow'] = 0
        for entry in live['trace']:
            options,attempts = shadow(w,active)
            row['shadow'] += attempts
            assert options==entry['menu']==legal(live['program'],active)
            active.remove(min(options))
        assert all(x['menu']==y['menu'] for x,y in zip(sham['trace'],live['trace']))
        cpu['shadow'] += process_time()-start
        start = process_time()
        raw = reader(w)
        if n<=6:
            row['all'] = exhaustive(n,q,raw,live['program'])
        else:
            for _ in range(64):
                x = [rng.randrange(q) for _ in range(n)]
                assert predict(live['program'],x)==raw(tuple(enumerate(x)))
        cpu['external'] += process_time()-start
        rows.append(row)
        if idx>=81:
            print(idx,n,q,live['work'],row['sham']['finished'],flush=True)
    start = process_time()
    negative = broken()
    seal('duel.holo',packet,record)
    seal('duel_stream.json',pack(rows)+b'\n',record)
    seal('duel_broken.json',pack(negative)+b'\n',record)
    cpu['archive'] += process_time()-start
    print('devices',len(rows),'library',len(bank),'cpu',dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
