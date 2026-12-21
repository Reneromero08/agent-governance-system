"""Paid alarms, changes of service, held-out devices and exact ablations.

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B audit_slope.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from collections import Counter
from random import Random
from resource import getrusage,RUSAGE_SELF
from time import process_time
import json
import sys

from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from duel import predict
from slope import learn
from slope_check import check,census,certify_small

KIND = 'compass.slope.v1'
DUEL = '1afebd5936354d7b4c6639eb595dc3d295a0c121bab2f0f053d881999a802330'


def stream():
    raw = (ROOT/'duel_broken.json').read_bytes()
    assert digest(raw)==DUEL
    old = json.loads(raw)['transcript']
    prior = []
    for key,y in old['paid']:
        if all(a==1 for _,a in key):
            x = sum(1<<i for i,_ in key)
            prior.append([x,int(y!=predict(old['program'],[(x>>i)&1 for i in range(4)]))])
    assert len(prior)==11 and not any(y for _,y in prior)
    for j,broken in enumerate((True,True,False,True)):
        values = []
        for x in range(16):
            args = [(x>>i)&1 for i in range(4)]
            out = (sum(args)+int(broken and x==15))%3
            values.append(int(out!=predict(old['program'],args)))
        yield 'duel'+str(j),4,values,prior if j==0 else [],j==0
    for t in census():
        yield 'all'+str(t),4,[(t>>i)&1 for i in range(16)],[],True

    rng = Random(1008101)
    for n in (7,9,12):
        for j in range(2):
            if j==0:
                sign = rng.getrandbits(n)
            else:
                sign ^= 1<<rng.randrange(n)
            values = [int((x^sign).bit_count()>n//2) for x in range(1<<n)]
            for k in range(2):
                yield f'n{n}-threshold{j}-{k}',n,values,[],j==k==0
        for j in range(4):
            sign = rng.getrandbits(n)
            terms = [sum(1<<i for i in rng.sample(range(n),rng.randint(2,n-1)))
                     for _ in range(n)]
            values = [int(any(v&(x^sign)==v for v in terms)) for x in range(1<<n)]
            for k in range(2):
                yield f'n{n}-dnf{j}-{k}',n,values,[],False
        for label,fn in [('literal',lambda x:x&1),('zero',lambda x:0),('one',lambda x:1)]:
            yield f'n{n}-'+label,n,[fn(x) for x in range(1<<n)],[],False


class Limit(Exception):
    pass


def oracle(values,budget=None):
    loan = bytearray([177])
    def read(x):
        if budget is not None and x.bit_count()>budget:
            raise Limit
        loan[0] ^= values[x]
        response = loan[0]^177
        loan[0] ^= values[x]
        assert loan[0]==177
        return response
    return read


def outside():
    seen = set(census())
    stats = Counter()
    first = {}
    for t in range(65536):
        if t in seen:
            continue
        values = [(t>>x)&1 for x in range(16)]
        try:
            run = learn(4,oracle(values),plan=False)
            assert int(run['truth'],16)!=t
            result = 'wrong'
        except ValueError:
            result = 'contradiction'
        stats[result] += 1
        first.setdefault(result,t)
    return dict(counts=dict(stats),first=first)


def run(record):
    cpu = Counter()
    rows = []
    start = process_time()
    for tag,n,values,prior,reset in stream():
        if reset:
            bank,path = {},[]
        row = dict(tag=tag,n=n,prior=prior)
        cpu['setup'] += process_time()-start
        start = process_time()
        live = row['live'] = learn(n,oracle(values),bank,prior)
        cpu['live'] += process_time()-start
        start = process_time()
        updated = dict(audit=live['audit'])
        path.append(transition(bank,updated,'compile_audit',len(path)))
        packet = envelope(KIND,updated,path,'test a replacement service')
        row.update(size=len(packet),pin=digest(packet))
        bank = open_record(packet,row['pin'],KIND)
        assert updated==bank
        cpu['holo'] += process_time()-start
        start = process_time()
        cold = learn(n,oracle(values),prior=prior)
        assert cold['truth']==live['truth'] and cold['audit']==live['audit']
        row['cold'] = dict(cost=len(cold['paid']),peak=cold['peak'],rounds=cold['work']['rounds'])
        cpu['cold'] += process_time()-start
        start = process_time()
        try:
            limited = learn(n,oracle(values,3),prior=prior,plan=False)
            assert limited['truth']==live['truth']
            row['ceiling'] = True
        except Limit:
            row['ceiling'] = False
        cpu['ceiling'] += process_time()-start
        start = process_time()
        # With no implication between separate settings, query every
        # unobserved value. This is also the direct lookup comparator.
        observed = dict(prior)
        independent = oracle(values)
        for x in sorted(range(1<<n),key=lambda a:(a.bit_count(),a)):
            if x not in observed:
                observed[x] = independent(x)
        assert all(observed[x]==v for x,v in enumerate(values))
        row['direct'] = len(observed)-len(prior)
        cpu['direct'] += process_time()-start
        start = process_time()
        row['oracle'] = check(n,values,live,prior,reset)
        assert row['oracle']['limited']==row['ceiling']
        if not reset:
            assert check(n,values,cold,prior)==row['oracle']
        if tag.startswith('all'):
            row['rival'] = certify_small(int(live['truth'],16),live)
        rows.append(row)
        cpu['verification'] += process_time()-start
        if not tag.startswith('all') and (n==12 or n==4):
            print(tag,len(live['paid']),len(cold['paid']),live['peak'],
                  len(live['audit']),row['oracle'],flush=True)
        start = process_time()
    noise = outside()
    cpu['outside'] += process_time()-start
    start = process_time()
    seal('slope.holo',packet,record)
    seal('slope_stream.json',pack(rows)+b'\n',record)
    seal('slope_outside.json',pack(noise)+b'\n',record)
    cpu['archive'] += process_time()-start
    print(len(rows),noise,dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
