"""Frozen transfer, controls, independent structural checks and byte replay.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
import resource
import sys
from collections import Counter
from random import Random
from time import process_time

from audit_vantage import ROOT,digest,envelope,open_record,pack,transition
from audit_graft import seal
from cedar import acquire,forest,unshared,price
from cedar_induce import calibrate,formulas
from cedar_check import borrow,census,certify,combine,forced,literal,outside,signature

KIND = 'compass.cedar.v1'


def panel():
    rng = Random(321222)
    for n in (12,32,96,256):
        for unused in (0,n//4,0):
            bag = [1<<i for i in range(n)]
            rng.shuffle(bag)
            bag = bag[:n-unused]
            while len(bag)>1:
                left = bag.pop(rng.randrange(len(bag)))
                right = bag.pop(rng.randrange(len(bag)))
                bag.append([rng.choice(['and','or']),left,right])
            yield 'random',n,bag[0]
    for n in (12,32):
        yield 'pairs',n,combine('or',[['and',1<<i,2<<i] for i in range(0,n,2)])


def store(state):
    packet = envelope(KIND,state,[transition({},state,'compile',0)],'predict switch subsets')
    obj = open_record(packet,digest(packet),KIND)
    assert pack(obj)==pack(state)
    return packet,obj


def run(n,tree,code,sharing,requests,timer):
    reads = []
    def read(x):
        assert 0<=x<1<<n
        v = borrow(literal(tree,x))
        reads.append((x,v))
        return v
    t = process_time()
    a = acquire(n,read,code,sharing)
    timer['acquire'] += process_time()-t
    a['reads'] = reads
    stats = a['stats']
    assert len(reads)==stats['calls']==len(dict(reads))
    stats['sent_bits'] = n*len(reads)
    if a['status']!='complete':
        assert not sharing
        return a
    t = process_time()
    packet,obj = store(dict(controller=code,program=a['program']))
    timer['archive'] += process_time()-t
    a.update(size=len(packet),pin=digest(packet))
    p,c = obj['program'],obj['controller']
    t = process_time()
    if sharing:
        certify(tree,p,c)
        assert stats['introduced']==signature(tree)[0].bit_count()
        assert stats['subproblems']<=n+1 and stats.get('transfer_questions',0)<=n*n
    timer['certificate'] += process_time()-t
    infer = forest if sharing else unshared
    t = process_time()
    guesses = [infer(p,x,c) for x in requests]
    timer['predict'] += process_time()-t
    assert guesses==[literal(tree,x) for x in requests]
    stats['fresh_unique'] = len(set(requests)-set(dict(reads)))
    return a


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    learned = calibrate()
    synth = process_time()-start
    print('induced',learned,'CPU',synth,flush=True)
    packet,restored = store(dict(controller=learned))
    code = restored['controller']
    formulas.cache_clear()
    t = process_time()
    assert pack(calibrate())==pack(code)
    print('cold CPU',process_time()-t)
    direct = dict(role=[0,1,0,14],reuse=[1,234])
    substitute = dict(role=[0,1,0,14],reuse=[2,234])
    small = census(code)
    miss = outside(code)
    print('census',small,'outside',miss,flush=True)
    timers = {k:Counter() for k in ['live','direct','substitute','unshared']}
    cases = []
    rng = Random(321223)
    for family,n,tree in panel():
        requests = [rng.getrandbits(n) for _ in range(256)]
        row = dict(family=family,n=n,tree=tree,cap=price(n),round_floor=forced(n),
                   fixed=(1<<n)-2,requests=requests)
        for arm,policy in zip(timers,[code,direct,substitute,code],strict=True):
            row[arm] = run(n,tree,policy,arm!='unshared',requests,timers[arm])
        assert row['direct']['reads']==row['live']['reads']
        cases.append(row)
        print(family,n,row['round_floor'],[row[k]['stats']['calls'] for k in timers],
              row['unshared']['status'],row['live']['stats'],flush=True)
    for k,timer in timers.items():
        print(k,dict(timer),sum(row[k].get('size',0) for row in cases),
              dict(sum((Counter(row[k]['stats']) for row in cases),Counter())))
    stream = dict(plan=digest((ROOT/'CEDAR_TEST.md').read_bytes()),controller=digest(packet),
                  census=small,outside=miss,cases=cases)
    seal('cedar.holo',packet,mode=='record')
    seal('cedar_stream.json',pack(stream)+b'\n',mode=='record')
    print('CPU',process_time()-start,'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
