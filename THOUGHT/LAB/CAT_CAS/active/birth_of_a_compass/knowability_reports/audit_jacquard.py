"""Blind operational address forecasts with an independent counterfactual audit.

FRAME: readout
OFF-FRAME: anonymous route learning from disposable rehearsals
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_jacquard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile predictable experiments across unidentified recurring routes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter
import json
from random import Random
from resource import getrusage,RUSAGE_CHILDREN,RUSAGE_SELF
import sys
from time import monotonic,process_time

from audit_graft import ROOT,digest,seal,envelope,open_record,transition,pack
from audit_twill import exclusions,extract,LAB
from jacquard import Controller,MODES
from verify_jacquard import verify

PLAN = LAB/'_research/gates/compass-counterfactual/058.plan.json'
PIN = '3cceb0392d9fd4cd1b81e0c01f87348658a382c3de0e7b8723f2bd0ad4406366'
KIND = 'compass.jacquard.v1'


def routes(i):
    ports = [[16*(s//16)+(s+1)%16 for s in range(256)],[(s+16)%256 for s in range(256)]]
    schedule = [0]*4+[1]*4
    Random(58000+i).shuffle(schedule)
    return [ports[a] for a in schedule]


def run(bits,path,mode):
    sensor = Controller(mode)
    h,z = bits[:],[0]*256
    log = []
    for route in path:
        for u in range(3):
            hist = Counter(zip(h,z))
            mask,forecast,options,width = sensor.decide(hist)
            log.append(dict(hist=sorted([a,b,n] for (a,b),n in hist.items()),
                            mask=sorted(mask),options=options,width=width,
                            forecast=sorted([a,b,v] for (a,b),v in forecast.items())))
            if u==2:
                guess = [forecast[a,b] for a,b in zip(h,z)]
            reply = [int(h[j] in mask) for j in route]
            if u==2:
                assert guess==reply
                h = [2*a+b for a,b in zip(h,reply)]
            else:
                z = [2*a+b for a,b in zip(z,reply)]
    return log


def record(i,info,bits):
    path = routes(i)
    logs = {m:run(bits,path,m) for m in MODES}
    flip = run(bits[::-1],[[255-v for v in reversed(r)] for r in path],'live')
    return dict(file=info,logs=logs,noise=int(logs['live']!=flip))


def price(cases,noise):
    costs = dict(tiles=len(cases),rounds=len(cases)*8,bits=len(cases)*8*768)
    totals = {m:sum(c['scores'][m] for c in cases) for m in MODES}
    best = min(MODES[1:],key=totals.get)
    signal = sum(bool(c['links']) for c in cases)
    print('best',best,'noise',noise,'signal',signal,totals,flush=True)
    return dict(candidate=dict(value=totals['live'],costs=costs),
                baseline=dict(value=totals[best],costs=costs),
                signal=signal,noise=noise,uncertainty=0,valid=noise==0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    plan = PLAN.read_bytes()
    assert digest(plan)==PIN
    keys = json.loads(plan)['holdouts']
    seen = exclusions()
    prior = open_record((ROOT/'twill.holo').read_bytes(),
        '41b364e7eaffa5b4a7aca2c743b3f1a1194de0a9312fbfcf1006fc8e92e20ce9','compass.twill.v1')
    seen.update(case['file']['sha'] for k in ('twill-code','twill-images') for case in prior[k])
    assert len(seen)==168
    files,packets = {},dict(plan=PIN)
    for key,family in zip(keys,(0,2),strict=True):
        files[key] = extract(family,seen)
        packets[key] = [record(i,f,bits) for i,(f,bits) in enumerate(files[key])]
        print(key,monotonic()-start,flush=True)
    buf = envelope(KIND,packets,[transition({},packets,'project',0)],'commit projected deployments')
    seal('jacquard.holo',buf,mode=='record')
    saved = open_record(buf,digest(buf),KIND)
    assert saved==packets
    ledger,rows = {},{}
    for key in keys:
        cases = []
        for i,((f,bits),trial) in enumerate(zip(files[key],saved[key],strict=True)):
            assert trial['file']==f
            cases.append(verify(bits,routes(i),trial['logs']))
        ledger[key] = cases
        rows[key] = price(cases,sum(t['noise'] for t in saved[key]))
    seal('jacquard_ledger.json',pack(ledger)+b'\n',mode=='record')
    seal('jacquard_pairs.json',pack(dict(plan_sha256=PIN,trials=['jacquard'],rows=rows))+b'\n',mode=='record')
    kids = getrusage(RUSAGE_CHILDREN)
    print('wall',monotonic()-start,'CPU',process_time()+kids.ru_utime+kids.ru_stime,
          'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
