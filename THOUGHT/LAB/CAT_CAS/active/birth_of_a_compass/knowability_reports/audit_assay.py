"""Archive reference acquisitions before privileged counterfactual scoring.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_assay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct adaptive experiments from acquired calibration data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from operator import add
from subprocess import check_output
from time import monotonic,process_time

from assay import TRIPLES, ALL, MODES, acquire, designer
from verify_assay import grade,check_universe


def instrument(panel):
    prefixes = [tuple(accumulate(row,add,initial=0)) for row in panel]
    def read(mask):
        assert mask==ALL or mask.bit_count()==7
        probes = [(j,a,b,c) for j,(a,b,c) in enumerate(TRIPLES) if mask>>j&1]
        return tuple(sum(((p[b]-p[a])*(c-b)>(p[c]-p[b])*(b-a))<<j
                         for j,a,b,c in probes) for p in prefixes)
    return read


def worker(args):
    practice,panels = args
    out = []
    for panel in panels:
        decide = designer()
        read = instrument(panel)
        plans = {m:acquire(m,practice,read,decide) for m in MODES}
        flip = acquire('live',practice,instrument(reversed(panel)),decide)
        for event in flip:
            event['replies'] = [int(format(x,'024b')[::-1],2) for x in event['replies']]
        out.append(dict(plans=plans,noise=int(plans['live']!=flip)))
    return out


def batch(args):
    buf = check_output([sys.executable,'-B','-W','error',__file__,'worker'],
                       input=json.dumps(args).encode())
    return json.loads(buf)


def price(cases,noise):
    scores = {}
    for m in MODES:
        group = [c['scores'][m] for c in cases]
        costs = dict(panels=24,passes=96,comparisons=16128,shots=sum(p['shots'] for p in group))
        scores[m] = dict(value=sum(sum(p['loss']) for p in group),costs=costs)
    best = min(MODES[1:],key=lambda m:scores[m]['value'])
    signal = sum(any(l['witness'] for l in c['links']) for c in cases)
    print(best,signal,noise,{m:p['value'] for m,p in scores.items()},flush=True)
    return dict(candidate=scores['live'],baseline=scores[best],valid=noise==0,
                noise=noise,signal=signal,uncertainty=0)


def main(mode):
    from resource import getrusage,RUSAGE_CHILDREN,RUSAGE_SELF
    from audit_graft import ROOT, digest, seal, envelope, open_record, transition, pack
    from alloy_data import LAB,data
    start = monotonic()
    assert __debug__ and mode in ('record','check')
    path = LAB/'_research/gates/compass-counterfactual/056.plan.json'
    pin = 'fa8257412d1933627acb361ac1ab93c984026a10e2ebdd58238919863aad27f8'
    assert digest(path.read_bytes())==pin
    keys = json.loads(path.read_bytes())['holdouts']
    kind = 'compass.assay.v1'
    check_universe()
    seen = set()
    meta,training = data(0,seen)
    practice = [s for panel in training for s in instrument(panel)(ALL)]
    data(1,seen)
    data(2,seen)
    used = {row for panel in training for row in panel}
    packets = dict(practice=meta,plan=pin)
    panels = {}
    workers = max(1,min(12,len(os.sched_getaffinity(0))-int(os.getloadavg()[0])))
    print('parallel panel workers',workers,flush=True)
    for j,key in enumerate(keys,1):
        files,panels[key] = data(j,seen)
        rows = {row for panel in panels[key] for row in panel}
        stats = dict(unique=len(rows),overlap=len(rows&used))
        used.update(rows)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = pool.map(batch,[(practice,panels[key][i:i+2]) for i in range(0,24,2)])
            results = [case for part in parts for case in part]
        packets[key] = dict(files=files,results=results,stats=stats)
        print(key,stats,'elapsed',monotonic()-start,flush=True)
    buf = envelope(kind,packets,[transition({},packets,'project',0)],'seal reference acquisitions')
    seal('assay.holo',buf,mode=='record')
    saved = open_record(buf,digest(buf),kind)
    assert saved==packets
    ledger,rows = {},{}
    for key in keys:
        trials = saved[key]['results']
        cases = [grade(panel,r['plans']) for panel,r in zip(panels[key],trials,strict=True)]
        ledger[key] = cases
        rows[key] = price(cases,sum(r['noise'] for r in trials))
    seal('assay_ledger.json',pack(ledger)+b'\n',mode=='record')
    seal('assay_pairs.json',pack(dict(plan_sha256=pin,trials=['assay'],rows=rows))+b'\n',mode=='record')
    kids = getrusage(RUSAGE_CHILDREN)
    print('wall',monotonic()-start,'CPU',process_time()+kids.ru_utime+kids.ru_stime,
          'max RSS KiB parent/largest child',getrusage(RUSAGE_SELF).ru_maxrss,kids.ru_maxrss)


if __name__=='__main__':
    if sys.argv[1]=='worker':
        print(json.dumps(worker(json.load(sys.stdin))))
    else:
        main(sys.argv[1])
