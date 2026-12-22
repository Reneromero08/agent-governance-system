"""Train, seal, acquire, then measure access from independent interval tables.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import sys
import json
from resource import getrusage, RUSAGE_SELF
from time import monotonic, process_time

from audit_graft import ROOT, digest, seal, envelope, open_record, transition
from audit_vantage import pack
from alloy import MODES,deploy
from alloy_eigen import train,policies,torch
from alloy_data import LAB,data
from verify_alloy import same_labels,verify


PLAN = LAB/'_research/gates/compass-counterfactual/055.plan.json'
PIN = '0f427c2e53f645255c65871892b163fa4de62012cf246af5e82099b4146077b1'
TRAIN,DEPLOY = 'compass.alloy.learn.v1','compass.alloy.read.v1'


def sources():
    folder = LAB/'EIGEN_HOLO/eigen_buddy/core'
    return {p:digest((folder/(p+'.py')).read_bytes())
            for p in ('engine','curvature','phase','attention')}


def boundary(kind,name,payload,mode):
    if mode=='verify':
        buf = (ROOT/name).read_bytes()
    else:
        buf = envelope(kind,payload,[transition({},payload,'project',0)],'seal destructive study')
        seal(name,buf,mode=='record')
    decoded = open_record(buf,digest(buf),kind)
    if mode!='verify':
        assert decoded==payload
    return decoded


def price(reports,noise):
    plans = {}
    for m in MODES:
        stats = [r['scores'][m] for r in reports]
        costs = dict(panels=len(stats),signals=len(stats)*24,shots=sum(s['shots'] for s in stats),
                     rounds=dict(live=3,first=1,second=2,empirical=3).get(m,0))
        plans[m] = dict(value=sum(s['pairs'] for s in stats),costs=costs)
    best = min(MODES[1:],key=lambda m:plans[m]['value'])
    signal = sum(r['depth']>=2 for r in reports)
    print('best',best,'signal',signal,'noise',noise,'optimum',sum(r['optimum'] for r in reports),
          {m:p['value'] for m,p in plans.items()},flush=True)
    return dict(candidate=plans['live'],baseline=plans[best],valid=noise==0,
                noise=noise,signal=signal,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check','verify','grade')
    grade = mode=='grade'
    if grade:
        mode = 'verify'
    if mode=='verify':
        for name,pin in (
            ('alloy_policy.holo','1b3c138ce595cb22095b6db1fb9caffe9cdccd996c6e644a3d2b8a80244ee482'),
            ('alloy.holo','09b80b5139666fcee2e898a82031826d9e6f6365267c0dce3890adfb41eb85d2')):
            assert digest((ROOT/name).read_bytes())==pin
    start,cpu = monotonic(),process_time()
    assert digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    seen = set()
    meta,learn = data(0,seen)
    payload = None if mode=='verify' else dict(train=train(learn),source=meta,core=sources(),
                                                torch=str(torch.__version__))
    restored = boundary(TRAIN,'alloy_policy.holo',payload,mode)
    assert restored['source']==meta and restored['core']==sources()
    tables = policies(restored['train'])
    print('training CPU',process_time()-cpu,'wall',monotonic()-start,flush=True)
    raw,programs = {},{}
    used = set(row for p in learn for row in p)
    stats = {}
    cpu2 = process_time()
    for j,k in enumerate(keys,1):
        files,raw[k] = data(j,seen)
        observed = set(row for p in raw[k] for row in p)
        stats[k] = dict(unique=len(observed),overlap=len(used&observed),
                        distinct=sum(m['unique'] for m in files))
        used.update(observed)
        print(k,stats[k],flush=True)
        if mode!='verify':
            trials = [dict(file=f,plans={}) for f in files]
            timing = {}
            for m in MODES:
                t = process_time()
                for sample,r in zip(raw[k],trials,strict=True):
                    r['plans'][m] = deploy(sample,m,tables.get(m))
                timing[m] = round(process_time()-t,4)
            programs[k] = trials
            print(k,timing,flush=True)
        else:
            programs[k] = files
    saved = boundary(DEPLOY,'alloy.holo',programs,mode)
    cpu3 = process_time()
    print('acquisition and seal CPU',cpu3-cpu2,flush=True)
    rows,ledger = {},{}
    for k in keys:
        noise = 0
        items = []
        for j,(sample,trial) in enumerate(zip(raw[k],saved[k],strict=True)):
            if mode=='verify':
                assert trial['file']==programs[k][j]
            logs = trial['plans']
            items.append(verify(sample,logs,tables))
            flip = deploy(tuple(reversed(sample)),'live',tables['live'])
            noise += int(not same_labels(logs['live'],flip))
        ledger[k] = dict(data=stats[k],cases=items)
        rows[k] = price(items,noise)
    seal('alloy_ledger.json',pack(ledger)+b'\n',mode=='record' or grade)
    pairs = dict(plan_sha256=PIN,trials=['alloy'],rows=rows)
    seal('alloy_pairs.json',pack(pairs)+b'\n',mode=='record' or grade)
    print('grade CPU',process_time()-cpu3,'total wall',monotonic()-start,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
