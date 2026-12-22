"""Freeze streaming programs, collect paired forecasts, then reveal the faults.

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_damask.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor
"""
from fractions import Fraction
from hashlib import sha256
import json
import os
from resource import getrusage,RUSAGE_SELF
from statistics import stdev
import sys
from time import monotonic,process_time

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from audit_graft import ROOT,digest,seal,envelope,open_record,transition,pack

LAB = ROOT.parents[3]
sys.path[:0] = [str(ROOT.parent/'repair_geometry'),str(LAB/'_refactor'),str(LAB)]
import compass_compression as baseline
import freeze_repair as freeze
import learner_repair as learner
import score_repair as score
from private_repair import trial_data,TYPES
from damask import build,programs,estimator,predict,run,BITS,WORDS,N,MODES
from verify_damask import audit

PLAN = LAB/'_research/gates/compass-counterfactual/059.plan.json'
PIN = '115cb1cd7120429f6ea66ef178123e4d626cbfafebd346030bfef5d524107c63'


def commit(name,data,record):
    kind = 'compass.'+name+'.v1'
    raw = envelope(kind,data,[transition({},data,'project',0)],'lock '+name)
    seal(name+'.holo',raw,record)
    saved = open_record(raw,digest(raw),kind)
    assert saved==data
    return saved,digest(raw)


def deploy(model,panel,plan):
    tables = programs(plan)
    rows = np.array(model.a,dtype=float)/float(model.den)
    codes = {m:run(t,BITS) for m,t in tables.items()}
    codes['full'] = WORDS
    inc = {m:estimator(rows,c) for m,c in codes.items()}
    actions = np.full(N,model.action,dtype=int)
    sessions,raw = [],[]
    for slot in range(6):
        y = trial_data(panel,slot,actions)
        meter,path = sha256(),sha256()
        bits = np.empty((11,N),dtype=int)
        for start in range(0,N,32):
            sl = slice(start,start+32)
            reads,receipt = freeze.borrow(y[sl],[792386,panel,slot,start])
            assert np.array_equal(reads,y[sl])
            meter.update(freeze.journal(receipt))
            path.update(actions[sl].astype('<u2').tobytes()+reads.tobytes())
            bits[:,sl] = (reads.sum(2)>=3).T
        counts = {m:np.bincount(run(t,bits),minlength=16) for m,t in tables.items()}
        words = (1<<np.arange(11)) @ bits
        counts['full'] = np.bincount(words,minlength=N)
        raw.append(np.packbits(np.count_nonzero(y,axis=2)>=3,axis=1,
                               bitorder='little').view('<u2').ravel())
        sessions.append(dict(slot=slot,tape=meter.hexdigest(),path=path.hexdigest(),
                             counts={m:c.tolist() for m,c in counts.items()},
                             pred={m:predict(inc[m],c) for m,c in counts.items()}))
    return sessions,raw


def price(panel,model,items):
    transform = score.physical_coordinates(panel,model.family,model.basis)
    assert len(score.HELD)==1254 and learner.Q==4096
    _,den = score.gram()
    losses = {}
    for item in items:
        kind,bias = score.secret(panel,item['slot'])
        cell = {}
        for m in MODES:
            w = transform @ np.array(item['pred'][m],dtype=np.int64)
            assert max(abs(w))<=4096
            best,gain = score.price(bias*2048,w)
            assert ((best-gain)*den).denominator==1
            cell[m] = int((best-gain)*den)
        losses[kind] = dict(center=int(best*den),loss=cell)
    assert set(losses)==set(TYPES)
    return losses


def compare(cases,kind):
    assert len(cases)==32
    costs = dict(charts=32,events=32*6*N,sensor_bits=32*6*N*132,state_bits=4,entries=352)
    data = [c['scores'][kind] for c in cases]
    def risk(m):
        return [Fraction(r['loss'][m]*1000000,r['center']) for r in data]
    totals = {m:round(sum(risk(m))/32) for m in MODES}
    best = min(MODES[1:-1],key=totals.get)
    diff = [float(x-y) for x,y in zip(risk(best),risk('live'))]
    signal = sum(c['signal'] for c in cases)
    noise = sum(c['noise'] for c in cases)
    print(kind,totals,best,'paired 2SE',2*stdev(diff)/32**.5,
          'signal',signal,'noise',noise,flush=True)
    return dict(candidate=dict(value=totals['live'],costs=costs),
                baseline=dict(value=totals[best],costs=costs),
                signal=signal,noise=noise,uncertainty=0,valid=noise==0)


def main(mode):
    assert __debug__ and mode in ('record','check','grade')
    start = monotonic()
    baseline.verify()
    assert digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    charts,models = [],[]
    for panel in range(5900000,5900064):
        prior,receipt = freeze.lower(*freeze.private(panel),seed=panel+1)
        model = learner.Instrument(prior)
        models.append(model)
        charts.append(dict(panel=panel,action=int(model.action),calibration=receipt,
                           plan=build(model.a,model.den)))
        if len(charts)%16==0:
            print('programs',len(charts),monotonic()-start,flush=True)
    saved,pin = commit('damask_programs',dict(plan=PIN,charts=charts),mode=='record')
    sessions,words = [],[]
    for model,c in zip(models,saved['charts'],strict=True):
        assert model.action==c['action']
        items,raw = deploy(model,c['panel'],c['plan'])
        sessions.append(items)
        words.append(raw)
    sealed,_ = commit('damask',dict(programs=pin,sessions=sessions),mode=='record')
    print('acquired',monotonic()-start,flush=True)
    ledger,rows = {},{}
    for i,key in enumerate(keys):
        cases = []
        for j in range(i*32,i*32+32):
            model,c = models[j],saved['charts'][j]
            items = sealed['sessions'][j]
            checks = audit(model,c['plan'],items,words[j])
            cases.append(dict(panel=c['panel'],scores=price(c['panel'],model,items),**checks))
        ledger[key] = cases
        rows[key] = compare(cases,key.split('-')[-1])
    seal('damask_ledger.json',pack(ledger)+b'\n',mode!='check')
    seal('damask_pairs.json',pack(dict(plan_sha256=PIN,trials=['damask'],rows=rows))+b'\n',mode!='check')
    print('wall',monotonic()-start,'CPU',process_time(),'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
