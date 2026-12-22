"""Audit the first live higher-order experiment and transfer on previously unseen inputs.

FRAME: readout
OFF-FRAME: learned measurement programs for changing inputs on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_sienna.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn model-generated observations into a physical experiment on a new context
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated rounding and Gaussian contexts with fixed weights, no deployment claim
"""
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, open_record, transition
from audit_fresco import LAB, Port, infer, mag, source
from sienna import Book, train, transfer, fresh, pairs, predict, simple, METHODS

PLAN = LAB/'_research/gates/compass-counterfactual/073.plan.json'
PIN = '60cd107a83c6e298cb7ad7b9bac8fc5d2e1282782af6991db648fe8382062638'
KIND = 'compass.sienna.v1'
FRESCO = 'c45b37a4a9e40f22a54ad133b1f307c1695103f51d37b8092b65e1cc6eead259'


def inherited():
    for name, pin in [('fresco.py','543c9135739a150b4d03cf71ae37494f94904f92d90bea5c17eb5c77e48fbe0d'),
                      ('audit_fresco.py','63f9bb33b62893737348799e947be976e8259ec230790455e56b6135790b8167')]:
        assert digest((ROOT/name).read_bytes()) == pin
    older = open_record((ROOT/'fresco.holo').read_bytes(), FRESCO, 'compass.fresco.v1')
    assert digest((ROOT/'mica.holo').read_bytes()) == older['parent']
    return source()


def setup(label, seed, pair):
    port = Port('mica-'+label.split('-')[1]+'-complex-'+str(seed), seed)
    basis, evidence = infer(port, *pair)
    assert len(basis) == 8 and evidence['valid'] and min(evidence['singletons']) > 1e-9
    assert all(g['deletion'] > 1e-9 for g in evidence['generators'])
    assert np.all(np.count_nonzero(basis,axis=0)==1)
    return port, basis, evidence


class Context:
    def __init__(self, setup_data, index):
        self.port, self.basis, _ = setup_data
        self.port.batches[1] = self.port.batches[1][index:index+1]
        self.base = self.port.raw(1)
        self.norm = np.linalg.norm(self.base)
        self.original = self.rms(self.base)
        self.cache, self.guard = {}, 0.

    def rms(self, y):
        return float(np.mean(abs(y[0,:1+self.port.seed%2])**2)**.5)

    def read(self, x):
        if x not in self.cache:
            turn = (np.array(x)*np.pi/12)@self.basis
            error = mag(self.port.read(turn,False,'guard',1)-self.base)/self.norm
            assert error <= 1e-9
            self.guard = max(self.guard, float(error))
            self.cache[x] = self.rms(self.port.read(turn,True,'rounded',1))-self.original
        return self.cache[x]


def lookup(log):
    data = {tuple(x):y for x,y in log}
    return lambda x:data[x]


def develop(label, seed, pair):
    installation = setup(label, seed, pair)
    ctx = Context(installation, 0)
    result = dict(seed=seed, evidence=installation[2])
    for method in ('live','direct'):
        paid = Book(ctx.read, 225)
        plan = train(paid,method=='live')
        assert all(np.count_nonzero(cmd) <= 2 for cmd in paid.data)
        cold = Book(lookup(paid.log()),225)
        assert pack(train(cold,method=='live')) == pack(plan) and cold.log() == paid.log()
        result[method] = dict(plan=plan, log=paid.log())
    result.update(guard=ctx.guard,costs=ctx.port.cost)
    return result


def late_commands(seed, index):
    rng = np.random.default_rng(seed+50000+index)
    out = []
    while len(out) < 512:
        x = tuple(rng.integers(0,6,size=8).tolist())
        if np.count_nonzero(x) >= 4 and x not in out:
            out.append(x)
    return out


def acquisition(read, dev, method, commands):
    book = Book(read, 280)
    if method == 'pairs':
        pairs(book)
        return dict(log=book.log(), meta={}, output=simple(book.data,commands,True).tolist())
    op = 'sum'
    if method == 'fresh':
        model, meta = fresh(book)
    else:
        plan = dev[method if method == 'direct' else 'live']['plan']
        op = plan.get('op')
        if method == 'without':
            history = dev['paid']
            return dict(log=history, meta={}, output=simple(
                {tuple(x):y for x,y in history},commands,False).tolist() if history else None)
        if method == 'direct_rule' and len(plan.get('rule') or []) != 8:
            return dict(log=[], meta=dict(failure='different order'), output=None)
        # An ablation changes only the level, never the set of observed rows.
        fixed = dev.get('fixed_rows') if method == 'stale' else None
        model, meta = transfer(book,plan,method,fixed)
    out = None
    if model is not None:
        forecast = predict(model,commands,op)
        assert all(x not in book.data for x in commands)
        if np.isfinite(forecast).all():
            out = forecast.tolist()
    return dict(log=book.log(), meta=meta, output=out)


def acquire(label, dev, index, pair):
    seed = dev['seed']
    setup_data = setup(label,seed,pair)
    assert pack(setup_data[2]) == pack(dev['evidence'])
    ctx = Context(setup_data,index)
    commands = late_commands(seed,index)
    arms = {}
    for method in METHODS:
        # No test command is visible to the acquisition routines.
        row = acquisition(ctx.read,dev,method,commands)
        cold = acquisition(lookup(row['log']),dev,method,commands)
        assert pack(row) == pack(cold)
        arms[method] = row
    paid = arms['live']['log']
    for method in ('stale','direct_rule','without'):
        locked = dict(dev,paid=paid,fixed_rows=arms['live']['meta'].get('rows'))
        item = acquisition(lookup(paid),locked,method,commands)
        if method != 'direct_rule' or item['log']:
            assert item['log'] == paid
        arms[method] = dict(output=item['output'],meta=item['meta'])
    return dict(seed=seed,index=index,arms=arms,guard=ctx.guard,costs=ctx.port.cost,
                commands=digest(pack(commands)))


def evaluate(entry, truth):
    y = entry['output']
    if y is None:
        return dict(success=False,wrong=list(range(256)),winner=None,error=None)
    a = np.array(y)
    err = float(mag(a-truth)/mag(truth))
    wrong = np.flatnonzero(np.argmin(abs(a).reshape(-1,2),axis=1) !=
                           np.argmin(abs(truth).reshape(-1,2),axis=1)).tolist()
    winner = int(np.argmin(abs(a)))
    return dict(error=err,wrong=wrong,winner=winner,
                success=not wrong and winner==int(np.argmin(abs(truth))) and err <= 1e-6)


def grade(label, record, pair):
    seed, index = record['seed'], record['index']
    ctx = Context(setup(label,seed,pair),index)
    commands = late_commands(seed,index)
    assert digest(pack(commands)) == record['commands']
    truth = np.array([ctx.read(cmd) for cmd in commands])
    results = {name:evaluate(row,truth) for name,row in record['arms'].items()}
    opt = int(np.argmin(abs(truth)))
    live, stale = results['live'], results['stale']
    signal = live['success'] and (bool(stale['wrong']) or stale['winner'] != opt)
    return dict(seed=seed,index=index,results=results,truth=truth.tolist(),winner=opt,
                signal=signal,guard=ctx.guard,original=ctx.original,costs=ctx.port.cost)


def scores(dev, reads, tests):
    def score(method):
        training = [len(d[method]['log']) if method in d else 0 for d in dev]
        charges = [len(x['arms'][method]['log']) for x in reads]
        credit = sum(280-n for n,c in zip(charges,tests,strict=True)
                     if c['results'][method]['success'])
        return dict(value=credit-sum(training), costs={'installations':len(dev),
                    'training reads per installation':max(training),
                    'transfer reads per input':max(charges),'fresh inputs per installation':4})
    winner = max(METHODS[1:],key=lambda m:score(m)['value'])
    print('net', {m:score(m)['value'] for m in METHODS}, 'best', winner, flush=True)
    return dict(candidate=score('live'),baseline=score(winner),
                valid=all(t['results']['live']['success'] for t in tests),
                signal=sum(c['signal'] for c in tests),noise=0,uncertainty=0)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','resume','check') and digest(PLAN.read_bytes())==PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = mode != 'check'
    cpu, wall = process_time(), monotonic()
    def clock():
        if record and process_time()-cpu >= (810 if mode == 'resume' else 900):
            raise TimeoutError('CPU cap')
    pair = inherited()
    families = {}
    for label in ([] if mode == 'resume' else json.loads(PLAN.read_bytes())['holdouts']):
        base = int(label.split('-')[-1])
        cases = families[label] = []
        for seed in range(base,base+4):
            clock()
            dev = develop(label,seed,pair)
            cases.append(dev)
            plan = dev['live']['plan']
            print(seed, plan['rank'], plan.get('op'), plan.get('rule'), plan.get('patch'),flush=True)
    payload = dict(plan=PIN, parent=FRESCO, families=families)
    if mode == 'resume':
        raw = (ROOT/'sienna.holo').read_bytes()
        assert digest(raw) == 'd56f4bee385cddf0067ca87c27d5a09df648f741819edde623a8bc4b9db83ab1'
    else:
        raw = envelope(KIND,payload,[transition({},payload,'project',0)],'before any physical triple')
        seal('sienna.holo',raw,record)
    frozen = open_record(raw,digest(raw),KIND)['families']
    transfer_records = {}
    for label, models in frozen.items():
        records = transfer_records[label] = []
        for dev in models:
            for index in range(1,5):
                clock()
                records.append(acquire(label,dev,index,pair))
            print('transferred',dev['seed'],len(records[-1]['arms']['live']['log']),flush=True)
    archive = pack(dict(seal=digest(raw),families=transfer_records))+b'\n'
    seal('sienna_decisions.json',archive,record)
    grades, rows = {}, {}
    for label, records in json.loads(archive)['families'].items():
        tests = grades[label] = []
        for row in records:
            clock()
            test = grade(label,row,pair)
            tests.append(test)
            print(test['seed'],test['index'],test['results']['live']['error'],
                  test['signal'],flush=True)
        rows[label] = scores(frozen[label],records,tests)
    seal('sienna_test.json',pack(dict(decisions=digest(archive),families=grades))+b'\n',record)
    seal('sienna_pairs.json',pack(dict(plan_sha256=PIN,rows=rows,trials=['sienna']))+b'\n',record)
    clock()
    print('CPU',process_time()-cpu,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
