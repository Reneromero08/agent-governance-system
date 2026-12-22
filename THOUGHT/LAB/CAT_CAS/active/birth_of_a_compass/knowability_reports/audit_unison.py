"""One census. Freeze final instruments before independent measurement and pricing.

FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_unison.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim
"""
import os
# Tiny dense matrices, deterministic reductions without nested BLAS teams.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from fractions import Fraction
from itertools import product
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import monotonic, process_time
import numpy as np
from audit_vantage import ROOT, digest, pack, envelope, open_record, transition
from audit_graft import seal
from unison import design
from verify_unison import audit


SPECS = [(9,3,3), (10,6,2)]
MODES = ['live','single','stage_qr','global_var','global_qr']
KIND = 'compass.unison.v1'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/053.plan.json'
PIN = '53edda2f57a3494bd56f0a2680db0c053c978ea470d0c5f04868e5ac023a8d87'


def frames(a):
    for seq in (a, a[::-1]):
        for j in range(len(seq)):
            b = seq[j:] + seq[:j]
            yield b
            yield tuple(-x for x in b)


def calibrate(n, plus, minus):
    reps = sorted({min(frames(w)) for w in product((-1,0,1), repeat=n)
                   if w.count(1)==plus and w.count(-1)==minus})
    perm = list(range(n))
    Random(5300+n).shuffle(perm)
    a = np.array([list(frames(w)) for w in reps], dtype=np.int8)[:, :, perm]
    assert not a.sum(1).any()
    return a, digest(pack([reps,perm]))


def run(spec):
    a, labels = calibrate(*spec)
    designs = {}
    for mode in MODES:
        t = process_time()
        designs[mode] = design(a,mode)
        print(spec,mode,'cpu',round(process_time()-t,4),flush=True)
    return dict(labels=labels, calibration=list(a.shape), designs=designs)


def grade(spec, record):
    a, labels = calibrate(*spec)
    assert record['labels']==labels
    noise = sum(design(a[:, ::-1], mode)!=record['designs'][mode] for mode in MODES)
    proof = audit(spec,record)
    scores = proof['scores']
    full = {m:Fraction(s['final']) for m,s in scores.items() if s['final'] is not None}
    others = [m for m in MODES[1:] if m in full]
    winner = min(others,key=full.get) if others else MODES[-1]
    proof['best'] = winner
    print(spec,proof['ranks'],'links',proof['links'], 'noise',noise,flush=True)
    for m in MODES:
        arm = record['designs'][m]
        print(m,[s['rank'] for s in arm['stages']],len(arm['swaps']),
              *(float(Fraction(s)) if s else None for s in scores[m].values()),flush=True)

    def price(m):
        bank = record['designs'][m]['final']
        costs = dict(replies=24*len(bank),depth=len(record['designs'][m]['stages']),
                     leaves=max(map(len,bank),default=0), designs=len(MODES))
        if m in full and others:
            value = 10000*full[m]/full[winner]
            # Round against a candidate within a floating-point ulp of the gate.
            return dict(costs=costs,value=(value.numerator*10**8+value.denominator-1)
                        //value.denominator/10**8)
        return dict(costs=costs,value=1000000000)
    return proof,dict(candidate=price('live'),baseline=price(winner),signal=proof['links'],
                      noise=noise,uncertainty=0,valid=bool(others) and not noise)


def main(mode):
    assert __debug__ and mode in ('record','check','verify')
    start, cpu = monotonic(), process_time()
    raw = PLAN.read_bytes()
    assert digest(raw)==PIN
    keys = json.loads(raw)['holdouts']
    create = mode=='record'
    if mode=='verify':
        packet = (ROOT/'unison.holo').read_bytes()
    else:
        data = {key:run(spec) for key,spec in zip(keys,SPECS,strict=True)}
        packet = envelope(KIND,data,[transition({},data,'project',0)],'freeze population instruments')
        seal('unison.holo',packet,create)
    restored = open_record(packet,digest(packet),KIND)
    t = process_time()
    print('CPU through seal',t-cpu,flush=True)
    ledger, rows = {}, {}
    for key,spec in zip(keys,SPECS,strict=True):
        ledger[key], rows[key] = grade(spec,restored[key])
    seal('unison_ledger.json',pack(ledger)+b'\n',create)
    seal('unison_pairs.json',pack(dict(plan_sha256=PIN,trials=['unison'],rows=rows))+b'\n',create)
    print('CPU grading and reversed calibration',process_time()-t,'wall',monotonic()-start,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
