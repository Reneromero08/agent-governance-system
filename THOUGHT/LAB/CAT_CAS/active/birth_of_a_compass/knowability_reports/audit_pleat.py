"""Seal blind calibration and forecasts before deployment and counterfactuals.

FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pleat.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
import sys
from base64 import b64encode
from resource import getrusage, RUSAGE_SELF
from time import monotonic, process_time
from zlib import compress

from audit_graft import ROOT, digest, seal, envelope, transition
from audit_vantage import pack
from pleat import run, predict, ARMS
from pleat_bench import service, workload
from verify_pleat import KIND, unpack, verify


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/050.plan.json'
PIN = '45712235286253323791eefe0d1a7dd3b01f34d4120cc5878ba78c9aaf3c874d'


def panel(name,j):
    meter = service(name,j)
    traces = {a:run(meter,a) for a in ARMS}
    exclude = {w for t in traces.values() for w,_ in t['memo']}
    words = workload(name,j,exclude)
    for t in traces.values():
        t['forecast'] = [predict(t['model'],w) for w in words]
    print(name,j,'calibration calls',[len(t['memo']) for t in traces.values()],flush=True)
    return dict(traces=traces,workload=digest(pack(words)))


def price(plan,rows):
    scores = {}
    for a in ARMS+['direct']:
        costs = {k:sum(row['scores'][a]['costs'][k] for row in rows) for k in plan['caps']}
        assert all(v<=plan['caps'][k] for k,v in costs.items())
        scores[a] = dict(value=sum(row['scores'][a]['value'] for row in rows),costs=costs)
    best = min(ARMS[1:]+['direct'],key=lambda a:scores[a]['value'])
    signal = sum(row['scores']['live']['chain']>0 for row in rows)
    print({a:b['value'] for a,b in scores.items()},'signal',signal,flush=True)
    return dict(candidate=scores['live'],baseline=scores[best],signal=signal,
                noise=0,valid=True,uncertainty=0)


def main(record):
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    plan = json.loads(PLAN.read_bytes())
    start,cpu = monotonic(),process_time()
    data = {name:[panel(name,j) for j in range(4)] for name in plan['holdouts']}
    payload = dict(payload=b64encode(compress(pack(data),9)).decode('ascii'))
    raw = envelope(KIND,payload,[transition({},payload,'project',0)],
                   'commit probes, contextual experiments and forecasts before scoring')
    seal('pleat.holo',raw,record)
    t = process_time()
    frozen = unpack(raw)
    assert frozen==data
    ledger = verify(frozen)
    pairs = dict(plan_sha256=PIN,trials=['pleat'],
                 rows={k:price(plan,rows) for k,rows in ledger.items()})
    for stem,obj in [('ledger',ledger),('pairs',pairs)]:
        seal('pleat_'+stem+'.json',pack(obj)+bytes([10]),record)
    print('CPU through seal',t-cpu,'verification and grading',process_time()-t,
          'elapsed',monotonic()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
