"""Freeze the learner before access to test files, seal all actions before pricing.

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
from resource import getrusage, RUSAGE_SELF
import sys
from time import monotonic, process_time

from audit_graft import ROOT,digest,seal,envelope,transition,open_record
from audit_vantage import pack
from willow import ARMS
from willow_bench import train,corpus,play
from verify_willow import TRAIN,DEPLOY,verify


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/052.plan.json'
PIN = '5a084d1ed3c5fc246184f1e3df2681a07018b3fba3cfcaea5df699352cfefce9'


def commit(name,kind,data,record):
    raw = envelope(kind,data,[transition({},data,'project',0)],'commit directed local programs')
    seal(name,raw,record)
    restored = open_record(raw,digest(raw),kind)
    assert restored==data
    return restored


def collect(programs):
    out = []
    spent = dict.fromkeys(ARMS,0.)
    for info,tree in corpus(True):
        arms = {}
        for a in ARMS:
            t = process_time()
            arms[a] = [play(info,tree,v,a,programs) for v in range(2)]
            spent[a] += process_time()-t
        out.append(dict(file=info,arms=arms))
    print('CPU in deployment',spent,flush=True)
    return out


def price(plan,rows):
    n = sum(r['n'] for r in rows)
    totals = {}
    for a in ARMS:
        cards = [r['scores'][a] for r in rows]
        pulses = sum(round_['charge'] for c in cards for round_ in c['rounds'])
        costs = dict(nodes=n,files=len(rows),pulses=pulses,rounds=8*len(rows))
        assert all(v<=plan['caps'][k] for k,v in costs.items())
        totals[a] = dict(value=sum(c['value'] for c in cards),costs=costs)
    winner = min(ARMS[1:],key=lambda a:totals[a]['value'])
    signal = sum(r['scores']['live']['successive'] for r in rows)
    print({a:c['value'] for a,c in totals.items()},winner,signal,flush=True)
    return dict(candidate=totals['live'],baseline=totals[winner],signal=signal,
                noise=0,valid=True,uncertainty=0)


def main(record):
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    plan = json.loads(PLAN.read_bytes())
    start,cpu = monotonic(),process_time()
    samples = list(corpus(False))
    programs = {}
    for a in ('live','restricted'):
        t = process_time()
        programs[a] = train(samples,a=='restricted')
        print('training',a,process_time()-t,flush=True)
    cal = commit('willow_policy.holo',TRAIN,dict(files=[s[0] for s in samples],
                                                programs=programs),record)
    deploy = commit('willow.holo',DEPLOY,collect(cal['programs']),record)
    t = process_time()
    ledger = verify(cal,deploy)
    assert sorted(ledger)==sorted(plan['holdouts'])
    pairs = dict(plan_sha256=PIN,trials=['willow'],
                 rows={k:price(plan,rows) for k,rows in ledger.items()})
    for stem,obj in [('ledger',ledger),('pairs',pairs)]:
        seal('willow_'+stem+'.json',pack(obj)+bytes([10]),record)
    print('CPU through seal',t-cpu,'verification and grading',process_time()-t,
          'elapsed',monotonic()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
