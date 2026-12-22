"""Seal price experiments and deployments before checking the universal proofs.

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
import sys
from resource import getrusage, RUSAGE_SELF
from time import monotonic, process_time

from audit_graft import ROOT, digest, seal, open_record, envelope, transition
from audit_vantage import pack
from selvedge_bench import Law, Meter, direct, blocks, balanced
from selvedge import learn, optimize, encode
from verify_selvedge import KIND, verify


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/049.plan.json'
PIN = 'ef51b9ef00f1c87b8a40a1c8557a8ff9072c433b13a888f04f14cf43100f79b1'


def run(name, arm, inputs):
    start = process_time()
    meter, law = Meter(name), Law(name)
    prog = (direct(law,meter.read) if arm=='direct'
            else learn(law.bound,meter.read,arm=='full'))
    memo = [list(item) for item in meter.memo.items()]
    # Freeze the decision before spending its one deployment call.
    chosen = [list(optimize(prog['model'],w)) for _,_,w in inputs]
    size = meter.size
    assert len(memo)+len(inputs)<=100000
    for (_,_,w),(cost,code) in zip(inputs,chosen,strict=True):
        actual = Meter(name).read(balanced(encode(w,code)))
        assert actual==cost
        size += len(w)
        assert size<=5000000
    print(name,arm,'calibration',len(memo),'CPU',process_time()-start,flush=True)
    return dict(program=prog, memo=memo, jobs=chosen, leaves=size)


def grade(plan, panel):
    arms = panel['arms']
    def receipt(a):
        costs = arms[a]['costs']
        assert all(v<=plan['caps'][k] for k,v in costs.items())
        return dict(value=costs['calls'],costs=costs)
    totals = {a:receipt(a) for a in arms}
    winner = min(('direct','full'),key=lambda a:totals[a]['value'])
    return dict(candidate=totals['live'], baseline=totals[winner], uncertainty=0,
                valid=True, noise=0, signal=len(arms['live']['classes'])-1)


def main(record):
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    plan = json.loads(PLAN.read_bytes())
    start, cpu = monotonic(), process_time()
    inputs = list(blocks())
    assert len(inputs)==16
    data = dict(inputs=inputs,panels={k:{a:run(k,a,inputs) for a in ['live','full','direct']}
                                    for k in plan['holdouts']})
    raw = envelope(KIND,data,[transition({},data,'project',0)],
                   'seal all paid calibration readings, models and deployments')
    seal('selvedge.holo',raw,record)
    t = process_time()
    ledger = verify(open_record(raw,digest(raw),KIND))
    pairs = dict(plan_sha256=PIN,trials=['selvedge'],
                 rows={k:grade(plan,p) for k,p in ledger.items()})
    for stem,obj in [('ledger',ledger),('pairs',pairs)]:
        seal('selvedge_'+stem+'.json',pack(obj)+bytes([10]),record)
    print('CPU through seal',t-cpu,'grading',process_time()-t,
          'elapsed',monotonic()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
