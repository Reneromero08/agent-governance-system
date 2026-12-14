"""Require a fresh failed stop and a successful predicted repair before writing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import emit,source,ident,check
from recover_path import fifth,FIFTH
from slots_new import install
from stop_search import witness,synthesize,scan
from path_cost import play


def train(mode):
    model,prior = fifth()
    failed = witness(prior)
    policy = synthesize(prior)
    check(len(policy['pool'])==1,'Equivocal rule')
    t = failed['table']
    plan = scan(t,failed['depth'],prior,policy['edit'])
    check(not plan['open'] and ident(plan['tree'])==ident(failed['after']['tree']),'Plan changed')
    check(max(play(t,plan['tree']))<=failed['depth'],'No repair')
    check(plan['work']['work']<failed['after']['stats']['work'],'No speed benefit')
    write = install(model,6,policy['edit'])
    print('counterexample',failed['size'],failed['attempts'],failed['before']['stats']['miss'],
          policy['edit'],plan['work'],write,flush=True)
    packet = emit('training6.holo',mode,dict(origin=FIFTH,witness=failed,policy=policy,guarded=plan,
          write=write,sources=source('STOP_METHOD.md','train_stop.py','stop_search.py','compose_probe.py',
                                     'path_cost.py','slots_new.py','recover_path.py')))
    emit('reader6.holo',mode,dict(origin=FIFTH,stage=6,weights=model.export(),trial=packet,
                                  state=ident(model.export())))


if __name__=='__main__':
    train(argv[1])
