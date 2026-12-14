"""Find a counterexample to a stored conditional, repair it and re-evaluate.

FRAME: bridge
CONSTRUCTION INPUTS: previous conditional deductions, synthetic events, paid action and sensor tests
VERIFICATION INPUTS: complete fixture relations and independent plan scoring after deployment
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from sys import argv
from evidence import check,source,ident,seal
from sensor_switch import synthetic_shift,apparatus
from guards import catalogue,verify
from inference import survey
from apply_audit import acquire
from messages import policy
from certify import twelve,TWELVE
from write_memory import update


def trial(seed,code,edit,style):
    veto,packing,prior = code[-3:]
    n = 12+2*(seed%4)
    cap = 2*n*n//3
    world = synthetic_shift(n,seed,(seed%5)/5)
    ask,receipt = apparatus(world,cap,seed)
    if style in ('old','literal'):
        state = survey(n,ask,cap,seed,prior if style=='old' else None)
    else:
        state = acquire(n,cap,ask,seed,prior,edit,style)
    plan = policy(state['positive'],n,veto,packing,n)
    # The public rehearsal follows the decision. This grader's outcomes
    # are not available to the action selector during acquisition.
    fault = None
    wrong = missed = 0
    for i,c in enumerate(plan['codes']):
        bad = 0
        for j in plan['ranks'][c]:
            value = world.audit(i,j)
            if state['known'][i]>>j&1 and state['positive'][i]>>j&1!=value:
                wrong += 1
                if fault is None:
                    fault = [i,j,int(value)]
            missed += bad*int(value)
            bad += int(not value)
    cost = [wrong,missed,sum(n-x.bit_count() for x in state['known']),state['paid']]
    return dict(seed=seed,cost=cost,first=fault,state=ident(state),plan=ident(plan),
                calibration=receipt(),checked=n*n,derived=state['derived'])


def batch(seeds,code,edit,style):
    rows = [trial(seed,code,edit,style) for seed in seeds]
    return dict(runs=rows,cost=list(map(sum,zip(*(r['cost'] for r in rows),strict=True))),
                derived=sum(r['derived'] for r in rows))


def learn(mode):
    net,code = twelve()
    train = list(range(846201,846225))
    original = batch(train,code,None,'old')
    check(original['cost'][0]>0,'No failure to explain')
    rules,reason = catalogue(code[-1],6)
    verify(code[-1],rules)
    found = [batch(train,code,rules+[order],'learned') for order in range(4)]
    choice = min(range(4),key=lambda i:found[i]['cost'])
    proposal = rules+[choice]
    check(found[choice]['cost']<original['cost'],'Unhelpful change')
    prediction = dict(known_errors=0,extra_tests='two per action',compare_to='literal')
    validation = {m:batch(range(939001,939025),code,proposal,m)
                  for m in ('old','literal','both','learned')}
    for key in validation:
        print(key,validation[key]['cost'],validation[key]['derived'],flush=True)
    selected = validation['learned']
    check(not selected['cost'][0] and selected['cost']<validation['old']['cost']
          and selected['derived']>0 and selected['cost'][1]<validation['literal']['cost'][1],
          'No improvement on independent validation')
    event = dict(previous=ident(code),code=proposal,reason=reason,original=original,
                 costs=[row['cost'] for row in found],chosen=found[choice],prediction=prediction,
                 validation=validation,source=source('learn_guards.py','sensor_switch.py','guards.py',
                                                       'apply_audit.py'))
    print('proposal',proposal,event['costs'],flush=True)
    packet = update(net,code,event,13,TWELVE,mode)
    seal('requirements.holo',mode,packet)


if __name__=='__main__':
    learn(argv[1])
