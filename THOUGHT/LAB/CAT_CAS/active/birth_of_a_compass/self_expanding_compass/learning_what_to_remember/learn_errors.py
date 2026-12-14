"""Attempt to recover the missing device property with no corrected training labels.

FRAME: bridge
CONSTRUCTION INPUTS: cold reader 21 and unlabeled paid histories
VERIFICATION INPUTS: fresh metered cases and a separate literal checker after choosing the machine
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv
from evidence import source,seal,check,ident
from closure_cold import twenty_one,READER
from error_language import fit,interpret,schedules
from unlabeled_meter import initial
from write_memory import update


def main(mode):
    net,prior = twenty_one()
    readings,bills = zip(*initial(),strict=True)
    code,account = fit(prior,6,readings)
    print('explanations',len(account['grammar']),len(account['survivors']),
          'failures',account['old_lost'],account['stationary_lost'],'code',code,flush=True)
    check(account['stationary_lost']>0 and account['old_lost']>0,'No model violation')
    model = prior+[code]
    restored = []
    for log in readings:
        chosen,possible,_ = interpret(model,6,log)
        check(possible,'Refused the observed family')
        restored.append((chosen,possible))
    from model_check import qualify
    report = qualify(model)
    print('qualification',report,flush=True)
    inputs = source('RELIABILITY_PLAN.md','learn_errors.py','error_language.py',
                    'unlabeled_meter.py','meter.py','closure_rules.py','model_check.py',
                    'sensor_program.py','merge_language.py','write_memory.py')
    event = dict(code=code,previous=ident(prior),raw=readings,bills=bills,inputs=inputs,
                 decisions=restored,study=account,validation=report,
                 predicts=[len(schedules(tuple(code),k)) for k in range(11)])
    seal('discover22.holo',mode,update(net,prior,event,22,READER,mode))


if __name__=='__main__':
    main(argv[1])
