"""Fit and install a fourth instruction without opening any peer challenge.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import emit,source,ident
from grow_menu import learn
from slots_new import THIRD,recover_reader,install


def train(mode):
    model,prior = recover_reader()
    study = learn(prior)
    evidence = study['forecast']
    _,j,k,_ = evidence['rule']
    code = study['program']+[j,k,evidence['cap']]
    study['write'] = install(model,4,code)
    study['sources'] = source('probe_history.py','slots_new.py','compose_probe.py','grow_menu.py',
                              'train_menu.py','METHOD.md')
    study['parent'] = THIRD
    print('fit',study['primitive'],study['scripts'][0],'validation',study['validation'],code,
          study['write'],flush=True)
    seal = emit('development.holo',mode,study)
    emit('reader4.holo',mode,dict(weights=model.export(),origin=THIRD,stage=4,trial=seal,
                                 state=ident(model.export())))


if __name__=='__main__':
    train(argv[1])
