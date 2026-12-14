"""Install the new price rule and path constructor through the fifth slot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import emit,ident,source
from recover_menu import recover,FOURTH
from slots_new import install
from learn_path import learn


def train(mode):
    net,prior = recover()
    result = learn(prior)
    result['write'] = install(net,5,result['code'])
    result['sources'] = source('learn_path.py','path_cost.py','train_path.py','slots_new.py',
                               'compose_probe.py','deploy_menu.py','recover_menu.py','PATH_METHOD.md')
    result['origin'] = FOURTH
    print(result['write'],flush=True)
    packet = emit('training5.holo',mode,result)
    emit('reader5.holo',mode,dict(origin=FOURTH,stage=5,trial=packet,weights=net.export(),
                                  state=ident(net.export())))


if __name__=='__main__':
    train(argv[1])
