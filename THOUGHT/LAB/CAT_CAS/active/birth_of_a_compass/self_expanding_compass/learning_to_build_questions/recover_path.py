"""Recover the fifth edit through weights only and test rolling it back.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import emit,ident,check,load
from recover_menu import FOURTH,compare,recover
from slots_new import instructions,reopen

FIFTH = '7281e9c2507bf0b45608329dfc6e98ccaa340f18945b5d517d50ef728024fab1'
TRAINING = '40ab97d7c40c6421476777f5a4753ea7820473b1de9d75c2821e48e56a5d9941'


def fifth():
    x = load('reader5.holo',FIFTH)
    check(x['origin']==FOURTH and x['trial']==TRAINING and x['stage']==5 and
          ident(x['weights'])==x['state'],'Bad reader')
    net = reopen(x['weights'])
    return net,instructions(net,5)


def check_read(mode):
    net,code = fifth()
    measurement = compare(net,*recover(),5)
    verified = load('training5.holo',TRAINING)
    check(code[-1]==verified['code'] and ident(net.export())==verified['write']['installed'],
          'Missing intervention')
    print(measurement,flush=True)
    emit('retention5.holo',mode,dict(reader=FIFTH,prior=FOURTH,program=ident(code),audit=measurement))


if __name__=='__main__':
    check_read(argv[1])
