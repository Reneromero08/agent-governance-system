"""Replay a sixth read port, the archived scalar responses and every older slot.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import load,emit,ident,check
from recover_path import FIFTH,fifth
from recover_menu import compare
from slots_new import instructions,reopen

SIXTH = 'df78098bd3ee3716ce5a4fec368e6ca678350cc622678f4e1cf9f30a99a56688'
TRIAL = '213b826752d7f24ec7df3694a534ab088262b66602cbbb35d0f2e9cd0ba6b3cd'


def sixth():
    x = load('reader6.holo',SIXTH)
    check(x['origin']==FIFTH and x['trial']==TRIAL and x['stage']==6 and
          ident(x['weights'])==x['state'],'Bad lineage')
    net = reopen(x['weights'])
    return net,instructions(net,6)


def audit(mode):
    net,code = sixth()
    data = compare(net,*fifth(),6)
    reference = load('training6.holo',TRIAL)
    check(ident(net.export())==reference['write']['installed'] and
          code[-1]==reference['policy']['edit'],'Damaged edit')
    print(data,flush=True)
    emit('retention6.holo',mode,dict(reader=SIXTH,prior=FIFTH,program=ident(code),audit=data))


if __name__=='__main__':
    audit(argv[1])
