"""Rebuild from the latest weights and separately inspect both rollbacks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from sys import argv
from archive import load,check,emit,ident
from recover_stop import SIXTH,sixth
from slots_new import instructions,reopen
from recover_menu import compare

DEV = 'a0668484c284d43ad1372e719040512444eb5bcad8c682e694dd6f91a4f83c4d'
READERS = {6:SIXTH,7:'997a1b7edc71ccac338b0639b21e7e67a938bd2f72b1fbd7be38ea89d9cf9abb',
           8:'efd20d266544fed67986cba487effdad6f042ad93491b4aefa557bdd2fc00cc5'}


def reader(stage=8):
    x = load('reader'+str(stage)+'.holo',READERS[stage])
    check(x['origin']==READERS[stage-1] and x['state']==ident(x['weights']) and
          x['stage']==stage,'Damaged archive')
    net = reopen(x['weights'])
    return net,instructions(net,stage)


def audit(mode):
    dev = load('development.holo',DEV)
    before,prior = sixth()
    evidence = []
    for stage in (7,8):
        net,code = reader(stage)
        log = compare(net,before,prior,stage)
        event = dev['installed'][stage-7]
        check(event['event']==ident(dev['main']['history'][stage-7])==
              load('reader'+str(stage)+'.holo',READERS[stage])['trial'],'Event mismatch')
        check(event['write']['ancestor']==event['write']['rollback']==log['ancestor']
              and event['write']['installed']==ident(net.export()) and
              code[-1]==dev['main']['edits'][stage-7],'Lineage mismatch')
        evidence.append(log)
        print(stage,log,flush=True)
        before,prior = net,code
    emit('retained.holo',mode,dict(readers=list(READERS.values()),audit=evidence,
                                   code=ident(prior),development=DEV))


if __name__=='__main__':
    audit(argv[1])
