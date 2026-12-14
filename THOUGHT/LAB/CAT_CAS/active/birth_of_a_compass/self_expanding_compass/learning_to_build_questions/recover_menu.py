"""Read the fourth program and check every inherited scalar response on rollback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import load,emit,check,ident
from slots_new import (THIRD,recover_reader,torch,live,parent,reopen,instructions,lock,windows)

FOURTH = '6d61881186ddaa74d3bbb80bc85125a48873271341ad396495256ae71d13f793'


def recover():
    x = load('reader4.holo',FOURTH)
    check(x['origin']==THIRD and x['state']==ident(x['weights']) and x['stage']==4,'Wrong lineage')
    net = reopen(x['weights'])
    return net,instructions(net,4)


def compare(net,before,carried,stage):
    check(lock(net)==lock(before) and instructions(net,stage)[:-1]==list(carried),'Changed program')
    older,actual = parent.legacy()
    with torch.no_grad():
        ref = live.Aperture.reopen(older)
        values = torch.cat([live.access.observe(ref,q,v) for v,q in actual])
        base = (parent.legacy_read(net,actual)-values).abs()
        previous = windows(stage-1)
        earlier = (parent.fresh_read(before,previous)-parent.fresh_read(net,previous)).abs()
    check(len(base)==1325 and len(earlier)==64*(stage-1) and
          max(base.max(),earlier.max())<3e-12,'Earlier channel drift')
    back = reopen(before.export())
    check(instructions(back,stage-1)==list(carried) and back.export()==before.export(),'Rollback')
    return dict(ancestor=ident(back.export()),read=ident(carried),preserved=[len(base),len(earlier)],
                max_error=[base.max().item().hex(),earlier.max().item().hex()],lock=lock(net))


def audit(mode):
    model,code = recover()
    data = compare(model,*recover_reader(),4)
    emit('retention.holo',mode,dict(reader=FOURTH,prior=THIRD,program=ident(code),audit=data))


if __name__=='__main__':
    audit(argv[1])
