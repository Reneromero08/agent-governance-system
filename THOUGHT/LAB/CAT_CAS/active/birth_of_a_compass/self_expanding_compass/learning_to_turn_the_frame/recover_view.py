"""Cold recovery and separate full retention audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from carry import check,seal,recover,ident
from third_slot import decode,SECOND,reader,reopen,live,parent,torch,slots,lock

THIRD = '2baa32f6b572eff5faf677648ab205902a30ae3bec7f31c1f2861936f7b691d4'


def recover_reader():
    x = recover('reader3.holo',THIRD)
    check(x['stage']==3 and x['parent']==SECOND,'Wrong archive')
    model = reopen(x['weights'])
    return model,decode(model)


def retention(mode):
    new,programs = recover_reader()
    before,*earlier = reader()
    check(list(programs[:3])==earlier and lock(before)==lock(new),'Earlier state damaged')
    older,actual = parent.legacy()
    with torch.no_grad():
        ref = live.Aperture.reopen(older)
        values = torch.cat([live.access.observe(ref,q,v) for v,q in actual])
        err = (parent.legacy_read(new,actual)-values).abs()
        diff = parent.fresh_read(new,slots()[:2])-parent.fresh_read(before,slots()[:2])
        check(len(values)==1325 and len(diff)==128 and max(err.max(),diff.abs().max())<3e-12,
              'Lost earlier responses')
        rollback = reopen(before.export())
        check(ident(rollback.export())==ident(before.export()),'Rollback')
    seal('retention.holo',mode,dict(start=SECOND,finish=THIRD,legacy=err.max().item().hex(),
                                    slots=diff.abs().max().item().hex(),count=[len(err),len(diff)],
                                    carried=ident(earlier),locked=lock(new),rollback=ident(rollback.export())))


if __name__=='__main__':
    retention(argv[1])
