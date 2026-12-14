"""Use the actual archived prompts in a separate process after both writes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import emit,check,ident,load,digest
from native_store import programs,old_code,open_parent,lock,torch,live,parent,reopen
from learn_again import inherited,FIRST
from read_bound import reader,SECOND


def test(mode):
    new,prior,law,code = reader()
    one,law0 = inherited()
    origin = open_parent()
    check(law==law0 and prior==old_code(one)==old_code(origin),'Lost instruction')
    check(lock(origin)==lock(one)==lock(new),'Lock')
    check(programs(origin,2)==[None,None],'Erasure')
    # Reference rollback uses the prior pinned snapshots.
    older,actual = parent.legacy()
    ref = live.Aperture.reopen(older)
    histories = []
    with torch.no_grad():
        values = torch.cat([live.access.observe(ref,q,v) for v,q in actual])
        check(len(values)==1325,'Number of archive prompts')
        snapshots = [origin,one,new,reopen(load('reader1.holo',FIRST)['weights']),open_parent()]
        for model in snapshots:
            err = (parent.legacy_read(model,actual)-values).abs()
            check(err.max().item()<3e-12,'Retention failed')
            histories.append(dict(state=ident(model.export()),count=len(err),
                                  max_error=err.max().item().hex(),unchanged=int((err==0).sum())))
    check(histories==histories[::-1] and len({x['state'] for x in histories})==3,'Rollback')
    check(programs(snapshots[-2],1)==[law] and programs(snapshots[-1],2)==[None,None],'Rollback read')
    check(digest((live.ROOT/'revision.holo').read_bytes())==parent.PIN,'Changed parent')
    # Reject an old-block change even when it is close to machine precision.
    damaged = reopen(new.export())
    with torch.no_grad():
        next(damaged.parameters()).view(-1)[0] += 1.e-8
    try:
        programs(damaged,2)
    except (ValueError,AssertionError,RuntimeError) as exc:
        check(str(exc)=='Old block moved','Wrong rejection')
    else:
        raise ValueError('Accepted damaged reader')
    emit('retention.json',mode,dict(parent=parent.PIN,first=FIRST,second=SECOND,
                                   preserved=histories,lock=lock(new),read=ident([prior,law,code]),
                                   changed_lock_rejected=True,erased=[None,None]))


if __name__=='__main__':
    test(argv[1])
