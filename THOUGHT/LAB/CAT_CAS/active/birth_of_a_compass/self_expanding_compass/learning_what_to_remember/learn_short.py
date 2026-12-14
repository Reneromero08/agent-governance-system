"""Reopen the old learner under a return-bit shortage and fit a new continuation.

FRAME: bridge
CONSTRUCTION INPUTS: inherited challenge and observation model, shape of a query and a bit limit
VERIFICATION INPUTS: literal support enumeration and separately generated passive banks
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from collections import Counter
from itertools import combinations
from sys import argv
from evidence import source,ident,check,seal
from short_budget import controller,fit
from reconsider_stop import simulate
from stop_cold import fifteen,FIFTEEN
from write_memory import update


def replay(code,edit,widths,method):
    model,stop = code[-2:]
    cases = []
    counts = Counter()
    witness = None
    for n in widths:
        limit = 2*(n-1).bit_length()+1
        for k in range(1,5):
            for group in combinations(range(n),k):
                log = []
                def ask(xs,p):
                    v = simulate(model[2:5],group)(xs,p)
                    log.append([sorted(xs),v])
                    return v
                result = controller(n,limit,model,stop,edit,ask,method)
                check(len(log)<=limit and (result is None or list(group)==result),
                      'False promise')
                counts[k] += int(result is not None)
                if result is None and witness is None:
                    witness = dict(case=group,trace=log,n=n,price=limit)
                cases.append((n,group,result,len(log)))
    return dict(per_size=[counts[x] for x in range(1,5)],total=len(cases),
                missed=witness,trace=ident(cases))


def main(mode):
    net,code = fifteen()
    issue = replay(code,None,(6,7),'parent')
    check(issue['missed'],'No budget issue')
    edit,selection = fit(tuple(code[-2][2:5]))
    validation = {name:replay(code,edit,(9,10,11,12),name)
                  for name in ('parent','single','learned')}
    a,b,c = (validation[x]['per_size'] for x in ('parent','single','learned'))
    print('found',edit,selection['metrics'],selection['tied'],a,b,c,flush=True)
    check(a[:2]==b[:2]==c[:2] and c[2]>max(a[2],b[2]),'No improvement')
    event = dict(previous=ident(code),code=edit,diagnosis=issue,selection=selection,
                 validation=validation,prediction='retain pairs and increase exact triples',
                 sources=source('learn_short.py','short_budget.py','reconsider_stop.py'))
    seal('short_fit.holo',mode,update(net,code,event,16,FIFTEEN,mode))


if __name__=='__main__':
    main(argv[1])
