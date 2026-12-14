"""Score physical answers only after the full set of traces is frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from collections import defaultdict,Counter
from sys import argv
from evidence import source,check,seal,take
from spare_trials import tasks,create,SIXTEEN,METHODS
from reopen_score import grade,verify_trace


def run(mode,pin):
    book = take('spare_choices.holo',pin)
    check(book['reader']==SIXTEEN and source(*book['source'])==book['source'],'Wrong experiment')
    scores = []
    totals = defaultdict(Counter)
    for task,item in zip(tasks(),book['rows'],strict=True):
        n,k,seed = task
        world = create(task)
        check(list(task)==item['task'] and item['world']==world.stamp and
              item['cap']==2*(n-1).bit_length()+1,'Wrong bank')
        live, = world.intervene()
        support = {i for i in range(n) if all(row[live]==row[i] for row in world.rows)}
        check(len(support)==k,'Changed linkage')
        results = {}
        for arm in METHODS:
            trace = item['arms'][arm]
            verify_trace(world,trace['trace'],support)
            result = grade(world,support,trace,arm,'original',item['cap'])
            check(not result['unsupported'],'Unconfirmed answer')
            results[arm] = result
            for tag in ('all','n'+str(n),'k'+str(k)):
                totals[tag+'_'+arm].update(result)
        check(results['parent']['certified']<=results['learned']['certified'],
              'Lost prior case')
        scores.append(dict(task=task,support=sorted(support),scores=results))
    for key,val in sorted(totals.items()):
        if key.startswith('all_') or (key.startswith('k') and key.endswith('_learned')):
            print(key,[val[k] for k in ('worlds','certified','pending','paid','cells')])
    seal('spare_results.holo',mode,dict(source=source('spare_judge.py','reopen_score.py'),
                                        choices=pin,totals=dict(totals),cases=scores))


if __name__=='__main__':
    run(*argv[1:])
