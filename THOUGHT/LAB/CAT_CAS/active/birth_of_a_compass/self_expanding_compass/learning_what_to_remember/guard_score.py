"""Open the frozen observations in a separate interpreter. No fitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from collections import Counter,defaultdict
from sys import argv
from evidence import check,take,seal,source
from guard_panels import assignments,budgets,panel
from guard_verify import evaluator,certify

MODEL = 'd5f0961ef81d60f471f1fec71dcc1f370063906ca964c8963ba3afd0dd89e3d5'
NAMES = ('old','literal','diagonal','both','learned','leaner')


def main(mode,pin):
    received = take('guarded.holo',pin)
    check(received['reader']==MODEL and source(*received['source'])==received['source'],
          'Packet differs')
    totals = defaultdict(Counter)
    indices = iter(received['cases'])
    log = []
    for task in assignments():
        family,n,seed,rate = task
        world = panel(*task)
        truth,answer = evaluator(world)
        groups = (['drift',family,'n'+str(n),'p'+str(rate)] if 0<rate<100
                  else [family if rate else 'clean'])
        for label,cap in budgets(n):
            row = next(indices)
            check(row['task']==list(task) and row['book']==world.digest and
                  row['budget']==label and cap==row['cap'] and set(row['arms'])==set(NAMES),
                  'Wrong schedule')
            results = {name:certify(truth,answer,row['arms'][name],cap,name) for name in NAMES}
            for g in groups:
                for name,r in results.items():
                    totals[g+'_'+label+'_'+name].update(r)
                    delta = r['missed']-results['learned']['missed']
                    totals[g+'_'+label+'_'+name].update(
                            learned_better=int(delta>0),learned_worse=int(delta<0))
            log.append(dict(task=task,budget=label,costs=results))
    check(next(indices,None) is None,'Extra cases')
    for g in ('drift','clean','ordered','repeat'):
        for name in NAMES:
            key = g+'_half_'+name
            t = totals[key]
            print(key,[t[k] for k in ('wrong','missed','unknown','paid','perfect')],flush=True)
    seal('guard_scores.holo',mode,dict(packet=pin,results=log,totals=dict(totals),
                                       source=source('guard_score.py','guard_verify.py')))


if __name__=='__main__':
    main(*argv[1:])
