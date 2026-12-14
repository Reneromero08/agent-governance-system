"""Use only distinct stopped prefixes for planning. No schedule or true state enters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import check,seal,take,source,ident
from inquiry_cold import latest,WEIGHTS
from future_questions import Model
from continue_reading import Follow

PRIOR = '66ec68e51f5f8d863612f603a612f8f700961daba1b3aafbb339594b49f580a9'


def main(mode):
    _,reader = latest()
    old = take('score23.holo',PRIOR)
    results = []
    for panel in old['panels']:
        if panel['arm']!='learned':
            continue
        n = panel['n']
        m = Model(reader,n,n+5)
        logs = [log for log,_,_ in panel['history']]
        check(len({ident(x) for x in logs})==len(logs),'Nonunique history')
        for arm in ('fixed','learned','conflict'):
            strategy = Follow(m,reader,arm)
            trees = [strategy.schedule(log) for log in logs]
            counts = [sum(int(r and c[i]) for _,c,r in trees) for i in range(5)]
            number = sum(int(r) for _,_,r in trees)
            print(n,arm,len(logs),number,counts,strategy.candidates,strategy.scored,flush=True)
            results.append(dict(n=n,arm=arm,trees=trees,paths=number,guarantee=counts,
                         nodes=strategy.nodes,columns=strategy.candidates,scores=strategy.scored))
    seal('tails.holo',mode,dict(reader=WEIGHTS,observations=PRIOR,plans=results,
         inputs=source('AFTER_PLAN.md','continue_reading.py','forecast_tail.py',
                       'future_questions.py','inquiry_cold.py')))


if __name__=='__main__':
    main(argv[1])
