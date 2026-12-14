"""Preserve the attempted fit before exposing any additional observational channel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv
from evidence import check,ident,seal,source
from closure_cold import READER,twenty_one
from error_language import fit,grammar,separates,residuals,state_after,minimal
from unlabeled_meter import initial


def frontier(bank):
    return [p for p in bank if all(p==q or separates(q,p) for q in bank)]


def explain(prior,readings):
    pool = list(grammar())
    logs = []
    for log in readings:
        book = residuals(6,prior[20][:2],log)
        front = minimal(book)
        pool = [p for p in pool if any(state_after(p,m,len(log)) for m in front)]
        logs.append((front,0 in book,0 in residuals(6,range(8),log)))
    bottom = frontier(pool)
    tests = [(p,q,separates(p,q)[0]) for p in bottom for q in bottom if p!=q]
    check(len(bottom)>1 and all(w for p,q,w in tests),'Missing obstruction')
    return dict(survivors=pool,minimums=bottom,incomparable=tests,reasons=logs,
                incompatible=sum(not a for _,a,b in logs),stationary=sum(not b for _,a,b in logs))


def main(mode):
    _,prior = twenty_one()
    readings,bills = zip(*initial(),strict=True)
    try:
        fit(prior,6,readings)
    except ValueError as exc:
        check(str(exc)=='No unique least explanation','Different failure')
    else:
        raise ValueError('The original failure did not reproduce')
    result = explain(prior,readings)
    print(result['incompatible'],result['stationary'],len(result['survivors']),
          result['minimums'],flush=True)
    seal('independent_runs.holo',mode,dict(base=READER,prior=ident(prior),result=result,
         readings=readings,bills=bills,inputs=source('learn_errors.py','unlabeled_meter.py',
         'error_language.py','independent_runs.py','RELIABILITY_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
