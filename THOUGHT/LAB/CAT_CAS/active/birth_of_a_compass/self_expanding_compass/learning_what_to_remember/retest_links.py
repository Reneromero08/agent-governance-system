"""Prospective comparison of the calibration strategies under equal query allowances.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from random import Random
from sys import argv
from functools import lru_cache
from evidence import check,seal,source,ident
from reliable_cold import current,NEW,FIT
from learn_devices import baseline
from independent_runs import frontier
from error_language import grammar,separates
from choose_links import retain,questions
from restart_meter import exposure


@lru_cache(maxsize=1024)
def minima(pool):
    return frontier(pool)


def planned(laws,pool,seed,i,arm):
    if arm!='nested':
        return questions(laws,pool,seed,i,arm)
    # Hand control. Ordered questions across a reset, one bit apart.
    rng = Random(194037+seed*2031+i*3913)
    perm = rng.sample(range(6),6)
    a,b,c,d,e,f = [1<<k for k in perm]
    base = [a|b,b|c,c|a,a|b|d,b|c|e,c|a|f]
    extra = rng.sample([q for q in range(1,63) if q not in base],42)
    return True,base[:3]+extra[:21],base[3:]+extra[21:],None


def trial(laws,pool,seed,arm,kind='original'):
    pool = untied = tuple(pool)
    events,logs,seen = [],[],set()
    work = 0
    for i in range(192):
        if len(minima(pool))<=1:
            break
        same,left,right,cost = planned(laws,pool,seed,i,arm)
        if cost and pool not in seen:
            work += cost['candidates']
            seen.add(pool)
        paid = exposure(i,same,left,right,seed,kind)
        pair = [log for log,b in paid]
        check(all(b['issued']==24 and b['pre']==b['post'] for _,b in paid),'Meter')
        logs.append((same,pair,[ident(b) for _,b in paid]))
        updated,_ = retain(laws,pool,pair,same)
        if same:
            untied,_ = retain(laws,untied,pair,False)
        else:
            untied,_ = retain(laws,untied,pair,False) if untied!=pool else (updated,None)
        if updated!=pool or not i:
            events.append((i,cost,[p for p in pool if p not in updated],minima(updated)))
        pool = updated
    least = minima(pool)
    if len(least)==1:
        check(all(not separates(least[0],p) for p in pool),'False least')
    return dict(steps=len(logs),bits=48*len(logs),search=work,remaining=pool,least=least,
                untied=minima(untied),events=events,transcript=ident(logs))


def alternate(laws,kind,seed):
    pool = grammar()
    logs = []
    for j in range(60):
        _,a,b,_ = questions(laws,pool,seed,j,'random_independent')
        paid = exposure(j,False,a,b,seed,kind)
        logs.append(paid)
        pool,_ = retain(laws,pool,[log for log,_ in paid],False)
    result = trial(laws,pool,seed+7,'adaptive',kind)
    print(kind,len(pool),minima(pool),result['steps'],result['least'],flush=True)
    return dict(seed=seed,initial=pool,before=minima(pool),baseline=ident(logs),result=result)


def main(mode):
    _,reader = current()
    pool = baseline(reader[:-1])
    laws = tuple(reader[20][:2])
    arms = ('adaptive','random_linked','random_independent','nested')
    trials = []
    rows = {a:[0]*6 for a in arms}
    for seed in range(1741100,1741112):
        by_arm = {}
        for arm in arms:
            t = trial(laws,pool,seed,arm)
            by_arm[arm] = t
            solved = t['least']==[tuple(reader[22])]
            stats = (solved and t['steps']<=129,solved,len(t['least'])==1 and not solved,
                     len(t['untied'])==1,t['steps'],t['search'])
            rows[arm] = [v+w for v,w in zip(rows[arm],stats,strict=True)]
        print(seed,[(t['steps'],len(t['least'])) for t in by_arm.values()],flush=True)
        trials.append((seed,by_arm))
    print('129 192 wrong untied pairs candidate-plans',rows,flush=True)
    other = {kind:alternate(laws,kind,1941275+j*401)
             for j,kind in enumerate(('clean','early','burst'))}
    seal('other_links.holo',mode,dict(reader=NEW,training=FIT,summary=rows,results=trials,
         changes=other,inputs=source('retest_links.py','choose_links.py','restart_meter.py',
                                    'error_language.py','independent_runs.py','unlabeled_meter.py')))


if __name__=='__main__':
    main(argv[1])
