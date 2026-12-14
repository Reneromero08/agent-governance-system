"""Post-score presentation stress test on the 61 fixed five-reading families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from random import Random
from sys import argv
from evidence import check,source,take,seal,ident
from region_cold import latest,MODEL,TRAIN
from region_trial import check_local
from combine_queries import external,dispatch,WAVE,Strategy
from law_devices import load,PIN
from generation_controls import remaining,assess
from build_query import Bank
from isolate_rivals import diagnose
from star_audit import audit
from fit_preimage import evaluate
from region_questions import Local

SCORE = '1d189efcc6e2651d32941a31f07e23859e52f57ebfa63bc63084fdb8ab1c7da1'


def relabel(mask,order):
    return sum(1<<j for i,j in enumerate(order) if mask>>i&1)


def grade(owner,driver,seen,used):
    m = driver.m
    win,solved,neg,tree = evaluate(driver,m.start,used,5)
    a,_,b,c = assess(owner,seen,m.n,tree,used,5)
    check((win,solved,neg)==(a,b,c),'Wrong assessment')
    return [win,tree[0],ident(tree),driver.work(),tree if not win else None]


def run(reader,owner,wave,p):
    n = p['n']
    original = p['result']['trials']
    support = [(s,d,2) for s in range(1,1<<n) for d in range(2)]
    for trial in range(8):
        order = list(range(n))
        if trial:
            Random(62441087+trial*1000003+p['seed']).shuffle(order)
        prefix = [(relabel(q,order),z) for q,z in p['prefix']]
        used = set(dict(prefix))
        rows = sorted((relabel(s,order),d,r) for s,d,r in p['seen'])
        m = Bank(reader,n,rows)
        cert = diagnose(m,4)
        check(cert and cert['lower']==5,'Changed obstruction')
        direct = grade(owner,Local(reader,m,reader[33],5),rows,used)
        accept,cost = check_local(reader,m,used)
        choice,bills = dispatch(reader,wave,m,used,5,reader[31])
        prior = grade(owner,Strategy(reader,wave,m,choice,5),rows,used)
        check(accept==direct[0] and rows==remaining(owner,support,prefix),'Different family')
        actual = audit(owner,n,rows,cert)
        if not trial:
            check(direct[2]==ident(original['local']['tree']) and
                  prior[2]==ident(original['union']['tree']),'Wrong identity')
        same = direct[1]==relabel(original['local']['tree'][0],order)
        yield dict(seed=p['seed'],n=n,trial=trial,order=order,local=direct,prior=prior,
                   guard=max(direct[0],prior[0]),equivariant=same,choice=choice,
                   inspection=cost,regions=actual,proof=cert)


def main(mode):
    _,reader = latest()
    owner = load()
    _,wave = external()
    data = take('score33.holo',SCORE)
    rows = [r for p in data['records'] if p['result'] for r in run(reader,owner,wave,p)]
    other = [r for r in rows if r['trial']]
    check(len(rows)==488 and len(other)==427,'Missing presentation')
    misses = []
    for i,(n,log,seen) in enumerate(take('discover33.holo',TRAIN)['event']['study']['games']):
        m = Bank(reader,n,seen)
        used = set(dict(log))
        direct = grade(owner,Local(reader,m,reader[33],5),[tuple(t) for t in seen],used)
        if not direct[0]:
            arm,bills = dispatch(reader,wave,m,used,5,reader[31])
            prior = grade(owner,Strategy(reader,wave,m,arm,5),[tuple(t) for t in seen],used)
            misses.append([i,arm,direct,prior])
    stats = [sum(r['local'][0] for r in other),sum(r['prior'][0] for r in other),
             sum(r['guard'] for r in other),sum(r['equivariant'] for r in other)]
    print('stress',len(other),stats,'practice misses',[(i,a,p[0]) for i,a,d,p in misses],flush=True)
    seal('order33.holo',mode,dict(reader=MODEL,past=SCORE,training=TRAIN,owner=PIN,wave=WAVE,
         cases=rows,total=stats,misses=misses,inputs=source('region_stress.py','region_trial.py',
         'region_questions.py','isolate_rivals.py','combine_queries.py','star_audit.py',
         'law_devices.py','generation_controls.py','fit_preimage.py','build_query.py')))


if __name__=='__main__':
    main(argv[1])
