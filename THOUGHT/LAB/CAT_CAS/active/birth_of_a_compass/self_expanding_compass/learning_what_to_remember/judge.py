"""Reconstruct physical reports and test a saved controller without refitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from collections import Counter
from random import Random
from sys import argv
from evidence import check,ident,seal,source,take
from panels import build

READER = '74cccb7a875318f4103a52942584ef0f4d7a22c919f1b147da89506bd9e62fdd'
ARMS = ('scratch','literal','prior','mirror','learned','manual','no_edit','capacity')


def book(family,n,seed):
    w = build(family,n,seed)
    # Full labels are local to this separate evaluator. Do not use the
    # calibration implementation's collision matrices.
    rows = [sum(1<<j for j in range(n) if w.audit(i,j)) for i in range(n)]
    return rows,w.digest


def review(run,world):
    n,seed = run['actions'],run['seed']
    rows,signature = world
    check(run['instruments']==signature,'Panel changed')
    logs = {}
    for tag,receipt in run['surveys'].items():
        data = receipt['data']
        loan = receipt['loan']
        check(loan['pre']==loan['post'] and
              loan['issued']==loan['disturbed']==data['paid']<=run['cap'],'Meter')
        wrong,missing,seen = 0,0,0
        for p,k,m,t in zip(data['positive'],data['known'],data['measured'],rows,strict=True):
            check(not p&~k and not m&~k and not m&(p^t) and k.bit_length()<=n,
                  'Bad paid feedback')
            wrong += ((p^t)&k).bit_count()
            seen += m.bit_count()
            missing += n-k.bit_count()
        check(missing==data['unseen'] and seen==data['paid'] and
              data['derived']==n*n-seen-missing,'Bad charge')
        logs[tag] = dict(paid=seen,wrong=wrong,unread=missing,refused=int(bool(data['conflicts'])),
                         derived=data['derived'],inferences=data['attempts'])
    # Fresh 3-option menus with a different seed, generated only here.
    rng = Random(384191+seed)
    challenges = [[rng.sample(range(n),3) for _ in range(8)] for _ in range(n)]
    results = {}
    for arm in ARMS:
        record = run['controllers'][arm]
        plan = record['plan']
        ranks = plan['ranks']
        check(len(ranks)<=(n if arm=='capacity' else run['limit']) and
              all(sorted(r)==list(range(n)) for r in ranks),'Invalid decoder')
        check(len(plan['codes'])==n and all(0<=u<len(ranks) for u in plan['codes']),'Invalid code')
        lost,possible,extra,future,certain = 0,0,0,0,0
        failure = None
        for i,row in enumerate(rows):
            order = ranks[plan['codes'][i]]
            loser = None
            early_misses = 0
            for a in order:
                if row>>a&1:
                    if loser is not None and failure is None:
                        failure = [i,loser,a]
                    lost += early_misses
                else:
                    early_misses += 1
                    loser = a
            possible += (n*(n-1)-early_misses*(early_misses-1))//2
            certain += int(not early_misses)
            level = {a:k for k,a in enumerate(order)}
            for menu in challenges[i]:
                best = min(menu,key=level.get)
                if any(row>>a&1 for a in menu):
                    future += 1
                    extra += int(not row>>best&1)
        log = logs[record['calibration']]
        ok = not(lost or extra or log['wrong']) and possible>0
        results[arm] = dict(lost=lost,possible=possible,future=future,missed=extra,
                            perfect=int(ok),messages=len(ranks),initial=plan['initial'],
                            overflow=plan['spilled'],failure=failure,tests=plan['pairs'],
                            calibration=record['calibration'])
    return dict(family=run['family'],seed=seed,n=n,rate=run['rate'],limit=run['limit'],
                sensing=logs,arms=results,followup=ident(challenges),
                nontrivial=any(0<x<(1<<n)-1 for x in rows))


def summary(records):
    out = {}
    for family in ('linear','ring','ordered','hidden','B3','B4','primary'):
        for rate in ((2,3,4) if family in ('linear','ring','primary') else (3,)):
            batch = [r for r in records if (r['family']==family or
                     family=='primary' and r['family'] in ('linear','ring')) and r['rate']==rate]
            main = {}
            for arm in ARMS:
                total = Counter()
                for row in batch:
                    a = row['arms'][arm]
                    total.update({k:v for k,v in a.items() if isinstance(v,int)})
                    total.update({k:v for k,v in row['sensing'][a['calibration']].items()
                                 if isinstance(v,int)})
                main[arm] = dict(total)
            out[family+str(rate)] = dict(worlds=len(batch),scores=main,
                                        nontrivial=sum(r['nontrivial'] for r in batch))
            print(family,rate,len(batch),
                  [(main[k]['perfect'],main[k]['lost'],main[k]['wrong']) for k in ARMS],flush=True)
    return out


def paired(records):
    rng = Random(111289)
    groups = [[r['arms']['learned']['perfect']-r['arms']['prior']['perfect'] for r in records
               if r['family']==family and r['n']==n and r['rate']==3]
              for family in ('linear','ring') for n in (16,24,40)]
    check(all(len(g)==6 for g in groups),'Unmatched design')
    boot = sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups) for _ in range(4096))
    return dict(point=sum(map(sum,groups)),denominator=36,low=boot[102],high=boot[3993],
                gains=sum(g.count(1) for g in groups),losses=sum(g.count(-1) for g in groups))


def main(mode,pin):
    index = take('catalogue.holo',pin)
    check(index['reader']==READER,'Wrong archive')
    records = []
    for family,key,length in index['index']:
        cohort = take('memory_'+family+'.holo',key)
        check(len(cohort['runs'])==length and cohort['reader']==READER,'Bad cohort')
        worlds = {}
        for run in cohort['runs']:
            seed = run['seed']
            if seed not in worlds:
                worlds[seed] = book(family,run['actions'],seed)
            records.append(review(run,worlds[seed]))
    scores = summary(records)
    interval = paired(records)
    print(interval,flush=True)
    seal('scores.holo',mode,dict(parent=pin,records=records,scores=scores,
                                paired=interval,source=source('judge.py')))


if __name__=='__main__':
    main(*argv[1:])
