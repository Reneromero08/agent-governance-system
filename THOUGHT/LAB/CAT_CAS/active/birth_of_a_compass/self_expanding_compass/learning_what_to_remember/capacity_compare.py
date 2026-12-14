"""Estimate paired changes while keeping the five budgets of each device together.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from random import Random
from sys import argv
from evidence import take,check,seal,source

ORDER = ['score23','conflict','reader24','reader25','simple','preview','conditional']


def table(rows):
    return [list(map(sum,zip(*(t['results'][j] for t in rows),strict=True)))
            for j in range(len(ORDER))]


def contrast(records,a,b):
    def diff(t):
        return t['results'][a][1]-t['results'][b][1]
    groups = [[sum(diff(t) for t in p['trials']) for p in records if p['n']==n]
              for n in range(8,13)]
    rng = Random(319045)
    samples = sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups) for _ in range(2000))
    values = [diff(t) for p in records for t in p['trials']]
    return dict(delta=sum(values),interval=[samples[49],samples[1949]],
                cases=[values.count(i) for i in (-1,0,1)],
                devices=[sum((v>0)-(v<0)==i for g in groups for v in g) for i in (-1,0,1)])


def main(mode,pin):
    score = take('score25.holo',pin)
    check(score['arms']==ORDER and source(*score['inputs'])==score['inputs'],'Input drift')
    records = score['records']
    trials = [t for p in records for t in p['trials']]
    check(len(trials)==2400 and score['total']==table(trials),'Wrong trial')
    contrasts = {name:contrast(records,3,i) for i,name in enumerate(ORDER) if i!=3}
    comparisons = {ORDER[i]:contrast(records,6,i) for i in (0,3,5)}
    x = contrasts['reader24']
    passed = x['delta']>=50 and x['interval'][0]>0 and all(
        t['results'][2][0]==t['results'][3][0] for t in trials)
    print('branch criterion',passed,contrasts,flush=True)
    print('conditional preview',comparisons,flush=True)
    split = [table([t for t in trials if t['excluded']==i]) for i in (0,1)]
    horizons = [table([t for t in trials if t['k']==h]) for h in range(2,7)]
    sizes = [table([t for p in records if p['n']==n for t in p['trials']])
             for n in range(8,13)]
    patterns = [table([t for p in records if p['pattern']==j for t in p['trials']])
                for j in range(4)]
    exact = [t for t in trials if t['limit'] is not None]
    oracle = [len(exact),sum(t['limit'][0] for t in exact),sum(t['excluded'] for t in exact),
              [a[0] for a in table(exact)]]
    saved = [sum(t['results'][5][i] for t in trials if t['excluded']) for i in range(4,7)]
    info = dict(total=score['total'],branch=passed,contrasts=contrasts,comparisons=comparisons,
                split=split,excluded=sum(t['excluded'] for t in trials),sizes=sizes,
                horizons=horizons,patterns=patterns,avoided=saved,oracle=oracle,
                prefix=sum(len(p['prefix']) for p in records))
    seal('compare25.holo',mode,dict(score=pin,report=info,inputs=source('capacity_compare.py')))


if __name__=='__main__':
    main(*argv[1:])
