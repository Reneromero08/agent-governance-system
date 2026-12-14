"""Paired device-level uncertainty and the gap to full-information planning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from random import Random
from sys import argv
from evidence import check,source,seal,take

ORDER = ['parent','conflict','learned','random','preview','neon']


def summaries(rows):
    return [[sum(b['results'][j][slot] for b in rows) for slot in range(4)] for j in range(6)]


def paired(records,arm,stat):
    def compare(b):
        return b['results'][2][stat]-b['results'][arm][stat]
    groups = [[sum(compare(b) for b in p['trials']) for p in records if p['n']==n]
              for n in range(8,12)]
    rng = Random(190238)
    values = sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups) for _ in range(2000))
    all_rows = [compare(b) for p in records for b in p['trials']]
    return dict(delta=sum(all_rows),interval=[values[49],values[1949]],
                paired=[all_rows.count(d) for d in (-1,0,1)],
                clusters=[sum((x>0)-(x<0)==j for g in groups for x in g) for j in (-1,0,1)])


def analyze(records):
    trials = [t for p in records for t in p['trials']]
    eligible = sum(bool(p['targets']) for p in records)
    by_k = [summaries([t for t in trials if t['k']==j]) for j in range(2,7)]
    by_n = [summaries([t for p in records if p['n']==n for t in p['trials']])
            for n in range(8,12)]
    timing = [summaries([t for p in records if p['pattern']==j for t in p['trials']])
              for j in range(4)]
    pair = {tag:[paired(records,i,j) for j in range(2)] for i,tag in enumerate(ORDER) if i!=2}
    useful = all(pair[tag][0]['delta']>=5 and pair[tag][0]['interval'][0]>0
                 for tag in ('parent','conflict'))
    tested = [b for b in trials if b['limit'] is not None]
    searches = [sum(t['limit'][1][i] for t in tested) for i in range(3)]
    reference = [len(tested),sum(t['limit'][0] for t in tested),
                 [x[0] for x in summaries(tested)],searches]
    misses = [(p['seed'],t['k'],t['choices'][2]) for p in records for t in p['trials']
              if t['results'][4][0]>t['results'][2][0]]
    preview = [sum(sum(cost[i] for cost in t['work']) for t in trials) for i in range(3)]
    live = [[sum(t['traces'][t['choices'][j]][4][i] for t in trials) for i in range(3)]
            for j in range(5)]
    return dict(useful=useful,pairs=pair,total=summaries(trials),eligible=eligible,
                horizons=by_k,sizes=by_n,timing=timing,exact=reference,misses=misses,
                chosen=sum(t['choices'][2] for t in trials),online=live,preview=preview,
                prefix=sum(len(p['prefix']) for p in records))


def main(mode,pin):
    score = take('score24.holo',pin)
    check(score['arms']==ORDER and source(*score['inputs'])==score['inputs'],'Changed trial')
    report = analyze(score['records'])
    check(report['total']==score['total'],'Changed result')
    print('transfer',report['useful'],report['total'],report['exact'],flush=True)
    for tag,items in report['pairs'].items():
        print(tag,items,flush=True)
    seal('compare24.holo',mode,dict(score=pin,report=report,inputs=source('horizon_summary.py')))


if __name__=='__main__':
    main(*argv[1:])
