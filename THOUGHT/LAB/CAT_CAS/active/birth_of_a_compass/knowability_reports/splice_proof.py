"""Exact post-score order audit, aggregate receipts and formation of a basis.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_splice.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing composition costs and generating safe order changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

from audit_splice import assemble,execute,profiles
from splice_identity import inspect


def check(r):
    seq = r['sequence']
    cols,lamp,goal,weights = r['cols'],r['lamp'],r['goal'],r['demand']
    table,end = profiles(seq,r['tail'],cols,lamp,goal)
    n = len(seq)
    price = [2*len(item[0]) for item in seq]
    mass = [0]*n
    deadline = [n]*n
    edges = set()
    fixed = 0
    for x,w in enumerate(weights):
        exits = [i for i in range(n) if not table[i][x][0]]
        if not exits:
            fixed += w*(sum(price)+end[x][2])
            continue
        first = exits[0]
        fixed += w*table[first][x][2]
        mass[first] += w
        deadline[first] = min(deadline[first],1+r['initial']['reads']-table[first][x][3])
        edges.update((first,j) for j in exits[1:])
    assert min(mass)>0 and mass==r['oracle']['mass']
    assert deadline==r['oracle']['deadlines'] and len(edges)==r['oracle']['forced']

    # Rows with no tight pair bound or small exact search have few
    # constrained positions and very few endpoints of precedence edges.
    def prefix(jobs):
        constrained = frozenset(k for i,j in edges if i in jobs and j in jobs for k in (i,j))
        free = sorted(jobs-constrained,key=lambda i:(Fraction(price[i],mass[i]),i))
        assert len(constrained)<=8
        @lru_cache(None)
        def best(k,pending):
            if k==len(free) and not pending:
                return 0,()
            total = sum(mass[i] for i in (*free[k:],*pending))
            moves = []
            if k<len(free):
                x = free[k]
                v,p = best(k+1,pending)
                moves.append((v+price[x]*(total-mass[x]),(x,)+p))
            for x in pending:
                if any(j==x and i in pending for i,j in edges):
                    continue
                v,p = best(k,pending-{x})
                moves.append((v+price[x]*(total-mass[x]),(x,)+p))
            return min(moves)
        return best(0,constrained)

    def last(jobs):
        if len(jobs)<=min(deadline):
            return prefix(jobs)
        candidates = []
        for i in jobs:
            if deadline[i]<len(jobs) or any(i==a and b in jobs for a,b in edges):
                continue
            rem = jobs-{i}
            v,p = last(rem)
            candidates.append((v+mass[i]*sum(price[j] for j in rem),p+(i,)))
        return min(candidates)
    extra,perm = last(frozenset(range(n)))
    assert all(perm.index(i)<perm.index(j) for i,j in edges)
    tree = assemble(seq,r['tail'],perm)
    bill = [execute(cols,lamp,goal,x,tree) for x in range(len(goal))]
    assert all(not a and not b and d<=r['initial']['reads'] for a,b,c,d in bill)
    value = sum(w*b[2] for w,b in zip(weights,bill,strict=True))
    assert value==fixed+extra
    assert r['oracle']['lower']<=value<=r['live']['price']
    assert value==r['oracle'].get('best',value)
    return value,perm


def summarize(rows):
    print('jobs',len(rows),'starts',sum(r['n'] for r in rows),
          'demand',sum(sum(r['demand']) for r in rows))
    for k in ('paid','acquisition'):
        print(k,dict(sum((Counter(r[k]) for r in rows),Counter())))
    for k in ('profiles','modeled_moves','modeled_reads'):
        print(k,sum(r[k] for r in rows))
    for name in ('live','direct','short','sham'):
        arms = [r[name] for r in rows]
        print(name,'before',sum(a['old'] for a in arms),'after',sum(a['price'] for a in arms),
              'wins',sum(a['price']<a['old'] for a in arms),
              'lost to live',sum(a['price']>r['live']['price'] for a,r in zip(arms,rows)),
              'pair bound',sum(a['certified'] for a in arms),
              'worse proposals',sum(a['predicted']>a['old'] for a in arms),
              'work',dict(sum((Counter(a['work']) for a in arms),Counter())))
    print('peak increases',sum(r['live']['bill']['moves']>r['initial']['moves'] for r in rows))
    print('peak readings before, after',sum(r['initial']['reads'] for r in rows),
          sum(r['live']['bill']['reads'] for r in rows))
    best = 0
    matches = 0
    for r in rows:
        assert r['live']['chosen']==r['direct']['chosen']
        if 'best' in r['oracle']:
            cost = r['oracle']['best']
        elif r['live']['certified']:
            cost = r['oracle']['lower']
        else:
            cost,order = check(r)
            print('additional check',r['i'],r['live']['price'],cost,order)
        best += cost
        matches += int(r['live']['price']==cost)
    print('minimum total',best,'exact matches',matches)


def main():
    rows = list(map(json.loads,Path(__file__).with_name('splice_stream.jsonl').read_text().splitlines()))
    assert len(rows)==62
    sample = rows[0]['learning']
    assert inspect(sample)==sample['association']
    print(sample['terms'],sample['paid'],sample['association'])
    assert all(y[-1]==1 for w,y in sample['singles'])
    assert sample['rounds'][0]['rank']==16 and sample['rounds'][1]['rank']==25
    summarize(rows[:38])
    summarize(rows[38:])


if __name__=='__main__':
    assert __debug__
    main()
