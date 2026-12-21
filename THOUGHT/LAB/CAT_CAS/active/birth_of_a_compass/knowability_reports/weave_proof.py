"""Audit the frozen failure and check the shortest universal count experiment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_weave.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, lifting learned experiments into reusable verification programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: changing partitions of reversible stacks, no hardware claim
"""
from collections import Counter
from itertools import combinations,permutations,product
import json
from pathlib import Path

from audit_weave import Tape,labels_for,partitions,height,emit


def mirror(names,a):
    return names+(a,)+names[::-1]


def count_check():
    work = Counter()
    for n in range(2,7):
        for p in partitions(n):
            t = Tape(labels_for(p))
            for a in range(n):
                peers = tuple(x for x in range(n) if x!=a)
                for size in range(n):
                    for s in combinations(peers,size):
                        assert height(t,mirror(s,a)) == 1+2*sum(p[x]==p[a] for x in s)
            work.update(t.work)
    print('nested count',dict(work))


def classify():
    # Fix anchor 0 by relabeling. Allow any decoder of height to count.
    for n in range(2,5):
        cases = [(p.count(0)-1,Tape(labels_for(p))) for p in partitions(n)]
        winners = set()
        for size in range(2*n):
            for w in product(range(n),repeat=size):
                answers = {}
                for count,t in cases:
                    h = height(t,w)
                    if answers.setdefault(h,count)!=count:
                        break
                else:
                    winners.add(w)
        possible = {mirror(s,0) for s in permutations(range(1,n))}
        if n==2:
            possible.add((0,1,0))
        assert winners==possible
        print('names',n,'words',sum(n**i for i in range(2*n)),'optimal',len(winners))


def obstruction(lib):
    for code in lib['candidates']:
        w = emit(code,(0,1,2))
        for a in range(3):
            seen = {}
            for p in partitions(3):
                h = height(Tape(labels_for(p)),w)
                if seen.setdefault(h,p.count(p[a])) != p.count(p[a]):
                    break
            else:
                raise AssertionError('found an old count instrument')
    print('old grammar fails at three names for each placement of the anchor')


def totals(rows):
    assert len(rows)==42
    lib = rows[34]['library']
    obstruction(lib)
    data = rows[1:34]
    seed = rows[0]['seed']['bill']
    print('initial calibration',seed)
    assert all(all(v['exact'] for v in r['scores'].values()) and r['job']['live']['optimal']
               for r in data)
    for group in (data[:11],data[11:22],data[22:],data):
        print('epochs',len(group))
        for mode in ('live','pair','blank','direct','insert'):
            bills = [r['scores'][mode]['bill'] for r in group]
            print(mode,*[sum(x[k] for x in bills) for k in ['pulses','reads','forks']],
                  'max',max(x['longest'] for x in bills))
        print('raw, adjacent, optimal',*[sum(r['job'][k] for r in group)
                                          for k in ('raw','adjacent','minimum')])
    print('old exact',sum(r['frozen'] for r in data),
          'old optimal',sum(r['job']['frozen']['optimal'] for r in data))
    print('work',sum((Counter(r['scores']['live']['trace']) for r in data),Counter()))
    print('verify',sum((Counter(r['verify']) for r in data),Counter()))
    print('exhaustive',sum((Counter(r['work']) for r in rows[35:]),Counter()))
    print('new',[(r['n'],r['epoch']) for r in data if r['new']])
    assert rows[-1]['cumulative']==10588


if __name__ == '__main__':
    assert __debug__
    totals(list(map(json.loads,Path(__file__).with_name('weave_stream.jsonl').read_text().splitlines())))
    count_check()
    classify()
