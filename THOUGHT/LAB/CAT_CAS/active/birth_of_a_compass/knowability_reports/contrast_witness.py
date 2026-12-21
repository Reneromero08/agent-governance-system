"""After scoring, exhibit two compatible laws and a rootless control circuit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_contrast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, universal control from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter, deque
import json
from pathlib import Path

import numpy as np

from audit_contrast import boards, Trip
from contrast import Compass
from contrast_proof import points
from audit_switchyard import act
from switchyard import interpolate, insert, reduce_row


def twins(row):
    i = row['index']
    table = next(board[-1] for j, board in enumerate(boards()) if j == i)
    run, meter = Compass(row['n']), Trip(table)
    verdict = run.run(meter.step, 921138+i)
    assert meter.finish() == row['trip'] and verdict == 'full'
    witness = row['audit']['witness']
    p = witness['p']
    item = next(item for item in row['programs'] if item['p'] == p)
    tests = points(row['n'])
    records = [(x, d) for _, q, x, d, _ in run.events[:item['cut']] if q == p]
    xs = np.arange(len(table[p]))
    rivals = []
    for key in ('first', 'second'):
        f = dict(zip(tests, witness[key], strict=True))
        col = [x ^ (item['delta'] if interpolate(f, x) else 0) for x in range(len(xs))]
        assert all(col[y] == x for x, y in enumerate(col))
        assert all(col[x] == x ^ d for x, d in records)
        cols = np.array(table)
        cols[p] = col
        assert (act(cols, item['word'], xs) == (xs ^ item['delta'])).all()
        rivals.append(col)
    x = witness['x']
    assert rivals[0][x] != rivals[1][x]
    print('board, pulse, observed arguments, rival input, two results, differing starts',
          i, p, len(set(x for x, _ in records)), x, rivals[0][x], rivals[1][x],
          sum(a != b for a, b in zip(*rivals)))


def first_translation(cols, p):
    # Independent proof by linear closure on functions. Assumes known
    # permutations for this mathematical counterexample only.
    xs = np.arange(cols.shape[1])
    v, = {int(i ^ j) for i, j in enumerate(cols[p]) if i != j}
    allowed = [q for q, col in enumerate(cols) if (col[xs ^ v] == (col ^ v)).all()]
    basis, terms = {}, []
    queue = deque([(cols[p] != xs, [p])])
    goal = (1 << len(xs))-1
    while queue:
        predicate, word = queue.popleft()
        mask = sum(1 << i for i, yes in enumerate(predicate) if yes)
        pivot, _ = insert(basis, mask, 1 << len(terms))
        if not pivot:
            continue
        terms.append(word)
        rest, combination = reduce_row(basis, goal, 0)
        if not rest:
            return sum((w for j, w in enumerate(terms) if combination >> j & 1), [])
        for q in allowed:
            queue.append((predicate[cols[q]], [q]+word+[q]))
    return None


def cycle():
    # Directions A,B,C,D correspond to bits a,b,c,d, low to high.
    cols = np.zeros((4, 16), dtype=np.intp)
    for x in range(16):
        a, b, c, d = ((x >> j) & 1 for j in range(4))
        for i, fires in enumerate((1 ^ b, c ^ d, b, a)):
            cols[i, x] = x ^ (fires << i)
    xs = np.arange(16)
    for col in cols:
        assert (col[col] == xs).all() and len(set(col ^ xs)) == 2
    a = first_translation(cols, 0)
    assert a == [0, 1, 0, 1, 2, 1, 0, 1, 2]
    d = ([3]+a)*2
    b = ([1]+d)*2
    c = ([2]+b)*2
    for k, w in enumerate([a, b, c, d]):
        assert (act(cols, w, xs) == (xs ^ (1 << k))).all()
    print('no raw translation, first word', a, 'lengths in construction order', list(map(len, [a,d,b,c])))


def main():
    rows = list(map(json.loads, Path(__file__).with_name('contrast_stream.jsonl').read_text().splitlines()))
    assert len(rows) == 72
    for kind in ['ordered', 'dense', 'anchored', 'unrestricted', 'all', 'full', 'fit']:
        t = [r for r in rows if kind in ('all', r['regime'], r['status']) or
             (kind == 'fit' and r['direct']['ready'])]
        ready = [r for r in t if r['direct']['ready']]
        print(kind, Counter(r['status'] for r in t),
              'fit, graph, direct, unshifted, reachable', len(ready),
              *(sum(len(r['direct'][k]['ids']) == r['n'] for r in ready) for k in ('graph','compiler')),
              sum(len(r['no_shift']['ids']) == r['n'] for r in t),
              sum(r['audit']['reach'] == 1 << r['n'] for r in t))
        print('programs, ambiguous, needs shifted evidence, all pairs, unseen pairs',
              sum(len(r['programs']) for r in t),
              sum(v > 0 for r in t for v, _ in r['audit']['evidence']),
              sum(not ok for r in t for _, ok in r['audit']['evidence']),
              sum((1 << r['n'])*len(r['programs']) for r in t),
              sum(((1 << r['n'])-r['trip']['visited'])*len(r['programs']) for r in t))
        print('reads, direct, deployed, direct, graph', sum(r['trip']['reads'] for r in t),
              sum(r['direct']['trip']['reads'] for r in t), sum(r['live']['length'] for r in t),
              *(sum(r['direct'][k]['length'] for r in ready) for k in ('compiler','graph')))
        if kind in ('all', 'full'):
            print('link counts', {k: Counter(max(0,len(r['audit']['paths'][k])-1) for r in t)
                                  for k in ('word','measurement','physical','both')})
    twins(rows[71])
    cycle()


if __name__ == '__main__':
    assert __debug__
    main()
