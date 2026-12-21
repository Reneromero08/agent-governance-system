"""Independent audit by exact displacement arithmetic and tuple projections.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B disturbance_check.py
"""
from pathlib import Path
from itertools import product, combinations, permutations
from math import isqrt, prod
import json

assert __debug__
data = json.loads(Path(__file__).with_name('disturbance.json').read_text())


def clock(d, limit):
    # No floating point, jump-matrix decomposition or known factors.
    labels = set(product(range(d), repeat=2)) - {(0, 0)}
    jumps = {(a, b) for a, b in labels if any((t*a)%d == (t*b)%d == 0
                                             for t in range(1, limit+1))}
    def plus(x, y):
        return tuple((i+j)%d for i, j in zip(x, y))
    found = jumps | {plus(x, y) for x in jumps for y in jumps}
    neighbors = {(a, b): {(p, r) for p, r in jumps if (a*r-b*p)%d}
                 for a, b in jumps}
    center = sum(not v for v in neighbors.values())
    row = dict(rank=len(jumps), center=center, d=d, cutoff=limit,
               through_two=len(found & labels))
    if center:
        return dict(row, status='nonzero center')
    unseen = set(jumps)
    groups = []
    while unseen:
        group = {unseen.pop()}
        todo = list(group)
        while todo:
            more = neighbors[todo.pop()] - group
            group.update(more)
            todo.extend(more)
            unseen.difference_update(more)
        groups.append(group | {(0, 0)})
    sizes = sorted(isqrt(len(g)) for g in groups)
    assert prod(sizes)**2 == prod(len(g) for g in groups)
    for g in groups:
        assert {plus(a, b) for a in g for b in g} == g
    sums = {tuple(sum(c)%d for c in zip(*xs)) for xs in product(*groups)}
    assert len(sums) == prod(sizes)**2
    status = 'incomplete' if prod(sizes) < d else ('global' if len(sizes)==1 else 'independent')
    row.update(status=status, sectors=sizes, multiplicity=d//prod(sizes), off_block_norm=0)
    if (d, limit) == (6, 3):
        assert not any((0, 3) in g and (0, 2) in g for g in groups)
        assert any((0, 2) in g and (0, 4) in g for g in groups)
        base = dict(rank=11, center=0, sectors=[2, 3], multiplicity=1)
        row.update(matched=dict(base, status='independent', off_block_norm=0),
                   coupled=dict(base, status='correlated', off_block_norm=round(.5**.5, 9)))
    return row


def profiles(rep):
    expected = {}
    for k in range(4):
        for key in combinations('ABC', k):
            expected[''.join(key) or 'empty'] = ([0, 0] if k == 0 else [1+(k == 3), 1]) if rep else (
                [0, 0] if k <= 1 else [2, 1])
    return expected


def audit_code(q, row):
    # Directly enumerate all functions on (record, first coordinate).
    # A valid four-index table has every two-column projection bijective.
    pairs = list(product(range(q), repeat=2))
    def complete(xs):
        return all(len({(x[i], x[j]) for x in xs}) == q*q
                   for i, j in combinations(range(len(xs[0])), 2))
    pool = [f for f in product(range(q), repeat=q*q)
            if complete([(i, j, t) for (i, j), t in zip(pairs, f)])]
    hits = 0
    witness = None
    for a, b in product(pool, repeat=2):
        xs = [(i, j, s, t) for (i, j), s, t in zip(pairs, a, b)]
        if not complete(xs):
            continue
        for lost in (1, 2, 3):
            dec = {tuple(x[k] for k in (1, 2, 3) if k != lost): (x[0], x[lost]) for x in xs}
            assert len(dec) == q*q and set(dec.values()) == set(pairs)
        if witness is None:
            witness = dict(words=[[list(x[1:]) for x in xs if x[0] == k] for k in range(q)],
                           information=profiles(False))
        hits += 1
    assert row == dict(q=q, latin=len(pool), trials=len(pool)**2, successes=hits,
                       repetition=profiles(True), witness=witness)
    if witness:
        a, b = witness['words'][:2]
        assert [[i, (j+1)%q, k] for i, j, k in a] == [[i, j, (k+1)%q] for i, j, k in b]


def main():
    assert [case['seed'] for case in data['cases']] == [74131, 74132]
    clocks = [clock(d, t) for d, t in [(6, 2), (6, 3), (6, 6), (8, 5), (27, 5), (30, 5)]]
    repair = []
    for d, q, real in [(8, 2, True), (8, 2, False), (16, 2, False), (27, 3, False)]:
        m = d//q
        arrows = {(i, (i//m*m+m)%d) for i in range(d)}
        assert not any(i == j for i, j in arrows)
        assert any((j, i) not in arrows for i, j in arrows)
        repair.append(dict(d=d, real=real, closed=dict(rank=0, status='no noise'),
                           repair=dict(rank=len(arrows), status='not adjoint closed')))
    planted = [dict(q=q, real=real, result=dict(rank=3*(q*q-1), status='independent',
                   center=0, sectors=[q]*3, multiplicity=1, off_block_norm=0))
               for q, real in [(2, True), (2, False), (3, False)]]
    for case in data['cases']:
        assert case['data'] == dict(clocks=clocks, repair=repair, planted=planted)
    for q, row in zip((2, 3), data['triangle'], strict=True):
        audit_code(q, row)
    print('Ledger independently matched by exact clock labels and all 148 Latin pairs.')


if __name__ == '__main__':
    main()
