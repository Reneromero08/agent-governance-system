"""Exhaust every optimal split and certify simultaneous direction feasibility.

FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error octant_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
import sys
from time import process_time

from audit_graft import ROOT, open_record, pack, seal
from octant import Q, INF, diff, dot, table, trits
from octant_bound import analytic
from thimble import execute, identity


def certificate(vectors, rule, counter):
    for size in range(1, min(len(vectors), 4)+1):
        for ids in combinations(range(len(vectors)), size):
            counter[0] += 1
            if counter[0] > 100000:
                raise TimeoutError('support cap')
            p = vectors[ids[0]]
            edges = [diff(vectors[i], p) for i in ids[1:]]
            weights = [F(1)]
            if edges:
                gram = [[dot(u, v) for v in edges] for u in edges]
                reduced, inverse, _, _ = execute(rule, gram, trace=True)
                if reduced != identity(len(edges)):
                    continue
                alpha = [-dot(row, [dot(e, p) for e in edges]) for row in inverse]
                weights = [1-sum(alpha), *alpha]
            if min(weights) < 0:
                continue
            point = [dot(weights, col) for col in zip(*(vectors[i] for i in ids), strict=True)]
            square = dot(point, point)
            if square <= 1:
                return dict(shared=False, ids=ids, weights=list(map(str, weights)))
            if all(dot(v, point) >= square for v in vectors):
                return dict(shared=True, axis=list(map(str, point)))
    raise AssertionError('no separating certificate')


def verify(vectors, proof):
    if proof['shared']:
        axis = list(map(F, proof['axis']))
        for v in vectors:
            value = sum(x*y for x, y in zip(axis, v, strict=True))
            assert value > 0 and value**2 > sum(x*x for x in axis)
    else:
        weights = list(map(F, proof['weights']))
        assert min(weights) >= 0 and sum(weights) == 1
        point = [sum(w*vectors[i][j] for i, w in zip(proof['ids'], weights, strict=True))
                 for j in range(3)]
        assert sum(x*x for x in point) <= 1


def panel(item, rule):
    points = [(a*a+b*b-c*c-d*d, 2*(a*c+b*d), 2*(b*c-a*d))
              for (a, b), (c, d) in item['centers']]
    d, e = len(points), item['e']
    digits = trits(d)
    menu, _ = table(points, analytic(points), e, 0)

    @lru_cache(None)
    def optimal(mask, h):
        size = mask.bit_count()
        if size == 1:
            return 0, []
        limit = 1 << (h-1)
        best, options = INF, []
        a = (mask-1) & mask
        while a:
            b = mask ^ a
            if (mask & -mask) & a and max(a.bit_count(), b.bit_count()) <= limit:
                price = min(menu[digits[a]+2*digits[b]][0], menu[digits[b]+2*digits[a]][0])
                if price < INF:
                    total = price*size+optimal(a, h-1)[0]+optimal(b, h-1)[0]
                    if total < best:
                        best, options = total, []
                    if total == best and best < INF:
                        options.append((a, b, price))
            a = (a-1) & mask
        return best, sorted(options)

    def required(split, sign):
        left, right, n = split
        scale = F(sign*n, 2*(e*n+Q*Q))
        return [tuple(scale*v for v in diff(x, y))
                for i, x in enumerate(points) if left >> i & 1
                for j, y in enumerate(points) if right >> j & 1]

    log, counter = [], [0]

    @lru_cache(None)
    def runs(mask, h):
        value, options = optimal(mask, h)
        if not options:
            assert mask.bit_count() == 1
            return {(0, 0): 1}
        scores = {}
        for a, b, cost in options:
            left, right = optimal(a, h-1)[1], optimal(b, h-1)[1]
            forced = bool(left and right)
            witnesses = []
            for l, r, flip in product(left, right, (1, -1)):
                vectors = required(l, 1)+required(r, flip)
                result = certificate(vectors, rule, counter)
                verify(vectors, result)
                witnesses.append(dict(left=l, right=r, flip=flip, **result))
                if result['shared']:
                    forced = False
            log.append(dict(mask=mask, depth=h, bill=value, split=[a, b, cost],
                            forced=forced, certificates=witnesses))
            for (u, k), n in runs(a, h-1).items():
                for (v, j), m in runs(b, h-1).items():
                    head = 1+max(u, v) if forced else 0
                    key = head, max(head, k, j)
                    scores[key] = scores.get(key, 0)+n*m
        return scores

    root = (1 << d)-1
    assert optimal(root, 4)[0] == item['live']['bill']
    try:
        outcomes = runs(root, 4)
        stats = dict(trees=sum(outcomes.values()), minimum=min(m for u, m in outcomes),
                     runs=sorted((u, m, count) for (u, m), count in outcomes.items()),
                     roots=[r['forced'] for r in log if r['mask'] == root],
                     forced=sum(r['forced'] for r in log), total=len(log))
    except TimeoutError:
        stats = dict(unresolved=True)
    optimal.cache_clear()
    runs.cache_clear()
    print(d, stats, counter, flush=True)
    return dict(d=d, stats=stats, supports=counter[0], log=log)


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    start = process_time()
    data = open_record((ROOT/'octant.holo').read_bytes(),
                       '9bb69103e9262c54f1e0e147dd82fb30ac46a5170c4088e2ab5392c14b5413ca',
                       'compass.octant.v1')
    old = (ROOT/'thimble.holo').read_bytes()
    rule = open_record(old, data['parent'], 'compass.thimble.v1')['full']['winner']
    logs = [panel(item, rule) for item in data['forecasts']]
    assert process_time()-start < 300
    seal('octant_feedback.json', pack(logs)+b'\n', mode == 'record')


if __name__ == '__main__':
    main(sys.argv[1])
