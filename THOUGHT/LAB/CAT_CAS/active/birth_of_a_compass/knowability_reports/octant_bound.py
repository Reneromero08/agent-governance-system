"""Check the closed Octant prices against continuous settings.

FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error octant_bound.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
"""
from functools import lru_cache
from itertools import combinations
from math import isqrt
from time import process_time
import sys

from audit_graft import ROOT, digest, open_record, pack, seal
from octant import INF, Q, cross, diff, dot, price, primitive, table, trits


def analytic(points):
    # All pair normals, point/line projections, triangle normals,
    # and normals to two disjoint edges. Extra directions are harmless.
    pairs = {p: diff(points[p[0]], points[p[1]]) for p in combinations(range(len(points)), 2)}
    out = set(map(primitive, pairs.values()))
    for (i, j), edge in pairs.items():
        for k, x in enumerate(points):
            if k != i and k != j:
                v = diff(x, points[i])
                out.add(primitive(cross(edge, cross(v, edge))))
    for u, v in combinations(pairs.values(), 2):
        out.add(primitive(cross(u, v)))
    return sorted(x for x in out if x is not None)


def bottom_up(points, e, normals):
    # Reuse only the exact geometric gap table. Construct policies by
    # joining pairs of disjoint feasible subtrees, no top-down search.
    prices, _ = table(points, normals, e, 0)
    d = len(points)
    idx = trits(d)
    feasible = {1 << i: 0 for i in range(d)}
    for _ in range(4):
        result = dict(feasible)
        for i, j in combinations(feasible, 2):
            if i & j:
                continue
            count = i.bit_count()+j.bit_count()
            n = min(prices[idx[i]+2*idx[j]][0], prices[idx[j]+2*idx[i]][0])
            charge = count*n+feasible[i]+feasible[j]
            if charge < result.get(i+j, INF):
                result[i+j] = charge
        feasible = result
    return feasible[(1 << d)-1]


def ordered(gaps):
    # Best depth-four alphabetic tree if every adjacent gap could
    # independently attain its favorable upper bound.
    @lru_cache(None)
    def bill(i, n, h):
        if n == 1:
            return 0
        k = 1 << (h-1)
        return min(n*gaps[i+j-1]+bill(i, j, h-1)+bill(i+j, n-j, h-1)
                   for j in range(max(1, n-k), min(n-1, k)+1))
    answer = bill(0, len(gaps)+1, 4)
    bill.cache_clear()
    return answer


def box_bound(points, e, chart, level, i, j):
    # Scaled axes have largest coordinate s, free coordinates i..i+2,
    # j..j+2, and norm at least floor(sqrt(sq)). Integer-square
    # comparisons keep this bound sharp in the coarse boxes as well.
    s = 1 << level
    u, v = (chart+1) % 3, (chart+2) % 3
    sq = s*s+max(0, abs(i+1)-1)**2+max(0, abs(j+1)-1)**2
    lower, upper = [], []
    for x in points:
        center = s*x[chart]+(i+1)*x[u]+(j+1)*x[v]
        half = abs(x[u])+abs(x[v])
        lower.append(center-half)
        upper.append(center+half)
    costs = []
    for a, b in zip(sorted(lower)[:-1], sorted(upper)[1:], strict=True):
        assert b >= a
        # ceil((b-a)/sqrt(sq)) in intensity ticks
        ceil = 0 if b == a else isqrt(((b-a)**2-1)//sq)+1
        gap = ceil+2*e
        costs.append(2*Q*Q//gap+1 if gap else INF)
    return ordered(costs)


def cover(xs, e, target):
    points = [diff(x, xs[0]) for x in xs]
    stack = [(k, 0, -1, -1) for k in range(3)]
    unresolved, visited, lowest, deepest = [], 0, INF, 0
    leaves = []
    while stack and visited < 200000:
        chart, level, i, j = stack.pop()
        bound = box_bound(points, e, chart, level, i, j)
        visited += 1
        deepest = max(deepest, level)
        if bound > target:
            lowest = min(lowest, bound)
            leaves.append([chart, level, i, j, bound])
        elif level >= 12:
            unresolved.append([chart, level, i, j, bound])
        else:
            stack.extend((chart, level+1, 2*i+a, 2*j+b) for a in (0, 2) for b in (0, 2))
    assert sum(4**(12-node[1]) for node in leaves+unresolved+stack) == 3*4**12
    return dict(boxes=visited, max_depth=deepest, leaves=len(leaves), terminal=digest(pack(leaves)),
                lower=lowest if not unresolved and not stack else None,
                unresolved=len(unresolved)+len(stack), sample=(unresolved+stack)[:3])


def levels(tree, points, e):
    tests = [[] for _ in range(4)]
    used = set()

    def walk(t, level):
        if isinstance(t, int):
            return [t]
        used.add(tuple(t['p']))
        a, b = walk(t['low'], level+1), walk(t['high'], level+1)
        tests[level].append((a, b, t['n']))
        return a+b

    walk(tree, 0)
    from math import sqrt, pi, cos, sin
    grid = {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
    grid.update(primitive(diff(a, b)) for a, b in combinations(points, 2))
    for k in range(2048):
        z = 1-(2*k+1)/2048
        phi = pi*(3-sqrt(5))*k
        r = sqrt(1-z*z)
        grid.add(primitive([round(t*10**9) for t in (r*cos(phi), r*sin(phi), z)]))
    answers = []
    for nodes in tests:
        for p in sorted(used)+sorted(grid-used):
            values = [dot(x, p) for x in points]
            splits = []
            for left, right, cap in nodes:
                a, b = [[values[i] for i in group] for group in (left, right)]
                reverse = max(b) < min(a)
                if reverse:
                    a, b = b, a
                n = price(min(b)-max(a), dot(p, p), e)
                if n > cap:
                    break
                splits.append([reverse, max(a)+min(b), cap])
            else:
                answers.append([p, splits])
                break
        else:
            answers.append(None)
    return answers


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    start = process_time()
    data = open_record((ROOT/'octant.holo').read_bytes(),
                       '9bb69103e9262c54f1e0e147dd82fb30ac46a5170c4088e2ab5392c14b5413ca',
                       'compass.octant.v1')
    logs = []
    for item in data['forecasts']:
        e, target = item['e'], item['live']['bill']
        points = [(a*a+b*b-c*c-d*d, 2*(a*c+b*d), 2*(b*c-a*d))
                  for (a, b), (c, d) in item['centers']]
        normals = analytic(points)
        best = bottom_up(points, e, normals)
        assert best == target
        chart = cover(points, e, target)
        schedule = levels(item['live']['tree'], points, e)
        logs.append(dict(d=len(points), normals=len(normals), optimum=best,
                         fixed=chart, shared=schedule))
        print(len(points), len(normals), best, chart, [bool(v) for v in schedule],
              process_time()-start, flush=True)
        assert process_time()-start < 300
    seal('octant_bound.json', pack(logs)+b'\n', mode == 'record')


if __name__ == '__main__':
    main(sys.argv[1])
