"""Exact probe design, ternary split table and one-bit budget planner.

FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_octant.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
"""
from functools import lru_cache
from itertools import combinations, product
from math import gcd, isqrt, sqrt, pi, sin, cos, lcm

from thimble import execute, identity

Q = 10**15
MAX = 10**9
INF = 10**30
CAL = ((1, 1, 0), (0, 1, 1), (1, 0, 1))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def diff(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def cross(u, v):
    a, b, c = u
    d, e, f = v
    return b*f-c*e, c*d-a*f, a*e-b*d


def primitive(row):
    s = next((1 if x > 0 else -1 for x in row if x), 0)
    den = gcd(*row)
    if den:
        return tuple(s*x//den for x in row)


def solve(rule, rows, rhs):
    reduced, coeffs, _, _ = execute(rule, rows, trace=True)
    return [dot(coeffs[reduced.index(e)], rhs) for e in identity(len(rows))]


def recover(rule, responses):
    features = []
    for rhs in responses:
        values = solve(rule, CAL, rhs)
        assert all(x.denominator == 1 for x in values)
        features.append(tuple(map(int, values)))
    return features


def correction(rule, vector, rivals):
    if len(rivals) == 2:
        normal = cross(*rivals)
        if not any(normal):
            return None
        expected = primitive(normal) if dot(normal, vector) else None
    else:
        expected = primitive(cross(rivals[0], cross(vector, rivals[0])))
    gram = [[dot(x, y) for y in rivals] for x in rivals]
    weights = solve(rule, gram, [dot(x, vector) for x in rivals])
    den = lcm(*(x.denominator for x in weights))
    nums = [int(w*den) for w in weights]
    actual = primitive([x*den-dot(nums, col) for x, col in zip(vector, zip(*rivals), strict=True)])
    assert actual == expected
    return actual


def directions(rule, points):
    starter = {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
    for j in range(2048):
        z = 1-(2*j+1)/2048
        r, phi = sqrt(1-z*z), pi*(3-sqrt(5))*j
        starter.add(primitive([round(MAX*v) for v in (r*cos(phi), r*sin(phi), z)]))
    extras = [set(), set()]
    for i, j in combinations(range(len(points)), 2):
        vector = diff(points[i], points[j])
        assert any(vector)
        starter.add(primitive(vector))
        rest = sorted(set(range(len(points)))-{i, j})
        for h in (1, 2):
            for ids in combinations(rest, h):
                for targets in product((i, j), repeat=h):
                    rivals = [diff(points[k], points[t]) for k, t in zip(ids, targets, strict=True)]
                    v = correction(rule, vector, rivals)
                    if v:
                        extras[h-1].add(v)
    return [sorted(starter), sorted(extras[0]-starter), sorted(extras[1]-extras[0]-starter)]


def price(gap, sq, e):
    # Rationalize the inverse margin, then take the floor and add one
    # for the strict inequality. Avoid floating point even at an exact tie.
    denom = gap*gap-4*e*e*sq
    if gap <= 0 or denom <= 0:
        return INF
    t = 2*Q*Q
    n = (2*e*sq*t+isqrt(t*t*gap*gap*sq))//denom+1
    assert (gap*n)**2 > 4*(e*n+Q*Q)**2*sq
    assert (gap*(n-1))**2 <= 4*(e*(n-1)+Q*Q)**2*sq
    return n if n <= MAX else INF


def fixed(prices, depth):
    @lru_cache(None)
    def rec(lo, hi, h):
        if hi-lo == 1:
            return 0
        k = 1 << (h-1)
        return min((hi-lo)*prices[t-1]+rec(lo, t, h-1)+rec(t, hi, h-1)
                   for t in range(max(lo+1, hi-k), min(hi-1, lo+k)+1))
    value = rec(0, len(prices)+1, depth)
    rec.cache_clear()
    return value


def trits(d):
    return [sum(3**i for i in range(d) if mask >> i & 1) for mask in range(1 << d)]


def table(points, settings, e, base_count):
    # One trit per candidate, absent / low / high. Prefix and suffix
    # states store an achievable price. Removing candidates never hurts.
    d = len(points)
    size = 3**d
    best = [(INF, 2, ())]*size
    single = (INF, ())
    for idx, p in enumerate(settings):
        sq = dot(p, p)
        vals = sorted((dot(p, x), 3**i) for i, x in enumerate(points))
        left, adjacent = 0, []
        for i, (x, node) in enumerate(vals[:-1]):
            left += node
            right = 0
            for j in range(d-1, i, -1):
                y, other = vals[j]
                right += 2*other
                n = price(y-x, sq, e)
                if i+1 == j:
                    adjacent.append(n)
                candidate = (n, int(idx >= base_count), p)
                if candidate < best[left+right]:
                    best[left+right] = candidate
        if max(adjacent) < INF:
            single = min(single, (fixed(adjacent, (d-1).bit_length()), p))
    for dim in range(d):
        stride = 3**dim
        for start in range(0, size, 3*stride):
            for pos in range(start, start+stride):
                best[pos] = min(best[pos], best[pos+stride], best[pos+2*stride])
    return best, single


def plan(points, menu, e, baseline):
    d = len(points)
    digits = trits(d)

    def lookup(cache, left, right):
        return min(cache[digits[left]+2*digits[right]], cache[digits[right]+2*digits[left]])

    @lru_cache(None)
    def visit(mask, h):
        size = mask.bit_count()
        if size == 1:
            return 0, 0
        limit = 1 << (h-1)
        left = (mask-1) & mask
        answer = (INF, 0)
        while left:
            right = mask ^ left
            if left & (mask & -mask) and max(left.bit_count(), right.bit_count()) <= limit:
                n, _, _ = lookup(menu, left, right)
                if n < INF:
                    total = n*size+visit(left, h-1)[0]+visit(right, h-1)[0]
                    answer = min(answer, (total, left))
            left = (left-1) & mask
        return answer

    def emit(mask, h):
        total, left = visit(mask, h)
        if not left:
            assert mask.bit_count() == 1
            return mask.bit_length()-1
        right = mask ^ left
        n, _, p = lookup(menu, left, right)
        old = lookup(baseline, left, right)[0]
        lo = [dot(p, pt) for i, pt in enumerate(points) if left >> i & 1]
        hi = [dot(p, pt) for i, pt in enumerate(points) if right >> i & 1]
        if max(hi) < min(lo):
            lo, hi, left, right = hi, lo, right, left
        assert price(min(hi)-max(lo), dot(p, p), e) == n <= old
        return dict(p=p, twice=max(lo)+min(hi), n=n, replacement=old,
                    low=emit(left, h-1), high=emit(right, h-1))

    root = (1 << d)-1, (d-1).bit_length()
    bill = visit(*root)[0]
    assert bill < INF
    result = dict(bill=bill, tree=emit(*root), states=visit.cache_info().currsize)
    visit.cache_clear()
    return result
