"""Exact order certificates for independent boxes and nonzero rank-one entries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from functools import lru_cache
from itertools import combinations, product
from math import prod

from design292 import SLOTS

V = [tuple(s.count(i) for i in range(3)) for s in SLOTS]
neg = lambda x: tuple(-u for u in x)
ROWS = V + list(map(neg,V))
SIGNS = [(1,1,1,a,b,a*b) for a,b in product((-1,1),repeat=2)]


def minors(a,b):
    return a[0]*b[1]-a[1]*b[0]


def det(a,b,c):
    return sum(a[i]*(b[i-2]*c[i-1]-b[i-1]*c[i-2]) for i in range(3))


def positive(rows):
    """Minimal positive dependency by signed maximal minors, up to scale."""
    n = len(rows)
    for cols in combinations(range(3),n-1):
        m = [tuple(row[j] for j in cols) for row in rows]
        f = {2:lambda a:a[0],3:minors,4:det}[n]
        x = [(-1)**i*f(*(m[:i]+m[i+1:])) for i in range(n)]
        if not any(x):
            continue
        if min(x)>0 or max(x)<0:
            if all(sum(c*y for c,y in zip(col,x))==0 for col in zip(*rows)):
                return list(map(abs,x))
        return None


@lru_cache(None)
def certificates(extra):
    # The optional last inequality has log bound zero. Only test circuits
    # containing that row after the basic box has passed.
    out = []
    for size in range(2,5):
        for ids in combinations(range(12),size-int(bool(extra))):
            rows = [ROWS[i] for i in ids]+([extra] if extra else [])
            coeff = positive(rows)
            if coeff:
                out.append(tuple(zip(ids,coeff)))
    return out


def feasible(bounds,extra=()):
    for test in certificates(extra):
        left = right = 1
        for i,c in test:
            b = bounds[i]
            if b is None:
                break
            if i<6:
                left *= b**c
            else:
                right *= b**c
        else:
            if left<right:
                return False
    return True


def signed_bounds(z,s):
    ab = [(l,h) if k>0 else (-h,-l) for (l,h),k in zip(z,s)]
    if any(h<=0 for l,h in ab):
        return None
    return [h for l,h in ab]+[max(l,0) or None for l,h in ab]


def direct(z):
    order = sorted(range(6),key=lambda t:z[t][0])
    return ''.join(map(str,order)) if all(z[i][1]<z[j][0] for i,j in zip(order,order[1:])) else '?'


def constrained(z):
    options = []
    for s in SIGNS:
        bounds = signed_bounds(z,s)
        if bounds and feasible(bounds):
            options.append((s,bounds))
    if not options:
        return 'empty'
    if len(options)>1:
        return '?'
    s,bounds = options[0]
    rank = [0]*6
    for i,j in combinations(range(6),2):
        if z[i][1]<z[j][0] or s[i]<s[j]:
            rank[j] += 1
        elif z[j][1]<z[i][0] or s[j]<s[i]:
            rank[i] += 1
        else:
            # Can entry i be <= j? Equality is a real obstruction to strict order.
            v = tuple(s[i]*(a-b) for a,b in zip(V[i],V[j]))
            le,ge = feasible(bounds,v),feasible(bounds,neg(v))
            if le and ge:
                return '?'
            if not (le or ge):
                raise ArithmeticError("lost both directions")
            rank[j if le else i] += 1
    if sorted(rank)!=list(range(6)):
        raise ArithmeticError("cycle")
    return ''.join(str(rank.index(i)) for i in range(6))
