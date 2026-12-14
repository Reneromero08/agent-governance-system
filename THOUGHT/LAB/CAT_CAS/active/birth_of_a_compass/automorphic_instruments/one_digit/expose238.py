"""Measure exposed clean ticks and attainable replies of an unordered projection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh expose238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from functools import lru_cache
from math import prod

from predict238 import P,forecast
from peel227 import need


def covers(a,b):
    return all(x<=u and v<=y for (x,y),(u,v) in zip(a,b,strict=True))


def simplify(bags):
    # A contained box can be dropped, including after a row permutation.
    out = set()
    for bag in sorted(set(tuple(sorted(v)) for v in bags),
                      key=lambda b:-prod(y-x+1 for x,y in b)):
        if not any(covers(u,bag) for u in out):
            out.update(tuple(bag[i] for i in p) for p in P)
    return sorted(out)


def expand(bags,r):
    return [tuple((a-r,b+r) for a,b in v) for v in bags if all(a-r<=b+r for a,b in v)]


def counts(a,b):
    # Exact lattice points in A, B, A intersect B. Sweep half-open slabs.
    @lru_cache(maxsize=4096)
    def count(boxes):
        if not boxes:
            return 0,0,0
        if not boxes[0][0]:
            pos,neg = int(((),0) in boxes),int(((),1) in boxes)
            return pos,neg,pos*neg
        events = {}
        for (r,*rest),s in boxes:
            for x,d in ((r[0],1),(r[1]+1,-1)):
                events.setdefault(x,[]).append(((tuple(rest),s),d))
        active = {}
        totals = [0,0,0]
        last = min(events)
        for x,items in sorted(events.items()):
            for i,v in enumerate(count(tuple(sorted(active)))):
                totals[i] += (x-last)*v
            for k,d in items:
                active[k] = active.get(k,0)+d
                if not active[k]:
                    del active[k]
            last = x
        return tuple(totals)
    value = count(tuple(sorted({(v,s) for s,group in enumerate((a,b)) for v in group})))
    count.cache_clear()
    return value


def fractions(a,b,e):
    u,v,common = counts(a,b)
    need(min(u,v)>0,"Missing support")
    replies = (Q(u-common,u),Q(v-common,v))
    clean = []
    for x,y in ((a,b),(b,a)):
        # Clean projected centers restricted to the integer grid. Opposing
        # centers are real and expanded twice, then restricted to that grid.
        n,_,h = counts(expand(x,-e),expand(y,e))
        clean.append(Q(n-h,n) if n else Q(0))
    return tuple(clean),replies


def exposure(worlds,d):
    a,b = [simplify(forecast(r,d) for k,r in worlds if k[0]==s) for s in (1,-1)]
    return fractions(a,b,d["cap"])
