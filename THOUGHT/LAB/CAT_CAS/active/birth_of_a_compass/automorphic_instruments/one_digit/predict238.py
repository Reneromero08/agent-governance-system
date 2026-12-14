"""Choose an unpaid probe from the feasible polygons of a two-probe history.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh predict238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import ceil, floor

from common236 import feasible, overlap
from read235 import reverse, UNIT
from read236 import P, axes, pair, zlist, permits, separation
from witness236 import vertices
from peel227 import need


def coordinate(a,x,y,readers,stress):
    left = pair(*axes(a,readers[0],stress),P[0])
    xs,ys = axes([u+v for u,v in zip(x,y,strict=True)],readers[1],stress)
    return left,xs,ys


def ticks(rows,d,stress):
    return tuple(z//UNIT for z in zlist(rows,d,stress))


def components(base,history,opts):
    # Work entirely in Bob's frame. A history contains only two paid lists.
    left,xs,ys = base
    columns = []
    for k,z in history:
        d = opts[k]
        c,e = d["c"],d["cap"]
        columns.append(tuple((c,(v-e)*UNIT,(v+e)*UNIT) for v in z))
    for sign in (1,-1):
        a = left if sign==1 else [(reverse(x),reverse(y)) for x,y in left]
        for i,p in enumerate(P):
            for j,match in enumerate(P):
                rows = tuple((overlap(xs[r],a[h][0]),overlap(ys[p[r]],a[h][1]))
                             for r,h in enumerate(match))
                if any(lo>hi for row in rows for lo,hi in row):
                    continue
                bags = [[tuple(col[t] for t in q) for q in P
                         if all(vertices(b,(col[t],)) for b,t in zip(rows,q,strict=True))]
                        for col in columns]
                for checks in product(*bags):
                    strips = tuple(zip(*checks,strict=True)) if checks else ((),)*3
                    triple = tuple((b,w) for b,w in zip(rows,strips,strict=True))
                    if all(vertices(*r) for r in triple):
                        yield (sign,i,j),triple


@lru_cache(maxsize=8192)
def interval(row,c,box):
    v = vertices(*row)
    # Exact projection in integer tick units, before adding the measurement error.
    if box:
        xs,ys = zip(*v,strict=True)
        v = product((min(xs),max(xs)),(min(ys),max(ys)))
    vals = [x*c+y*UNIT for x,y in v]
    return ceil(min(vals)),floor(max(vals))


def forecast(rows,d,box=False):
    e = d["cap"]
    return tuple((l-e,h+e) for l,h in (interval(r,d["c"],box) for r in rows))


def mask(labels):
    out = [0,0]
    for sign,i,j in labels:
        out[sign<0] |= 1<<(i*6+j)
    return out


def labels(states,task):
    return {s if task=="sign" else i for s,i,j in states}


def design(worlds,d,task,box=False):
    # One entry per unordered box, with the set of possible answers it implies.
    table = {}
    for key,rows in worlds:
        bag = tuple(sorted(forecast(rows,d,box)))
        table.setdefault(bag,set()).add(key)
    classes = {b:labels(keys,task) for b,keys in table.items()}
    # Distinct targets within one bag also count as a collision.
    # No signed bottleneck can beat the negative of the narrowest
    # participating interval. Visit wider boxes first and prune exact ties.
    def width(b):
        return min(v-u for u,v in b)
    ordered = sorted(table,key=width,reverse=True)
    gap = None
    for i,v in enumerate(ordered):
        if gap is not None and gap<=-width(v):
            break
        if len(classes[v])>1:
            gap = -width(v)
            break
        for t in range(i):
            u = ordered[t]
            if classes[u]==classes[v]:
                continue
            g = separation(u,v)
            if gap is None or g<gap:
                gap = g
    need(gap is not None,"No competing labels")
    return Q(gap,2*d["cap"])


def choose(worlds,opts,menu,task="sign",box=False):
    need(task in ("sign","link") and worlds and menu,"Missing history")
    if len(labels((k for k,r in worlds),task))==1:
        return None,()
    scores = tuple(design(worlds,opts[k],task,box) for k in menu)
    return menu[max(range(len(menu)),key=scores.__getitem__)],scores


def after(worlds,d,z):
    return mask(key for key,row in worlds if permits(forecast(row,d),z))


@lru_cache(maxsize=16384)
def intersect(r,t):
    (x,y),p = r
    (u,v),q = t
    return feasible(overlap(x,u),overlap(y,v),p+q)


def shared(worlds,task):
    # An indistinguishable pair even with perfect tomography on Bob's side.
    # A common unordered latent catalogue requires one row permutation.
    which = 0 if task=="sign" else 1
    groups = {}
    for h,(key,r) in enumerate(worlds):
        groups.setdefault(key[which],[]).append((h,r))
    past = []
    for group in groups.values():
        for i,left in group:
            for j,right in past:
                for p in P:
                    if all(intersect(left[k],right[t]) for k,t in enumerate(p)):
                        return i,j,p
        past.extend(group)
    return None


def decode(maskpair,task):
    a,b = maskpair
    need(a or b,"Inconsistent")
    if task=="sign":
        return (1 if a else 0)-(1 if b else 0)
    possible = [i for i in range(6) if (a|b)>>(6*i)&63]
    return possible[0]+1 if len(possible)==1 else 0
