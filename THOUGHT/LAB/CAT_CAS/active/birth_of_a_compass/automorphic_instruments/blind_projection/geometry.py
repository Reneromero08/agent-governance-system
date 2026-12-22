"""Continuous directional optimization in two dimensions using integers.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from functools import cache
from itertools import combinations
from math import gcd,isqrt
from fractions import Fraction


def normal(x,y):
    a = gcd(x,y)
    return None if not a else (x//a,y//a) if x>0 or (not x and y>0) else (-x//a,-y//a)


def candidates(points,shared):
    diff = [(x-u,y-v) for (x,y),(u,v) in combinations(points,2)]
    rays = set()
    for x,y in diff:
        rays.add(normal(x,y))
        rays.add(normal(-y,x))
    if shared:
        for (x,y),(u,v) in combinations(diff,2):
            rays.add(normal(y+v,-x-u))
            rays.add(normal(y-v,u-x))
    rays.discard(None)
    return sorted(rays)


def solve(points):
    full = tuple(range(len(points)))
    height = (len(points)-1).bit_length()
    nearest = min((x-u)**2+(y-v)**2 for (x,y),(u,v) in combinations(points,2))
    if not nearest:
        raise ValueError("coincident centers")

    def order(ids,x,y):
        return sorted((points[i][0]*x+points[i][1]*y,i) for i in ids)

    fixed = Fraction(-1)
    for x,y in candidates(points,True):
        p = order(full,x,y)
        gap = min(v-u for (u,_),(v,_) in zip(p,p[1:]))
        score = Fraction(gap*gap,x*x+y*y)
        if score>fixed:
            fixed,direction = score,[x,y]

    @cache
    def tree(ids,h):
        if len(ids)==1:
            return nearest,ids[0]
        if not h:
            raise ValueError("depth")
        m = 2**(h-1)
        best,node = Fraction(-1),None
        for x,y in candidates([points[i] for i in ids],False):
            p = order(ids,x,y)
            for j in range(max(1,len(ids)-m),min(m,len(ids)-1)+1):
                l,r = p[j-1][0],p[j][0]
                if r==l:
                    continue
                score = Fraction((r-l)**2,x*x+y*y)
                if score<=best:
                    continue
                u,a = tree(tuple(sorted(i for _,i in p[:j])),h-1)
                v,b = tree(tuple(sorted(i for _,i in p[j:])),h-1)
                score = min(score,u,v)
                if score>best:
                    best,node = score,[x,y,l+r,a,b]
        if node is None:
            raise ValueError("no split")
        return best,node
    opt,policy = tree(full,height)
    if not 0<fixed<=opt<=nearest:
        raise ValueError("information order")
    return (fixed,Fraction(opt),Fraction(nearest)),direction,policy


def price(square,radius,scale):
    # square is four times the squared center clearance in tick units.
    a,b = square.numerator,square.denominator
    def bits(r):
        for k in range(101):
            t = scale+(r<<k)
            if t<=0 or a*(1<<(2*k))>4*b*t*t:
                return k
        return None
    low = isqrt(a//(4*b))
    return dict(square=[a,b],lower=low-radius,upper=low+1+radius,
                optimistic=bits(-radius),sufficient=bits(radius))
