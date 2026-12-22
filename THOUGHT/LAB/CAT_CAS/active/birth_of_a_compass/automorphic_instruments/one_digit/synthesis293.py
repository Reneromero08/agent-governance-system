"""Build cuts from anonymous moment slots. This module has no wave inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design293.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize measurements separating rival order regions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: archived numerical intervals with controlled synthetic remixing
"""
from functools import lru_cache
from itertools import combinations,product
from math import gcd

SLOTS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def expand(recipe):
    return tuple(sum(c*v[i]*v[j]*(1+(i!=j)) for c,v in recipe) for i,j in SLOTS)


def normalize(w):
    a = next((c for c in w if c),0)
    if not a:
        return None
    g = gcd(*w)*(1 if a>0 else -1)
    return tuple(c//g for c in w),g


def library():
    dirs = [v for v in product((-1,0,1),repeat=3) if next((x for x in v if x),0)==1]
    pool = {}
    raw = 0
    for k in (1,2,3):
        for vs in combinations(dirs,k):
            taps = sum(sum(map(abs,v)) for v in vs)
            for cs in product((1,-1,2,-2,4,-4),repeat=k):
                if cs[0]<0 or gcd(*cs)!=1:
                    continue
                raw += 1
                recipe = tuple(zip(cs,vs))
                form = normalize(expand(recipe))
                if not form:
                    continue
                w,f = form
                if f<0:
                    recipe = tuple((-c,v) for c,v in recipe)
                key = k,sum(map(bool,w)),sum(map(abs,w)),taps,w,recipe
                if w not in pool or key<pool[w]:
                    pool[w] = key
    return raw,sorted(pool.values())


def sign(w,order):
    # If the smallest slot is a cross term, exactly two cross terms are negative.
    pivot = 2 if int(order[0])>=3 else 0
    a = [w[int(t)] for t in order]
    gaps = [-sum(a[:i+1]) if i<pivot else sum(a[i:]) for i in range(6)]
    return int(min(gaps)>=0)-int(max(gaps)<=0)


def partition(w,orders):
    bits = [sign(w,o) for o in orders]
    return tuple(sum(1<<i for i,b in enumerate(bits) if b==s) for s in (-1,1))


def compile_all(orders):
    raw,programs = library()
    selected = {}
    cuts = {}
    for k,n,l,t,w,recipe in programs:
        minus,plus = partition(w,orders)
        if not (minus and plus):
            continue
        signature = tuple(sorted((minus,plus)))
        if signature in cuts:
            continue
        cuts[signature] = w
        for i,j in combinations(range(len(orders)),2):
            if ((minus>>i)&(plus>>j) | (plus>>i)&(minus>>j))&1:
                selected.setdefault((i,j),dict(w=w,recipe=recipe,left=sign(w,orders[i])))
    return raw,len(programs),cuts,selected


def tree(size,cuts):
    # Only use a cut when neither side leaves the answer unspecified.
    @lru_cache(None)
    def build(mask,depth):
        if mask.bit_count()==1:
            return mask.bit_length()-1
        if mask.bit_count()>2**depth:
            return None
        options = {}
        for (a,b),w in cuts.items():
            if mask & ~(a|b):
                continue
            l,r = mask&a,mask&b
            if not l or not r:
                continue
            options.setdefault(tuple(sorted((l,r))),w)
        for l,r in sorted(options,key=lambda lr:abs(lr[0].bit_count()-lr[1].bit_count())):
            x = build(l,depth-1)
            if x is not None:
                y = build(r,depth-1)
                if y is not None:
                    return [options[l,r],x,y]
        return None
    for d in range((size-1).bit_length(),size):
        t = build((1<<size)-1,d)
        if t is not None:
            return dict(depth=d,tree=t)
    raise ValueError("no identifying tree")
