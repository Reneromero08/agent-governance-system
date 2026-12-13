"""Generate disjoint calibration and scoring words, keeping code masks outside the selector.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations
from random import Random

from reader_bank import check
from menu_shapes import ALL,TAPS,Device

NORMAL = ((3,3,6),(4,5,7),(6,7,7),(2,9,9))


def space(columns):
    masks = [0]
    for c in columns:
        masks += [x^c for x in masks]
    return masks


def encode(seed,kind):
    rng = Random(seed)
    if kind==4:
        while True:
            masks = rng.sample(range(1,1024),4)
            if min(v.bit_count() for v in space(masks)[1:])>=3:
                break
    else:
        a,b,c = NORMAL[kind]
        span = (a+b+c)//2
        basis = rng.sample(range(10),10)
        masks = [sum(1<<i for i in part) for part in (basis[:a],basis[span-b:span])]
        check((masks[0]^masks[1]).bit_count()==c,"Wrong mask weights")
    taps = [rng.choice(TAPS) for _ in range(10)]
    return masks,taps


def code(masks,x):
    return sum(((x&m).bit_count()%2)<<i for i,m in enumerate(masks))


def panel(seed,kind,n,part):
    masks,taps = encode(seed,kind)
    bins = [[] for _ in range(1<<len(masks))]
    for x in range(1024):
        bins[code(masks,x)].append(x)
    rand = Random(seed+3500000)
    for group in bins:
        rand.shuffle(group)
    twin = len(masks)==4
    cols = []
    if part==0:
        n = 4
        for g in range(n):
            for y in range(4):
                slot = 5*y if twin else y
                for j in range(4):
                    cols.append((g,y,bins[slot][g*4+j]))
    elif twin:
        for g in range(n):
            for i in range(16):
                if i%4!=i//4:
                    cols.append((g,i%4 if part==1 else i//4,bins[i][g]))
    else:
        off = 16+(part-1)*2*n
        for g in range(n):
            for y in range(4):
                for j in range(2):
                    cols.append((g,y,bins[y][off+g*2+j]))
    rng = Random(seed+3800000+(min(part,1) if twin else part)*100000)
    labels = [rng.sample(range(4),4) for _ in range(n)]
    rng.shuffle(cols)
    decks = tuple(tuple(t if x>>j&1 else t^ALL for g,y,x in cols)
                  for j,t in enumerate(taps))
    return Device(decks,(1,)*10,tuple((g,labels[g][y]) for g,y,x in cols),2)


def raw_pair(w):
    def ok(a,b):
        matches = {}
        for i,(g,y) in enumerate(w.roles):
            key = g,a[i],b[i]
            if matches.setdefault(key,y)!=y:
                return False
        return True
    return any(ok(a,b) for a,b in combinations(w.decks,2))


def development():
    for i in range(12):
        yield 881000000+i,min(i//2,4),4


def tests():
    for level,(kind,n) in enumerate(((0,4),(1,8),(2,16),(4,8))):
        for i in range(32):
            yield 882000000+10000*level+i,kind,n
