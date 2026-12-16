"""Make the calibration pairs. This module is not imported by the receiver.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from itertools import permutations,product
from random import Random
from functools import lru_cache
from hashlib import sha256
import json


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def group(perms):
    ix = {v:i for i,v in enumerate(perms)}
    table = [[ix[tuple(x[j] for j in y)] for y in perms] for x in perms]
    return table,[line.index(0) for line in table]


@lru_cache(None)
def symmetric(n):
    return group(list(permutations(range(n))))


@lru_cache(None)
def circle(n):
    return [[(i+j)%n for j in range(n)] for i in range(n)],[(-i)%n for i in range(n)]


@lru_cache(None)
def signed():
    v = list(product((-1,1),repeat=4))
    elements = []
    for p in permutations(range(4)):
        for signs in product((1,-1),repeat=4):
            elements.append(tuple(v.index(tuple(x[j]*s for j,s in zip(p,signs))) for x in v))
    assert len(set(elements))==384
    return group(elements)


def value(word,x,m):
    out = 0
    for i in word:
        out = m[out][x[i]]
    return out


def sources(seed):
    rng = Random(seed)
    # Multiplicities specify strata only. The receiver never sees these.
    groups = {
        "unit":[((2,1),(2,1)),((2,2,1),(2,2,1)),((3,1,2,2),(3,1,2,2))],
        "compound":[((2,3),(2,3)),((3,4,2),(3,4,2)),((2,2,3,3),(2,2,3,3))],
        "deeper":[((2,5),(2,5)),((3,5),(3,5)),((3,7),(3,7))],
        "unequal":[((2,3),(3,4)),((2,3,2),(3,4,3)),((2,2,3),(2,3,3))],
        "obstructed":[((2,2),(2,2)),((3,3,3),(3,3,3)),((2,4,2),(2,4,2))],
        "skew":[((2,3),(3,2)),((2,2,3),(3,3,2)),((3,4),(4,3))]}
    for name,sizes in groups.items():
        for left,right in sizes:
            for _ in range(4):
                ids = list(range(len(left)))
                rng.shuffle(ids)
                def draw(counts):
                    items = [i for i,n in zip(ids,counts,strict=True) for _ in range(n)]
                    rng.shuffle(items)
                    return items
                u,v = draw(left),draw(right)
                while u==v:
                    v = draw(right)
                if rng.randrange(2):
                    u,v = v,u
                yield name,len(ids),[u,v],rng.getrandbits(50)


def sample(case,weak=False):
    _,width,laws,key = case
    rng = Random(key)
    table,_ = symmetric(5)
    n = len(table)
    rows = [[rng.randrange(n) for _ in range(width)] for _ in range(96)]
    if weak:
        rows = [rows[0]]*96
    seen = []
    for word in laws:
        labels = rng.sample(range(1000,9000),n)
        seen.append([labels[value(word,x,table)] for x in rows])
    return rows,seen
