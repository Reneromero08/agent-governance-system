"""New offers and independent graders. No access to trained programs.

FRAME: calibration
CONSTRUCTION INPUTS: reproducible task seeds, elementary operations
VERIFICATION INPUTS: direct graph traversal, modular subset DP and linear rank
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from itertools import combinations
from math import gcd
from random import Random

from relations import Panel, valid, shift_cert, shifts, basis, need


def distinct_rows(gens,q):
    # Independent literal enumeration, outside the learner.
    for n in range(1,len(gens)+1):
        for sel in combinations(gens,n):
            if q:
                yield tuple(sum(col)%q for col in zip(*sel))
            else:
                from functools import reduce
                from operator import xor
                yield tuple(reduce(xor,col) for col in zip(*sel))


def cycle(row):
    # Decide simple-cycle membership without linear algebra. Edge
    # coordinates are fixed, and each active entry names its endpoints.
    neigh = {}
    for edge in row:
        if not edge:
            continue
        a = edge & -edge
        b = edge ^ a
        need(b and not b & (b-1), "invalid edge")
        neigh.setdefault(a,set()).add(b)
        neigh.setdefault(b,set()).add(a)
    if not neigh or any(len(x)!=2 for x in neigh.values()):
        return None
    reached = set()
    queue = [next(iter(neigh))]
    while queue:
        x = queue.pop()
        if x not in reached:
            reached.add(x)
            queue.extend(neigh[x])
    return len(neigh) if len(reached)==len(neigh) else None


def graph_gens(rng, d):
    n = 7
    pairs = list(combinations(range(n),2))
    edges = [(1<<a)|(1<<b) for a,b in pairs]
    names = rng.sample(range(n),n)
    chain = [(1<<a)|(1<<b) for a,b in zip(names,names[1:])]
    chords = [(a,b) for a,b in pairs if a+1 < b]
    gs = []
    for a,b in rng.sample(chords,d):
        support = set(chain[a:b]) | {(1<<names[a])|(1<<names[b])}
        gs.append(tuple(e if e in support else 0 for e in edges))
    # Mix the basis without changing the underlying graph space.
    for _ in range(3*d if d>1 else 0):
        i,j = rng.sample(range(d),2)
        gs[i] = tuple(a^b for a,b in zip(gs[i],gs[j]))
    return gs


def orbit(row,q):
    return min(tuple(sorted((a*x)%q for x in row if x))
               for a in range(1,q) if gcd(a,q)==1)


def modular(row,q):
    active = [x for x in row if x]
    if not active:
        return None
    # Count all zero-sum subsets including the empty and full subsets.
    count = [1]+[0]*(q-1)
    for x in active:
        count = [v+count[(j-x)%q] for j,v in enumerate(count)]
    return orbit(row,q) if count[0]==2 else None


def clock_gens(rng,d,q):
    gs = []
    for _ in range(d):
        size = rng.randint(2,6)
        values = [rng.randrange(1,q) for _ in range(size-1)]
        values += [(-sum(values))%q]+[0]*(6-size)
        rng.shuffle(values)
        gs.append(tuple(values))
    return gs


def independent(name,row):
    if name == "graph":
        return cycle(row)
    if name == "clock":
        return modular(row,8)
    v = [x for x in row if x]
    return len(v) if v and len(basis(v))==len(v)-1 else None


def gold(name,gs,q):
    return {tag for row in distinct_rows(gs,q) if (tag:=independent(name,row)) is not None}


def make(name, i):
    if name == "shift5":
        return shifts(5,375000+i)
    if name == "graph":
        r = Random(376000+i)
        q = 0
        build = lambda d:graph_gens(r,d)
        cert, key = shift_cert,None
    elif name == "clock":
        r = Random(377000+i)
        q = 8
        build = lambda d:clock_gens(r,d,q)
        key = lambda row:orbit(row,q)
        def cert(row):
            ok,price = valid(row,q)
            return (key(row) if ok else None),price
    else:
        raise ValueError("unknown family")
    offers = [build(r.randint(2,8)) for _ in range(8)]
    fresh = [build(r.randint(1,3)) for _ in range(48)]
    return Panel(offers,[gold(name,g,q) for g in fresh],q,cert,name,key)
