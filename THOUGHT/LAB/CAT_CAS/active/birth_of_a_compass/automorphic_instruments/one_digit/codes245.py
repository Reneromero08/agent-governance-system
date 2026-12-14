"""Compile learned predicates into public codebooks and check the pricing proof.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from functools import lru_cache
from itertools import combinations
from math import ceil

from fit244 import P
from peel227 import need
from reader244 import color
from reader245 import dot


def parity(w):
    return sum(a>b for a,b in combinations(w,2))%2


def mask(model,row):
    return sum(1<<i for i,f in enumerate(model["atoms"]) if dot(f,row)>=0)


def graph(model,edges,pattern):
    on = [all(pattern>>i&1 for i in group) for group in model["rules"]]
    return frozenset(tuple(e) for e,k in zip(edges,model["outputs"],strict=True) if on[k])


@lru_cache(None)
def book(edges):
    # Different original parity bits already separate the two halves.
    need(all(parity(P[a])==parity(P[b]) for a,b in edges),"Wrong parity")
    code = [0]*len(P)
    sizes = []
    for p in (0,1):
        vertices = [i for i,v in enumerate(P) if parity(v)==p]
        inner = [(a,b) for a,b in edges if a in vertices]
        for width in range(1,len(vertices)+1):
            marks = color(vertices,inner,width)
            if marks is not None:
                sizes.append(width)
                for v in vertices:
                    code[v] = marks[v]
                break
    need(len(sizes)==2 and all(code[a]!=code[b] for a,b in edges),"Coding error")
    return dict(symbols=max(sizes),bits=(max(sizes)-1).bit_length(),code=code)


def proof(edges):
    # The largest number of words that can share any one symbol
    # is an independent upper bound on the size of that color class.
    halves = []
    for p in (0,1):
        side = [i for i,v in enumerate(P) if parity(v)==p]
        for k in range(len(side),0,-1):
            sets = [s for s in combinations(side,k) if edges.isdisjoint(combinations(s,2))]
            if sets:
                halves.append(dict(max_class=k,example=sets[0],bound=ceil(len(side)/k)))
                break
    answer = book(edges)
    return dict(**answer,classes=halves,capacity_lower=max(q["bound"] for q in halves))


def obstruction(model,edges):
    # After fitting, identify an algebraic certificate valid for arbitrary
    # sorted unbounded centers and a common nonnegative error triple.
    # For each anonymous pair compute its independent common-packet demands.
    def maximal(pairs):
        return sorted((i,j) for i,j in pairs
                      if not any(a<=i and j<=b and (i,j)!=(a,b) for a,b in pairs))
    verified = 0
    for (i,j),k in zip(edges,model["outputs"],strict=True):
        a,b = P[i],P[j]
        expected = maximal({tuple(sorted((a.index(t),b.index(t)))) for t in a
                            if a.index(t)!=b.index(t)})
        found = []
        for idx in model["rules"][k]:
            f = model["atoms"][idx]
            if sorted(f[:4])!=[-1,0,0,1] or f[4:]!=[2,2,2]:
                return dict(verified=verified,ok=False,failed=[i,j])
            found.append((f.index(1),f.index(-1)))
        if expected!=sorted(found):
            return dict(verified=verified,ok=False,failed=[i,j])
        verified += 1
    return dict(verified=verified,ok=True)


def public_price(model,edges):
    # The learner's rule is a partition of public reports, allowing a
    # universal lookup shared by both parties without a length header.
    return {i:graph(model,edges,i) for i in range(1<<len(model["atoms"]))}
