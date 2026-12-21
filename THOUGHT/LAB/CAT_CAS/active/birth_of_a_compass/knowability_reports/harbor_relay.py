"""Prepare anonymous diagrams using the Estuary population symmetry.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from itertools import combinations,product
from math import comb
from random import Random


def devices():
    for d in range(2,7):
        yield 'sum'+str(d),d,2*d+1,[i+j for i,j in product(range(d+1),repeat=2)]
    for i in range(256):
        yield 'binary'+str(i),2,2,[((2*i)>>j)&1 for j in range(9)]
    rng = Random(411557)
    for i in range(24):
        yield 'fresh'+str(i),3,3,[rng.randrange(3) for j in range(16)]


def diagram(d,m,law):
    # State 0 is a private start. Even if a later support is diagonal
    # in counts it does not imply equality of individual bits.
    counts = range(d+1)
    handles = [None]
    known = {}
    edges = []
    work = 0
    for support in handles:
        cells = [set() for _ in range(m)]
        initial = ((x,x) for x in counts) if support is None else support
        for x,y in initial:
            for z in counts:
                cells[law[y*(d+1)+z]].add((x,z))
                work += 1
        row = []
        for cell in cells:
            key = frozenset(cell)
            if key and key not in known:
                if len(handles)>=160:
                    return None,[],work
                known[key] = len(handles)
                handles.append(key)
            row.append(known.get(key,-1))
        edges.append(row)
    return handles,edges,work


def price(d,support,probe):
    # Common factor from unselected nuisance bits is included.
    k,r = probe
    groups = [set() for _ in range(k+r+1)]
    weights = [0]*len(groups)
    for x,y in support:
        for kept in range(max(0,y-d+k),min(y,k)+1):
            ways = comb(d,x)*comb(k,kept)*comb(d-k,y-kept)
            for extra in range(r+1):
                groups[kept+extra].add(x)
                weights[kept+extra] += ways*comb(r,extra)*(1<<(2-r))
    return sum(w*((1<<d)-1 if next(iter(xs)) in (0,d) else 1)
               for w,xs in zip(weights,groups) if len(xs)==1)


class Service:
    def __init__(self,d,handles):
        self.handles = handles
        self.d = d
        self.offers = list(combinations(product(range(1,d+1),range(3)),2))
        self.table = {}
        self.loans = 0

    def read(self,i,j):
        scores = []
        for probe in self.offers[j]:
            if (i,probe) not in self.table:
                self.table[i,probe] = price(self.d,self.handles[i],probe)
            scores.append(self.table[i,probe])
        answer = (scores[0]>scores[1])-(scores[0]<scores[1])
        loan = bytearray([197])
        loan[0] ^= 1+answer
        response = (loan[0]^197)-1
        loan[0] ^= 1+response
        assert loan==bytearray([197])
        self.loans += 1
        return response
