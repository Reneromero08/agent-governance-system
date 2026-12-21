"""Raw path counter, independent inversion and sharp observational witnesses.

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B audit_shoal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from random import Random

from shoal import masks,coords,order


def board():
    # Rebuild KBQA-20261221185432 directly, independent of port coloring.
    import numpy as np
    matrices = []
    graphs = []
    for b in (False,True):
        a = np.zeros((12,12),dtype=int)
        for r,p in enumerate(combinations(range(4),2),6):
            for j in [int(0 not in p)]+[2+i for i in range(4) if (i in p)!=b]:
                a[j,r] = a[r,j] = 1
        assert (a.sum(0)==3).all()
        matrices.append(a)
        graphs.append([tuple(int(v) for v in np.flatnonzero(a[j]) if v)
                       for j in np.flatnonzero(a[0])])
    q = 2*np.eye(12,dtype=int)
    q[2:6,2:6] = 1-2*np.eye(4,dtype=int)
    assert np.array_equal(q@q,4*np.eye(12,dtype=int))
    assert np.array_equal(q@matrices[0]@q,4*matrices[1])
    assert np.array_equal(q[0],2*np.eye(12,dtype=int)[0])
    return graphs


def from_types(m,types):
    return [tuple(j for j,s in enumerate(types) if s>>i&1) for i in range(m)]


def census(m,d):
    def generate(s,left,types):
        if not any(left):
            yield from_types(m,types)
            return
        for u in range(s,1<<m):
            if all(left[i] for i in coords(u)):
                yield from generate(u,[c-((u>>i)&1) for i,c in enumerate(left)],types+[u])
    yield from generate(1,[d]*m,[])


def jobs():
    for rows in board():
        yield 'board','union',rows
    for m in (3,4):
        for rows in census(m,2):
            yield 'census','union',rows
    rng = Random(382112)
    tasks = list(product(range(4,9),(1,2,3,4,5,8)))
    rng.shuffle(tasks)
    for m,d in tasks:
        for size in (d,2*d,m*d):
            yield 'fresh','union',[rng.sample(range(size),d) for _ in range(m)]
    for name in ('two','odd'):
        for m,d in tasks:
            yield name,name,[rng.sample(range(2*d),d) for _ in range(m)]


def truth(rows):
    profile = Counter()
    point = {}
    for i,row in enumerate(rows):
        assert len(set(row))==len(row)==len(rows[0])
        for v in row:
            point[v] = point.get(v,0)|(1<<i)
    profile.update(point.values())
    return profile


def contacts(rows,s):
    return len(set.intersection(*(set(rows[i]) for i in coords(s))))


class PathBank:
    def __init__(self,rows):
        self.rows = rows
        self.d = len(rows[0])
        self.cost = Counter()

    def read(self,s,recipe):
        assert sorted(recipe)==coords(s)
        k = len(recipe)
        bill = self.d**k
        assert self.cost['launches']+bill*k<=2000000
        count = 0
        for ends in product(*(self.rows[i] for i in recipe)):
            # All comparisons performed, even on a mismatched tuple.
            count += int(sum(v==ends[0] for v in ends[1:])==k-1)
        assert count==contacts(self.rows,s)
        self.cost.update(tuples=bill,launches=k*bill,hops=2*k*bill,
                         comparisons=(k-1)*bill,readings=1,reply_bits=self.d.bit_length(),
                         request_bits=len(self.rows))
        loan = bytearray([179])
        loan[0] ^= count
        reply = loan[0]^179
        loan[0] ^= count
        assert loan==bytearray([179]) and reply==count
        return reply


def direct(rows,name):
    # Closed-form coefficients, bounds by descending containment.
    d,m = len(rows[0]),len(rows)
    known = {1<<i:d for i in range(m)}
    bought = {}
    bounds = {}
    total = 0
    complete = 0
    for s in order(m):
        k = s.bit_count()
        if k>1:
            complete += k*d**k
            sub = list(masks(s))
            valid = []
            for t in range(d+1):
                counts = {s:t}
                for z in sub[1:]:
                    counts[z] = known[z]-sum(v for u,v in counts.items() if u&z==z)
                    if counts[z]<0:
                        break
                else:
                    valid.append(t)
            assert valid==list(range(min(valid),max(valid)+1))
            bounds[s] = min(valid),max(valid)
            if len(valid)==1:
                known[s] = valid[0]
            else:
                known[s] = bought[s] = contacts(rows,s)
        factor = {'two':comb(k,2)*(-1)**k,'odd':(-2)**(k-1),'union':(-1)**(k+1)}
        total += factor[name]*known[s]
    return total,bought,bounds,complete


def alternate(profile,s,sign):
    # Change only the chosen contact while preserving every other reading.
    alt = profile.copy()
    for t in masks(s):
        alt[t] += sign*(-1)**((s^t).bit_count())
    return alt if min(alt.values())>=0 else None


def witness():
    cases = []
    for k in range(2,9):
        d = 1<<(k-2)
        full = (1<<k)-1
        worlds = []
        for parity in (0,1):
            bag = [s for s in masks(full) if s.bit_count()%2==parity]+[1<<k]*d
            rows = from_types(k+1,bag)
            assert all(len(r)==d for r in rows)
            worlds.append(rows)
        a,b = worlds
        assert abs(sum(truth(a).values())-sum(truth(b).values()))==1
        assert [s for s in order(k+1) if contacts(a,s)!=contacts(b,s)]==[full]
        if k<=4:
            for rows in worlds:
                bank = PathBank(rows)
                for s in order(k+1):
                    bank.read(s,coords(s))
        cases.append([k,d,k*d**k])
    return cases
