"""Post-run boundary proofs and controls. No changes to the deployed learner.

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B atoll_limits.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from functools import cache
from itertools import combinations
import json

from audit_vantage import ROOT,open_record
from atoll_check import worlds,plane


def fractional():
    # Quarter units. Every membership pattern strictly positive.
    weights = [5]+[1]*15
    for s in range(1,16):
        assert sum(w for x,w in enumerate(weights) if x&s==s)==(16>>s.bit_count())
    assert sum(weights)==20
    group, = [g for p,g in worlds(4,2) if len(p)==6]
    assert len(group)==1 and (0,1,2,3) in group[0]
    print('four-source full intersection: fractional 1/4 vs unique integer 1')


def first_gap():
    pairs = {(0,1),(0,2),(0,3),(0,4),(1,2)}
    group, = [g for p,g in worlds(5,3) if p==pairs]
    assert len(group)==1 and (0,1,2) in group[0]
    # If outsiders 3,4 may intersect, the opposite answer is viable.
    alt = [(0,1),(0,2),(1,2),(0,3,4),(1,),(2,),(3,),(3,),(4,),(4,)]
    assert all(sum(i in row for row in alt)==3 for i in range(5))
    assert Counter(e for row in alt for e in combinations(row,2))==Counter(pairs|{(3,4)})
    print('unique forced triple flips to feasible zero after relaxing just pair (3,4)')


def sharp(d):
    # The three pairwise-shared slots are numbered 0,1,2 by missing
    # source. The remaining slots are private. Build a maximal compatible
    # family using a cyclic Latin square.
    r = d-2
    slot = lambda x,i:3+x*r+i
    base = [{0,1,2}-{x}|{slot(x,i) for i in range(r)} for x in range(3)]
    extra = [{x,slot(x,i)} for x in range(3) for i in range(r)]
    extra += [{slot(0,i),slot(1,j),slot(2,(i+j)%r)} for i in range(r) for j in range(r)]
    assert len(extra)==d*(d-1)-2
    assert all(len(row&b)==1 for row in extra for b in base)
    assert all(len(a&b)<=1 for a,b in combinations(extra,2))
    return len(extra)


def designs():
    # A non-star at equality for d=3 partitions the pairs into triples.
    def visit(pairs,blocks):
        if not pairs:
            yield frozenset(blocks)
            return
        i,j = min(pairs)
        for k in range(7):
            if k in (i,j):
                continue
            row = tuple(sorted((i,j,k)))
            edges = set(combinations(row,2))
            if edges<=pairs:
                yield from visit(pairs-edges,blocks+[row])
    return list(visit(set(combinations(range(7),2)),[]))


def fano():
    models = designs()
    assert len(set(models))==len(models)==30
    models.append(frozenset(combinations(range(7),3)))
    questions = [sum(1<<j for j,m in enumerate(models) if t in m)
                 for t in combinations(range(7),3)]
    @cache
    def possible(pool,r):
        if pool.bit_count()<=1:
            return True
        if pool.bit_count()>1<<r:
            return False
        splits = {(pool&q,pool&~q) for q in questions if pool&q and pool&~q}
        for a,b in sorted(splits,key=lambda z:max(i.bit_count() for i in z)):
            if b.bit_count()>a.bit_count():
                a,b = b,a
            if possible(a,r-1) and possible(b,r-1):
                return True
        return False
    full = (1<<len(models))-1
    value = next(i for i in range(36) if possible(full,i))
    print('seven-source complete record, d=3, 31 inventories, exact minimax',
          value,possible.cache_info())


def center(d):
    # At equality in the non-star bound, a station lies in at most d
    # sources. Distinct triples through a pair force distinct third sources.
    q = d-1
    lines = [set(s) for s in plane(q)]
    n = q*d+1
    assert all(sum({i,j}<=a for a in lines)==1 for i,j in combinations(range(n),2))
    # For d<=4, any smaller collection of positive triples embeds in
    # this alternative via relabeling. For two triples check every overlap.
    assert all(len(s)==d for s in lines)
    if d==4:
        triples = {x for s in lines for x in combinations(sorted(s),3)}
        assert {len(set(a)&set(b)) for a,b in combinations(triples,2)}=={0,1,2}
    print('center certificate',n,d-1)


if __name__=='__main__':
    assert __debug__
    fractional()
    first_gap()
    rules = open_record((ROOT/'atoll.holo').read_bytes(),
        'f454f0667afcae4b98432546f65608cc7767895e0250837ada1408c8126725ed',
        'compass.atoll.v1')
    for d in (2,3,4):
        a,b = rules[str(d)+'/7']
        assert sharp(d)==a['bound'] and b['bound'] is None
        print('d',d,'nonshared capacity',a['bound'],'shared unbounded')
        center(d)
    fano()
