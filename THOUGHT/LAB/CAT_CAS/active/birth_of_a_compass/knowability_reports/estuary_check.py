"""Independent relational histories, delayed reference and unrestricted finite oracle.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B audit_estuary.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from collections import Counter,defaultdict
from functools import cache
from itertools import product
from random import Random

from shoal_check import PathBank


def cases():
    small = list(product(range(1,4),repeat=2))
    for banks in product(range(4),repeat=4):
        yield 'tiny',2,banks,[small]*3
    rng = Random(401229)
    for w in (3,4):
        items = list(product(range(1,1<<w),repeat=2))
        for i in range(24):
            banks = [rng.randrange(1<<w) for _ in range(9)]
            yield 'fresh'+str(w),w,banks,[rng.sample(items,6) for _ in range(8)]
    yield 'forced',4,[3,6,12,9]*16+[3],[[(15,15)]]*64


def meter(w,old,new,p,cost):
    # Each junction has its own local names. The observer gets just the sum.
    y = 0
    for bank,mask in zip((old,new),p):
        for i in range(w):
            if mask>>i&1:
                shared = bank>>i&1
                rows = [(0,1),(0,2),(0,3) if shared else (1,2)]
                assert all(len(set(a)&set(b))==1 for a,b in
                           ((rows[0],rows[1]),(rows[0],rows[2]),(rows[1],rows[2])))
                device = PathBank(rows)
                y += device.read(7,[0,1,2])
                for k in ('tuples','launches','hops','comparisons'):
                    cost[k] += device.cost[k]
                cost['junctions'] += 1
    cost['pools'] += 1
    cost['sent'] += 2*w
    cost['received'] += sum(a.bit_count() for a in p).bit_length()
    b = bytearray([169])
    b[0] ^= y
    answer = b[0]^169
    b[0] ^= y
    assert b[0]==169
    return answer


def total(p,x,y):
    return (p[0]&x).bit_count()+(p[1]&y).bit_count()


def branches(w,worlds,p):
    options = defaultdict(set)
    for first,old in worlds:
        for new in range(1<<w):
            options[total(p,old,new)].add((first,new))
    return options


def values(w,worlds,final):
    start = {x for x,y in worlds if y==final}
    assert start
    return [sorted({(x&s).bit_count() for x in start}) for s in range(1,1<<w)]


def grade(w,worlds,menu):
    # Explicit scores under the uniform distribution on supported triples.
    def score(p):
        cells = {}
        for x,y in worlds:
            for z in range(1<<w):
                key = (z,total(p,y,z))
                if key not in cells:
                    cells[key] = [0,x,0]
                cell = cells[key]
                cell[0] += 1
                if x!=cell[1]:
                    cell[2] |= 1<<x
        hits = 0
        for n,x,others in cells.values():
            if not others:
                hits += n*((1<<w)-1)
            else:
                hits += n*common(w,x,others)
        a,b = p
        return hits,a.bit_count(),-b.bit_count(),-a,-b
    return max(menu,key=score)


@cache
def common(w,x,others):
    return sum(all((x&s).bit_count()==(z&s).bit_count() for z in range(1<<w)
                   if others>>z&1) for s in range(1,1<<w))


def margins(w,worlds):
    return tuple(frozenset(row[i//w]>>(i%w)&1 for row in worlds) for i in range(2*w))


def sibling(w,parts,y,new,x0,menu):
    # A cut is evaluated before the next decision, allowing replanning.
    identical = margins(w,parts[y])
    proofs = {}
    live = grade(w,parts[y],menu) if menu else None
    for other,W in sorted(parts.items()):
        if other==y or margins(w,W)!=identical:
            continue
        rivals = sorted(a for a,b in W if new==b)
        if not rivals:
            continue
        different = bool(menu and grade(w,W,menu)!=live)
        for a in rivals:
            for s in range(1,1<<w):
                if (s&x0).bit_count()!=(s&a).bit_count():
                    if s not in proofs or different:
                        proofs[s] = (other,a,different)
    return proofs


def optimal():
    # Integer multiplicities retain the relative probabilities of histories.
    @cache
    def best(state,h):
        if not h:
            win = 0
            for z in range(4):
                starts = [x for x in range(4) if state[x*4+z]]
                win += sum(state[x*4+z] for x in starts)*sum(
                    len({(x&s).bit_count() for x in starts})==1 for s in (1,2,3))
            return win
        scores = []
        for a,b in product((1,2,3),repeat=2):
            sons = defaultdict(lambda:[0]*16)
            for i,c in enumerate(state):
                if c:
                    x,old = divmod(i,4)
                    for z in range(4):
                        sons[total((a,b),old,z)][x*4+z] += c
            scores.append(sum(best(tuple(k),h-1) for k in sons.values()))
        return max(scores)
    total_score = best(tuple(int(i%5==0) for i in range(16)),3)
    return total_score,best.cache_info().currsize
