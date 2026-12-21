"""Independent clique partitions, exact query planner and direct strategy.

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B audit_atoll.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from functools import cache
from itertools import combinations,product
from random import Random

from shoal_check import PathBank


def worlds(m,d):
    # Every shared station consumes a clique of pair edges. No edge
    # may belong to two cliques. Isolated memberships fill each deficit.
    edges = list(combinations(range(m),2))
    def split(left,free,chosen):
        if not left:
            yield chosen+[(i,) for i,n in enumerate(free) for _ in range(n)]
            return
        a,b = min(left)
        for n in range(m-1):
            extra = [v for v in range(m) if v!=a and v!=b]
            for xs in combinations(extra,n):
                clique = tuple(sorted((a,b)+xs))
                cost = set(combinations(clique,2))
                if cost<=left and all(free[i] for i in clique):
                    yield from split(left-cost,[v-int(i in clique) for i,v in enumerate(free)],
                                     chosen+[clique])
    for mask in range(1<<len(edges)):
        pairs = {e for j,e in enumerate(edges) if mask>>j&1}
        group = list(split(pairs,[d]*m,[]))
        if group:
            yield pairs,group


def oracle(group):
    words = [frozenset(t for row in world for t in combinations(row,3)) for world in group]
    assert len(set(words))==len(words)
    @cache
    def best(pool):
        if len(pool)<=1:
            return 0
        questions = set.union(*(set(w) for w in pool))
        prices = []
        for t in questions:
            a = frozenset(w for w in pool if t in w)
            if a!=pool:
                prices.append(1+max(best(a),best(pool-a)))
        return min(prices)
    return best(frozenset(words))


def public(world,m,d):
    rows = [tuple(j for j,s in enumerate(world) if i in s) for i in range(m)]
    assert all(len(r)==d for r in rows)
    bank = PathBank(rows)
    pairs = set()
    for i,j in combinations(range(m),2):
        y = bank.read((1<<i)|(1<<j),[i,j])
        assert y<=1
        if y:
            pairs.add((i,j))
    return pairs,bank


def meter(bank):
    # PathBank encodes endpoint counts, including when zero.
    return lambda t:bank.read(sum(1<<i for i in t),list(t))


def direct(m,pairs,read):
    # Specific to two stations per source. Stars and triangles flip
    # across a diamond. An external neighbor of one or three pins a star.
    tri = [set(t) for t in combinations(range(m),3)
           if all(p in pairs for p in combinations(t,2))]
    pending = []
    for i,t in enumerate(tri):
        for j in set(range(m))-t:
            n = sum(tuple(sorted((k,j))) in pairs for k in t)
            if n%2:
                pending.append((i,1))
    answers = {}
    probes = 0
    while len(answers)<len(tri):
        if not pending:
            i = next(i for i in range(len(tri)) if i not in answers)
            pending.append((i,read(tuple(sorted(tri[i])))))
            probes += 1
        i,v = pending.pop()
        if i in answers:
            assert answers[i]==v
            continue
        answers[i] = v
        for j,t in enumerate(tri):
            if len(t&tri[i])==2 and tuple(sorted(t^tri[i])) not in pairs:
                pending.append((j,1-v))
    return {tuple(sorted(tri[i])):b for i,b in answers.items()},probes


def plane(q):
    # Two affine coordinates, a point at infinity for each slope and
    # one extra line at infinity. At q=1 use the triangle.
    if q==1:
        return [(0,1),(1,2),(0,2)]
    lines = []
    for a,b in product(range(q),repeat=2):
        lines.append([x*q+(a*x+b)%q for x in range(q)]+[q*q+a])
    for x in range(q):
        lines.append([x*q+y for y in range(q)]+[q*q+q])
    n = q*q+q+1
    lines.append(list(range(q*q,n)))
    return [tuple(j for j,s in enumerate(lines) if i in s) for i in range(n)]


def transfer():
    rng = Random(391227)
    for d in (2,3,4):
        cutoff = d*(d-1)+1
        for tag,size in (('edge',cutoff),('above',cutoff+1),('plane',cutoff)):
            world = plane(d-1) if tag=='plane' else [
                tuple(range(size))]+[(i,) for i in range(size) for _ in range(d-1)]
            perm = list(range(size))
            rng.shuffle(perm)
            yield tag,size,d,[tuple(sorted(perm[i] for i in s)) for s in world]
