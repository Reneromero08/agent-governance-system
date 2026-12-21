"""Post-score deductions from the pre-audit transcript alone.

FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from itertools import combinations
import json
from pathlib import Path

from meridian import columns, indices


def shapes(power, m, top=None):
    if power == 0 and m == 0:
        yield ()
    for b in range(min(power, top or power), 0, -1):
        h = 1 << (b-1)
        if h <= m:
            for rest in shapes(power-b, m-h, b):
                yield (h,)+rest


def quadrants(s, p, q):
    return (s & ~p & ~q, s & ~p & q, s & p & ~q, s & p & q)


def groupings(n, m, known, bits):
    assert n > 0 and not (n & (n-1))
    universe = (1 << m)-1
    sizes = list(shapes(n.bit_length()-1, m))
    if sizes == [(m,)]:
        yield (universe,)
        return
    allowed = [[universe]*m for _ in range(m)]
    for i,j,k in combinations(range(m),3):
        s = known[i] & known[j] & known[k]
        if all(quadrants(s, bits[i]^bits[k], bits[j]^bits[k])):
            for a,b,c in ((i,j,k),(j,k,i),(k,i,j)):
                allowed[a][b] &= ~(1 << c)
                allowed[b][a] = allowed[a][b]

    def groups(h, pool):
        # A pair in any legal h-set must permit at least h partners
        # counting the pair itself. Then test every triple in that set.
        adj = [sum(1 << j for j in indices(pool)
                   if (allowed[i][j] & pool).bit_count() >= h) for i in range(m)]

        def grow(chosen, rest, need):
            if need == 0:
                yield chosen
                return
            while rest.bit_count() >= need:
                bit = rest & -rest
                rest ^= bit
                j = bit.bit_length()-1
                future = rest & adj[j]
                for i in indices(chosen):
                    future &= allowed[i][j]
                yield from grow(chosen | bit, future, need-1)
        yield from grow(0, pool, h)

    def partition(shape, pool, last=0):
        if not shape:
            assert not pool
            yield ()
            return
        for g in groups(shape[0], pool):
            if last.bit_count() == shape[0] and g <= last:
                continue
            for tail in partition(shape[1:], pool ^ g, g):
                yield (g,)+tail
    for shape in sizes:
        yield from partition(shape, universe)


def close(n, m, masks, replies):
    known = columns(masks,m)
    bits = columns([x & y for x,y in zip(masks,replies)],m)
    groups, = groupings(n,m,known,bits)
    full = (1 << n)-1
    rules = []
    for g in groups:
        a,*others = indices(g)
        assert known[a] == full
        rules.extend((a,i,j) for i,j in combinations(others,2))
    rounds = []
    while True:
        ones, zeros = [0]*m, [0]*m
        for a,i,j in rules:
            p,q = bits[i]^bits[a], bits[j]^bits[a]
            cells = quadrants(known[i] & known[j],p,q)
            assert not all(cells)
            if cells.count(0) != 1:
                continue
            u,v = divmod(cells.index(0),2)
            for x,y,z,r,s in ((i,j,p,u,v),(j,i,q,v,u)):
                rows = known[x] & (z if r else ~z) & ~known[y]
                truth = ~bits[a] if s == 0 else bits[a]
                ones[y] |= rows & truth
                zeros[y] |= rows & ~truth
        count = 0
        for j in range(m):
            assert not (ones[j] & zeros[j])
            new = ones[j] | zeros[j]
            known[j] |= new
            bits[j] |= ones[j]
            count += new.bit_count()
        if not count:
            break
        rounds.append(count)
    return groups,known,bits,rounds


def paths(n, proof):
    length = n.bit_length()-1
    for i,(mask,bits) in enumerate(zip(proof['seen'],proof['paid'])):
        node = 0
        for _ in range(length):
            assert node >= 0
            j,left,right = proof['tree'][node]
            assert mask >> j & 1
            node = right if bits >> j & 1 else left
        assert node == -1-i
    return n*length


if __name__ == '__main__':
    from audit_meridian import plate
    assert __debug__
    total = labels = 0
    for line in Path(__file__).with_name('meridian_stream.jsonl').read_text().splitlines()[1:-1]:
        e = json.loads(line)
        p,n,m = e['proof'],e['n'],e['m']
        groups,known,bits,rounds = close(n,m,p['pre'],p['paid'])
        # Only now inspect the fitted groups, grading key and path checks.
        assert sorted(groups) == sorted(p['groups'])
        truth = columns(plate(e['seed'],e['shape'])[0],m)
        assert all((t & k) == b for t,k,b in zip(truth,known,bits))
        missing = n*m - sum(k.bit_count() for k in known)
        assert sum(rounds)+missing == e['live']['held']
        labels += paths(n,p)
        total += sum(rounds)
        print(e['seed'], [g.bit_count() for g in groups], rounds, missing, flush=True)
    print('forced',total,'path labels',labels)
