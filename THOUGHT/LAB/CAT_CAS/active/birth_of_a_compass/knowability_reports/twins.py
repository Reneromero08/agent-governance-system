"""Check sharp positive certificate size and construct indistinguishable extensions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B twins.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a necessary and sufficient count of positive observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite table theorem with unknown state bound
"""
from itertools import product,permutations,combinations
from random import Random


def reachable(w,s):
    seen = set(range(s))
    while True:
        more = {w[j][i] for i,j in product(seen,repeat=2)}-seen
        if not more:
            return seen
        seen.update(more)


def inspect(w,s):
    n = len(w)
    reps = {i:chr(97+i) for i in range(s)}
    tree = set()
    while len(reps)<n:
        old = sorted(reps)
        for x,y in product(old,repeat=2):
            z = w[y][x]
            if z not in reps:
                reps[z] = '+'+reps[x]+reps[y]
                tree.add((x,y))
        assert len(reps)>len(old)
    # Build paths ending at stocks. Every column has finite order.
    paths = {i:(i,'?') for i in range(s)}
    while len(paths)<n:
        size = len(paths)
        for x,y in product(range(n),repeat=2):
            z = w[y][x]
            if x not in paths and z in paths:
                c,q = paths[z]
                paths[x] = c,q.replace('?','+?'+reps[y])
        assert len(paths)>size

    def test(i,q):
        c,p = paths[i]
        return c,p.replace('?',q)

    positives = [test(w[y][x],'+'+reps[x]+reps[y])
                 for x,y in product(range(n),repeat=2) if (x,y) not in tree]
    negatives = [test(i,reps[j]) for i,j in combinations(range(n),2)]
    assert len(set(positives))==len(positives)==n*n-n+s
    assert all(test(i,reps[i]) in positives for i in range(s,n))

    def reading(table,key):
        lamp,q = key
        stack = []
        for a in reversed(q):
            if a!='+':
                stack.append((ord(a)-97,0))
            else:
                x,bits = stack.pop()
                y,_ = stack.pop()
                stack.append((table[y][x],bits^(1<<(n*(x%n)+y%n))))
        assert len(stack)==1
        z,bits = stack.pop()
        return z==lamp,bits

    assert not any(reading(w,k)[0] for k in negatives)
    # The non-tree entries form coordinates after fixing every tree bit to zero.
    free = sum(1<<(n*x+y) for x,y in product(range(n),repeat=2) if (x,y) not in tree)
    pivots = {}
    for index,key in enumerate(positives):
        yes,bits = reading(w,key)
        assert yes
        bits &= free
        origin = 1<<index
        while bits:
            col = bits.bit_length()-1
            if col not in pivots:
                pivots[col] = bits,origin
                break
            v,u = pivots[col]
            bits ^= v
            origin ^= u
        assert bits
    assert len(pivots)==free.bit_count()
    # One physical double cover per deletion. Check all retained signs on it.
    for index in range(len(positives)):
        mask = 0
        for col,(v,u) in sorted(pivots.items()):
            if ((v&mask).bit_count()^(u>>index))&1:
                mask |= 1<<col
        assert mask and not mask&~free
        lifted = [[w[y%n][x%n]+n*((x//n)^((mask>>(n*(x%n)+y%n))&1))
                   for x in range(2*n)] for y in range(2*n)]
        assert all(sorted(col)==list(range(2*n)) for col in lifted)
        assert len(reachable(lifted,s))>n
        assert all(reading(lifted,k)[0]==(j!=index) for j,k in enumerate(positives))
        assert not any(reading(lifted,k)[0] for k in negatives)
    return len(positives)


def families():
    for n in (1,2,3):
        for w in product(permutations(range(n)),repeat=n):
            for s in range(1,n+1):
                if len(reachable(w,s))==n:
                    yield w,s
    rng = Random(720513)
    for n in range(4,10):
        for s in (1,2,3):
            w = [rng.sample(range(n),n) for _ in range(n)]
            # One directed cycle forces generation even with a single stock.
            w[0] = list(range(1,n))+[0]
            yield w,s


if __name__=='__main__':
    assert __debug__
    counts = [inspect(w,s) for w,s in families()]
    print('tables with stock sets, deletions, largest positive basis',
          len(counts),sum(counts),max(counts))
