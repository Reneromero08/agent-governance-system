"""Independent bit masks, finite closures and all-observation lower bound.

FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B audit_chime.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim
"""
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement,product

from chime import infer,possible,report


def make(f,n):
    mask = (1<<n)-1
    def op(a,b):
        return mask & (((~a & ~b) if f&1 else 0) | ((~a & b) if f&2 else 0) |
                       ((a & ~b) if f&4 else 0) | ((a & b) if f&8 else 0))
    return op


def transpose(rows,d):
    return [sum(((x>>i)&1)<<j for j,x in enumerate(rows)) for i in range(d)]


class CounterWire:
    def __init__(self,rows,d,f):
        self.n = len(rows)
        self.columns = transpose(rows,d)
        self.op = make(f,self.n)
        self.calls = self.work = self.bits = 0
        self.loan = bytearray([173])

    def read(self,w):
        assert len(w)<=20000
        self.calls += 1
        self.work += len(w)*self.n
        self.bits += self.n.bit_length()
        assert self.calls<=20000 and self.work<=200000000
        stack = []
        for i in w:
            if i==255:
                right = stack.pop()
                stack.append(self.op(stack.pop(),right))
            else:
                stack.append(self.columns[i])
        v, = stack
        y = v.bit_count()
        self.loan[0] ^= y
        result = self.loan[0]^173
        self.loan[0] ^= y
        assert self.loan[0]==173
        return result


def closure(f,g,left,right,n):
    op,other = make(f,n),make(g,n)
    pairs = list(dict.fromkeys(zip(left,right)))
    seen = set(pairs)
    for i,(x,y) in enumerate(pairs):
        assert i<512
        for u,v in pairs[:i+1]:
            for p in ((op(x,u),other(y,v)),(op(u,x),other(v,y))):
                if p not in seen:
                    seen.add(p)
                    pairs.append(p)
    return pairs


@cache
def two(f,g):
    return closure(f,g,[10,12],[10,12],4)


def sums(hist,v):
    return sum(m for x,m in hist if v>>x&1)


def small():
    populations = [tuple(sorted(Counter(w).items())) for w in
                   combinations_with_replacement(range(4),3)]
    counts = Counter()
    for f in range(16):
        for h in populations:
            wire = CounterWire([x for x,m in h for _ in range(m)],2,f)
            row = infer(3,2,range(16),wire.read)
            alternatives = [(g,k) for g in range(16) for k in populations
                            if all(sums(h,x)==sums(k,y) for x,y in two(f,g))]
            gates = possible(row)
            assert gates=={g for g,k in alternatives}
            rivals = {k for g,k in alternatives}
            proposed = report(row,gates)
            assert len(proposed)==min(len(rivals),2)
            assert all((g,tuple(k)) in alternatives for g,k in proposed)
            for g in gates:
                examples = row['models'][str(g)]['options']
                assert all((g,tuple(k)) in alternatives for k in examples)
                actual = [k for a,k in alternatives if a==g]
                assert len(examples)==min(2,len(actual))
            counts['cases'] += 1
            counts['unique'] += len(rivals)==1
            counts['button'] += len(gates)==1
            counts['calls'] += wire.calls
            counts['challenges'] += len(row['challenges'])
    return dict(counts)


def certify(row,f,rows,d):
    assert f in possible(row)
    truth = sorted(Counter(rows).items())
    a = transpose(rows,d)
    for g in possible(row):
        for h in row['models'][str(g)]['options']:
            h = [tuple(item) for item in h]
            assert len(rows)==sum(m for _,m in h)
            if g==f and h==truth:
                continue
            b = transpose([x for x,m in h for _ in range(m)],d)
            assert all(x.bit_count()==y.bit_count()
                       for x,y in closure(f,g,a,b,len(rows)))
    choices = report(row,possible(row))
    if len(choices)==1:
        assert choices[0][1]==truth
    else:
        assert choices[0][1]!=choices[1][1]


def universal():
    # The coefficient on a child count can only be -1, 0 or 1.
    # Even granting every such row, no two cover the central histogram.
    rows = list(product((-1,0,1),repeat=3))
    matched = 0
    for a,b in product(rows,repeat=2):
        for change in product(range(-2,3),repeat=3):
            if any(change) and all(sum(x*y for x,y in zip(r,change))==0 for r in (a,b)):
                matched += 1
                break
    assert matched==729
    # The parity twins agree after dropping any one input.
    evens = [x for x in range(64) if x.bit_count()%2==0]
    odds = [x for x in range(64) if x.bit_count()%2==1]
    for i in range(6):
        assert Counter(x&~(1<<i) for x in evens)==Counter(x&~(1<<i) for x in odds)
    return matched
