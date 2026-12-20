"""Exact finite falsifier for the delayed-reference argument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B delayed_reference.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish decision memory from construction memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign experiment with explicit streaming model
"""
from collections import Counter, defaultdict
from itertools import product
from fractions import Fraction

if not __debug__:
    raise SystemExit('Assertions required')
bits = (0, 1)
words = list(product(bits, repeat=3))
primes = (2, 3, 5, 7)


def ratio(x, j, start=0):
    # Toggle the two primes jointly from the original corner.
    change = Fraction(1)
    for i in (start, j):
        change *= Fraction(primes[i])**(1-2*x[i])
    return max(change, 1/change)


def index(w):
    a,b,c = w
    return 4*a+2*b+c


cases = []
for x in product(bits, repeat=4):
    w = tuple(int(ratio(x,j) != primes[0]*primes[j]) for j in (1,2,3))
    assert w == tuple(x[0]^v for v in x[1:])
    for j in (1,2,3):
        cases.append((index(w),j,x[j],x[0]))


def wins(code):
    # Optimize all decoders, including ones that ignore the signed bit.
    groups = defaultdict(lambda: [0,0])
    for i,j,sign,target in cases:
        groups[code[i],j,sign][target] += 1
    return sum(max(pair) for pair in groups.values())


def streaming():
    # Fixed start. Arbitrary clocked first map and two binary transition tables.
    for first,left,right in product(product(bits,repeat=2),product(bits,repeat=4),
                                    product(bits,repeat=4)):
        yield tuple(right[2*left[2*first[a]+b]+c] for a,b,c in words)


def residuals(code):
    # Prefixes can share a register iff all suffix completions agree.
    return [len({code[i:i+k] for i in range(0,8,k)}) for k in (8,4,2,1)]


def check():
    codes = list(product(bits,repeat=8))
    best = max(map(wins,codes))
    optimal = [c for c in codes if wins(c)==best]
    assert len(optimal)==8 and best==36
    assert all(residuals(c)==[1,2,3,2] for c in optimal)
    majority = tuple(int(sum(w)>=2) for w in words)
    assert majority in optimal
    # Available one-bit queries are all six unsigned prime pairs.
    # In the relative frame these are three coordinates and three pair parities.
    queries = [tuple(sum(a*b for a,b in zip(w,mask))%2 for w in words)
               for mask in words if sum(mask) in (1,2)]
    fixed = [wins(tuple(table[2*a+b] for a,b in zip(q,r)))
             for q,r in product(queries,repeat=2) for table in product(bits,repeat=4)]
    adaptive = [wins(tuple(b if a else c for a,b,c in zip(q,r,t)))
                for q,r,t in product(queries,repeat=3)]
    assert max(fixed)==32 and max(adaptive)==36
    for x in product(bits,repeat=4):
        w = tuple(x[0]^v for v in x[1:])
        # Toggle primes 3 and 5 and restore, then pair 2 with 7 or 3.
        different = ratio(x,2,1) != 15
        j = 3 if different else 1
        assert int(ratio(x,j) != 2*primes[j]) == majority[index(w)]
    print('Fixed two pair probes',max(fixed),'adaptive routing',max(adaptive))
    hist = Counter(map(wins,streaming()))
    assert sum(hist.values())==1024 and max(hist)==34
    one_pass = tuple((a|b)&c for a,b,c in words)
    assert wins(one_pass)==34
    assert wins((0,)*8)==24 and wins(tuple(range(8)))==48
    assert all(wins(tuple(w[j] for w in words))==32 for j in range(3))
    assert all(wins(tuple(sum(a*b for a,b in zip(w,mask))%2 for w in words))<=32
               for mask in words)
    # Conditional side-information dependence. Each marginal stays uniform.
    for i in range(8):
        for j in (1,2,3):
            pair = [(s,t) for r,k,s,t in cases if r==i and k==j]
            assert sorted(s for s,t in pair)==sorted(t for s,t in pair)==[0,1]
            assert all((s^t)==words[i][j-1] for s,t in pair)
    # Announce the requested coordinate before reading, or break the pairing.
    assert all(words[i][j-1]^s==t for i,j,s,t in cases)
    assert all(sum(int(words[i][j-1]^fresh==t) for fresh in bits)==1
               for i,j,s,t in cases)
    print('48 cases. Batch maximum',best,'optimal encoders',len(optimal))
    print('Minimal layer widths',residuals(majority))
    print('Binary streaming machines by correct decisions',sorted(hist.items()))


if __name__=='__main__':
    check()
