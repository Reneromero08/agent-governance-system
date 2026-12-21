"""Exhaust all binary placements within one correspondence cell.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from itertools import combinations, product
from math import factorial
from mirror import bounds


def partitions(n):
    if n==1:
        yield (0,)
    else:
        for p in partitions(n-1):
            for i in range(max(p)+2):
                yield p+(i,)


def exhaust():
    cells = placements = labeled = loose = 0
    for n in range(1,7):
        for group in partitions(n):
            sizes = list(Counter(group).values())
            results = [[] for _ in range(n+1)]
            for bits in product(range(2),repeat=n):
                counts = list(Counter(bits).values())
                lo,hi,mean = bounds(sizes,counts)
                actual = sum(group[i]==group[j] and bits[i]!=bits[j]
                             for i,j in combinations(range(n),2))
                assert lo<=actual<=hi
                results[sum(bits)].append(actual)
                placements += 1
                labeled += factorial(sum(bits))*factorial(n-sum(bits))
            for k,values in enumerate(results):
                lo,hi,mean = bounds(sizes,[c for c in (k,n-k) if c])
                assert mean==sum(values)*100000//len(values)
                loose += (lo,hi)!=(min(values),max(values))
                cells += 1
    print('cells',cells,'placements',placements,'labeled matchings',labeled,'loose',loose)


if __name__=='__main__':
    assert __debug__
    exhaust()
