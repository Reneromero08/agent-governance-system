"""Count all valid phase responses analytically and by a tiny independent search.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial,prod


def volume(g,p,e):
    # Each v remaining slopes in a bin own v / size disjoint output
    # blocks. Distribute distinguishable blocks among child bins.
    q = p**e
    assert len(g)==q
    parent = Counter({0:q})
    result = 1
    for j in range(1,e+1):
        size = p**(e-j+1)
        bins = Counter(x%(p**j) for x in g)
        if any(n%size for n in bins.values()):
            return 0
        ways = prod(factorial(n//size) for n in parent.values())
        div = prod(factorial(n//size) for n in bins.values())
        assert ways%div==0
        result *= ways//div
        parent = bins
    return result*prod(factorial(n) for n in parent.values())


def count(g):
    # Backtrack by adding candidate intercepts, one disjoint line
    # at a time. A bit is an occupied (reading,output) cell.
    q = len(g)
    masks = [[sum(1<<(q*r+(z+v*r)%q) for r in range(q)) for z in range(q)] for v in g]
    def visit(i,used):
        if i==q:
            return 1
        return sum(visit(i+1,used|m) for m in masks[i] if not used&m)
    # Common translation acts freely. Keep just z[0]=0.
    return q*visit(1,masks[0][0])


def verify():
    checked = 0
    for p,e in ((2,1),(3,1),(2,2),(2,3),(3,2)):
        q = p**e
        histogram = Counter()
        orbit = factorial(p)**((q-1)//(p-1))
        for g in combinations_with_replacement(range(q),q):
            predicted = volume(g,p,e)
            assert predicted==count(g) and predicted%orbit==0
            histogram[predicted] += 1
            checked += 1
        print(q,"tree orbit",orbit,"volume to multiplicity",dict(sorted(histogram.items())))
    print("checked",checked)
    for e in (3,4,14):
        q = 2**e
        n = volume([(2*t)%q for t in range(q)],2,e)
        assert n==2**(q-1)
        print("binary balanced",q,"log2 count",n.bit_length()-1)


if __name__=="__main__":
    verify()
