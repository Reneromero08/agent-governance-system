"""Exhaustive small tests of the derivation and all partial multisets.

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
from itertools import product,combinations_with_replacement
from math import gcd
from tiny72 import witness
from expert72 import fits,proof,build,demand,prior_feasible
from rules72 import valid,Budget
from reader72 import calibrate


def test():
    certified = 0
    for q in range(2,65):
        for a,b in product(range(q),repeat=2):
            k = prior_feasible(q,a,b)
            assert (k is None)==(gcd(1-a,b,q)>1)
            if k is None:
                s = q//gcd(1-a,b,q)
                assert s%q and not ((1-a)*s)%q and not b*s%q
            certified += 1
    print("prior socket",certified)
    checked = partial = 0
    for p,e in [(2,1),(3,1),(2,2),(2,3),(3,2)]:
        q = p**e
        possible = set()
        count = passed = 0
        for g in combinations_with_replacement(range(q),q):
            target = witness(g)
            assert bool(target)==fits(g,p,e)
            checked += 1
            if target:
                z = build(g,p,e)
                assert valid(g,z) and proof(g,z)
                for mask in range(1<<q):
                    possible.add(tuple(v for i,v in enumerate(g) if mask>>i&1))
                passed += 1
            count += 1
        for n in range(q):
            for prefix in combinations_with_replacement(range(q),n):
                assert (prefix in possible)==(demand(prefix,p,e)<=q)
                counter = Budget(p,e,(1,-1,1))
                for s in prefix:
                    counter.add(s)
                assert counter.total==demand(prefix,p,e)
                partial += 1
        print(q,count,passed)
    print("total",checked,"proper prefix",partial)
    # Off-alphabet evidence should never be reduced to a plausible probe.
    for x in (-1,4,8,1.5):
        assert calibrate(2,2,[1,-1,1],[2,2],lambda i:(0,x))["kind"]=="invalid"
    print("invalid raw probes",4)
    # A deliberately off-model instrument looks identical on both paid
    # slices. A changed single legal cell destroys the third permutation.
    q = 8
    first = [[0]*q for t in range(q)]
    other = [row.copy() for row in first]
    other[0][2] = 1
    programs = [calibrate(2,3,[1,-1,1],[2,2],lambda i:grid[i][:2]) for grid in (first,other)]
    assert programs[0]==programs[1]
    f = programs[0]["program"]
    assert len(set(f))==q
    assert len({(f[t]+other[t][2])%q for t in range(q)})==q-1
    print("off-model calibration twin",q,q-1)
    # A nested rounding counterexample for flat tests at each depth.
    for h in combinations_with_replacement(range(0,16,2),8):
        sizes = [sum(((sum(x%m==v for x in h)+s-1)//s)*s for v in set(x%m for x in h))
                 for m,s in ((2,16),(4,8),(8,4),(16,2))]
        if max(sizes)<=16<demand(h,2,4):
            print("independent layer trap",h,sizes,demand(h,2,4))
            break


if __name__=="__main__":
    test()
