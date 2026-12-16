"""Analyst derivation. No classifier, learner, case type or held-out label.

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
from math import gcd


def demand(prefix,p,e):
    # Aggregate complete subtrees. A bin at level j can grow only in
    # groups of p^(e-j+1). Round children before rounding their parent.
    q = p**e
    population = Counter(prefix)
    width = 1
    while q>1:
        q //= p
        width *= p
        next_layer = Counter()
        for symbol,weight in population.items():
            next_layer[symbol%q] += weight+(-weight)%width
        population = next_layer
    return population[0]


def fits(g,p,e):
    size = 1
    modulus = p**e
    while modulus>1:
        size *= p
        if any(v%size for v in Counter(x%modulus for x in g).values()):
            return False
        modulus //= p
    return True


def build(g,p,e):
    # Distribute intercept classes recursively to the slope buckets.
    z = [None]*len(g)
    def assign(ids,depth,slots):
        child = [a+j*p**(depth-1) for a in slots for j in range(p)]
        if depth==e:
            for i,v in zip(ids,child,strict=True):
                z[i] = v
            return
        bins = {}
        for k in ids:
            bins.setdefault((g[k]//(p**depth))%p,[]).append(k)
        block = p**(e-depth)
        start = 0
        for b in sorted(bins):
            n,r = divmod(len(bins[b]),block)
            assert r==0
            assign(bins[b],depth+1,child[start:start+n])
            start += n
        assert start==len(child)
    assign(list(range(len(g))),1,[0])
    return z


def proof(g,z):
    # A collision exists iff a linear congruence is soluble.
    q = len(g)
    return all((z[j]-z[i])%gcd(g[i]-g[j],q)!=0
               for j in range(q) for i in range(j))


def prior_feasible(q,a,b):
    # For the previous socket, avoid the single forbidden slope at each
    # prime divisor where the programmable input still moves.
    if gcd(1-a,b,q)!=1:
        return None
    k,product = 0,1
    n = q
    p = 2
    while n>1:
        if n%p==0:
            if (k*(1-a)-b)%p==0:
                k += product
            product *= p
            while n%p==0:
                n //= p
        p += 1
    assert gcd(k*(1-a)-b,q)==1
    return k%q
