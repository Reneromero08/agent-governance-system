"""All two-port multiplicity pairs in the calibration grammar, after scoring.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B profiles76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from itertools import combinations_with_replacement,product,combinations
from functools import lru_cache
from collections import Counter
from reader76 import catalogue,games,matches,decode
from dual76 import compile_pair

U = (1,0,1,0)
V = (0,1,0,1)


def sieve(orders):
    truth,encode,first = games(orders)
    full = sum(truth)
    @lru_cache(None)
    def masks(x):
        a = encode(x)
        return a,matches(first,a,full)
    def ok(a,b):
        x,i = masks(a)
        y,j = masks(b)
        return decode(truth,full,i,j,matches(x,y,full)) is not None
    return ok


def main():
    stats = Counter()
    binary = sieve((2,))
    shapes = list(product(range(2),repeat=4))
    allowed = {(a,b) for a,b in product(shapes,repeat=2) if binary(a,b)}
    larger = sieve((2,3,5,7))
    witnesses = {}
    profiles = [(i,j) for i in range(1,10) for j in range(1,11-i)]
    assert len(profiles)==45
    # Order of the positive words has no effect in these clock games.
    for x,y in combinations_with_replacement(profiles,2):
        laws = [[0]*a+[1]*b for a,b in (x,y)]
        options = catalogue(2,laws,3)
        par = {e:tuple(k%2 for k in e) for e in options}
        best = 7
        winners = []
        for a,b in combinations(options,2):
            cost = len(options[a])+len(options[b])
            if cost>best or (par[a],par[b]) not in allowed or not larger(a,b):
                continue
            if cost<best:
                best = cost
                winners = []
            winners.append((a,b))
        # Independent arithmetic check. Does there exist a short unary
        # controller that replays the exact signal in both laws?
        vectors = [(i,j) for i,j in product(range(-3,4),repeat=2) if abs(i)+abs(j)<=3 and
                   all(i*a+j*b==1 for a,b in (x,y))]
        assert (U in options and V in options)==bool(vectors)
        route,_ = compile_pair(2,laws)
        assert bool(route)==bool(winners)
        if winners:
            assert 2*len(route)==best
            for pair in winners:
                for a,b,c,d in pair:
                    assert (a+b)%210==(c+d)%210==1
        common = sum({a,b}=={U,V} for a,b in winners)
        if not winners:
            label = "none"
        elif common==len(winners):
            label = "only_reset"
        elif common:
            label = "tied"
        elif vectors:
            label = "shortcut"
        else:
            label = "other_only"
        stats.update([label])
        stats["admits_reset"] += bool(vectors)
        if winners and common!=len(winners):
            other = next((a,b) for a,b in winners if {a,b}!={U,V})
            witnesses.setdefault(label,(x,y,best,other,[options[k] for k in other]))
    print("profiles",len(profiles),"pairs",len(profiles)*(len(profiles)+1)//2,dict(stats))
    print("exceptions",witnesses)


if __name__=="__main__":
    main()
