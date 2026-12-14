"""Pairs indistinguishable even after every single binary operation on old names.

FRAME: calibration
CONSTRUCTION INPUTS: only opaque handles, blanks and the group operation
VERIFICATION INPUTS: exhaustive literal subsets and the independent order of a clock element
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from collections import Counter
from itertools import combinations
from math import gcd
from random import Random

from sensor import classify, observe, view, require
from history38 import channel, port
from inherit38 import ident, seal
from test38 import MODEL, cold, source


def circuit(q, n, split, seed):
    # Each block has a single dependence spanning all its entries.
    # Random invertible row operations change the ambient coordinates.
    rng = Random(seed)
    a = []
    first = 0
    for size in ([n//2, n-n//2] if split else [n]):
        for j in range(size-1):
            a.append([int(i==first+j) for i in range(n)])
        a.append([q-1 if first<=i<first+size-1 else 0 for i in range(n)])
        first += size
    for _ in range(4*n):
        i,j = rng.sample(range(n),2)
        for row in a:
            row[i] = (row[i]+row[j])%q
    rng.shuffle(a)
    return a


def literal(a,q):
    require(all(sum(col)%q==0 for col in zip(*a)),"unbalanced")
    # Check every smaller side of a bipartition directly by coordinates.
    for k in range(1,len(a)//2+1):
        for subset in combinations(a,k):
            if all(sum(col)%q==0 for col in zip(*subset)):
                return False
    return True


def black_box(a,q,seed,available=True):
    n = len(a)
    zero = (0,)*n

    def expose(u):
        return 0 if u==zero else u

    def add(x,y):
        return expose(tuple((i+j)%q for i,j in zip(x or zero, y or zero, strict=True)))

    return channel([expose(tuple(x)) for x in a],add,seed,available)


def one_round(row,op):
    all_old = (0,)+row
    return view(all_old+tuple(op(x,y) for x in all_old for y in all_old))


def experiment(code,q,n,seed):
    observations, verdicts, blocked, costs, truths, checks = [], [], [], [], [], []
    order = [False,True]
    Random(seed).shuffle(order)
    for j, split in enumerate(order):
        a = circuit(q,n,split,seed+j+2)
        r, op = black_box(a,q,seed+j+4)
        observations.append(one_round(r,op))
        # Run on a fresh namespace without exposing the preliminary test.
        r, op = black_box(a,q,seed+j+6)
        verdicts.append(observe(code,r,op))
        costs.append(op.calls)
        r, denied = black_box(a,q,seed+j+8,False)
        blocked.append(classify(code,r,denied))
        truths.append(literal(a,q))
        checks.append(ident(a))
    require(observations[0]==observations[1] and truths[0]!=truths[1], "not blind")
    require(blocked==[None,None], "unobserved answer")
    return dict(seed=seed, n=n, law=q, transcript=ident(observations[0]),
                expected=truths, got=verdicts, cost=costs, hidden=checks)


def clocks(code):
    # Identical repeated symbol. Its order is either n or n/2. No powerset
    # or supplied subset oracle is used to evaluate these long instances.
    results = []
    for n in (8,16,32,64,128,256,512,1024):
        steps = []
        descriptions = []
        for q in (n,n//2):
            x = 3
            row, op = port([x]*n,q,6380000+n+q)
            trace = []
            observed = observe(code,row,op,trace)
            descriptions.append(view(row))
            answer = (q//gcd(q,x)==n)
            steps.append(dict(expected=answer, got=observed, calls=op.calls,
                              peak=max(t[1] for t in trace), scanned=len(trace)))
        require(descriptions[0]==descriptions[1],"visible clock order")
        results.append(dict(n=n, pair=steps))
    return results


def run(code):
    output = {}
    for q in (2,3,6):
        state = Counter()
        records = []
        for n in (10,12,14):
            for j in range(8):
                r = experiment(code,q,n,800000+q*10000+n*100+10*j)
                state.update(pairs=1, split=int(r["got"]==r["expected"]), abstain=2,
                             calls=sum(r["cost"]))
                records.append(r)
        output[str(q)] = dict(totals=dict(state), records=records)
        print("product",q,dict(state),flush=True)
    stretch = clocks(code)
    print("clock",stretch[-1],flush=True)
    return dict(products=output, clocks=stretch)


def score(mode, code=None):
    if code is None:
        _, code = cold()
    return seal("pairs38.holo",mode,dict(reader=MODEL,trial=run(code),
                sources=source("unfamiliar.py","test38.py")))


if __name__=="__main__":
    import sys
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    score(sys.argv[1])
