"""Equal-access fixed code and two-query audit, adapted from OpenCode Go Flash.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from math import factorial

INPUTS = tuple(product((1,-1),repeat=4))


def binary_reference(d,send):
    if type(d) is not int or d<1 or not callable(send):
        raise ValueError("invalid interface")

    def checked(x):
        y = send(x)
        if type(y) is not tuple or not y or any(type(v) is not int or v not in (-1,1) for v in y):
            raise ValueError("expected a nonempty tuple of signs")
        return y

    base = checked((1,)*d)
    codes = [0]*len(base)
    for k in range((d-1).bit_length()):
        probe = tuple(-1 if (i>>k)&1 else 1 for i in range(d))
        row = checked(probe)
        if len(row)!=len(base):
            raise ValueError("output length changed")
        for j,(b,v) in enumerate(zip(base,row,strict=True)):
            if v==-b:
                codes[j] |= 1<<k
    if max(codes)>=d:
        raise ValueError("unused code")
    return tuple((code+1)*b for code,b in zip(codes,base,strict=True))


def two_probe_counts(routes,sense):
    """Check every branch, including repeated inputs and either order."""
    best = len(routes)
    counts = Counter()
    for x,y in product(INPUTS,repeat=2):
        m = sum(a!=b for a,b in zip(x,y,strict=True))
        sizes = Counter((sense(r,x),sense(r,y)) for r in routes)
        optimum = factorial(m)*factorial(4-m)
        if set(sizes.values())!={optimum} or len(sizes)*optimum!=384:
            raise ValueError("different ambiguity on a reachable branch")
        best = min(best,min(sizes.values()))
        counts[str(optimum)] += 1
    return best,dict(counts)


def malformed(learner):
    for bad in ((),(0,),(True,),(-1,0),(2,)):
        try:
            learner(1,lambda _:bad)
        except ValueError:
            continue
        raise ValueError("bad sign accepted")
    stream = iter(((1,),(-1,1)))
    try:
        learner(2,lambda _:next(stream))
    except ValueError:
        return
    raise ValueError("wrong length accepted")
