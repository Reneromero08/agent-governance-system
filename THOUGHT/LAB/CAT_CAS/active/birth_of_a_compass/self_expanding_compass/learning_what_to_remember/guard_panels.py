"""Paired role changes. No development fixture, prior failed seed or score is fitted.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from random import Random
from meter import World
from panels import build


def assignments():
    for k,family in enumerate(('linear','ring')):
        for n in (16,24,40,64):
            start = 15000000+k*100000+100*n
            for trial in range(6):
                yield family,n,start+trial,(15,45,80)[trial//2]
            yield family,n,start+30,0
            yield family,n,start+31,0
    for n in (16,24,40,64):
        for j in range(2):
            yield 'ordered',n,18270000+100*n+j,100
    for i in range(8):
        yield 'repeat',24,7401300+i,100


def panel(family,n,seed,rate):
    if family in ('ordered','repeat'):
        return build('ordered',n,seed)
    base = build(family,n,seed)
    # In a changed instrument exactly one role loses the low bit.
    # Apply injective label changes to every column, including controls.
    left,right = [],[]
    rng = Random(934+seed)
    for col in base.columns:
        lose = rng.randrange(2) if rng.randrange(100)<rate else -1
        for k,bank in enumerate((left,right)):
            offset = rng.randrange(10,500)
            bank.append([offset-5*(x>>int(k==lose)) for x in col])
    ix = list(range(n))
    rng.shuffle(ix)
    return World([left[i] for i in ix],base.want,[right[i] for i in ix])


def budgets(n):
    return [('half',(n*n+1)//2),('extra',n*(n+1)//2+2*n)]
