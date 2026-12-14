"""One new primitive. It compares two response functions without using the target.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from random import Random
from evidence import check
from meter import meter,World


def refines(source,target):
    # Is every value of the target fixed by observing the source?
    decoder = {}
    for x,y in zip(source,target,strict=True):
        if decoder.setdefault(x,y)!=y:
            return False
    return True


def apparatus(world,cap,seed):
    n = world.n
    def evaluate(i,j):
        if i<n and j<n:
            return world.review(i,j)
        check(i>=n and j>=n,'An invalid connection')
        sensors = (world.columns,world.next)
        return refines(sensors[i//n-1][i%n],sensors[j//n-1][j%n])
    return meter(3*n,seed,cap,evaluate)


def synthetic_shift(n,seed,drift):
    # Development source. Each sensor can be coarsened independently on
    # either side, replaced, or left identical up to a bijection of labels.
    rng = Random(seed)
    size = 12
    target = [i%2 for i in range(size)]
    left,right = [],[]
    for j in range(n):
        def draw():
            width = rng.choice((6,9,12,16,28,80))
            return [rng.randrange(width) for _ in range(size)]
        a = draw()
        b = list(a)
        if rng.random()<drift:
            change = rng.randrange(3)
            if change==0:
                b = draw()
            elif change==1:
                a = [v//3 for v in a]
            else:
                b = [v//3 for v in b]
        left.append(a)
        right.append([117-3*x for x in b])
    return World(left,target,right)
