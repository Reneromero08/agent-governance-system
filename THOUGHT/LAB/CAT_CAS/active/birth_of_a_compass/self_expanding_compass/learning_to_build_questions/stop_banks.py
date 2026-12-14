"""Fresh transfer banks for a learned cutoff.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from itertools import combinations
from random import Random


def banks():
    for n in (16,32,64,128,256):
        for i in range(8):
            rng = Random(677201+n*913+i)
            width = rng.randint(n//2,n+1)
            # Add nonuniform higher-order associations.
            rows = {tuple(sorted(rng.sample(range(width),rng.choice([1,2,2,3]))))
                    for _ in range(5*n)}
            pop = rng.sample(sorted(rows),n-1)+[()]
            rng.shuffle(pop)
            yield 'sparse',n,i,[[int(j in row) for row in pop] for j in range(width)],(n-1).bit_length()+i%2
    for width in (32,64,128,256,512):
        for i in range(2):
            # Observe membership in a random rooted subtree. Every vertex
            # has a different path, including the root with an empty path.
            rng = Random(294128+width*4+i)
            branches = [set()]
            for j in range(1,width+1):
                branches.append(branches[rng.randrange(j)]|{j})
            rng.shuffle(branches)
            t = [[int(j in row) for row in branches] for j in range(1,width+1)]
            rng.shuffle(t)
            yield 'nested',width,i,t,width.bit_length()+i
        rng = Random(163843+width)
        patterns = [set()]+[{(a+r)%width for r in range(k)}
                            for a in range(width) for k in (1,2,5,8,13)]
        rng.shuffle(patterns)
        t = [[int(j in row) for row in patterns] for j in range(width)]
        rng.shuffle(t)
        yield 'arcs',width,0,t,(len(patterns)-1).bit_length()+2
