"""Fresh synthetic response tables with a known row alias on a subset.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from random import Random


def holdouts():
    for k,name in enumerate(('categorical','parity','distance')):
        r = (3,2,4)[k]
        for j,n in enumerate((12,20,28,32)):
            width = 8+2*j
            d = 0
            while r**d<n:
                d += 1
            for i in range(12):
                seed = 24141000+1000*k+100*j+i
                rng = Random(seed)
                points = rng.sample(range(64),n)
                masks = rng.sample(range(1,64),width)
                if k==0:
                    t = [[rng.choice([0,1,2]+[0]*a) for _ in points]
                         for a in (rng.randrange(4) for _ in masks)]
                elif k==1:
                    t = [[(x&q).bit_count()%2 for x in points] for q in masks]
                else:
                    t = [[(x^q).bit_count()//2 for x in points] for q in masks]
                if i>=10:
                    for col in t:
                        col[-1] = col[0]
                yield name,seed,t,d+2
