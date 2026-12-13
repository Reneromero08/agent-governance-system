"""Make separate calibration and transfer sources for composing three signs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from random import Random

from sign_functions import ALL
from prior_menus import Device,TAPS,draw


def scaled(seed,n,hidden):
    rng = Random(seed)
    labels = [rng.sample(range(4),4) for _ in range(n)]
    rows = [(g,y,r) for g in range(n) for y in range(4) for r in range(2)]
    rng.shuffle(rows)
    roles = tuple((g,labels[g][y]) for g,y,r in rows)
    bits = []
    for j in range(2):
        flips = [rng.randrange(2) for _ in range(n)]
        bits.append([((y>>j)&1)^flips[g] for g,y,r in rows])
    if not hidden:
        subset = set(rng.sample(range(n),rng.randint(1,n-1)))
        bits.append([int(g in subset) for g,y,r in rows])
    bits.append([r for g,y,r in rows])
    while len(bits)<10:
        noise = [0,1]*(len(rows)//2)
        rng.shuffle(noise)
        bits.append(noise)
    rng.shuffle(bits)
    decks = []
    for col in bits:
        mask = rng.choice(TAPS)
        sign = rng.randrange(2)
        decks.append(tuple(mask if x^sign else ALL^mask for x in col))
    return Device(tuple(decks),(1,)*len(decks),roles,2)


def sources():
    for level,n in enumerate((2,4,8,16,8)):
        for i in range(64):
            seed = 852000000+10000*level+i
            w = draw(2,seed) if level==0 else scaled(seed,n,level==4)
            yield level,seed,w
