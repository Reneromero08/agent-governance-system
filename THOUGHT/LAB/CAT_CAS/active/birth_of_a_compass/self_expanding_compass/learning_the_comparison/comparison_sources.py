"""Supply fresh public calibration and separate scoring panels on new latent geometries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from random import Random

from instruments import check
from new_panels import ALL,TAPS,Device,code,space,panel as old_panel

FACES = ((0,2,4,6),(0,1,4,5),(0,1,2,3))
CORNERS = ((0,2,4,5),(0,2,4,7),(0,3,4,5))


def recipe(seed,kind):
    rng = Random(seed+11117)
    rank = (2,3,3,4,4)[kind]
    while True:
        masks = rng.sample(range(1,1024),rank)
        if min(m.bit_count() for m in space(masks)[1:])>=3:
            break
    shift = rng.randrange(1<<rank)
    taps = [rng.choice(TAPS) for _ in range(10)]
    phase = rng.randrange(3)
    return masks,shift,taps,phase


def layout(g,kind,phase):
    if kind==0:
        return tuple(range(4))
    if kind==1:
        return FACES[(g+phase)%3]
    if kind in (2,4):
        bit = 8*(g//3%2) if kind==4 else 0
        return tuple(x^bit for x in CORNERS[(g+phase)%3])
    raise ValueError("Unsupported profile")


def panel(case,part):
    seed,kind,n,capacity,dev = case
    check(part in (0,1,2),"Panel type")
    if kind==3:
        return old_panel(seed,4,n,part)
    masks,shift,taps,phase = recipe(seed,kind)
    bins = [[] for _ in range(1<<len(masks))]
    for x in range(1024):
        bins[code(masks,x)^shift].append(x)
    rng = Random(seed+21117)
    for group in bins:
        rng.shuffle(group)
    for j in range(part+1):
        groups,k = ((3,4) if dev else (6,3)) if j==0 else (n,2)
        rows = []
        for g in range(groups):
            names = rng.sample(range(4),4)
            for name,slot in zip(names,layout(g,kind,phase),strict=True):
                for _ in range(k):
                    rows.append((g,name,bins[slot].pop()))
        rng.shuffle(rows)
    cols = tuple(tuple(tap if x>>j&1 else ALL^tap for g,name,x in rows)
                 for j,tap in enumerate(taps))
    return Device(cols,(1,)*10,tuple((g,name) for g,name,x in rows),2)


def capacity(kind,i):
    return (3,4+i%3,7+i%4,10,10)[kind]


def development():
    return [(891000000+i,i//6,6,capacity(i//6,i%6),True) for i in range(24)]


def tests():
    for level,n in enumerate((4,8,16,8,12)):
        kinds = [0]*8+[1]*12+[2]*12 if level<3 else [level]*32
        for i,kind in enumerate(kinds):
            yield 892000000+10000*level+i,kind,n,capacity(kind,i),False
