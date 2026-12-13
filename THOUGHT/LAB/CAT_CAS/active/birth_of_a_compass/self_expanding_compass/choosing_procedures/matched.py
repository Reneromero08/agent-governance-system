"""Pair catalogues with identical old profiles and opposing demands on planning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
from pathlib import Path
from random import Random
import sys

PLACE = Path(__file__).resolve().parent
sys.path.insert(0,str(PLACE.parent/"growing_rules"))
from new_worlds import TAPS,ALL,Device


def pair(seed,contexts=2,extra=0,copies=3):
    rng = Random(seed)
    maps = [rng.sample(range(4),4) for _ in range(contexts)]
    rows = [(g,k&1,k>>1,maps[g][k]) for g in range(contexts) for k in range(4) for _ in range(copies)]
    rng.shuffle(rows)
    roles = tuple((g,a) for g,x,y,a in rows)
    x = tuple(x for g,x,y,a in rows)
    y = tuple(y for g,x,y,a in rows)
    z = rng.randrange(1,(1<<contexts)-1)
    tie = tuple(v if z>>g&1 else u for g,u,v,a in rows)
    partial = [tuple(int(u==k and v==1) for _,u,v,_ in rows) for k in (0,1)]
    variations = [rng.randrange(1<<contexts) for _ in range(2+extra)]
    left = [tie,x,y]
    for _ in range(extra):
        mask = rng.randrange(1,(1<<contexts)-1)
        left.append(tuple(v if mask>>g&1 else u for g,u,v,a in rows))
    right = [x]+[tuple(u^(mask>>g&1) for g,u,v,_ in rows) for mask in variations]
    # Move the two quarter cuts anywhere. Keep the first balanced
    # address first among balanced ones. No ordering cue distinguishes sides.
    layout = list(range(1,len(left)))
    rng.shuffle(layout)
    layout.insert(0,0)
    for j in (len(left),len(left)+1):
        layout.insert(rng.randrange(len(layout)+1),j)
    wires = [(rng.choice(TAPS),rng.randrange(2)) for j in layout]
    def world(columns):
        decks = []
        for ix,(mask,flip) in zip(layout,wires,strict=True):
            col = (columns+partial)[ix]
            decks.append(tuple(mask if v^flip else ALL^mask for v in col))
        return Device(tuple(decks),(1,)*len(decks),roles,2)
    result = [world(left),world(right)]
    rng.shuffle(result)
    return result


def pilot():
    from grow_planner import Builder,menu,WORDS
    from collections import Counter
    result = Counter()
    for i in range(16):
        profiles = []
        for w in pair(7130970+i):
            b = Builder(menu(w),((1,1,1,1),))
            profiles.append([(s,p) for a,s,p in b.options(b.live,2,1)])
            result[tuple(b.build((s,(WORDS.index((0,1,-1,p)),)))["success"]
                         for s,p in [(1,1),(2,0)])] += 1
        if profiles[0]!=profiles[1]:
            raise ValueError("Profile mismatch")
    print(dict(result))


if __name__=="__main__":
    pilot()
