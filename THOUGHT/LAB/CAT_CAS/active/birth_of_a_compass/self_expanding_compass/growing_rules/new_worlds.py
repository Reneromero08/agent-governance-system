"""Build unlabelled public menus for development and cold replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"replacement"))
from worlds import TAPS, distract
from panels_inquiry import ALL, Device, draw


def mixed(seed,contexts,extra,adaptive=False):
    rng = Random(seed)
    names = [rng.sample(range(4),4) for _ in range(contexts)]
    rows = [(g,j,names[g][j]) for g in range(contexts) for j in range(4) for _ in range(3)]
    rng.shuffle(rows)
    x = [v&1 for g,v,y in rows]
    y = [v>>1 for g,v,y in rows]
    if adaptive:
        columns = [x]+[[b if a==side else 0 for a,b in zip(x,y,strict=True)] for side in (0,1)]
    else:
        columns = [x,y]
        for subset in rng.sample(range(1,1<<(contexts-1)),extra):
            columns.append([((v>>1) if (subset<<1)>>g&1 else (v&1)) for g,v,t in rows])
    rng.shuffle(columns)
    decks = []
    for signals in columns:
        flip = rng.randrange(2)
        mask = rng.choice(TAPS)
        decks.append(tuple(mask if s^flip else ALL^mask for s in signals))
    return Device(tuple(decks),(1,)*len(columns),tuple((g,t) for g,v,t in rows),2)


def generate(stage,offset,n):
    for i in range(n):
        seed = 721000000+100000*stage+offset+i
        if stage==1:
            yield distract(seed,6)
        elif stage==2:
            yield mixed(seed,2,1)
        elif stage==3:
            yield mixed(seed,6,10)
        elif stage==4:
            yield mixed(seed,2,0,True)
        else:
            raise ValueError("Unknown population")


def controls():
    for j,kind in enumerate(("impossible","silent","familiar")):
        for i in range(16):
            yield kind,draw(3,722000000+1000*j+i,kind)
