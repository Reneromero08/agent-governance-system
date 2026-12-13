"""Generate phase decks for sequential calibration and future decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from pathlib import Path
from random import Random
import sys

BASE = Path(__file__).resolve().parent
PREV = BASE.parent/"self_challenge"
sys.path.insert(0,str(BASE.parent/"choosing_procedures"))
from matched import ALL,TAPS,Device
sys.path.insert(0,str(PREV))


def installation(seed,contexts,style="any",replicas=3,*,scramble=False):
    """Modulate the second bit globally, by context, or at individual rows."""
    rng = Random(seed)
    n = contexts
    if style=="any":
        style = rng.choice(("context","row","mixed","paired","incomplete"))
    names = [rng.sample(range(4),4) for _ in range(n)]
    rows = [(g,k&1,k>>1,names[g][k]) for g in range(n) for k in range(4)
            for _ in range(replicas)]
    rng.shuffle(rows)
    x = [a for g,a,b,y in rows]
    y = [b for g,a,b,y in rows]
    partial = [[b if a==k else 0 for g,a,b,z in rows] for k in range(2)]
    intercept = set(rng.sample(range(n),rng.randint(1,n-1)))
    shifted = [a if g in intercept else b for g,a,b,z in rows]
    def noisy():
        # A permutation within a context keeps a balanced individual
        # histogram. The same public answer can have several signatures.
        col = y.copy()
        for g in rng.sample(range(n),rng.randint(1,n)):
            u = rng.choice((0,1))
            group = [j for j,row in enumerate(rows) if row[0]==g and row[1]==u]
            i,j = [rng.choice([j for j in group if y[j]==k]) for k in (0,1)]
            col[i],col[j] = col[j],col[i]
        return col
    if style=="paired":
        cols = [shifted,x,y,*partial]
    elif style=="incomplete":
        cols = [x,*partial[:1],x]
    elif style in ("context","row","mixed"):
        cols = [x,*partial]
        if style!="row":
            cols.append(shifted)
        if style!="context":
            cols.append(noisy())
    else:
        raise ValueError("Unknown style")
    extras = [rng.choice(cols) for _ in range(rng.randrange(4))]
    tail = cols[1:] + extras
    rng.shuffle(tail)
    decks = []
    for col in [cols[0],*tail]:
        phase = [rng.randrange(2) for _ in range(n)]
        if col is x and not scramble:
            # The receiver knows the context only after both readings.
            # Preserve which branch can ask each partial question.
            phase = [phase[0]]*n
        mask = rng.choice(TAPS)
        decks.append(tuple(mask if bit^phase[row[0]] else ALL^mask
                           for row,bit in zip(rows,col,strict=True)))
    return Device(tuple(decks),(1,)*len(decks),tuple((g,z) for g,a,b,z in rows),2)
