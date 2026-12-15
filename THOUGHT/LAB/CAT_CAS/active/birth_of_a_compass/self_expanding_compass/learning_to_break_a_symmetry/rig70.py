"""Independent pre-drift sign profiles, determined by X alone on a given rig.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from hashlib import shake_256
from itertools import product
from random import Random

from source70 import require
from chambers69 import public
from obstruction69 import independent,SEED

WIDTHS = (8,16,32,64)
COUNT = 32
DRAW = 700782549


def pack(X,law,width,bus,limit=6):
    require(len(set(map(tuple,X)))==len(X)==len(bus),"rows")
    require(all(0<=u<1<<width for u in bus) and len(law)==64,"rig")
    return dict(x=X,t=list(law),width=width,bus=bus,limit=limit)


def archive(laws):
    domains = independent()
    for i,t in enumerate(laws):
        for j in range(2):
            panel = public(SEED+2000+1000*j+i,domains[(i+j)%2])
            X = panel["sites"]
            assert panel["base"]==X
            # Two independent half-turn switches per raw site.
            bus = [sum(v<<(2*q) for q,v in enumerate(row)) for row in X]
            yield pack(X,t,16,bus)


def fresh(d,i,seed=DRAW):
    # No planted masks, rank rejection or rerolls based on any channel.
    rng = Random(seed+1000*d+i)
    forms = rng.sample(range(4**7),d)
    X = []
    for f in forms:
        u = [0]+[(f>>(2*j))%4 for j in range(7)]
        for h in rng.sample(range(4),2):
            X.append([(v+h)%4 for v in u])
    rng.shuffle(X)
    # Fresh shift-covariant ternary function. Never send the factorization.
    a = [rng.randrange(4) for _ in range(16)]
    law = [(x+a[4*((y-x)%4)+(z-x)%4])%4 for x,y,z in product(range(4),repeat=3)]
    # A random Boolean feature bank, public on every possible row of this
    # family. No input from hidden labels, pair identities, scores or laws.
    salt = rng.getrandbits(128).to_bytes(16,"little")
    bits = [int.from_bytes(shake_256(salt+bytes(x)).digest(d//8),"little") for x in X]
    return pack(X,law,d,bits)


def decoys():
    # The last raw site differs. Projection can buy the two missing
    # differences, provided the budget is two or more.
    x = [[0]*8,[0]*7+[1]]
    law = [z for _,_,z in product(range(4),repeat=3)]
    yield pack(x,law,2,[0,1],1)
    yield pack(x,law,2,[0,1],2)
    # The same budget pair with a universal old collision.
    z = [[0]*8,[1]*8]
    yield pack(z,law,2,[0,1],2)
    yield pack(z,law,2,[0,1],3)
    # An odd dependency. Every pair can be split on its own.
    yield pack([[v]*8 for v in range(3)],law,2,[0,1,2])
    # A blind bank, then a family that is sufficient from the start.
    yield pack(z,law,2,[1,1])
    yield pack([[0]*8,[0,1,2,3]*2],law,2,[1,0])


def series(laws):
    yield from archive(laws)
    for d in WIDTHS:
        for i in range(COUNT):
            yield fresh(d,i)
    yield from decoys()
