"""Independent physical generators. Public rows are separate from the calibration backend.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from random import Random
from pathlib import Path
import sys

sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"discovering_the_phase_law"))
from sweep71 import panels

SEED = 72089419
FULL = ((2,2),(2,3),(3,2),(2,4),(5,2),(3,3))
LARGE = ((2,5),(7,2),(2,6),(3,4),(5,3),(2,8),(3,6),(2,10),(2,14))
KINDS = ("linear","warped","branch","split","chip","middle","curved","tilt")
REPEATS = 4


def draw(p,e,name,i,seed):
    # Unordered coefficient vectors. The test never receives the generator
    # order, seeds, distributions or a witness assignment.
    q = p**e
    r = Random(seed*1000000+q*1000+10*i+KINDS.index(name))
    u = [r.randrange(q) for _ in range(q)]
    b = r.randrange(q)
    if name=="linear":
        rate,origin = r.randrange(q),r.randrange(q)
        u = [(rate*t+origin)%q for t in range(q)]
    if name in ("linear","warped"):
        g = [b]*q
    else:
        # Uniform multiples of p translated by b. Randomize labels.
        g = [(b+p*t)%q for t in range(q)]
        if name=="curved":
            h,j = r.randrange(q),r.randrange(q)
            g = [(b+p*(t**2+h*t+j))%q for t in range(q)]
        if name=="split":
            # Two distinct rates modulo p.
            for j in range(q//2):
                g[j] = (g[j]+1)%q
        if name=="chip":
            g[0] = (g[0]+p**(e-1))%q
        if name=="middle" and e>=3:
            g = [(v+p)%q if v==b else v for v in g]
        if name=="tilt":
            rate,origin = r.randrange(q),r.randrange(q)
            u = [(rate*t+origin)%q for t in range(q)]
        else:
            r.shuffle(g)
    return u,g


def cases(sizes=FULL,reps=REPEATS,seed=SEED):
    seq = [(p,e,k,i) for p,e in sizes for k in KINDS for i in range(reps)
           if e>2 or k!="middle"]
    Random(seed).shuffle(seq)
    for p,e,k,i in seq:
        yield (p,e,k,i),draw(p,e,k,i,seed)


def panel(key,seed=SEED):
    p,e,k,i = key
    return panels(p**e,i,seed)


def raw(device,t,r):
    u,g = device
    return (u[t]+g[t]*r)%len(u)


def ask_stream(device,indices):
    return [[t,raw(device,t,0),raw(device,t,1)] for t in indices]
