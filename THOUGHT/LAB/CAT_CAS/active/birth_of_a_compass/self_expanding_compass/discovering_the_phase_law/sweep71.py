"""Generate public calibration tables separately from physical channel replay.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from itertools import product
from random import Random

SEED = 71318307
SCHOOLS = 24
CLOCKS = (4,5,6,7,8,9,10,12)
MOUNTS = ((0,1),(0,-1),(0,2),(0,4),(-1,1),(-1,2),(1,0))
REPEATS = 4


def bench(q,a,b):
    # Public calibration grid. A row [t,d] contains the incoming
    # symbol, the outgoing map on arbitrary symbols and old reading.
    return dict(q=q,grid=[[(t+a*d)%q,[(u+b*d)%q for u in range(q)],(t+d)%q]
                          for t,d in product(range(q),repeat=2)])


def school(i,seed=SEED):
    # All 24 permutations of the cycle's starting frame. The anonymous
    # gates are a cycle, adjacent transposition and one directed merge.
    from itertools import permutations
    frame = list(permutations(range(4)))[i]
    r = Random(seed+i)
    back = [frame.index(z) for z in range(4)]
    gates = [[frame[f[z]] for z in back] for f in
             ([1,2,3,0],[1,0,2,3],[1,1,2,3])]
    r.shuffle(gates)
    return dict(gates=gates,**bench(4,0,1))


def rig(q,a,b,seed=SEED):
    # For transfer only, two generic mixers combine any program's output
    # with its unmodified input. No output exponent is designated.
    tables = [[[(s+h*t)%q for t in range(q)] for s in range(q)] for h in (1,-1)]
    Random(seed+71000+q*500+a*9+b).shuffle(tables)
    return dict(mix=tables,**bench(q,a,b))


def panels(q,i,seed=SEED):
    # Same underlying public family across all mounts. Every uniform
    # row is present. Three nearby orbits force local fault correction.
    rng = Random(seed+10100*q+i)
    starts = [[0]*8]
    for j in rng.sample(range(8),3):
        w = [0]*8
        w[j] = rng.randrange(1,q)
        starts.append(w)
    x = [[(v+h)%q for v in source] for source in starts for h in range(q)]
    rng.shuffle(x)
    f = [0]+[rng.randrange(q) for _ in range(q*q-1)]
    t = [(u+f[q*((v-u)%q)+(w-u)%q])%q for u,v,w in product(range(q),repeat=3)]
    assert len(set(map(tuple,x)))==4*q
    return dict(x=x,t=t,q=q)


def devices():
    return [(q,a,b) for q in CLOCKS for a,b in MOUNTS]
