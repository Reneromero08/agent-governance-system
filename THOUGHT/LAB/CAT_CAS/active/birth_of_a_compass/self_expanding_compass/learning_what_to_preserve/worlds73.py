"""Case owner. The induction channel has no access to these functions.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from itertools import permutations,combinations
from random import Random
from pathlib import Path
import sys

sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"choosing_which_symmetry_to_keep"))
from reader72 import calibrate
from repair72 import scaffold

PARTS = {4:((2,2),),8:((2,3),),9:((3,2),),12:((3,1),(2,2)),
         16:((2,4),),18:((2,1),(3,2)),25:((5,2),)}
TRAIN = (4,8)
TEST = (8,9,12,16,18)
SEED = 738263451
PRACTICE = 7312291
KINDS = ("singles","overlap","wide")
IDENTITY = tuple(range(6))


def perm(rng,q):
    return rng.sample(range(q),q)


def blind(g,rng):
    q = len(g)
    grid = []
    for r in perm(rng,q):
        labels = perm(rng,q)
        grid.append([labels[s*r%q] for s in g])
    return grid


def legal(z,g):
    q = len(z)
    return all(len({(a+r*b)%q for a,b in zip(z,g,strict=True)})==q for r in range(q))


def school():
    rng = Random(73914)
    for q in TRAIN:
        z = perm(rng,q)
        g = [(2*a+1)%q for a in z]
        yield blind(g,rng),[legal([z[i] for i in pi],g) for pi in permutations(range(q))]


def device(q,rng,parent):
    # Combine coprime clocks only at the interface. The component
    # programs come from the frozen Reader 72 pages.
    parts = PARTS[q]
    u = [rng.randrange(q) for _ in range(q)]
    g,z = [0]*q,[0]*q
    for p,e in parts:
        n = p**e
        b = rng.randrange(n)
        rates = [(b+p*t)%n for t in perm(rng,n)]
        reply = calibrate(p,e,parent[:3],parent[3:],lambda i:(0,rates[i]))
        assert reply["paid"]==2*n and reply["kind"]=="build"
        w = (q//n)*pow(q//n,-1,n)
        for t in range(q):
            g[t] = (g[t]+w*rates[t%n])%q
            z[t] = (z[t]+w*reply["program"][t%n])%q
    order = perm(rng,q)
    g,z = [[a[i] for i in order] for a in (g,z)]
    assert legal(z,g)
    return u,g,z


def panel(q,kind,rng):
    # Each motif supplies an orbit. Some simultaneously occupy
    # two nearby sites, outside the old three-singleton fallback.
    offsets = [[0]*8]
    sites = perm(rng,8)
    patterns = dict(singles=[(0,),(1,),(2,)],overlap=[(0,),(1,),(0,1),(1,2)],
                    wide=[(0,),(1,),(2,),(3,),(1,3)])[kind]
    delta = [rng.randrange(1,q) for _ in range(8)]
    for pattern in patterns:
        a = [0]*8
        for i in pattern:
            a[sites[i]] = delta[i]
        offsets.append(a)
    v = [0]+[rng.randrange(q) for _ in range(q*q-1)]
    t = [(i+v[q*((j-i)%q)+(k-i)%q])%q
         for i in range(q) for j in range(q) for k in range(q)]
    rows = [[(x+h)%q for x in a] for a in offsets for h in range(q)]
    assert len(set(map(tuple,rows)))==len(rows)
    return dict(q=q,x=rows,t=t)


def fixture(rng,task):
    # A bank designed for the panel using only the supports. Balance
    # incidence so a single local exception is not trivially invisible.
    pool = list(combinations(range(8),3))
    sites = sorted({j for a in task["x"][::task["q"]] for j,v in enumerate(a) if v})
    bank = []
    for j in range(12):
        site = sites[j%len(sites)]
        abc = rng.choice([a for a in pool if site in a])
        pool.remove(abc)
        bank.append([int(j<6 or j>=10),*rng.sample(abc,3)])
    return bank


def draw(q,kind,i,seed,parent):
    rng = Random(seed*100000+q*1000+KINDS.index(kind)*100+i)
    dev = device(q,rng,parent)
    task = panel(q,kind,rng)
    bank = fixture(rng,task)
    return dict(device=dev,task=task,bank=bank,grid=blind(dev[1],rng),
                fallback=scaffold(task),salt=rng.getrandbits(48))


def keys(sizes,n,seed):
    assert n<=100
    cases = [(q,k,i) for q in sizes for k in KINDS for i in range(n)]
    Random(seed).shuffle(cases)
    return cases
