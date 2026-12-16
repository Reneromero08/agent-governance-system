"""Fit a relation from binary outcomes and turn it into permutations.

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
from itertools import permutations
from random import Random


def relations(grid):
    n = len(grid)
    # Grid rows are opaque contexts. Only equality within one row is
    # meaningful. There is no clock arithmetic in these descriptions.
    cols = list(zip(*grid,strict=True))
    masses = [sum(row.count(x) for x,row in zip(col,grid,strict=True)) for col in cols]
    def features(i,j):
        bits = [a==b for a,b in zip(cols[i],cols[j],strict=True)]
        k = sum(bits)
        return (0,i==j,bits[0],bits[-1],k>0,k==n,2*k>=n,k%2,k>1,k,
                masses[i],masses[i]==masses[j])
    return tuple(zip(*(features(i,j) for i in range(n) for j in range(n)),strict=True))


def stable(color,perm):
    n = len(perm)
    return all(color[i*n+j]==color[x*n+y]
               for i,x in enumerate(perm) for j,y in enumerate(perm))


def learn(banks):
    losses = None
    totals = []
    for grid,truth in banks:
        n = len(grid)
        features = relations(grid)
        if losses is None:
            losses = [0]*len(features)
        for perm,y in zip(permutations(range(n)),truth,strict=True):
            for k,col in enumerate(features):
                losses[k] += stable(col,perm)!=y
        totals.append([n,len(truth),sum(truth)])
    return dict(index=losses.index(min(losses)),errors=losses,sample=totals)


def proposals(grid,index,seed,limit):
    # No backtracking. Extend a partial assignment only with a
    # compatible image. Cycles and arbitrary support sizes are legal.
    rng = Random(seed)
    n = len(grid)
    color = relations(grid)[index]
    vertices = range(n)
    sig = [sorted(color[n*i:n*(i+1)]) for i in vertices]
    seen = {tuple(vertices)}
    out = []
    work = 0
    for _ in range(limit):
        order = rng.sample(vertices,n)
        mapping = {}
        free = set(vertices)
        for i in order:
            choices = []
            for j in sorted(free):
                work += 1
                if sig[i]==sig[j] and all(color[i*n+x]==color[j*n+y] and
                                         color[x*n+i]==color[y*n+j] for x,y in mapping.items()):
                    choices.append(j)
            if not choices:
                break
            if i in choices and mapping and rng.randrange(3)==0:
                j = i
            else:
                j = rng.choice(choices)
            free.remove(j)
            mapping[i] = j
        if free:
            out.append(None)
            continue
        perm = tuple(mapping[i] for i in vertices)
        assert stable(color,perm)
        out.append(None if perm in seen else perm)
        seen.add(perm)
    return out,work
