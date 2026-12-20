"""A task-specific landmark planner. Input handles have no shared names.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_reference.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an executable decision without identifying the entire frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite noiseless observers with shared late symbols, no hardware claim
"""
from itertools import combinations
from instrument import calibrate, invent


def maps(left, right):
    """All bijections respecting the two public structures.
    Each consists of an edge-color matrix and unordered unoriented binary cuts.
    """
    edges, cuts = left
    other, targets = right
    n = len(edges)
    if len(other)!=n or len(cuts)!=len(targets):
        return ()
    def pattern(bank,indices):
        rows = []
        for mask in bank:
            vals = tuple((mask>>i)&1 for i in indices)
            rows.append(tuple(x^vals[0] for x in vals))
        return sorted(rows)
    prefixes = [pattern(cuts,range(i+1)) for i in range(n)]

    def extend(placed):
        i = len(placed)
        if i==n:
            yield placed
            return
        for j in range(n):
            if j in placed:
                continue
            trial = placed+(j,)
            if any(edges[i][k]!=other[j][v] or edges[k][i]!=other[v][j]
                   for k,v in enumerate(trial)):
                continue
            if pattern(targets,trial)==prefixes[i]:
                yield from extend(trial)
    return tuple(extend(()))


def move(code,p):
    result = [None]*len(code)
    for i,j in enumerate(p):
        result[j] = code[i]
    return tuple(result)


def landmarks(code, automorphisms):
    # Each harmful symmetry contributes one set of points to hit.
    n = len(code)
    constraints = {sum(1<<i for i,j in enumerate(p) if i!=j)
                   for p in automorphisms if any(code[i]!=code[j] for i,j in enumerate(p))}
    for size in range(n+1):
        for subset in combinations(range(n),size):
            mask = sum(1<<i for i in subset)
            if all(mask & support for support in constraints):
                return subset
    raise ValueError('invalid automorphisms')


def transport(code, candidates, anchors):
    versions = {move(code,p) for p in candidates if all(p[i]==j for i,j in anchors)}
    if not versions:
        raise ValueError('inconsistent references')
    if len(versions)>1:
        return None
    return versions.pop()


def realize(code,cols,decoder):
    # Only the transported message serves as supervision for local probes.
    rows = [[[1-v,v]] for v in code]
    score,_,_,(root,arms,translation) = invent(calibrate(rows),cols)
    if score!=len(code):
        return None
    return root,arms,tuple(tuple(y[v] for v in translation[0]) for y in decoder)
