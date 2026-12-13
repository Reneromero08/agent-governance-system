"""Generate fresh required workloads separately from the placement search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from itertools import product
from random import Random

DEVELOPMENT = [
    ("easy","single","pair","short","absent"),
    ("long","woven","pair","absent","short"),
]
ORDINARY = ("easy","single","pair","long","absent","woven","mixed","random","random","random")
LARGE = ("two","long","woven","random")


def batches(stage):
    if stage in (0,1):
        return [(4,False,k,951000000+stage*1000+i)
                for i,k in enumerate(DEVELOPMENT[stage])]
    if stage==2:
        return [(r,changed,k,952000000+r*10000+int(changed)*1000+i)
                for r,changed in product((5,6),(False,True))
                for i,k in enumerate(ORDINARY if r==5 else LARGE)]
    raise ValueError("Invalid stage")


def basis(r,rng):
    span = {0}
    out = []
    while len(out)<r:
        mask = rng.randrange(1<<(r-1),1<<r)
        if mask not in span:
            out.append(mask)
            span.update({mask^v for v in span})
    return out


def bundles(kind,r,rng):
    def twins(i):
        return [(i,i+1,i+2),(i+1,i+2,i)]
    def displaced(d):
        return [(j,j+1) for j in range(d-1)]+[(0,)]
    def singles(start):
        return [(j,) for j in range(start,r)]
    if kind=="single":
        return [(0,1)]+singles(2)+[(2,)]
    if kind=="pair":
        return twins(0)+2*singles(3)
    if kind=="two":
        return twins(0)+twins(3)+2*singles(6)
    if kind=="easy":
        return singles(0)
    if kind=="short":
        return displaced(2)+singles(2)
    if kind=="long":
        return displaced(r)
    if kind=="absent":
        return singles(1)+[(1,)]
    if kind=="woven":
        return [(0,1,r-1)]+[(j,j+1) for j in range(1,r-2)]+[(r-2,r-1,0)]
    if kind=="mixed":
        return twins(0)+[(3,4),(3,),(3,)]
    if kind=="random":
        return [tuple(rng.sample(range(r),rng.randrange(1,4))) for _ in range(r+1)]
    raise ValueError("Unknown bundle")


def generate(r,changed,kind,seed):
    rng = Random(seed)
    masks = basis(r,rng)
    eligible = [i for i in range(r-1) if not changed or i!=1]
    items = []
    for pack in bundles(kind,r,rng):
        # Preserve row order within displacement chains. The other
        # families can assign any available sequence of layers.
        rows = eligible[:]
        if kind in ("random","woven","two"):
            rng.shuffle(rows)
        if len(pack)>len(rows):
            raise ValueError("Not enough active rows")
        items.append(tuple(sorted((i,r+b) for i,j in zip(rows,pack)
                                  for b in range(r) if masks[j]>>b&1)))
    # The extra copies are distinct tasks, all with nonzero
    # affine offsets. The high y interaction balances the
    # derivative in row i, when that row exists.
    for i in range(1,r-1):
        items.extend([((0,i),(i,2*r-1))]*2)
    # Interleave the two catalogues without breaking the order
    # of the chain meant to exercise reassignment.
    if kind in ("short","long","mixed"):
        split = len(items)-2*(r-2)
        tail = items[split:]
        rng.shuffle(tail)
        items = items[:split]
        for q in tail:
            items.insert(rng.randrange(len(items)+1),q)
    else:
        rng.shuffle(items)
    offsets = rng.sample(range(1,4**r),len(items))
    return [(q,offset) for q,offset in zip(items,offsets,strict=True)]


def later(r,seed):
    rng = Random(seed+10000000)
    return [rng.getrandbits(4**r) for _ in range(6)]
