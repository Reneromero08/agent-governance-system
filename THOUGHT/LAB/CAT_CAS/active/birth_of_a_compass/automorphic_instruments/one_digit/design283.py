"""Synthesize monitor and time access before reading coefficient intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
"""
from functools import lru_cache
from itertools import product,combinations
from design282 import geometry, Q, pin, save, check

DIALS = tuple(range(8))


def bench(code,u,v):
    # All controls public. The injector sees both upstream signs.
    p,q,r = (-1 if code&bit else 1 for bit in (1,2,4))
    common = p*r*u+p*r*v
    return (q*common,common,u,p*u,-q*common)


def calibration():
    return [list(zip(bench(c,1,0),bench(c,0,1),strict=True)) for c in DIALS]


@lru_cache(None)
def temporal(tag):
    return geometry(tag,(1,)*len(tag))


def design(table):
    # A path with a fixed calibration direction reads a signed scalar
    # combination. Each path has its own drift. No hardware labels here.
    tags,axes = [],[]
    for path in zip(*table,strict=True):
        axis = path[0]
        signs = tuple(1 if z==axis else -1 for z in path)
        check(all(tuple(h*x for x in axis)==z for h,z in zip(signs,path,strict=True)),"fixed axes")
        tags.append(signs)
        axes.append(axis)
    a,b = axes[0]
    history = []
    for size in range(3,7):
        counts = [0]*len(axes)
        best = None
        for j,(x,y) in enumerate(axes):
            if a*y==b*x:
                continue
            for rest in product(range(len(table)),repeat=size-1):
                seq = (0,)+rest
                first = tuple(tags[0][k] for k in seq)
                second = tuple(tags[j][k] for k in seq)
                g,cz = temporal(first)
                h,dz = temporal(second)
                if not g or not h:
                    continue
                counts[j] += 1
                changes = sum((i^k).bit_count() for i,k in zip(seq,seq[1:]+(0,),strict=True))
                order = (-min(g,h),changes,j,seq)
                if best is None or order<best[0]:
                    best = (order,dict(monitor=j,sequence=seq,changes=changes,
                                      margins=[str(g),str(h)],tags=[first,second],contrasts=[cz,dz]))
        history.append([size,counts])
        if best:
            return dict(axes=axes,history=history,answer=best[1])
    return dict(axes=axes,history=history,answer=None)


def access():
    table = calibration()
    d = design(table)
    check(d["answer"] is not None,"no access found")
    j = d["answer"]["monitor"]
    # Blind the useful tap by moving it behind the addition, retaining its tag.
    moved = [row.copy() for row in table]
    for line in moved:
        sign = line[j][0]
        line[j] = sign,sign
    blind = design(moved)
    check(blind["answer"] is None,"moved tap")
    return dict(inputs={f:pin(f) for f in ("PLAN283.md","design283.py","design282.py")},
                calibration=table,design=d,moved=blind)


if __name__=="__main__":
    d = access()
    save("access283.json",d)
    print(d["design"])
