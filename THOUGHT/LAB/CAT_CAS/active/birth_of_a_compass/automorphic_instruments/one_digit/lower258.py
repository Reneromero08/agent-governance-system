"""Force identical adaptive transcripts by a kernel at the base replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lower258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import defaultdict
from math import ceil
from fractions import Fraction as F
from atlas256 import split
from audit257 import factors,poly,damp
from limits257 import BASE
from peel227 import need,lock,save,mode,encoded,digest

R = F(30001,1000000)


def affine():
    # No powers or products of two varied primes can survive the disk.
    # At p<=924 use m+u,m-u (two dimensions); above, D/2,-D/2.
    # Each coordinate has radius R. At the cube boundary the ordered
    # loss or difference loss in at least one coordinate is >=R.
    anchors = {(2,1):F(2),(2,-1):F(-2)}
    live = {}
    for p,(a,b) in split().items():
        if p<=68:
            continue
        for sign in (1,-1):
            if 5*p<=4624:
                live[a,b*sign] = {f"{p}m":F(1),f"{p}u":F(sign)}
            else:
                live[a,b*sign] = {f"{p}d":F(sign,2)}
    coeff = defaultdict(lambda:defaultdict(F))
    for n,s,parts in factors():
        ids = [pi for pi,e in parts if pi in live for _ in range(e)]
        need(len(ids)<=1,"Quadratic response")
        for pi,e in parts:
            if pi not in live:
                s *= poly(anchors.get(pi,0),e)
        changes = live[ids[0]] if ids else {"base":F(1)}
        for name,x in changes.items():
            coeff[name][n] += s*x
    base = coeff.pop("base")
    normal = abs(base.pop(5))
    minimum = normal-sum(abs(x)*damp(n) for n,x in base.items())
    need(minimum>0 and all(5 not in c for c in coeff.values()),"Normalisation")
    response = {i:sum(abs(x)*damp(n) for n,x in c.items())*R/minimum
                for i,c in coeff.items()}
    need(min(response.values())>0 and len(response)==sum(2 if 5*p<=4624 else 1
         for p in split() if p>68),"Direction count")
    # Common outward lattice so summing hundreds of unrelated denominators
    # stays reproducible within small serialization limits.
    return {i:F(ceil(x*10**30),10**30) for i,x in response.items()},minimum


def bound(weights,depth,task):
    # A mean-only side message is identical throughout this zero-outer-mean
    # family. Ordered loss requires twice the contrast displacement.
    items = sorted((w*(2 if task=="ordered" and i.endswith("d") else 1),i)
                   for i,w in weights.items() if task in ("joint","ordered")
                   or (task=="outer")==i.endswith("d"))
    eps = BASE/2**depth
    z = F(0)
    for k,(w,i) in enumerate(items):
        if z+w>=1 or (z+w)**2>4*eps*(1-z-w)**2:
            break
        z += w
    else:
        k = len(items)
    # A complex kernel without any noise allowance gives a second bound.
    count = len(items)
    real = k+1
    complex_count = count//2+1
    dim = {"inner":148,"outer":233,"joint":381,"ordered":381}[task]
    return dict(depth=depth,task=task,dimension=dim,nonadaptive=dim+1,
                affine=count,exact=complex_count,adaptive=max(real,complex_count),
                eps=str(eps),z=str(z),charge=str(z*z/(2*(1-z)**2)),
                kernel_size=k,coordinates=[i for _,i in items[:k]])


def run():
    weights,minimum = affine()
    out = [bound(weights,b,task) for task,b in (("inner",27),("outer",31),
                                               ("joint",31),("ordered",33))]
    for case in out:
        print(case["task"],case["depth"],case["adaptive"],case["nonadaptive"],
              float(F(case["z"])),float(F(case["charge"])/F(case["eps"])))
    return dict(floor=str(minimum),weights={i:str(w) for i,w in weights.items()},rows=out)


if __name__=="__main__":
    write = mode()
    names = ("lower258.py","audit257.py","atlas256.py","bridge256.py","limits257.py")
    save("lower258.json",encoded(dict(inputs={f:digest(lock(f)) for f in names},**run())),write)
