"""Search for indistinguishable inputs after all policy outputs are fixed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gap242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from itertools import combinations,product
from math import fsum,sqrt

from check_gap242 import exact, layouts, UNIT, dot, nearest
from partial242 import EPS, WIDTH, template


def correction(row,q):
    # Adjust only the latent vector, strictly within each quantization cell.
    # First try zero correction. The verifier needs no knowledge of the search.
    p = dot(row.b,q)
    def clamp(x):
        return min(UNIT//2-1,max(1-UNIT//2,x))
    delta = [clamp(nearest(UNIT*(p*b-x*row.norm),row.norm)) for b,x in zip(row.b,q)]
    for c in ([0]*4,delta):
        v = [UNIT*t+e for t,e in zip(q,c)]
        norm = row.norm*dot(v,v)
        if 625**2*(norm-dot(v,row.b)**2)<=norm:
            return c
    return None


@lru_cache(None)
def extreme(row,mask,sign):
    """Propose integer completions near the continuous projection boundary."""
    q = row.q
    if mask==15:
        return [mask,list(q),[0]*4]
    b = template(row.seed)
    fixed = [i for i in range(4) if mask>>i&1]
    free = [i for i in range(4) if i not in fixed]
    total = fsum(x*x for x in b)
    power = fsum(b[i]**2 for i in fixed)
    rest = total-power
    y = fsum(b[i]*q[i] for i in fixed)/power
    err = fsum((q[i]-y*b[i])**2 for i in fixed)
    norm = fsum(q[i]**2 for i in fixed)
    lo,hi = 0,.1*y
    for _ in range(52):
        d = (lo+hi)/2
        residual = sqrt(err+power*rest*d*d/total)
        if residual<=EPS*sqrt(norm+rest*(y+sign*d)**2)+1+EPS:
            lo = d
        else:
            hi = d
    guess = [round((y+sign*lo)*b[i]) for i in free]
    best = [mask,list(q),[0]*4]
    value = sign*row.x
    for ds in product(range(-2,3),repeat=len(free)):
        alt = list(q)
        for i,u,v in zip(free,guess,ds):
            alt[i] = u+v
        obj = sign*row.project(alt)
        if obj<=value:
            continue
        c = correction(row,alt)
        if c is not None:
            best,value = [mask,alt,c],obj
    return best


def pair(rows,i,j,step,cost):
    xs = [r.x for r in rows[:step]]
    truth = exact(xs)
    gap = xs[i]-xs[j]
    direction = (1 if gap>0 else -1)*(1 if abs(gap)<=WIDTH else -1)
    left,right = {},{}
    for a,b in layouts(cost):
        left[a] = extreme(rows[i],a,direction)
        right[b] = extreme(rows[j],b,-direction)
        changed = xs.copy()
        changed[i] = rows[i].project(left[a][1])
        changed[j] = rows[j].project(right[b][1])
        if exact(changed)==truth:
            return None
    return dict(ids=[i,j],at=step,need=cost,left=list(left.values()),right=list(right.values()))


def unseen(rows):
    """Replace one wholly unread packet at a time by a pure leading mode."""
    xs = [r.x for r in rows]
    ref = exact(xs)
    for i,row in enumerate(rows):
        for j,x in enumerate(xs):
            if i in ref[j] or len(ref[j])<3:
                continue
            q = [nearest(x*b,row.scale) for b in row.b]
            changed = xs.copy()
            changed[i] = row.realize(q,[0]*4)
            if exact(changed)!=ref:
                yield q
                break
        else:
            raise ValueError("No unseen-row witness")


def build(rows,final,online,last):
    """Search disjoint pairs. Final and online depths suggest budgets only."""
    proof = dict(unseen=list(unseen(rows)))
    used = set()
    for arm,depths in (("final",final),("extra",online)):
        certificates = []
        for i,j in combinations(range(len(rows)),2):
            if i in used or j in used:
                continue
            price = depths[i]+depths[j]
            if price<=2:
                continue
            a,b = rows[i].bound(1)
            c,d = rows[j].bound(1)
            if not max(a-d,c-b)<=WIDTH<max(b-c,d-a):
                continue
            step = len(rows) if arm=="final" else max(last[i],last[j])
            item = pair(rows,i,j,step,price)
            if item is not None:
                certificates.append(item)
                used.update([i,j])
        proof[arm] = certificates
    return proof
