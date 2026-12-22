"""Post-score theorem. Allow arbitrary prewritten questions and ambiguous bits.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from itertools import combinations
from functools import cache
from fractions import Fraction
from pathlib import Path
import json
import sys


def cover(points,epsilon):
    n = len(points)
    pairs = list(combinations(range(n),2))
    masks = {}
    # Any two strictly separated sets have a maximum gap normal either
    # parallel to a point difference or perpendicular to a supporting edge.
    for i,j in pairs:
        x,y = [u-v for u,v in zip(points[i],points[j])]
        for a,b in ((x,y),(-y,x)):
            p = [u*a+v*b for u,v in points]
            fee = 4*epsilon**2*(a*a+b*b)
            for left in sorted(set(p)):
                right = min((z for z in p if z>left and (z-left)**2>fee),default=None)
                if right is None:
                    continue
                lo = [k for k,z in enumerate(p) if z<=left]
                hi = [k for k,z in enumerate(p) if z>=right]
                m = sum(1<<k for k,(s,t) in enumerate(pairs)
                        if (s in lo and t in hi) or (s in hi and t in lo))
                masks.setdefault(m,[a,b,left+right,lo,hi])
    full = (1<<len(pairs))-1
    maximal = sorted(m for m in masks if not any(m!=t and m&t==m for t in masks))
    if not all(any(m&(1<<k) for m in maximal) for k in range(len(pairs))):
        raise ValueError("no batch can separate")

    @cache
    def search(todo):
        if not todo:
            return ()
        choices = min(([m for m in maximal if m&(1<<k)] for k in range(len(pairs))
                       if todo&(1<<k)),key=len)
        return min(((m,)+search(todo&~m) for m in choices),key=len)
    path = search(full)
    return len(maximal),[masks[m] for m in path]


def run():
    data = json.loads(Path("trees.json").read_bytes())
    out = []
    for row in data["panels"]:
        b = row["prices"]["active"]["sufficient"]
        eps = Fraction(data["scale"],2**b)
        r = row["radius"]
        if eps<=r:
            raise ValueError("optimistic slack")
        count,relaxed = cover(row["centers"],eps-r)
        _,safe = cover(row["centers"],eps+r)
        out.append(dict(weight=row["weight"],N=row["N"],bits=b,lower=len(relaxed),
                        upper=len(safe),maximal_relaxed=count,questions=safe))
    return out


if __name__=="__main__":
    data = run()
    if sys.argv[1:]==["--check"]:
        if data!=json.loads(Path("batch.json").read_bytes()):
            raise ValueError("batch drift")
        print("Batch covers and lower bounds replayed")
    elif len(sys.argv)==1:
        with Path("batch.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    else:
        raise ValueError("usage [--check]")
