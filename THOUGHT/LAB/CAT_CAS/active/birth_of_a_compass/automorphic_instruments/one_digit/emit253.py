"""Simulate blind pilots and then acquire new measurements at precommitted depths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh emit253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from hashlib import shake_256
import argparse
import json
from peel227 import digest,encoded,lock,need,save
from predict253 import N,point
from transfer252 import NOISE,U,line,moments

PATTERNS = ("random","plusQ","minusQ","plusG","minusG")
ARMS = ("primary","raw","transport")
SOURCES = ("PLAN253.md","predict253.py","emit253.py","precision252.py","transfer252.py",
           "curiosity251.py","quiet251.py","dense251.txt","budgets253.json","peel227.py")


def random_mask(label):
    data = shake_256(("study253/"+label).encode("ascii")).digest(N)
    return [1 if z&1 else -1 for z in data]


def disturb(row,v,b):
    # Downward integer rounding keeps the realized error in the cube.
    eps = NOISE//2**b
    y = [t+eps*w for t,w in zip(row,v,strict=True)]
    return [z-y[0] for z in y]


def inputs():
    rows = [list(map(int,row.split())) for row in lock("dense251.txt").splitlines()]
    need(len(rows)==76 and all(len(x)==N for x in rows),"Archived input")
    for j,x in enumerate(rows):
        for pattern in PATTERNS:
            if pattern=="random":
                v = random_mask("pilot/"+str(j))
            else:
                w = moments()[1][0] if pattern[-1]=="Q" else line(37)
                s = -1 if pattern.startswith("minus") else 1
                v = [s if t>=0 else -s for t in w]
            yield j,pattern,x,disturb(x,v,0)


def run(write):
    src = {k:digest(lock(k)) for k in SOURCES}
    frozen = json.loads(lock("budgets253.json"))["rows"]
    results = []
    for (i,pattern,x,first),decision in zip(inputs(),frozen,strict=True):
        need(decision["tape"]==digest(encoded(first)),"Pilot identity")
        # Common fresh signs for equal-depth comparisons across policies.
        noise = random_mask("final/"+str(i)+"/"+pattern)
        out = {}
        for arm in ARMS:
            b = decision[arm]
            last = None if b is None else first if b==0 else disturb(x,noise,b)
            out[arm] = dict(bits=b,readings=N*(1+int(bool(b))),extra=N*(b or 0),
                            pair=point(last) if last is not None else None)
        results.append(dict(i=i,pattern=pattern,arms=out,
                            clean=point(x) if pattern=="random" else None))
    data = encoded(dict(inputs=src,rows=results,scale=U))
    save("forecasts253.json",data,write)
    print("Forecasts",len(results),digest(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("pilots","check","write"):
        action.add_argument("--"+name,action="store_true")
    args = parser.parse_args()
    if args.pilots:
        for *_,packet in inputs():
            print(*packet)
    else:
        run(args.write)
